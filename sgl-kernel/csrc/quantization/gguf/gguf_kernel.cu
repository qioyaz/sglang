// Adatped from
// https://github.com/vllm-project/vllm/blob/755ed7b05be4743237d3339c4ff8c22bcaae04f4/csrc/quantization/gguf/gguf_kernel.cu
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>

// dont use clang-format here, it breaks the include order
// clang-format off
#include "utils.h"

#include "ggml-common.h"
#include "vecdotq.cuh"
#include "dequantize.cuh"
#include "mmvq.cuh"
#include "mmq.cuh"
#include "moe.cuh"
#include "moe_vec.cuh"
#include "moe_vec_bf16.cuh"
#include "moe_shared_m1_algo13.cuh"
#include "moe_vec_q6_fp64.cuh"
#include "moe_wmma_bf16.cuh"
#include "moe_grouped_bf16.cuh"
// clang-format off

// Q8 gemv
template <typename scalar_t>
static __global__ void
quantize_q8_1(const scalar_t* __restrict__ x, void* __restrict__ vy, const int kx, const int kx_padded) {
  const auto ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const auto iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1* y = (block_q8_1*)vy;

  const int ib = i_padded / QK8_1;   // block index
  const int iqs = i_padded % QK8_1;  // quant index

  const float xi = ix < kx ? static_cast<float>(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), amax, mask, 32));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), sum, mask, 32);
  }

  const float d = amax / 127;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }

  y[ib].ds.x = __float2half(d);
  y[ib].ds.y = __float2half(sum);
}

// Quantize x as the sum of two Q8_1 rows. The second row quantizes the
// residual left by the stored fp16 scale of the first row. Using that stored
// scale makes q0 + q1 approximate what the vec-dot kernel actually consumes.
template <typename scalar_t>
static __global__ void quantize_q8_1_with_residual(
    const scalar_t* __restrict__ x,
    void* __restrict__ vy,
    void* __restrict__ vy_residual,
    const int kx,
    const int kx_padded) {
  const auto ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const auto iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1* y = (block_q8_1*)vy;
  block_q8_1* y_residual = (block_q8_1*)vy_residual;
  const int ib = i_padded / QK8_1;
  const int iqs = i_padded % QK8_1;

  const float xi = ix < kx ? static_cast<float>(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), amax, mask, 32));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), sum, mask, 32);
  }

  const float d = amax / 127;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  const half d_stored = __float2half(d);
  const float residual = xi - __half2float(d_stored) * static_cast<float>(q);

  float residual_amax = fabsf(residual);

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    residual_amax = fmaxf(
        residual_amax, SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), residual_amax, mask, 32));
  }

  const float residual_d = residual_amax / 127;
  const int8_t residual_q = residual_amax == 0.0f ? 0 : roundf(residual / residual_d);

  y[ib].qs[iqs] = q;
  y_residual[ib].qs[iqs] = residual_q;

  if (iqs > 0) {
    return;
  }

  y[ib].ds.x = d_stored;
  y[ib].ds.y = __float2half(sum);
  y_residual[ib].ds.x = __float2half(residual_d);
  // Q4_K's min term is linear in sum(x). Keep the complete original sum in
  // the primary block and contribute zero from the residual block, so the two
  // passes reproduce the standard Q8_1 min term exactly. Q6_K and Q8_0 ignore
  // ds.y (their MMQ kernels use need_sum=false as well).
  y_residual[ib].ds.y = __float2half(0.0f);
}

template <typename scalar_t>
static void quantize_row_q8_1_cuda(const scalar_t* x, void* vy, const int kx, const int ky, cudaStream_t stream) {
  const int64_t kx_padded = (kx + 512 - 1) / 512 * 512;
  const int block_num_x = (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  constexpr int MAX_BLOCK_SIZE = 65535;
  for (int off = 0; off < ky; off += MAX_BLOCK_SIZE) {
    const int num_blocks_y = std::min(ky, off + MAX_BLOCK_SIZE) - off;
    const dim3 num_blocks(block_num_x, num_blocks_y, 1);
    const dim3 block_size(CUDA_DEQUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(
        &x[off * kx], (int32_t*)vy + off * (kx_padded / 32 * 9), kx, kx_padded);
  }
}

template <typename scalar_t>
static void quantize_row_q8_1_with_residual_cuda(
    const scalar_t* x, void* vy, void* vy_residual, const int kx, const int ky, cudaStream_t stream) {
  const int64_t kx_padded = (kx + 512 - 1) / 512 * 512;
  const int block_num_x = (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  constexpr int MAX_BLOCK_SIZE = 65535;
  for (int off = 0; off < ky; off += MAX_BLOCK_SIZE) {
    const int num_blocks_y = std::min(ky, off + MAX_BLOCK_SIZE) - off;
    const dim3 num_blocks(block_num_x, num_blocks_y, 1);
    const dim3 block_size(CUDA_DEQUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1_with_residual<<<num_blocks, block_size, 0, stream>>>(
        &x[off * kx],
        (int32_t*)vy + off * (kx_padded / 32 * 9),
        (int32_t*)vy_residual + off * (kx_padded / 32 * 9),
        kx,
        kx_padded);
  }
}

torch::Tensor ggml_dequantize(
    torch::Tensor W,  // quant weight
    int64_t type,
    int64_t m,
    int64_t n,
    std::optional<at::ScalarType> const& dtype) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(W));
  auto dtype_ = dtype.value_or(torch::kFloat16);
  auto options = torch::TensorOptions().dtype(dtype_).device(W.device());
  at::Tensor DW = torch::empty({m, n}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_FLOAT_TYPES(DW.scalar_type(), "ggml_dequantize", [&] {
    auto to_cuda = ggml_get_to_cuda<scalar_t>(type);
    to_cuda((void*)W.data_ptr(), (scalar_t*)DW.data_ptr(), m * n, stream);
  });

  return DW;
}

torch::Tensor ggml_mul_mat_vec_a8(
    torch::Tensor W,  // quant weight
    torch::Tensor X,  // input
    int64_t type,
    int64_t row) {
  int col = X.sizes()[1];
  int vecs = X.sizes()[0];
  const int padded = (col + 512 - 1) / 512 * 512;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::empty({vecs, row}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({vecs, padded / 32 * 9}, options);
  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_mul_mat_vec_a8", [&] {
    quantize_row_q8_1_cuda<scalar_t>((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(), col, vecs, stream);
    switch (type) {
      case 2:
        mul_mat_vec_q4_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 3:
        mul_mat_vec_q4_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 6:
        mul_mat_vec_q5_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 7:
        mul_mat_vec_q5_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 8:
        mul_mat_vec_q8_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 10:
        mul_mat_vec_q2_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 11:
        mul_mat_vec_q3_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 12:
        mul_mat_vec_q4_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 13:
        mul_mat_vec_q5_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 14:
        mul_mat_vec_q6_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 16:
        mul_mat_vec_iq2_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 17:
        mul_mat_vec_iq2_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 18:
        mul_mat_vec_iq3_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 19:
        mul_mat_vec_iq1_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 20:
        mul_mat_vec_iq4_nl_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 21:
        mul_mat_vec_iq3_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 22:
        mul_mat_vec_iq2_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 23:
        mul_mat_vec_iq4_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 29:
        mul_mat_vec_iq1_m_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(), (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
    }
  });
  return Y;
}

torch::Tensor ggml_mul_mat_vec_a8_residual(
    torch::Tensor W, torch::Tensor X, int64_t type, int64_t row) {
  TORCH_CHECK(
      type == 8 || type == 12 || type == 14,
      "ggml_mul_mat_vec_a8_residual supports only Q8_0, Q4_K, and Q6_K weights");
  TORCH_CHECK(X.dim() == 2, "X must be a 2D tensor");
  TORCH_CHECK(W.dim() == 2, "W must be a 2D [rows, packed_cols] tensor");
  TORCH_CHECK(W.scalar_type() == torch::kUInt8, "W must have uint8 dtype");
  TORCH_CHECK(X.is_cuda() && W.is_cuda(), "X and W must be CUDA tensors");
  TORCH_CHECK(X.device() == W.device(), "X and W must be on the same CUDA device");
  TORCH_CHECK(X.is_contiguous() && W.is_contiguous(), "X and W must be contiguous");
  TORCH_CHECK(row > 0 && W.size(0) == row, "row must be positive and match W.size(0)");

  const int col = X.sizes()[1];
  const int vecs = X.sizes()[0];
  const int quant_block_size = type == 8 ? QK8_0 : QK_K;
  TORCH_CHECK(
      col % quant_block_size == 0,
      "X.size(1) must be divisible by the quant block size (32 for Q8_0; 256 for Q4_K/Q6_K)");
  const int64_t packed_block_size =
      type == 8 ? sizeof(block_q8_0) : (type == 12 ? sizeof(block_q4_K) : sizeof(block_q6_K));
  const int64_t expected_packed_cols = (col / quant_block_size) * packed_block_size;
  TORCH_CHECK(W.size(1) == expected_packed_cols, "W packed width does not match X.size(1) and quant type");
  const int padded = (col + 512 - 1) / 512 * 512;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto output_options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::empty({vecs, row}, output_options);
  if (vecs == 0) {
    return Y;
  }
  auto q8_options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({vecs, padded / 32 * 9}, q8_options);
  at::Tensor quant_residual = torch::empty({vecs, padded / 32 * 9}, q8_options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_mul_mat_vec_a8_residual", [&] {
    quantize_row_q8_1_with_residual_cuda<scalar_t>(
        (scalar_t*)X.data_ptr(),
        (void*)quant_X.data_ptr(),
        (void*)quant_residual.data_ptr(),
        col,
        vecs,
        stream);
    switch (type) {
      case 8:
        mul_mat_vec_q8_0_q8_1_residual_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (void*)quant_residual.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            vecs,
            stream);
        break;
      case 12:
        mul_mat_vec_q4_K_q8_1_residual_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (void*)quant_residual.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            vecs,
            stream);
        break;
      case 14:
        mul_mat_vec_q6_K_q8_1_residual_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (void*)quant_residual.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            vecs,
            stream);
        break;
    }
  });
  return Y;
}

torch::Tensor ggml_mul_mat_a8(
    torch::Tensor W,  // quant weight
    torch::Tensor X,  // input
    int64_t type,
    int64_t row) {
  int col = X.sizes()[1];
  int padded = (col + 512 - 1) / 512 * 512;
  int batch = X.sizes()[0];
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::empty({batch, row}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({batch, padded / 32 * 9}, options);
  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_mul_mat_a8", [&] {
    quantize_row_q8_1_cuda((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(), col, batch, stream);

    switch (type) {
      case 2:
        ggml_mul_mat_q4_0_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 3:
        ggml_mul_mat_q4_1_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 6:
        ggml_mul_mat_q5_0_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 7:
        ggml_mul_mat_q5_1_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 8:
        ggml_mul_mat_q8_0_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 10:
        ggml_mul_mat_q2_K_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 11:
        ggml_mul_mat_q3_K_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 12:
        ggml_mul_mat_q4_K_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 13:
        ggml_mul_mat_q5_K_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
      case 14:
        ggml_mul_mat_q6_K_q8_1_cuda(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            col,
            row,
            batch,
            padded,
            row,
            stream);
        break;
    }
  });
  return Y;
}

torch::Tensor ggml_moe_a8(
    torch::Tensor X,  // input
    torch::Tensor W,  // expert weights
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded,
    int64_t type,
    int64_t row,
    int64_t top_k,
    int64_t tokens) {
  int col = X.sizes()[1];
  int padded = (col + 512 - 1) / 512 * 512;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::empty({tokens * top_k, row}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({tokens, padded / 32 * 9}, options);
  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_moe_a8", [&] {
    quantize_row_q8_1_cuda((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(), col, tokens, stream);
    switch (type) {
      case 2:
        ggml_moe_q4_0_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 3:
        ggml_moe_q4_1_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 6:
        ggml_moe_q5_0_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 7:
        ggml_moe_q5_1_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 8:
        ggml_moe_q8_0_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 10:
        ggml_moe_q2_K_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 11:
        ggml_moe_q3_K_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 12:
        ggml_moe_q4_K_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 13:
        ggml_moe_q5_K_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
      case 14:
        ggml_moe_q6_K_q8_1_cuda(
            (void*)quant_X.data_ptr(),
            (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(),
            W.stride(0),
            col,
            row,
            tokens,
            padded,
            row,
            top_k,
            sorted_token_ids.sizes()[0],
            stream);
        break;
    }
  });
  return Y;
}

torch::Tensor ggml_moe_a8_vec(
    torch::Tensor X,  // input
    torch::Tensor W,  // expert weights
    torch::Tensor topk_ids,
    int64_t top_k,
    int64_t type,
    int64_t row,
    int64_t tokens) {
  int col = X.sizes()[1];
  const int padded = (col + 512 - 1) / 512 * 512;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::zeros({tokens * top_k, row}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({tokens, padded / 32 * 9}, options);
  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_moe_vec_a8", [&] {
    quantize_row_q8_1_cuda<scalar_t>((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(), col, tokens, stream);
    switch (type) {
      case 2:
        moe_vec_q4_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 3:
        moe_vec_q4_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 6:
        moe_vec_q5_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 7:
        moe_vec_q5_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 8:
        moe_vec_q8_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 10:
        moe_vec_q2_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 11:
        moe_vec_q3_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 12:
        moe_vec_q4_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 13:
        moe_vec_q5_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 14:
        moe_vec_q6_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 16:
        moe_vec_iq2_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 17:
        moe_vec_iq2_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 18:
        moe_vec_iq3_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 19:
        moe_vec_iq1_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 20:
        moe_vec_iq4_nl_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 21:
        moe_vec_iq3_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 22:
        moe_vec_iq2_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 23:
        moe_vec_iq4_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 29:
        moe_vec_iq1_m_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
    }
  });
  return Y;
}

torch::Tensor ggml_moe_a8_vec_residual(
    torch::Tensor X,
    torch::Tensor W,
    torch::Tensor topk_ids,
    int64_t top_k,
    int64_t type,
    int64_t row,
    int64_t tokens) {
  TORCH_CHECK(type == 12 || type == 14, "ggml_moe_a8_vec_residual supports only Q4_K and Q6_K weights");
  TORCH_CHECK(X.dim() == 2, "X must be a 2D tensor");
  TORCH_CHECK(W.dim() == 3, "W must be a 3D [experts, rows, packed_cols] tensor");
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must have int32 dtype");
  TORCH_CHECK(W.scalar_type() == torch::kUInt8, "W must have uint8 dtype");
  TORCH_CHECK(X.is_cuda() && W.is_cuda() && topk_ids.is_cuda(), "X, W, and topk_ids must be CUDA tensors");
  TORCH_CHECK(
      X.device() == W.device() && X.device() == topk_ids.device(),
      "X, W, and topk_ids must be on the same CUDA device");
  TORCH_CHECK(X.is_contiguous() && W.is_contiguous() && topk_ids.is_contiguous(), "all inputs must be contiguous");
  TORCH_CHECK(top_k > 0 && tokens >= 0 && row > 0, "top_k and row must be positive; tokens must be non-negative");
  TORCH_CHECK(X.size(0) == tokens, "tokens must match X.size(0)");
  TORCH_CHECK(W.size(1) == row, "row must match W.size(1)");
  TORCH_CHECK(topk_ids.numel() == tokens * top_k, "topk_ids.numel() must equal tokens * top_k");

  const int col = X.sizes()[1];
  TORCH_CHECK(col % QK_K == 0, "X.size(1) must be divisible by 256 for Q4_K/Q6_K");
  const int64_t expected_packed_cols =
      (col / QK_K) * (type == 12 ? sizeof(block_q4_K) : sizeof(block_q6_K));
  TORCH_CHECK(W.size(2) == expected_packed_cols, "W packed width does not match X.size(1) and quant type");
  const int padded = (col + 512 - 1) / 512 * 512;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  auto output_options = torch::TensorOptions().dtype(X.dtype()).device(W.device());
  at::Tensor Y = torch::empty({tokens * top_k, row}, output_options);
  if (tokens == 0) {
    return Y;
  }
  auto q8_options = torch::TensorOptions().dtype(torch::kInt32).device(W.device());
  at::Tensor quant_X = torch::empty({tokens, padded / 32 * 9}, q8_options);
  at::Tensor quant_residual = torch::empty({tokens, padded / 32 * 9}, q8_options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  DISPATCH_FLOAT_TYPES(X.scalar_type(), "ggml_moe_vec_a8_residual", [&] {
    quantize_row_q8_1_with_residual_cuda<scalar_t>(
        (scalar_t*)X.data_ptr(),
        (void*)quant_X.data_ptr(),
        (void*)quant_residual.data_ptr(),
        col,
        tokens,
        stream);
    switch (type) {
      case 12:
        moe_vec_q4_K_q8_1_residual_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (void*)quant_residual.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
      case 14:
        moe_vec_q6_K_q8_1_residual_cuda<scalar_t>(
            (void*)W.data_ptr(),
            (void*)quant_X.data_ptr(),
            (void*)quant_residual.data_ptr(),
            (scalar_t*)Y.data_ptr(),
            (int*)topk_ids.data_ptr(),
            top_k,
            tokens,
            col,
            row,
            quant_X.stride(0),
            stream);
        break;
    }
  });
  return Y;
}

torch::Tensor ggml_mul_mat_vec_bf16(torch::Tensor W, torch::Tensor X, int64_t type, int64_t row) {
  TORCH_CHECK(
      type == 8 || type == 12 || type == 14,
      "ggml_mul_mat_vec_bf16 supports only Q8_0, Q4_K, and Q6_K weights");
  TORCH_CHECK(X.dim() == 2, "X must be a 2D [tokens, hidden_size] tensor");
  TORCH_CHECK(W.dim() == 2, "W must be a 2D [rows, packed_cols] tensor");
  TORCH_CHECK(X.scalar_type() == torch::kBFloat16, "X must have bfloat16 dtype");
  TORCH_CHECK(W.scalar_type() == torch::kUInt8, "W must have uint8 dtype");
  TORCH_CHECK(X.is_cuda() && W.is_cuda(), "X and W must be CUDA tensors");
  TORCH_CHECK(X.device() == W.device(), "X and W must be on the same CUDA device");
  TORCH_CHECK(X.is_contiguous() && W.is_contiguous(), "X and W must be contiguous");
  TORCH_CHECK(row > 0 && W.size(0) == row, "row must be positive and match W.size(0)");
  TORCH_CHECK(row <= 2147483647LL && X.size(0) <= 2147483647LL, "row and token count must fit int32");

  const int64_t tokens = X.size(0);
  const int64_t col = X.size(1);
  const int64_t quant_block_size = type == 8 ? QK8_0 : QK_K;
  TORCH_CHECK(col > 0 && col <= 2147483647LL, "X.size(1) must be positive and fit int32");
  TORCH_CHECK(col % quant_block_size == 0, "X.size(1) must be divisible by the quant block size");
  const int64_t packed_block_size =
      type == 8 ? sizeof(block_q8_0) : (type == 12 ? sizeof(block_q4_K) : sizeof(block_q6_K));
  const int64_t expected_packed_cols = (col / quant_block_size) * packed_block_size;
  TORCH_CHECK(W.size(1) == expected_packed_cols, "W packed width does not match X.size(1) and quant type");

  const int64_t row_tiles = (row + GGML_MOE_BF16_ROWS_PER_BLOCK - 1) / GGML_MOE_BF16_ROWS_PER_BLOCK;
  TORCH_CHECK(
      tokens == 0 || row_tiles <= 2147483647LL / tokens,
      "requested output exceeds the CUDA grid.x limit");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  at::Tensor Y = torch::empty({tokens, row}, X.options());
  if (tokens == 0) {
    return Y;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  switch (type) {
    case 8:
      // The existing packed scalar Q8_0 kernel is both faster and bitwise
      // identical to the same-bytes BF16 F.linear oracle at decode M=1 on
      // L40S. Keep WMMA for batched shared projections and for all routed MoE.
      if (tokens == 1) {
        ggml_shared_m1_algo13_cuda<block_q8_0>(
            static_cast<const c10::BFloat16*>(X.data_ptr()),
            W.data_ptr(),
            static_cast<c10::BFloat16*>(Y.data_ptr()),
            static_cast<int>(col),
            static_cast<int>(row),
            stream);
      } else {
        moe_wmma_q8_0_bf16_cuda<float>(
            static_cast<const c10::BFloat16*>(X.data_ptr()),
            W.data_ptr(),
            static_cast<const int*>(nullptr),
            static_cast<const float*>(nullptr),
            static_cast<c10::BFloat16*>(Y.data_ptr()),
            1,
            1,
            static_cast<int>(tokens),
            static_cast<int>(col),
            static_cast<int>(row),
            stream);
      }
      break;
    case 12:
      moe_wmma_q4_K_bf16_cuda<float>(
          static_cast<const c10::BFloat16*>(X.data_ptr()),
          W.data_ptr(),
          static_cast<const int*>(nullptr),
          static_cast<const float*>(nullptr),
          static_cast<c10::BFloat16*>(Y.data_ptr()),
          1,
          1,
          static_cast<int>(tokens),
          static_cast<int>(col),
          static_cast<int>(row),
          stream);
      break;
    case 14:
      // Accuracy-first decode branch for shared Q6_K. Routed MoE and batched
      // shared projections retain the WMMA implementation below.
      if (tokens == 1) {
        ggml_shared_m1_algo13_cuda<block_q6_K>(
            static_cast<const c10::BFloat16*>(X.data_ptr()),
            W.data_ptr(),
            static_cast<c10::BFloat16*>(Y.data_ptr()),
            static_cast<int>(col),
            static_cast<int>(row),
            stream);
      } else {
        moe_wmma_q6_K_bf16_cuda<float>(
            static_cast<const c10::BFloat16*>(X.data_ptr()),
            W.data_ptr(),
            static_cast<const int*>(nullptr),
            static_cast<const float*>(nullptr),
            static_cast<c10::BFloat16*>(Y.data_ptr()),
            1,
            1,
            static_cast<int>(tokens),
            static_cast<int>(col),
            static_cast<int>(row),
            stream);
      }
      break;
  }
  return Y;
}

torch::Tensor ggml_moe_bf16_vec(
    torch::Tensor X,
    torch::Tensor W,
    torch::Tensor topk_ids,
    std::optional<torch::Tensor> topk_weights,
    int64_t top_k,
    int64_t type,
    int64_t row,
    int64_t tokens) {
  TORCH_CHECK(type == 12 || type == 14, "ggml_moe_bf16_vec supports only Q4_K and Q6_K weights");
  TORCH_CHECK(X.dim() == 2, "X must be a 2D [tokens, hidden_size] tensor");
  TORCH_CHECK(W.dim() == 3, "W must be a 3D [experts, rows, packed_cols] tensor");
  TORCH_CHECK(topk_ids.dim() == 1 || topk_ids.dim() == 2, "topk_ids must be a 1D or 2D tensor");
  TORCH_CHECK(X.scalar_type() == torch::kBFloat16, "X must have bfloat16 dtype");
  TORCH_CHECK(W.scalar_type() == torch::kUInt8, "W must have uint8 dtype");
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must have int32 dtype");
  TORCH_CHECK(X.is_cuda() && W.is_cuda() && topk_ids.is_cuda(), "X, W, and topk_ids must be CUDA tensors");
  TORCH_CHECK(
      X.device() == W.device() && X.device() == topk_ids.device(),
      "X, W, and topk_ids must be on the same CUDA device");
  TORCH_CHECK(X.is_contiguous() && W.is_contiguous() && topk_ids.is_contiguous(), "all inputs must be contiguous");
  TORCH_CHECK(top_k > 0 && tokens >= 0 && row > 0, "top_k and row must be positive; tokens must be non-negative");
  TORCH_CHECK(X.size(0) == tokens, "tokens must match X.size(0)");
  TORCH_CHECK(W.size(0) > 0, "W must contain at least one expert");
  TORCH_CHECK(W.size(1) == row, "row must match W.size(1)");
  TORCH_CHECK(
      tokens <= 2147483647LL && top_k <= 2147483647LL && row <= 2147483647LL && W.size(0) <= 2147483647LL,
      "tokens, top_k, row, and expert count must fit int32");

  const int64_t pair_count = tokens * top_k;
  TORCH_CHECK(topk_ids.numel() == pair_count, "topk_ids.numel() must equal tokens * top_k");
  const int64_t col = X.size(1);
  TORCH_CHECK(col > 0 && col <= 2147483647LL, "X.size(1) must be positive and fit int32");
  TORCH_CHECK(col % QK_K == 0, "X.size(1) must be divisible by 256 for Q4_K/Q6_K");
  const int64_t expected_packed_cols =
      (col / QK_K) * (type == 12 ? sizeof(block_q4_K) : sizeof(block_q6_K));
  TORCH_CHECK(W.size(2) == expected_packed_cols, "W packed width does not match X.size(1) and quant type");

  if (topk_weights.has_value()) {
    const torch::Tensor& weights = topk_weights.value();
    TORCH_CHECK(weights.dim() == 1 || weights.dim() == 2, "topk_weights must be a 1D or 2D tensor");
    TORCH_CHECK(weights.is_cuda(), "topk_weights must be a CUDA tensor");
    TORCH_CHECK(weights.device() == X.device(), "topk_weights must be on the same CUDA device as X");
    TORCH_CHECK(weights.is_contiguous(), "topk_weights must be contiguous");
    TORCH_CHECK(weights.numel() == pair_count, "topk_weights.numel() must equal tokens * top_k");
    TORCH_CHECK(
        weights.scalar_type() == torch::kFloat32 || weights.scalar_type() == torch::kFloat16 ||
            weights.scalar_type() == torch::kBFloat16,
        "topk_weights must have float32, float16, or bfloat16 dtype");
  }

  const int64_t row_tiles = (row + GGML_MOE_BF16_ROWS_PER_BLOCK - 1) / GGML_MOE_BF16_ROWS_PER_BLOCK;
  TORCH_CHECK(
      pair_count == 0 || row_tiles <= 2147483647LL / pair_count,
      "requested output exceeds the CUDA grid.x limit");
  TORCH_CHECK(pair_count * row_tiles <= 2147483647LL, "requested output exceeds the CUDA grid.x limit");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  // KTEP represents routes missing from the packed GPU cache with -1.  The
  // direct kernels skip those routes, so their contribution must start at 0.
  at::Tensor Y = torch::zeros({pair_count, row}, X.options());
  if (pair_count == 0) {
    return Y;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const auto launch = [&](const auto* route_weights) {
    switch (type) {
      case 12:
        moe_wmma_q4_K_bf16_cuda(
            static_cast<const c10::BFloat16*>(X.data_ptr()),
            W.data_ptr(),
            static_cast<const int*>(topk_ids.data_ptr()),
            route_weights,
            static_cast<c10::BFloat16*>(Y.data_ptr()),
            static_cast<int>(W.size(0)),
            static_cast<int>(top_k),
            static_cast<int>(tokens),
            static_cast<int>(col),
            static_cast<int>(row),
            stream);
        break;
      case 14:
        moe_wmma_q6_K_bf16_cuda(
            static_cast<const c10::BFloat16*>(X.data_ptr()),
            W.data_ptr(),
            static_cast<const int*>(topk_ids.data_ptr()),
            route_weights,
            static_cast<c10::BFloat16*>(Y.data_ptr()),
            static_cast<int>(W.size(0)),
            static_cast<int>(top_k),
            static_cast<int>(tokens),
            static_cast<int>(col),
            static_cast<int>(row),
            stream);
        break;
    }
  };

  if (!topk_weights.has_value()) {
    launch(static_cast<const float*>(nullptr));
  } else {
    const torch::Tensor& weights = topk_weights.value();
    DISPATCH_FLOAT_TYPES(weights.scalar_type(), "ggml_moe_bf16_vec_topk_weights", [&] {
      launch(static_cast<const scalar_t*>(weights.data_ptr()));
    });
  }
  return Y;
}

torch::Tensor ggml_moe_bf16_grouped(
    torch::Tensor X,
    torch::Tensor W,
    torch::Tensor sorted_pair_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded,
    std::optional<torch::Tensor> topk_weights,
    int64_t input_top_k,
    int64_t type,
    int64_t row) {
  TORCH_CHECK(
      type == 12 || type == 14,
      "ggml_moe_bf16_grouped supports only Q4_K and Q6_K weights");
  TORCH_CHECK(X.dim() == 2, "X must be a 2D [input_rows, hidden_size] tensor");
  TORCH_CHECK(W.dim() == 3, "W must be a 3D [experts, rows, packed_cols] tensor");
  TORCH_CHECK(sorted_pair_ids.dim() == 1, "sorted_pair_ids must be a 1D tensor");
  TORCH_CHECK(expert_ids.dim() == 1, "expert_ids must be a 1D tensor");
  TORCH_CHECK(
      num_tokens_post_padded.dim() == 1 &&
          num_tokens_post_padded.numel() == 1,
      "num_tokens_post_padded must contain one int32 value");
  TORCH_CHECK(X.scalar_type() == torch::kBFloat16, "X must have bfloat16 dtype");
  TORCH_CHECK(W.scalar_type() == torch::kUInt8, "W must have uint8 dtype");
  TORCH_CHECK(
      sorted_pair_ids.scalar_type() == torch::kInt32,
      "sorted_pair_ids must have int32 dtype");
  TORCH_CHECK(expert_ids.scalar_type() == torch::kInt32, "expert_ids must have int32 dtype");
  TORCH_CHECK(
      num_tokens_post_padded.scalar_type() == torch::kInt32,
      "num_tokens_post_padded must have int32 dtype");
  TORCH_CHECK(
      X.is_cuda() && W.is_cuda() && sorted_pair_ids.is_cuda() &&
          expert_ids.is_cuda() && num_tokens_post_padded.is_cuda(),
      "ggml_moe_bf16_grouped requires CUDA tensors");
  TORCH_CHECK(
      X.device() == W.device() && X.device() == sorted_pair_ids.device() &&
          X.device() == expert_ids.device() &&
          X.device() == num_tokens_post_padded.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      X.is_contiguous() && W.is_contiguous() &&
          sorted_pair_ids.is_contiguous() && expert_ids.is_contiguous() &&
          num_tokens_post_padded.is_contiguous(),
      "all inputs must be contiguous");
  TORCH_CHECK(input_top_k > 0, "input_top_k must be positive");
  TORCH_CHECK(row > 0 && W.size(1) == row, "row must be positive and match W.size(1)");
  TORCH_CHECK(W.size(0) > 0, "W must contain at least one expert");
  TORCH_CHECK(X.size(0) > 0 && X.size(1) > 0, "X must not be empty");
  TORCH_CHECK(
      X.size(0) <= 2147483647LL / input_top_k,
      "X.size(0) * input_top_k must fit int32");
  const int64_t pair_count = X.size(0) * input_top_k;
  TORCH_CHECK(
      pair_count > 0 && pair_count <= 2147483647LL,
      "flattened route pair count must be positive and fit int32");
  TORCH_CHECK(
      sorted_pair_ids.numel() >= pair_count &&
          sorted_pair_ids.numel() <= 2147483647LL,
      "sorted_pair_ids must have capacity for every flattened route pair and fit int32");
  TORCH_CHECK(
      sorted_pair_ids.numel() % GGML_MOE_GROUPED_BF16_BLOCK_M == 0,
      "sorted_pair_ids capacity must be block16 aligned");
  TORCH_CHECK(
      expert_ids.numel() > 0 && expert_ids.numel() <= 2147483647LL,
      "expert_ids must be non-empty and fit int32");
  TORCH_CHECK(
      expert_ids.numel() * GGML_MOE_GROUPED_BF16_BLOCK_M ==
          sorted_pair_ids.numel(),
      "expert_ids must exactly cover the sorted_pair_ids block16 capacity");
  TORCH_CHECK(
      X.size(1) <= 2147483647LL && row <= 2147483647LL &&
          W.size(0) <= 2147483647LL,
      "logical dimensions and expert count must fit int32");
  TORCH_CHECK(
      X.size(1) % QK_K == 0,
      "X.size(1) must be divisible by 256 for Q4_K/Q6_K");
  const int64_t expected_packed_cols =
      (X.size(1) / QK_K) *
      (type == 12 ? sizeof(block_q4_K) : sizeof(block_q6_K));
  TORCH_CHECK(
      W.size(2) == expected_packed_cols,
      "W packed width does not match X.size(1) and quant type");
  const int64_t row_tiles =
      (row + GGML_MOE_GROUPED_BF16_BLOCK_N - 1) /
      GGML_MOE_GROUPED_BF16_BLOCK_N;
  TORCH_CHECK(
      expert_ids.numel() <= 2147483647LL / row_tiles,
      "maximum grouped work-item count must fit int32");

  if (topk_weights.has_value()) {
    const torch::Tensor& weights = topk_weights.value();
    TORCH_CHECK(weights.dim() == 1 || weights.dim() == 2, "topk_weights must be a 1D or 2D tensor");
    TORCH_CHECK(weights.is_cuda(), "topk_weights must be a CUDA tensor");
    TORCH_CHECK(weights.device() == X.device(), "topk_weights must be on the same CUDA device as X");
    TORCH_CHECK(weights.is_contiguous(), "topk_weights must be contiguous");
    TORCH_CHECK(weights.numel() == pair_count, "topk_weights.numel() must equal the flattened route count");
    TORCH_CHECK(
        weights.scalar_type() == torch::kFloat32 ||
            weights.scalar_type() == torch::kFloat16 ||
            weights.scalar_type() == torch::kBFloat16,
        "topk_weights must have float32, float16, or bfloat16 dtype");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(X));
  // Includes the reserved num_experts sentinel groups produced for KTEP
  // misses; skipped groups must remain exact zero contributions.
  at::Tensor Y = torch::zeros({pair_count, row}, X.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const auto launch = [&](const auto* route_weights) {
    switch (type) {
      case 12:
        ggml_moe_grouped_bf16_cuda<block_q4_K>(
            static_cast<const c10::BFloat16*>(X.data_ptr()), W.data_ptr(),
            static_cast<const int*>(sorted_pair_ids.data_ptr()),
            static_cast<const int*>(expert_ids.data_ptr()),
            static_cast<const int*>(num_tokens_post_padded.data_ptr()),
            route_weights, static_cast<c10::BFloat16*>(Y.data_ptr()),
            static_cast<int>(W.size(0)), static_cast<int>(input_top_k),
            static_cast<int>(pair_count),
            static_cast<int>(sorted_pair_ids.numel()),
            static_cast<int>(expert_ids.numel()), static_cast<int>(X.size(1)),
            static_cast<int>(row), stream);
        break;
      case 14:
        ggml_moe_grouped_bf16_cuda<block_q6_K>(
            static_cast<const c10::BFloat16*>(X.data_ptr()), W.data_ptr(),
            static_cast<const int*>(sorted_pair_ids.data_ptr()),
            static_cast<const int*>(expert_ids.data_ptr()),
            static_cast<const int*>(num_tokens_post_padded.data_ptr()),
            route_weights, static_cast<c10::BFloat16*>(Y.data_ptr()),
            static_cast<int>(W.size(0)), static_cast<int>(input_top_k),
            static_cast<int>(pair_count),
            static_cast<int>(sorted_pair_ids.numel()),
            static_cast<int>(expert_ids.numel()), static_cast<int>(X.size(1)),
            static_cast<int>(row), stream);
        break;
    }
  };

  if (!topk_weights.has_value()) {
    launch(static_cast<const float*>(nullptr));
  } else {
    const torch::Tensor& weights = topk_weights.value();
    DISPATCH_FLOAT_TYPES(weights.scalar_type(), "ggml_moe_bf16_grouped_topk_weights", [&] {
      launch(static_cast<const scalar_t*>(weights.data_ptr()));
    });
  }
  return Y;
}

int64_t ggml_moe_get_block_size(int64_t type) {
  switch (type) {
    case 2:
      return MOE_X_Q4_0;
    case 3:
      return MOE_X_Q4_1;
    case 6:
      return MOE_X_Q5_0;
    case 7:
      return MOE_X_Q5_1;
    case 8:
      return MOE_X_Q8_0;
    case 10:
      return MOE_X_Q2_K;
    case 11:
      return MOE_X_Q3_K;
    case 12:
      return MOE_X_Q4_K;
    case 13:
      return MOE_X_Q5_K;
    case 14:
      return MOE_X_Q6_K;
  }
  return 0;
}
