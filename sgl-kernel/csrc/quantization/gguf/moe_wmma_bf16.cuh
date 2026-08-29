// Packed Q8_0/Q4_K/Q6_K x BF16 MoE GEMM using BF16 tensor-core MMA.
//
// The production Triton reference uses BLOCK_N=64, BLOCK_K=128 and four
// warps. Match that decomposition for decode: one CUDA block owns one
// (token, routed expert) pair and 64 output rows, and each warp owns one 16x16
// WMMA output tile. Only matrix-A row zero is live; the remaining rows are
// zero padding. Packed weights are decoded directly into a 16x16 BF16 shared
// tile and are never materialized as a full BF16 row, layer, slot, or expert.

#include <assert.h>
#include <cuda_bf16.h>
#include <mma.h>

constexpr int GGML_MOE_BF16_WMMA_N = 64;
constexpr int GGML_MOE_BF16_WMMA_K_OUTER = 128;
constexpr int GGML_MOE_BF16_WMMA_TILE = 16;
constexpr int GGML_MOE_BF16_WMMA_WARPS = 4;

template <typename block_q_t>
static __device__ __forceinline__ float ggml_moe_wmma_decode_bf16(
    const block_q_t& weight, const int index);

template <>
__device__ __forceinline__ float ggml_moe_wmma_decode_bf16<block_q8_0>(
    const block_q8_0& weight, const int index) {
  return ggml_moe_round_weight_bf16(
      __half2float(weight.d) * static_cast<float>(weight.qs[index]));
}

// Scalar indexing and arithmetic are identical to
// ggml_moe_dot_q4_K_bf16_block in moe_vec_bf16.cuh.
template <>
__device__ __forceinline__ float ggml_moe_wmma_decode_bf16<block_q4_K>(
    const block_q4_K& weight, const int index) {
  const int group = index / 64;
  const int within_group = index - group * 64;
  const int lane = within_group & 31;
  const int high = within_group >= 32;
  uint8_t scale;
  uint8_t minimum;
  get_scale_min_k4(2 * group + high, weight.scales, scale, minimum);
  const uint8_t packed = weight.qs[32 * group + lane];
  const uint8_t quant = high ? packed >> 4 : packed & 0x0F;
  const float d = __half2float(__low2half(weight.dm));
  const float min = __half2float(__high2half(weight.dm));
  return ggml_moe_round_weight_bf16(
      d * static_cast<float>(scale) * static_cast<float>(quant) -
      min * static_cast<float>(minimum));
}

// Scalar indexing and arithmetic are identical to
// ggml_moe_dot_q6_K_bf16_block in moe_vec_bf16.cuh.
template <>
__device__ __forceinline__ float ggml_moe_wmma_decode_bf16<block_q6_K>(
    const block_q6_K& weight, const int index) {
  const int half = index / 128;
  const int within_half = index - half * 128;
  const int quarter = within_half / 32;
  const int lane = within_half & 31;
  const uint8_t* __restrict__ ql = weight.ql + 64 * half;
  const uint8_t* __restrict__ qh = weight.qh + 32 * half;
  const int8_t* __restrict__ scales = weight.scales + 8 * half;
  const uint8_t low = ql[lane + ((quarter & 1) ? 32 : 0)];
  const int ql_value = quarter < 2 ? low & 0x0F : low >> 4;
  const int quant =
      (ql_value | (((qh[lane] >> (2 * quarter)) & 3) << 4)) - 32;
  const int scale_index = lane / 16 + 2 * quarter;
  return ggml_moe_round_weight_bf16(
      __half2float(weight.d) * static_cast<float>(scales[scale_index]) *
      static_cast<float>(quant));
}

template <typename block_q_t, typename route_weight_t>
static __global__ void moe_wmma_bf16_q(
    const c10::BFloat16* __restrict__ activation,
    const block_q_t* __restrict__ weight,
    const int* __restrict__ topk_ids,
    const route_weight_t* __restrict__ topk_weights,
    c10::BFloat16* __restrict__ output,
    const int num_experts,
    const int top_k,
    const bool bf16_split_k_1024,
    const int ncols,
    const int nrows) {
  namespace wmma = nvcuda::wmma;
  const int warp = threadIdx.x / WARP_SIZE_GGUF;
  const int lane = threadIdx.x & (WARP_SIZE_GGUF - 1);
  const int row_tiles =
      (nrows + GGML_MOE_BF16_WMMA_N - 1) / GGML_MOE_BF16_WMMA_N;
  const int pair = static_cast<int>(blockIdx.x) / row_tiles;
  const int row_tile = static_cast<int>(blockIdx.x) - pair * row_tiles;
  const int row_base = row_tile * GGML_MOE_BF16_WMMA_N +
      warp * GGML_MOE_BF16_WMMA_TILE;

  const int expert = topk_ids == nullptr ? 0 : topk_ids[pair];
  if (expert < 0 || expert >= num_experts) {
    if (lane < GGML_MOE_BF16_WMMA_TILE) {
      const int output_row = row_base + lane;
      if (output_row < nrows) {
        output[static_cast<int64_t>(pair) * nrows + output_row] =
            ggml_moe_float_to_bf16(0.0f);
      }
    }
    return;
  }
  const int token = pair / top_k;
  constexpr int values_per_block =
      ggml_moe_values_per_block<block_q_t>::value;
  const int blocks_per_row = ncols / values_per_block;
  const c10::BFloat16* __restrict__ token_activation =
      activation + static_cast<int64_t>(token) * ncols;

  // Private per-warp tiles avoid a block-wide barrier for every K=16 step.
  __shared__ __align__(16) __nv_bfloat16 shared_a
      [GGML_MOE_BF16_WMMA_WARPS]
      [GGML_MOE_BF16_WMMA_TILE * GGML_MOE_BF16_WMMA_TILE];
  __shared__ __align__(16) __nv_bfloat16 shared_b
      [GGML_MOE_BF16_WMMA_WARPS]
      [GGML_MOE_BF16_WMMA_TILE * GGML_MOE_BF16_WMMA_TILE];
  __shared__ __align__(16) float shared_c
      [GGML_MOE_BF16_WMMA_WARPS]
      [GGML_MOE_BF16_WMMA_TILE * GGML_MOE_BF16_WMMA_TILE];

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                 wmma::row_major>
      a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                 wmma::col_major>
      b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  float reduced_sum = 0.0f;

  // Keep one FP32 accumulator across Triton's K=128 outer decomposition.
  for (int k_outer = 0; k_outer < ncols;
       k_outer += GGML_MOE_BF16_WMMA_K_OUTER) {
#pragma unroll
    for (int k_inner = 0; k_inner < GGML_MOE_BF16_WMMA_K_OUTER;
         k_inner += GGML_MOE_BF16_WMMA_TILE) {
      const int k_base = k_outer + k_inner;
#pragma unroll
      for (int tile_index = lane;
           tile_index < GGML_MOE_BF16_WMMA_TILE * GGML_MOE_BF16_WMMA_TILE;
           tile_index += WARP_SIZE_GGUF) {
        const int matrix_row = tile_index / GGML_MOE_BF16_WMMA_TILE;
        const int matrix_col = tile_index & (GGML_MOE_BF16_WMMA_TILE - 1);
        shared_a[warp][tile_index] = matrix_row == 0
            ? reinterpret_cast<const __nv_bfloat16*>(token_activation)
                  [k_base + matrix_col]
            : __float2bfloat16(0.0f);

        // B is KxN column-major, hence linear [N,K] tile indexing.
        const int output_row = row_base + matrix_row;
        __nv_bfloat16 decoded = __float2bfloat16(0.0f);
        if (output_row < nrows) {
          const int k = k_base + matrix_col;
          const block_q_t& packed_block =
              weight[(static_cast<int64_t>(expert) * nrows + output_row) *
                         blocks_per_row +
                     k / values_per_block];
          decoded = __float2bfloat16(ggml_moe_wmma_decode_bf16(
              packed_block, k % values_per_block));
        }
        shared_b[warp][tile_index] = decoded;
      }
      __syncwarp();
      wmma::load_matrix_sync(
          a_fragment, shared_a[warp], GGML_MOE_BF16_WMMA_TILE);
      wmma::load_matrix_sync(
          b_fragment, shared_b[warp], GGML_MOE_BF16_WMMA_TILE);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      __syncwarp();
    }
    const int k_end = k_outer + GGML_MOE_BF16_WMMA_K_OUTER;
    if (bf16_split_k_1024 &&
        (k_end % 1024 == 0 || k_end >= ncols)) {
      wmma::store_matrix_sync(
          shared_c[warp], accumulator, GGML_MOE_BF16_WMMA_TILE,
          wmma::mem_row_major);
      __syncwarp();
      if (lane < GGML_MOE_BF16_WMMA_TILE) {
        reduced_sum += static_cast<float>(
            ggml_moe_float_to_bf16(shared_c[warp][lane]));
      }
      wmma::fill_fragment(accumulator, 0.0f);
      __syncwarp();
    }
  }

  if (!bf16_split_k_1024) {
    wmma::store_matrix_sync(
        shared_c[warp], accumulator, GGML_MOE_BF16_WMMA_TILE,
        wmma::mem_row_major);
    __syncwarp();
  }
  if (lane < GGML_MOE_BF16_WMMA_TILE) {
    const int output_row = row_base + lane;
    if (output_row < nrows) {
      float value = bf16_split_k_1024
          ? reduced_sum
          : shared_c[warp][lane];
      if (topk_weights != nullptr) {
        value *= static_cast<float>(topk_weights[pair]);
      }
      output[static_cast<int64_t>(pair) * nrows + output_row] =
          ggml_moe_float_to_bf16(value);
    }
  }
}

template <typename block_q_t, typename route_weight_t>
static void moe_wmma_bf16_cuda(
    const c10::BFloat16* activation,
    const block_q_t* weight,
    const int* topk_ids,
    const route_weight_t* topk_weights,
    c10::BFloat16* output,
    const int num_experts,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  if (tokens == 0) {
    return;
  }
  const int64_t row_tiles =
      (static_cast<int64_t>(nrows) + GGML_MOE_BF16_WMMA_N - 1) /
      GGML_MOE_BF16_WMMA_N;
  const int64_t grid_blocks = static_cast<int64_t>(tokens) * top_k * row_tiles;
  const dim3 block_dims(
      WARP_SIZE_GGUF * GGML_MOE_BF16_WMMA_WARPS, 1, 1);
  const dim3 block_nums(static_cast<unsigned int>(grid_blocks), 1, 1);
  // cuBLAS uses BF16-reduced K=1024 partials for dense BF16 GEMM only in
  // the M=17..64 regime on the zqy L40S. Mirror that accumulation boundary
  // for shared linear projections; routed MoE always keeps full FP32 WMMA.
  const bool bf16_split_k_1024 =
      topk_ids == nullptr && topk_weights == nullptr && top_k == 1 &&
      tokens >= 17 && tokens <= 64 && ncols > 1024;
  moe_wmma_bf16_q<block_q_t, route_weight_t>
      <<<block_nums, block_dims, 0, stream>>>(
          activation, weight, topk_ids, topk_weights, output, num_experts,
          top_k, bf16_split_k_1024, ncols, nrows);
}

template <typename route_weight_t>
static void moe_wmma_q8_0_bf16_cuda(
    const c10::BFloat16* activation,
    const void* weight,
    const int* topk_ids,
    const route_weight_t* topk_weights,
    c10::BFloat16* output,
    const int num_experts,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  moe_wmma_bf16_cuda(
      activation, static_cast<const block_q8_0*>(weight), topk_ids,
      topk_weights, output, num_experts, top_k, tokens, ncols, nrows, stream);
}

template <typename route_weight_t>
static void moe_wmma_q4_K_bf16_cuda(
    const c10::BFloat16* activation,
    const void* weight,
    const int* topk_ids,
    const route_weight_t* topk_weights,
    c10::BFloat16* output,
    const int num_experts,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  moe_wmma_bf16_cuda(
      activation, static_cast<const block_q4_K*>(weight), topk_ids,
      topk_weights, output, num_experts, top_k, tokens, ncols, nrows, stream);
}

template <typename route_weight_t>
static void moe_wmma_q6_K_bf16_cuda(
    const c10::BFloat16* activation,
    const void* weight,
    const int* topk_ids,
    const route_weight_t* topk_weights,
    c10::BFloat16* output,
    const int num_experts,
    const int top_k,
    const int tokens,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  moe_wmma_bf16_cuda(
      activation, static_cast<const block_q6_K*>(weight), topk_ids,
      topk_weights, output, num_experts, top_k, tokens, ncols, nrows, stream);
}
