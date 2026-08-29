#pragma once

// Packed Q8_0/Q6_K x BF16 shared-expert M=1 kernel that mirrors the
// cuBLASLt algo13 CTA schedules observed on the zqy L40S.
//
// Qwen3.6 shared w13 (N=1024,K=2048): option73, block=(16,4,1), one
// scalar-strided 16-lane reduction per output row.
// Qwen3.6 shared down (N=2048,K=512): option74, block=(32,4,1), each lane
// accumulates one contiguous 16-value vector before a 32-lane reduction.
// Packed weights are decoded and BF16-rounded inside the dot; no dense BF16
// row, tile, projection, slot, or expert is materialized.

constexpr int GGML_SHARED_M1_ALGO13_ROWS_PER_CTA = 4;
constexpr int GGML_SHARED_M1_ALGO13_MAX_LANES = 32;

template <typename block_q_t>
static __device__ __forceinline__ float ggml_shared_m1_algo13_decode_bf16(
    const block_q_t& weight,
    const int index);

template <>
__device__ __forceinline__ float
    ggml_shared_m1_algo13_decode_bf16<block_q8_0>(
        const block_q8_0& weight,
        const int index) {
  return ggml_moe_round_weight_bf16(
      __half2float(weight.d) * static_cast<float>(weight.qs[index]));
}

template <>
__device__ __forceinline__ float
    ggml_shared_m1_algo13_decode_bf16<block_q6_K>(
        const block_q6_K& weight,
        const int index) {
  const int half = index >> 7;
  const int within_half = index & 127;
  const int group = within_half >> 5;
  const int lane = within_half & 31;
  const uint8_t* __restrict__ ql = weight.ql + 64 * half;
  const uint8_t* __restrict__ qh = weight.qh + 32 * half;
  const int8_t* __restrict__ scales = weight.scales + 8 * half;
  const uint8_t low = ql[lane + ((group & 1) ? 32 : 0)];
  const int ql_value = group < 2 ? low & 0x0F : low >> 4;
  const int quant =
      (ql_value | (((qh[lane] >> (2 * group)) & 3) << 4)) - 32;
  const int scale_index = lane / 16 + 2 * group;
  return ggml_moe_round_weight_bf16(
      __half2float(weight.d) *
      static_cast<float>(scales[scale_index]) *
      static_cast<float>(quant));
}

template <typename block_q_t, int Lanes, int VectorWidth>
static __global__ void ggml_shared_m1_algo13_q(
    const c10::BFloat16* __restrict__ activation,
    const block_q_t* __restrict__ weight,
    c10::BFloat16* __restrict__ output,
    const int ncols,
    const int nrows) {
  static_assert(Lanes == 16 || Lanes == 32, "algo13 lanes must be 16 or 32");
  static_assert(
      VectorWidth == 1 || VectorWidth == 16,
      "algo13 vector width must be 1 or 16");
  const int lane = static_cast<int>(threadIdx.x);
  const int row_in_cta = static_cast<int>(threadIdx.y);
  const int row =
      static_cast<int>(blockIdx.x) * GGML_SHARED_M1_ALGO13_ROWS_PER_CTA +
      row_in_cta;
  if (row >= nrows) {
    return;
  }

  constexpr int values_per_block =
      ggml_moe_values_per_block<block_q_t>::value;
  const int blocks_per_row = ncols / values_per_block;
  const block_q_t* __restrict__ weight_row =
      weight + static_cast<int64_t>(row) * blocks_per_row;

  float sum = 0.0f;
  for (int base = lane * VectorWidth; base < ncols;
       base += Lanes * VectorWidth) {
#pragma unroll
    for (int item = 0; item < VectorWidth; ++item) {
      const int column = base + item;
      const block_q_t& packed_block =
          weight_row[column / values_per_block];
      const float decoded = ggml_shared_m1_algo13_decode_bf16(
          packed_block, column % values_per_block);
      const float input = static_cast<float>(activation[column]);
      const float product = __fmul_rn(decoded, input);
      sum = __fadd_rn(sum, product);
    }
  }

  __shared__ float partial
      [GGML_SHARED_M1_ALGO13_ROWS_PER_CTA]
      [GGML_SHARED_M1_ALGO13_MAX_LANES];
  partial[row_in_cta][lane] = sum;
  __syncthreads();

#pragma unroll
  for (int stride = Lanes / 2; stride > 0; stride >>= 1) {
    if (lane < stride) {
      partial[row_in_cta][lane] = __fadd_rn(
          partial[row_in_cta][lane],
          partial[row_in_cta][lane + stride]);
    }
    __syncthreads();
  }

  if (lane == 0) {
    reinterpret_cast<__nv_bfloat16*>(output)[row] =
        __float2bfloat16_rn(partial[row_in_cta][0]);
  }
}

template <typename block_q_t>
static void ggml_shared_m1_algo13_cuda(
    const c10::BFloat16* activation,
    const void* weight,
    c10::BFloat16* output,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  const int row_ctas =
      (nrows + GGML_SHARED_M1_ALGO13_ROWS_PER_CTA - 1) /
      GGML_SHARED_M1_ALGO13_ROWS_PER_CTA;
  const dim3 grid(static_cast<unsigned int>(row_ctas), 1, 1);
  if (ncols == 2048 && nrows == 1024) {
    const dim3 block(16, GGML_SHARED_M1_ALGO13_ROWS_PER_CTA, 1);
    ggml_shared_m1_algo13_q<block_q_t, 16, 1>
        <<<grid, block, 0, stream>>>(
            activation,
            static_cast<const block_q_t*>(weight),
            output,
            ncols,
            nrows);
    return;
  }
  if (ncols == 512 && nrows == 2048) {
    const dim3 block(32, GGML_SHARED_M1_ALGO13_ROWS_PER_CTA, 1);
    ggml_shared_m1_algo13_q<block_q_t, 32, 16>
        <<<grid, block, 0, stream>>>(
            activation,
            static_cast<const block_q_t*>(weight),
            output,
            ncols,
            nrows);
    return;
  }
  TORCH_CHECK(
      false,
      "shared M=1 algo13 supports only Qwen3.6 w13 [1024,2048] or "
      "down [2048,512], got rows=",
      nrows,
      ", cols=",
      ncols);
}
