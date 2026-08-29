#pragma once

// Accuracy-first packed Q6_K x BF16 matvec for shared-expert decode M=1.
//
// Each packed weight is decoded and rounded to BF16 exactly as in the
// correctness oracle. Products and the warp reduction accumulate in FP64 so
// the final BF16 store approximates a correctly rounded dense BF16 dot without
// ever materializing a dense BF16 weight row, projection, slot, or expert.

static_assert(
    sizeof(c10::BFloat16) == sizeof(__nv_bfloat16),
    "BF16 storage types must be layout-compatible");

static __device__ __forceinline__ double ggml_shared_bf16_product_add_fp64(
    const double sum, const float weight, const c10::BFloat16 activation) {
  // BF16 x BF16 is exactly representable in FP32. Explicit round-to-nearest
  // intrinsics keep --use_fast_math from reassociating the accurate path.
  const float product = __fmul_rn(weight, static_cast<float>(activation));
  return __dadd_rn(sum, static_cast<double>(product));
}

static __device__ __forceinline__ double ggml_shared_q6_K_bf16_dot_block_fp64(
    const block_q6_K& weight,
    const c10::BFloat16* __restrict__ activation,
    const int lane) {
  const float d = __half2float(weight.d);
  double sum = 0.0;

#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int base = 128 * half;
    const uint8_t* __restrict__ ql = weight.ql + 64 * half;
    const uint8_t* __restrict__ qh = weight.qh + 32 * half;
    const int8_t* __restrict__ scales = weight.scales + 8 * half;
    const int scale_index = lane / 16;
    const uint8_t qh_lane = qh[lane];

    const int8_t q0 =
        static_cast<int8_t>((ql[lane] & 0x0F) | (((qh_lane >> 0) & 3) << 4)) -
        32;
    const int8_t q1 = static_cast<int8_t>(
                          (ql[lane + 32] & 0x0F) |
                          (((qh_lane >> 2) & 3) << 4)) -
        32;
    const int8_t q2 =
        static_cast<int8_t>((ql[lane] >> 4) | (((qh_lane >> 4) & 3) << 4)) -
        32;
    const int8_t q3 = static_cast<int8_t>(
                          (ql[lane + 32] >> 4) |
                          (((qh_lane >> 6) & 3) << 4)) -
        32;

    const float w0 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 0]) *
        static_cast<float>(q0));
    const float w1 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 2]) *
        static_cast<float>(q1));
    const float w2 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 4]) *
        static_cast<float>(q2));
    const float w3 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 6]) *
        static_cast<float>(q3));

    sum = ggml_shared_bf16_product_add_fp64(sum, w0, activation[base + lane]);
    sum = ggml_shared_bf16_product_add_fp64(sum, w1, activation[base + lane + 32]);
    sum = ggml_shared_bf16_product_add_fp64(sum, w2, activation[base + lane + 64]);
    sum = ggml_shared_bf16_product_add_fp64(sum, w3, activation[base + lane + 96]);
  }
  return sum;
}

static __global__ void ggml_shared_q6_K_bf16_fp64_q(
    const c10::BFloat16* __restrict__ activation,
    const block_q6_K* __restrict__ weight,
    c10::BFloat16* __restrict__ output,
    const int ncols,
    const int nrows) {
  const int lane = threadIdx.x;
  const int row =
      static_cast<int>(blockIdx.x) * GGML_MOE_BF16_ROWS_PER_BLOCK +
      threadIdx.y;
  if (row >= nrows) {
    return;
  }

  const int blocks_per_row = ncols / QK_K;
  const block_q6_K* __restrict__ weight_row =
      weight + static_cast<int64_t>(row) * blocks_per_row;
  double sum = 0.0;
  for (int block = 0; block < blocks_per_row; ++block) {
    sum = __dadd_rn(
        sum,
        ggml_shared_q6_K_bf16_dot_block_fp64(
            weight_row[block], activation + block * QK_K, lane));
  }

#pragma unroll
  for (int mask = WARP_SIZE_GGUF / 2; mask > 0; mask >>= 1) {
    sum = __dadd_rn(sum, SGLANG_SHFL_XOR_SYNC(uint32_t(-1), sum, mask));
  }
  if (lane == 0) {
    reinterpret_cast<__nv_bfloat16*>(output)[row] = __double2bfloat16(sum);
  }
}

static void ggml_shared_q6_K_bf16_fp64_cuda(
    const c10::BFloat16* activation,
    const void* weight,
    c10::BFloat16* output,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  const int row_tiles =
      (nrows + GGML_MOE_BF16_ROWS_PER_BLOCK - 1) /
      GGML_MOE_BF16_ROWS_PER_BLOCK;
  const dim3 block_dims(
      WARP_SIZE_GGUF, GGML_MOE_BF16_ROWS_PER_BLOCK, 1);
  ggml_shared_q6_K_bf16_fp64_q<<<row_tiles, block_dims, 0, stream>>>(
      activation,
      static_cast<const block_q6_K*>(weight),
      output,
      ncols,
      nrows);
}
