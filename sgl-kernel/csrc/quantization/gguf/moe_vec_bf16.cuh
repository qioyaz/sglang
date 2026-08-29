// Direct packed Q8_0/Q4_K/Q6_K matvec with BF16 activations.
//
// This intentionally mirrors the BF16 materialization semantics in
// kt-kernel/cuda/custom_gguf/dequant.cu without materializing a BF16 weight
// row (or even a BF16 tile): each packed weight is decoded in float, rounded
// once to BF16, converted back to float for FP32 FMA, and the final accumulator
// is stored once as BF16. One warp owns one (token, top-k expert, output row).

#include <assert.h>

constexpr int GGML_MOE_BF16_ROWS_PER_BLOCK = 4;

static __device__ __forceinline__ c10::BFloat16 ggml_moe_float_to_bf16(const float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __float2bfloat16(value);
#else
  return c10::BFloat16(value);
#endif
}

static __device__ __forceinline__ float ggml_moe_round_weight_bf16(const float value) {
  return static_cast<float>(ggml_moe_float_to_bf16(value));
}

// Shared experts in Qwen3.5 use Q8_0 as well as Q6_K. Match the current KT
// Q8_0 BF16 materializer by multiplying in float and then rounding the weight.
static __device__ __forceinline__ float ggml_moe_dot_q8_0_bf16_block(
    const block_q8_0& weight, const c10::BFloat16* __restrict__ activation, const int lane) {
  const float d = __half2float(weight.d);
  const float rounded_weight =
      ggml_moe_round_weight_bf16(d * static_cast<float>(weight.qs[lane]));
  return rounded_weight * static_cast<float>(activation[lane]);
}

// Match dequantize_q4_k_bf16_kernel: float d/min and scale products, followed
// by per-weight BF16 rounding. Lane l covers l and l + 32 in each 64-value
// group, so a warp consumes the complete 256-value super-block.
static __device__ __forceinline__ float ggml_moe_dot_q4_K_bf16_block(
    const block_q4_K& weight, const c10::BFloat16* __restrict__ activation, const int lane) {
  const float d = __half2float(__low2half(weight.dm));
  const float min = __half2float(__high2half(weight.dm));
  float sum = 0.0f;

#pragma unroll
  for (int group = 0; group < 4; ++group) {
    uint8_t sc_low;
    uint8_t min_low;
    uint8_t sc_high;
    uint8_t min_high;
    get_scale_min_k4(2 * group, weight.scales, sc_low, min_low);
    get_scale_min_k4(2 * group + 1, weight.scales, sc_high, min_high);

    const float d_low = d * static_cast<float>(sc_low);
    const float m_low = min * static_cast<float>(min_low);
    const float d_high = d * static_cast<float>(sc_high);
    const float m_high = min * static_cast<float>(min_high);
    const uint8_t quant = weight.qs[32 * group + lane];

    const float w_low = ggml_moe_round_weight_bf16(d_low * static_cast<float>(quant & 0x0F) - m_low);
    const float w_high = ggml_moe_round_weight_bf16(d_high * static_cast<float>(quant >> 4) - m_high);
    sum = fmaf(w_low, static_cast<float>(activation[64 * group + lane]), sum);
    sum = fmaf(w_high, static_cast<float>(activation[64 * group + 32 + lane]), sum);
  }
  return sum;
}

// Match dequantize_q6_k_bf16_kernel. The two 128-value halves have separate
// scale groups; each lane decodes four values from each half.
static __device__ __forceinline__ float ggml_moe_dot_q6_K_bf16_block(
    const block_q6_K& weight, const c10::BFloat16* __restrict__ activation, const int lane) {
  const float d = __half2float(weight.d);
  float sum = 0.0f;

#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int base = 128 * half;
    const uint8_t* __restrict__ ql = weight.ql + 64 * half;
    const uint8_t* __restrict__ qh = weight.qh + 32 * half;
    const int8_t* __restrict__ scales = weight.scales + 8 * half;
    const int scale_index = lane / 16;
    const uint8_t qh_lane = qh[lane];

    const int8_t q0 = static_cast<int8_t>((ql[lane] & 0x0F) | (((qh_lane >> 0) & 3) << 4)) - 32;
    const int8_t q1 = static_cast<int8_t>((ql[lane + 32] & 0x0F) | (((qh_lane >> 2) & 3) << 4)) - 32;
    const int8_t q2 = static_cast<int8_t>((ql[lane] >> 4) | (((qh_lane >> 4) & 3) << 4)) - 32;
    const int8_t q3 = static_cast<int8_t>((ql[lane + 32] >> 4) | (((qh_lane >> 6) & 3) << 4)) - 32;

    const float w0 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 0]) * static_cast<float>(q0));
    const float w1 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 2]) * static_cast<float>(q1));
    const float w2 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 4]) * static_cast<float>(q2));
    const float w3 = ggml_moe_round_weight_bf16(
        d * static_cast<float>(scales[scale_index + 6]) * static_cast<float>(q3));

    sum = fmaf(w0, static_cast<float>(activation[base + lane]), sum);
    sum = fmaf(w1, static_cast<float>(activation[base + lane + 32]), sum);
    sum = fmaf(w2, static_cast<float>(activation[base + lane + 64]), sum);
    sum = fmaf(w3, static_cast<float>(activation[base + lane + 96]), sum);
  }
  return sum;
}

template <typename block_q_t>
struct ggml_moe_values_per_block;

template <>
struct ggml_moe_values_per_block<block_q8_0> {
  static constexpr int value = QK8_0;
};

template <>
struct ggml_moe_values_per_block<block_q4_K> {
  static constexpr int value = QK_K;
};

template <>
struct ggml_moe_values_per_block<block_q6_K> {
  static constexpr int value = QK_K;
};

template <typename block_q_t>
static __device__ __forceinline__ float ggml_moe_dot_bf16_block(
    const block_q_t& weight, const c10::BFloat16* __restrict__ activation, const int lane);

template <>
__device__ __forceinline__ float ggml_moe_dot_bf16_block<block_q8_0>(
    const block_q8_0& weight, const c10::BFloat16* __restrict__ activation, const int lane) {
  return ggml_moe_dot_q8_0_bf16_block(weight, activation, lane);
}

template <>
__device__ __forceinline__ float ggml_moe_dot_bf16_block<block_q4_K>(
    const block_q4_K& weight, const c10::BFloat16* __restrict__ activation, const int lane) {
  return ggml_moe_dot_q4_K_bf16_block(weight, activation, lane);
}

template <>
__device__ __forceinline__ float ggml_moe_dot_bf16_block<block_q6_K>(
    const block_q6_K& weight, const c10::BFloat16* __restrict__ activation, const int lane) {
  return ggml_moe_dot_q6_K_bf16_block(weight, activation, lane);
}

template <typename block_q_t, typename route_weight_t>
static __global__ void moe_vec_bf16_q(
    const c10::BFloat16* __restrict__ activation,
    const block_q_t* __restrict__ weight,
    const int* __restrict__ topk_ids,
    const route_weight_t* __restrict__ topk_weights,
    c10::BFloat16* __restrict__ output,
    const int num_experts,
    const int top_k,
    const int ncols,
    const int nrows) {
  const int lane = threadIdx.x;
  const int row_tiles = (nrows + GGML_MOE_BF16_ROWS_PER_BLOCK - 1) / GGML_MOE_BF16_ROWS_PER_BLOCK;
  const int pair = static_cast<int>(blockIdx.x) / row_tiles;
  const int row =
      (static_cast<int>(blockIdx.x) - pair * row_tiles) * GGML_MOE_BF16_ROWS_PER_BLOCK + threadIdx.y;
  if (row >= nrows) {
    return;
  }

  const int expert = topk_ids == nullptr ? 0 : topk_ids[pair];
  if (expert < 0 || expert >= num_experts) {
    if (lane == 0) {
      output[static_cast<int64_t>(pair) * nrows + row] =
          ggml_moe_float_to_bf16(0.0f);
    }
    return;
  }

  const int token = pair / top_k;
  constexpr int values_per_block = ggml_moe_values_per_block<block_q_t>::value;
  const int blocks_per_row = ncols / values_per_block;
  const c10::BFloat16* __restrict__ token_activation = activation + static_cast<int64_t>(token) * ncols;
  const block_q_t* __restrict__ expert_row =
      weight + (static_cast<int64_t>(expert) * nrows + row) * blocks_per_row;

  float sum = 0.0f;
  for (int block = 0; block < blocks_per_row; ++block) {
    sum += ggml_moe_dot_bf16_block(expert_row[block], token_activation + block * values_per_block, lane);
  }

#pragma unroll
  for (int mask = WARP_SIZE_GGUF / 2; mask > 0; mask >>= 1) {
    sum += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), sum, mask);
  }

  if (lane == 0) {
    if (topk_weights != nullptr) {
      sum *= static_cast<float>(topk_weights[pair]);
    }
    output[static_cast<int64_t>(pair) * nrows + row] = ggml_moe_float_to_bf16(sum);
  }
}

template <typename block_q_t, typename route_weight_t>
static void moe_vec_bf16_cuda(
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
      (static_cast<int64_t>(nrows) + GGML_MOE_BF16_ROWS_PER_BLOCK - 1) / GGML_MOE_BF16_ROWS_PER_BLOCK;
  const int64_t grid_blocks = static_cast<int64_t>(tokens) * top_k * row_tiles;
  const dim3 block_dims(WARP_SIZE_GGUF, GGML_MOE_BF16_ROWS_PER_BLOCK, 1);
  const dim3 block_nums(static_cast<unsigned int>(grid_blocks), 1, 1);
  moe_vec_bf16_q<block_q_t, route_weight_t><<<block_nums, block_dims, 0, stream>>>(
      activation, weight, topk_ids, topk_weights, output, num_experts, top_k, ncols, nrows);
}

template <typename route_weight_t>
static void moe_vec_q8_0_bf16_cuda(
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
  moe_vec_bf16_cuda(
      activation,
      static_cast<const block_q8_0*>(weight),
      topk_ids,
      topk_weights,
      output,
      num_experts,
      top_k,
      tokens,
      ncols,
      nrows,
      stream);
}

template <typename route_weight_t>
static void moe_vec_q4_K_bf16_cuda(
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
  moe_vec_bf16_cuda(
      activation,
      static_cast<const block_q4_K*>(weight),
      topk_ids,
      topk_weights,
      output,
      num_experts,
      top_k,
      tokens,
      ncols,
      nrows,
      stream);
}

template <typename route_weight_t>
static void moe_vec_q6_K_bf16_cuda(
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
  moe_vec_bf16_cuda(
      activation,
      static_cast<const block_q6_K*>(weight),
      topk_ids,
      topk_weights,
      output,
      num_experts,
      top_k,
      tokens,
      ncols,
      nrows,
      stream);
}
