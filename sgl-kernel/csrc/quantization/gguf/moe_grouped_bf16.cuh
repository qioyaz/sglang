// Expert-grouped packed Q4_K/Q6_K x BF16 routed MoE GEMM.
//
// One logical work item owns one aligned M=16 expert group and one N=64
// output tile. The four warps share the same 16 route rows; each warp owns
// one N=16 WMMA tile. Packed weights are decoded exactly once per
// (group, N=64, K=16) tile through ggml_moe_wmma_decode_bf16 and are never
// materialized as a dense BF16 expert.

#include <cuda_bf16.h>
#include <mma.h>

constexpr int GGML_MOE_GROUPED_BF16_BLOCK_M = 16;
constexpr int GGML_MOE_GROUPED_BF16_BLOCK_N = 64;
constexpr int GGML_MOE_GROUPED_BF16_BLOCK_K = 16;
constexpr int GGML_MOE_GROUPED_BF16_WARPS = 4;
constexpr int GGML_MOE_GROUPED_BF16_GRID_CAP = 1024;

static __device__ __forceinline__ void ggml_moe_grouped_bf16_trap() {
  asm volatile("trap;");
}

template <typename block_q_t, typename route_weight_t>
static __global__ __launch_bounds__(
    WARP_SIZE_GGUF * GGML_MOE_GROUPED_BF16_WARPS)
    void moe_grouped_bf16_q(
        const c10::BFloat16* __restrict__ activation,
        const block_q_t* __restrict__ weight,
        const int* __restrict__ sorted_pair_ids,
        const int* __restrict__ expert_ids,
        const int* __restrict__ num_tokens_post_padded,
        const route_weight_t* __restrict__ topk_weights,
        c10::BFloat16* __restrict__ output,
        const int num_experts,
        const int input_top_k,
        const int pair_count,
        const int sorted_pair_capacity,
        const int max_groups,
        const int ncols,
        const int nrows) {
  namespace wmma = nvcuda::wmma;
  const int warp = threadIdx.x / WARP_SIZE_GGUF;
  const int lane = threadIdx.x & (WARP_SIZE_GGUF - 1);
  const int row_tiles =
      (nrows + GGML_MOE_GROUPED_BF16_BLOCK_N - 1) /
      GGML_MOE_GROUPED_BF16_BLOCK_N;

  __shared__ int shared_active_groups;
  __shared__ int shared_expert;
  __shared__ int shared_pair_ids[GGML_MOE_GROUPED_BF16_BLOCK_M];
  __shared__ __align__(16) __nv_bfloat16 shared_a
      [GGML_MOE_GROUPED_BF16_WARPS]
      [GGML_MOE_GROUPED_BF16_BLOCK_M * GGML_MOE_GROUPED_BF16_BLOCK_K];
  __shared__ __align__(16) __nv_bfloat16 shared_b
      [GGML_MOE_GROUPED_BF16_WARPS]
      [GGML_MOE_GROUPED_BF16_BLOCK_K *
       (GGML_MOE_GROUPED_BF16_BLOCK_N /
        GGML_MOE_GROUPED_BF16_WARPS)];
  __shared__ __align__(16) float shared_c
      [GGML_MOE_GROUPED_BF16_WARPS]
      [GGML_MOE_GROUPED_BF16_BLOCK_M *
       (GGML_MOE_GROUPED_BF16_BLOCK_N /
        GGML_MOE_GROUPED_BF16_WARPS)];

  if (threadIdx.x == 0) {
    const int num_post = num_tokens_post_padded[0];
    if (num_post < 0 || num_post % GGML_MOE_GROUPED_BF16_BLOCK_M != 0 ||
        num_post > sorted_pair_capacity) {
      ggml_moe_grouped_bf16_trap();
    }
    const int active_groups = num_post / GGML_MOE_GROUPED_BF16_BLOCK_M;
    if (active_groups > max_groups) {
      ggml_moe_grouped_bf16_trap();
    }
    shared_active_groups = active_groups;
  }
  __syncthreads();

  const int active_work_items = shared_active_groups * row_tiles;
  for (int work = static_cast<int>(blockIdx.x); work < active_work_items;
       work += static_cast<int>(gridDim.x)) {
    const int group = work / row_tiles;
    const int row_tile = work - group * row_tiles;
    const int row_base = row_tile * GGML_MOE_GROUPED_BF16_BLOCK_N;

    if (threadIdx.x == 0) {
      const int expert = expert_ids[group];
      // The alignment kernel emits -1 for groups containing only KTEP's
      // non-resident route sentinel. Those groups are exact-zero work.
      if (expert < -1 || expert >= num_experts) {
        ggml_moe_grouped_bf16_trap();
      }
      shared_expert = expert;
    }
    if (threadIdx.x < GGML_MOE_GROUPED_BF16_BLOCK_M) {
      const int pair = sorted_pair_ids[
          group * GGML_MOE_GROUPED_BF16_BLOCK_M + threadIdx.x];
      // pair_count is the sole legal padding sentinel.
      if (pair < 0 || pair > pair_count) {
        ggml_moe_grouped_bf16_trap();
      }
      shared_pair_ids[threadIdx.x] = pair;
    }
    __syncthreads();
    if (shared_expert == -1) {
      continue;
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major>
        a_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major>
        b_fragment;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);

    constexpr int values_per_block =
        ggml_moe_values_per_block<block_q_t>::value;
    const int blocks_per_row = ncols / values_per_block;
    const int warp_row_base =
        row_base + warp * GGML_MOE_GROUPED_BF16_BLOCK_K;

    for (int k_base = 0; k_base < ncols;
         k_base += GGML_MOE_GROUPED_BF16_BLOCK_K) {
#pragma unroll
      for (int tile_index = lane;
           tile_index < GGML_MOE_GROUPED_BF16_BLOCK_M *
                   GGML_MOE_GROUPED_BF16_BLOCK_K;
           tile_index += WARP_SIZE_GGUF) {
        const int route_slot = tile_index / GGML_MOE_GROUPED_BF16_BLOCK_K;
        const int k_inner =
            tile_index & (GGML_MOE_GROUPED_BF16_BLOCK_K - 1);
        const int pair = shared_pair_ids[route_slot];
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (pair < pair_count) {
          const int input_row = pair / input_top_k;
          value = reinterpret_cast<const __nv_bfloat16*>(activation)
              [static_cast<int64_t>(input_row) * ncols + k_base + k_inner];
        }
        shared_a[warp][tile_index] = value;

        const int output_row =
            warp_row_base + tile_index / GGML_MOE_GROUPED_BF16_BLOCK_K;
        __nv_bfloat16 decoded = __float2bfloat16(0.0f);
        if (output_row < nrows) {
          const int k = k_base + k_inner;
          const block_q_t& packed_block =
              weight[(static_cast<int64_t>(shared_expert) * nrows +
                      output_row) *
                         blocks_per_row +
                     k / values_per_block];
          decoded = __float2bfloat16(ggml_moe_wmma_decode_bf16(
              packed_block, k % values_per_block));
        }
        shared_b[warp][tile_index] = decoded;
      }
      __syncwarp();
      wmma::load_matrix_sync(
          a_fragment, shared_a[warp], GGML_MOE_GROUPED_BF16_BLOCK_K);
      wmma::load_matrix_sync(
          b_fragment, shared_b[warp], GGML_MOE_GROUPED_BF16_BLOCK_K);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      __syncwarp();
    }

    wmma::store_matrix_sync(
        shared_c[warp], accumulator, GGML_MOE_GROUPED_BF16_BLOCK_K,
        wmma::mem_row_major);
    __syncthreads();

    constexpr int values_per_output_tile =
        GGML_MOE_GROUPED_BF16_BLOCK_M * GGML_MOE_GROUPED_BF16_BLOCK_N;
    for (int tile_index = threadIdx.x; tile_index < values_per_output_tile;
         tile_index += blockDim.x) {
      const int route_slot =
          tile_index / GGML_MOE_GROUPED_BF16_BLOCK_N;
      const int n_inner =
          tile_index - route_slot * GGML_MOE_GROUPED_BF16_BLOCK_N;
      const int pair = shared_pair_ids[route_slot];
      const int output_row = row_base + n_inner;
      if (pair < pair_count && output_row < nrows) {
        const int output_warp =
            n_inner / GGML_MOE_GROUPED_BF16_BLOCK_K;
        const int output_col =
            n_inner & (GGML_MOE_GROUPED_BF16_BLOCK_K - 1);
        float value = shared_c[output_warp]
            [route_slot * GGML_MOE_GROUPED_BF16_BLOCK_K + output_col];
        if (topk_weights != nullptr) {
          value *= static_cast<float>(topk_weights[pair]);
        }
        output[static_cast<int64_t>(pair) * nrows + output_row] =
            ggml_moe_float_to_bf16(value);
      }
    }
    // A persistent block must finish every scatter before reusing shared
    // storage for its next (group, N=64) work item.
    __syncthreads();
  }
}

template <typename block_q_t, typename route_weight_t>
static void ggml_moe_grouped_bf16_cuda(
    const c10::BFloat16* activation,
    const void* weight,
    const int* sorted_pair_ids,
    const int* expert_ids,
    const int* num_tokens_post_padded,
    const route_weight_t* topk_weights,
    c10::BFloat16* output,
    const int num_experts,
    const int input_top_k,
    const int pair_count,
    const int sorted_pair_capacity,
    const int max_groups,
    const int ncols,
    const int nrows,
    cudaStream_t stream) {
  if (pair_count == 0) {
    return;
  }
  const int row_tiles =
      (nrows + GGML_MOE_GROUPED_BF16_BLOCK_N - 1) /
      GGML_MOE_GROUPED_BF16_BLOCK_N;
  const int64_t max_work_items =
      static_cast<int64_t>(max_groups) * row_tiles;
  const int grid_blocks = static_cast<int>(
      max_work_items < GGML_MOE_GROUPED_BF16_GRID_CAP
          ? max_work_items
          : GGML_MOE_GROUPED_BF16_GRID_CAP);
  const dim3 block_dims(
      WARP_SIZE_GGUF * GGML_MOE_GROUPED_BF16_WARPS, 1, 1);
  const dim3 block_nums(static_cast<unsigned int>(grid_blocks), 1, 1);
  moe_grouped_bf16_q<block_q_t, route_weight_t>
      <<<block_nums, block_dims, 0, stream>>>(
          activation, static_cast<const block_q_t*>(weight), sorted_pair_ids,
          expert_ids, num_tokens_post_padded, topk_weights, output,
          num_experts, input_top_k, pair_count, sorted_pair_capacity,
          max_groups, ncols, nrows);
}
