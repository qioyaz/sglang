from typing import Optional

import torch


def ggml_dequantize(
    weight: torch.Tensor, quant_type: int, M: int, N: int, dtype: torch.dtype
):
    assert M > 0 and N > 0, "GGUF weight Input shape must be of positive dimensions"
    return torch.ops.sgl_kernel.ggml_dequantize.default(weight, quant_type, M, N, dtype)


def ggml_mul_mat_vec_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_mul_mat_vec_a8.default(weight, x, quant_type, row)


def ggml_mul_mat_vec_a8_residual(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    """Q8_0/Q4_K/Q6_K MMVQ with primary-plus-residual Q8_1 activations."""
    return torch.ops.sgl_kernel.ggml_mul_mat_vec_a8_residual.default(
        weight, x, quant_type, row
    )


def ggml_mul_mat_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_mul_mat_a8.default(weight, x, quant_type, row)


def ggml_moe_a8(
    input: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_token_post_padded: torch.Tensor,
    type: int,
    row: int,
    topk: int,
    tokens: int,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_moe_a8.default(
        input,
        weight,
        sorted_token_ids,
        expert_ids,
        num_token_post_padded,
        type,
        row,
        topk,
        tokens,
    )


def ggml_moe_a8_vec(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
) -> torch.Tensor:
    return torch.ops.sgl_kernel.ggml_moe_a8_vec.default(
        input, weight, topk_ids, top_k, type, row, tokens
    )


def ggml_moe_a8_vec_residual(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
) -> torch.Tensor:
    """Q4_K/Q6_K MoE MMVQ with primary-plus-residual Q8_1 activations."""
    return torch.ops.sgl_kernel.ggml_moe_a8_vec_residual.default(
        input, weight, topk_ids, top_k, type, row, tokens
    )


def ggml_mul_mat_vec_bf16(weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int) -> torch.Tensor:
    """Direct packed Q8_0/Q4_K/Q6_K matvec with BF16 materialization semantics.

    No BF16 weight row or tile is allocated.
    """
    return torch.ops.sgl_kernel.ggml_mul_mat_vec_bf16.default(weight, x, quant_type, row)


def ggml_moe_bf16_vec(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    top_k: int,
    quant_type: int,
    row: int,
    tokens: int,
) -> torch.Tensor:
    """Direct packed Q4_K/Q6_K MoE matvec with BF16 activation semantics.

    The optional flattened ``topk_weights`` is applied to the FP32 accumulator
    before its single BF16 store, which matches the routed down-projection
    ordering. Passing ``None`` implements the unweighted w13 projection.
    """
    return torch.ops.sgl_kernel.ggml_moe_bf16_vec.default(
        input,
        weight,
        topk_ids,
        topk_weights,
        top_k,
        quant_type,
        row,
        tokens,
    )


def ggml_moe_get_block_size(type: int) -> int:
    return torch.ops.sgl_kernel.ggml_moe_get_block_size.default(type)
