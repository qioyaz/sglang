import numpy as np
import pytest
import torch

from sgl_kernel import ggml_moe_bf16_vec, ggml_mul_mat_vec_bf16

Q8_0 = 8
Q4_K = 12
Q6_K = 14


def _put_half(blocks: np.ndarray, offset: int, value: float) -> None:
    blocks[..., offset : offset + 2] = np.frombuffer(np.float16(value).tobytes(), dtype=np.uint8)


def _get_half(block: np.ndarray, offset: int) -> np.float32:
    return np.float32(np.frombuffer(block[offset : offset + 2].tobytes(), dtype=np.float16)[0])


def _get_scale_min_k4(index: int, scales: np.ndarray) -> tuple[int, int]:
    if index < 4:
        return int(scales[index] & 63), int(scales[index + 4] & 63)
    scale = int(scales[index + 4] & 0x0F) | (int(scales[index - 4] >> 6) << 4)
    minimum = int(scales[index + 4] >> 4) | (int(scales[index] >> 6) << 4)
    return scale, minimum


def _make_packed(quant_type: int, experts: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(17 + quant_type)
    qk, block_bytes = {Q8_0: (32, 34), Q4_K: (256, 144), Q6_K: (256, 210)}[quant_type]
    blocks_per_row = cols // qk
    blocks = rng.integers(0, 256, size=(experts, rows, blocks_per_row, block_bytes), dtype=np.uint8)
    decoded = np.empty((experts, rows, cols), dtype=np.float32)

    if quant_type == Q8_0:
        _put_half(blocks, 0, 0.002)
        for expert in range(experts):
            for row in range(rows):
                for block_index in range(blocks_per_row):
                    block = blocks[expert, row, block_index]
                    d = _get_half(block, 0)
                    quants = block[2:34].view(np.int8).astype(np.float32)
                    decoded[expert, row, block_index * qk : (block_index + 1) * qk] = d * quants
    elif quant_type == Q4_K:
        _put_half(blocks, 0, 0.001)
        _put_half(blocks, 2, 0.0005)
        for expert in range(experts):
            for row in range(rows):
                for block_index in range(blocks_per_row):
                    block = blocks[expert, row, block_index]
                    d = _get_half(block, 0)
                    minimum = _get_half(block, 2)
                    scales = block[4:16]
                    quants = block[16:144]
                    output = decoded[expert, row, block_index * qk : (block_index + 1) * qk]
                    for group in range(4):
                        scale_low, min_low = _get_scale_min_k4(2 * group, scales)
                        scale_high, min_high = _get_scale_min_k4(2 * group + 1, scales)
                        packed = quants[32 * group : 32 * (group + 1)]
                        output[64 * group : 64 * group + 32] = d * scale_low * (packed & 15) - minimum * min_low
                        output[64 * group + 32 : 64 * (group + 1)] = d * scale_high * (packed >> 4) - minimum * min_high
    else:
        _put_half(blocks, 208, 0.001)
        for expert in range(experts):
            for row in range(rows):
                for block_index in range(blocks_per_row):
                    block = blocks[expert, row, block_index]
                    d = _get_half(block, 208)
                    ql, qh = block[:128], block[128:192]
                    scales = block[192:208].view(np.int8)
                    output = decoded[expert, row, block_index * qk : (block_index + 1) * qk]
                    for half in range(2):
                        for lane in range(32):
                            ql_base, qh_base, scale_base = 64 * half, 32 * half, 8 * half
                            high = int(qh[qh_base + lane])
                            low0, low1 = int(ql[ql_base + lane]), int(ql[ql_base + lane + 32])
                            scale_index = lane // 16
                            quantized = (
                                (low0 & 15) | (((high >> 0) & 3) << 4),
                                (low1 & 15) | (((high >> 2) & 3) << 4),
                                (low0 >> 4) | (((high >> 4) & 3) << 4),
                                (low1 >> 4) | (((high >> 6) & 3) << 4),
                            )
                            for section, quant in enumerate(quantized):
                                index = 128 * half + 32 * section + lane
                                output[index] = d * int(scales[scale_base + scale_index + 2 * section]) * (quant - 32)

    # The kernel must reproduce KT's per-weight BF16 materialization exactly.
    dequant_bf16 = torch.from_numpy(decoded).to(torch.bfloat16)
    packed = torch.from_numpy(blocks.reshape(experts, rows, blocks_per_row * block_bytes).copy())
    return packed, dequant_bf16


def _reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    topk_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    outputs = []
    for pair, expert in enumerate(topk_ids.flatten().tolist()):
        accumulator = torch.dot(x[pair // top_k].float(), weight[expert, 0].float())
        if topk_weights is not None:
            accumulator = accumulator * topk_weights.flatten()[pair].float()
        outputs.append(accumulator.to(torch.bfloat16))
    return torch.stack(outputs).reshape(-1, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("quant_type", [Q4_K, Q6_K])
def test_direct_bf16_moe_matches_materialized_weight(quant_type: int) -> None:
    experts, rows, cols, tokens, top_k = 3, 1, 512, 5, 2
    packed, dequant_bf16 = _make_packed(quant_type, experts, rows, cols)
    generator = torch.Generator().manual_seed(11)
    x = torch.randn((tokens, cols), generator=generator, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2], [1, 0], [2, 1], [0, 1], [2, 0]], dtype=torch.int32)
    route_weights = torch.linspace(0.15, 0.95, tokens * top_k, dtype=torch.float32).reshape(tokens, top_k)

    actual = ggml_moe_bf16_vec(x.cuda(), packed.cuda(), topk_ids.cuda(), None, top_k, quant_type, rows, tokens).cpu()
    weighted = ggml_moe_bf16_vec(
        x.cuda(), packed.cuda(), topk_ids.cuda(), route_weights.cuda(), top_k, quant_type, rows, tokens
    ).cpu()
    torch.testing.assert_close(actual, _reference(x, dequant_bf16, topk_ids, top_k), rtol=0.02, atol=0.25)
    torch.testing.assert_close(
        weighted, _reference(x, dequant_bf16, topk_ids, top_k, route_weights), rtol=0.02, atol=0.25
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("quant_type", [Q8_0, Q6_K])
def test_direct_bf16_shared_linear_matches_materialized_weight(quant_type: int) -> None:
    packed, dequant_bf16 = _make_packed(quant_type, 1, 3, 512)
    x = torch.randn((7, 512), generator=torch.Generator().manual_seed(5), dtype=torch.bfloat16)
    actual = ggml_mul_mat_vec_bf16(packed[0].cuda(), x.cuda(), quant_type, 3).cpu()
    expected = (x.float() @ dequant_bf16[0].float().T).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.25)
