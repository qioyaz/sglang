# SPDX-License-Identifier: Apache-2.0
# Adapted from: https://github.com/vllm-project/vllm/blob/ab3e80042eac24dd362408e6d63ad98768046359/vllm/model_executor/layers/quantization/gguf.py
from __future__ import annotations

import logging
import os
import warnings
from typing import TYPE_CHECKING, Any, List, Optional

import gguf
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.utils import is_cuda, is_hip, is_xpu, set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()

if _is_cuda:
    from sgl_kernel import (
        gelu_and_mul,
        moe_align_block_size as sgl_moe_align_block_size,
        moe_sum,
        silu_and_mul,
    )
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )
else:
    if not _is_hip:
        warnings.warn(f"Only CUDA support GGUF quantization currently.")

logger = logging.getLogger(__name__)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, modules_to_not_convert: list[str] | None = None) -> None:
        super().__init__()
        if _is_hip:
            warnings.warn(f"Only CUDA support GGUF quantization currently.")
        self.modules_to_not_convert = modules_to_not_convert or []

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_name(self) -> "str":
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GGUFConfig":
        modules_to_not_convert = cls.get_from_keys_or(config, ["modules_to_not_convert"], None)
        return cls(modules_to_not_convert)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional["QuantizeMethodBase"]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if isinstance(layer, LinearBase):
            if is_layer_skipped_gguf(prefix, self.modules_to_not_convert):
                return UnquantizedLinearMethod()
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, FusedMoE):
            return GGUFMoEMethod(self)
        return None


def is_layer_skipped_gguf(prefix: str, modules_to_not_convert: list[str]):
    return any(module_name in prefix for module_name in modules_to_not_convert)


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# TODO(Isotr0py): Currently, we don't have MMQ kernel for I-Matrix quantization.
# Consolidate DEQUANT_TYPES, MMVQ_QUANT_TYPES and MMQ_QUANT_TYPES after we add
# MMQ kernel for I-Matrix quantization.
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES


_CUDA_MOE_BLOCK_SIZES = {
    WeightType.Q4_K: 4,
    WeightType.Q6_K: 4,
}
_DIRECT_BF16_MOE_TYPES = {int(WeightType.Q4_K), int(WeightType.Q6_K)}
_DIRECT_BF16_LINEAR_TYPES = _DIRECT_BF16_MOE_TYPES | {int(WeightType.Q8_0)}
_DEQUANT_BF16_REFERENCE_SPECS = {
    int(WeightType.Q8_0): ("dequantize_q8_0_to_buffer_bf16", 34, 32),
    int(WeightType.Q4_K): ("dequantize_q4_k_to_buffer_bf16", 144, 256),
    int(WeightType.Q6_K): ("dequantize_q6_k_to_buffer_bf16", 210, 256),
}

DIRECT_PREFILL_A8_ENV = "SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS"
DIRECT_PREFILL_A8_MIN_ALLOWED = 32
DIRECT_PREFILL_A8_POLICY = (
    "direct routed MoE only; M<=64 uses ggml_moe_a8_vec; "
    "M>=65 uses expert-grouped ggml_moe_a8; M below threshold, "
    "decode, and shared linear remain direct-BF16 v7"
)
_DIRECT_PREFILL_A8_PACKING = {
    int(WeightType.Q4_K): (256, 144),
    int(WeightType.Q6_K): (256, 210),
}
DIRECT_PREFILL_GROUPED_BF16_ENV = "SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS"
DIRECT_PREFILL_GROUPED_BF16_MIN_ALLOWED = 2
DIRECT_PREFILL_GROUPED_BF16_POLICY = (
    "direct routed MoE prefill only; block16 expert-grouped packed Q4_K/Q6_K "
    "x BF16 with one shared route alignment for w13/w2; M=1 and shared linear "
    "remain direct-BF16 v7"
)
CPU_Q8K_COMPAT_ENV = "SGLANG_GGUF_CPU_Q8K_COMPAT"
CPU_Q8K_COMPAT_POLICY = (
    "routed packed MoE decode uses CPU-compatible Q8_K activation quantization "
    "and Q4_K/Q6_K dot products; grouped prefill and shared linear keep their "
    "existing direct packed paths"
)
_DIRECT_PREFILL_GROUPED_BF16_PACKING = {
    int(WeightType.Q4_K): (256, 144),
    int(WeightType.Q6_K): (256, 210),
}


def _validate_direct_prefill_a8_min_tokens(value: int, *, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{source} must be an integer")
    if value == 0:
        return 0
    if value < DIRECT_PREFILL_A8_MIN_ALLOWED:
        raise ValueError(f"{source} must be 0 (disabled) or >=" f"{DIRECT_PREFILL_A8_MIN_ALLOWED}, got {value}")
    return value


def get_direct_prefill_a8_min_tokens() -> int:
    raw_value = os.environ.get(DIRECT_PREFILL_A8_ENV)
    if raw_value is None:
        return 0
    if not raw_value.isdecimal():
        raise ValueError(
            f"{DIRECT_PREFILL_A8_ENV} must be 0 (disabled) or an integer >="
            f"{DIRECT_PREFILL_A8_MIN_ALLOWED}, got {raw_value!r}"
        )
    return _validate_direct_prefill_a8_min_tokens(
        int(raw_value, 10),
        source=DIRECT_PREFILL_A8_ENV,
    )


def _validate_direct_prefill_grouped_bf16_min_tokens(value: int, *, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{source} must be an integer")
    if value == 0:
        return 0
    if value < DIRECT_PREFILL_GROUPED_BF16_MIN_ALLOWED:
        raise ValueError(
            f"{source} must be 0 (disabled) or >=" f"{DIRECT_PREFILL_GROUPED_BF16_MIN_ALLOWED}, got {value}"
        )
    return value


def get_direct_prefill_grouped_bf16_min_tokens() -> int:
    raw_value = os.environ.get(DIRECT_PREFILL_GROUPED_BF16_ENV)
    if raw_value is None:
        return 0
    if not raw_value.isdecimal():
        raise ValueError(
            f"{DIRECT_PREFILL_GROUPED_BF16_ENV} must be 0 (disabled) or an integer >="
            f"{DIRECT_PREFILL_GROUPED_BF16_MIN_ALLOWED}, got {raw_value!r}"
        )
    return _validate_direct_prefill_grouped_bf16_min_tokens(
        int(raw_value, 10),
        source=DIRECT_PREFILL_GROUPED_BF16_ENV,
    )


def get_cpu_q8k_compat_enabled() -> bool:
    raw_value = os.environ.get(CPU_Q8K_COMPAT_ENV, "0")
    if raw_value not in ("0", "1"):
        raise ValueError(f"{CPU_Q8K_COMPAT_ENV} must be 0 or 1, got {raw_value!r}")
    return raw_value == "1"


def _get_gguf_execution_modes(quant_config: GGUFConfig) -> tuple[bool, bool, bool]:
    use_direct_bf16 = bool(getattr(quant_config, "use_direct_bf16", False))
    use_residual_q8 = bool(getattr(quant_config, "use_residual_q8", False))
    use_dequant_bf16_reference = bool(getattr(quant_config, "use_dequant_bf16_reference", False))
    if sum((use_direct_bf16, use_residual_q8, use_dequant_bf16_reference)) > 1:
        raise ValueError(
            "GGUF direct BF16, residual Q8, and dequant-BF16 reference " "execution modes are mutually exclusive"
        )
    return use_direct_bf16, use_residual_q8, use_dequant_bf16_reference


def _get_dequant_bf16_reference_ops(quant_config: GGUFConfig) -> Any:
    reference_ops = getattr(quant_config, "dequant_bf16_reference_ops", None)
    if reference_ops is None:
        raise ValueError("GGUF dequant-BF16 reference mode requires " "quant_config.dequant_bf16_reference_ops")
    return reference_ops


def _dequantize_gguf_bf16_reference(
    qweight: torch.Tensor,
    qweight_type: int,
    reference_ops: Any,
) -> torch.Tensor:
    """Materialize one correctness-only transient dense BF16 tensor."""
    try:
        op_name, block_bytes, elements_per_block = _DEQUANT_BF16_REFERENCE_SPECS[int(qweight_type)]
    except (KeyError, TypeError, ValueError) as exc:
        raise NotImplementedError(
            "Dequant-BF16 GGUF reference supports only Q8_0/Q4_K/Q6_K; " f"got qtype={qweight_type}"
        ) from exc

    op = getattr(reference_ops, op_name, None)
    if not callable(op):
        raise RuntimeError(f"KTransformersOps is missing required op {op_name}")
    if not isinstance(qweight, torch.Tensor):
        raise TypeError("Dequant-BF16 GGUF reference requires a torch.Tensor")
    if qweight.dtype != torch.uint8 or not qweight.is_cuda:
        raise ValueError("Dequant-BF16 GGUF reference requires CUDA uint8 packed weights")
    if not qweight.is_contiguous():
        raise ValueError("Dequant-BF16 GGUF reference requires contiguous packed weights")
    if qweight.numel() == 0:
        raise ValueError("Dequant-BF16 GGUF reference rejects empty packed weights")
    if qweight.ndim < 2 or qweight.shape[-1] % block_bytes:
        row_width = qweight.shape[-1] if qweight.ndim else 0
        raise ValueError(f"Packed GGUF row width {row_width} is not aligned to " f"{block_bytes} bytes")

    logical_last_dim = qweight.shape[-1] // block_bytes * elements_per_block
    output_shape = (*qweight.shape[:-1], logical_last_dim)
    output_flat = torch.empty(
        qweight.numel() // block_bytes * elements_per_block,
        dtype=torch.bfloat16,
        device=qweight.device,
    )
    op(
        qweight.view(torch.int8),
        output_flat,
        block_bytes,
        elements_per_block,
        torch.cuda.current_stream(qweight.device).cuda_stream,
    )
    return output_flat.view(output_shape)


def _apply_dequant_bf16_reference_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    reference_ops: Any,
) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        raise ValueError("Dequant-BF16 GGUF reference linear requires bfloat16 activations")
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("Dequant-BF16 GGUF reference linear rejects empty activations")
    if x.numel() == 0:
        return torch.empty(
            (*x.shape[:-1], qweight.shape[0]),
            dtype=x.dtype,
            device=x.device,
        )
    flat_x = x.reshape(-1, x.shape[-1]).contiguous()
    weight = _dequantize_gguf_bf16_reference(qweight, qweight_type, reference_ops)
    if weight.ndim != 2 or weight.shape[1] != flat_x.shape[1]:
        raise ValueError(
            "Dequant-BF16 GGUF reference linear shape mismatch: "
            f"activation K={flat_x.shape[1]}, weight={tuple(weight.shape)}"
        )
    out = F.linear(flat_x, weight)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def _run_unquantized_triton_fused_experts(
    *,
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    topk_output: Any,
    moe_runner_config: MoeRunnerConfig,
) -> torch.Tensor:
    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts

    return fused_experts(
        hidden_states=hidden_states,
        w1=w13_weight,
        w2=w2_weight,
        topk_output=topk_output,
        moe_runner_config=moe_runner_config,
    )


def dequant_bf16_reference_moe(
    *,
    hidden_states: torch.Tensor,
    w13_qweight: torch.Tensor,
    w2_qweight: torch.Tensor,
    w13_qweight_type: int,
    w2_qweight_type: int,
    topk_output: Any,
    moe_runner_config: MoeRunnerConfig,
    reference_ops: Any,
) -> torch.Tensor:
    """Same-GGUF-bytes oracle; never eligible for performance measurement."""
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("Dequant-BF16 GGUF reference MoE requires bfloat16 activations")
    if hidden_states.ndim != 2:
        raise ValueError("Dequant-BF16 GGUF reference MoE requires matrix activations")
    if hidden_states.shape[0] == 0:
        return torch.empty_like(hidden_states)
    if int(w13_qweight_type) not in _DIRECT_BF16_MOE_TYPES or int(w2_qweight_type) not in _DIRECT_BF16_MOE_TYPES:
        raise NotImplementedError(
            "Dequant-BF16 GGUF reference MoE supports only Q4_K/Q6_K; "
            f"got w13={w13_qweight_type}, w2={w2_qweight_type}"
        )

    # These full BF16 tensors are deliberately local to this layer invocation.
    # The reference mode is correctness-only and must never cache them.
    w13_weight = _dequantize_gguf_bf16_reference(w13_qweight, w13_qweight_type, reference_ops)
    w2_weight = _dequantize_gguf_bf16_reference(w2_qweight, w2_qweight_type, reference_ops)
    return _run_unquantized_triton_fused_experts(
        hidden_states=hidden_states,
        w13_weight=w13_weight,
        w2_weight=w2_weight,
        topk_output=topk_output,
        moe_runner_config=moe_runner_config,
    )


def _get_moe_block_size(qweight_type: int) -> int:
    try:
        return _CUDA_MOE_BLOCK_SIZES[WeightType(qweight_type)]
    except (KeyError, ValueError) as exc:
        raise NotImplementedError(f"Unsupported GGUF MoE MMQ block-size type: {qweight_type}") from exc


def _align_moe_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    *,
    round_capacity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Keep this allocation wrapper local. Importing the public
    # fused_moe_triton package here also imports the optional KTEP integration,
    # which must not be required by the independent GGUF arm.
    if topk_ids.numel() < num_experts + 1:
        max_num_tokens_padded = topk_ids.numel() * block_size
    else:
        max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)
    if round_capacity:
        max_num_tokens_padded = (max_num_tokens_padded + block_size - 1) // block_size * block_size
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    cumsum_buffer = torch.empty((num_experts + 2,), dtype=torch.int32, device=topk_ids.device)
    sgl_moe_align_block_size(
        topk_ids,
        num_experts + 1,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        True,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


def _validate_direct_prefill_a8_inputs(
    *,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
) -> None:
    qtype_pair = (int(qweight_type), int(qweight_type2))
    if any(qtype not in _DIRECT_PREFILL_A8_PACKING for qtype in qtype_pair):
        raise NotImplementedError(
            "Direct prefill A8 canary supports only routed Q4_K/Q6_K pairs; "
            f"got w13={qweight_type}, w2={qweight_type2}"
        )
    tensors = {
        "activations": x,
        "w13": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
    }
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors.values()):
        raise TypeError("Direct prefill A8 canary requires torch.Tensor inputs")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Direct prefill A8 canary requires BF16 activations, got {x.dtype}")
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise ValueError("Direct prefill A8 canary requires packed uint8 w13/w2")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Direct prefill A8 canary requires int32/int64 topk_ids, got {topk_ids.dtype}")
    if topk_weights.dtype != torch.float32:
        raise ValueError(f"Direct prefill A8 canary requires float32 topk_weights, got {topk_weights.dtype}")
    if any(not tensor.is_cuda for tensor in tensors.values()):
        raise ValueError("Direct prefill A8 canary requires all inputs on CUDA")
    if any(tensor.device != x.device for tensor in tensors.values()):
        raise ValueError("Direct prefill A8 canary requires all inputs on one CUDA device")
    noncontiguous = [name for name, tensor in tensors.items() if not tensor.is_contiguous()]
    if noncontiguous:
        raise ValueError(f"Direct prefill A8 canary requires contiguous inputs: {noncontiguous}")
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Direct prefill A8 canary expects x[M,H], w13[E,2I,packed_H], " "and w2[E,H,packed_I]")
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("Direct prefill A8 canary requires matching 2D topk ids/weights")
    num_tokens, hidden_size = x.shape
    num_experts, intermediate_times_two, packed_hidden = w1.shape
    if num_tokens == 0 or hidden_size == 0 or intermediate_times_two == 0 or intermediate_times_two % 2:
        raise ValueError("Direct prefill A8 canary rejects empty or odd logical dimensions")
    intermediate_size = intermediate_times_two // 2
    if w2.shape[0] != num_experts or w2.shape[1] != hidden_size:
        raise ValueError(
            "Direct prefill A8 canary expert/hidden shape mismatch: "
            f"x={tuple(x.shape)}, w13={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
    if topk_ids.shape[0] != num_tokens or not (0 < topk_ids.shape[1] <= num_experts):
        raise ValueError(
            "Direct prefill A8 canary route shape mismatch: "
            f"routes={tuple(topk_ids.shape)}, M={num_tokens}, E={num_experts}"
        )
    w13_block, w13_bytes = _DIRECT_PREFILL_A8_PACKING[qtype_pair[0]]
    w2_block, w2_bytes = _DIRECT_PREFILL_A8_PACKING[qtype_pair[1]]
    if hidden_size % w13_block or intermediate_size % w2_block:
        raise ValueError(
            "Direct prefill A8 canary logical widths are not aligned to GGUF blocks: "
            f"H={hidden_size}, I={intermediate_size}"
        )
    expected_packed_hidden = hidden_size // w13_block * w13_bytes
    expected_packed_intermediate = intermediate_size // w2_block * w2_bytes
    if packed_hidden != expected_packed_hidden or w2.shape[2] != expected_packed_intermediate:
        raise ValueError(
            "Direct prefill A8 canary packed shape/qtype mismatch: "
            f"w13_packed={packed_hidden}, expected={expected_packed_hidden}; "
            f"w2_packed={w2.shape[2]}, expected={expected_packed_intermediate}"
        )


def _validate_direct_prefill_grouped_bf16_inputs(
    *,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
) -> None:
    qtype_pair = (int(qweight_type), int(qweight_type2))
    if any(qtype not in _DIRECT_PREFILL_GROUPED_BF16_PACKING for qtype in qtype_pair):
        raise NotImplementedError(
            "Direct grouped BF16 prefill supports only routed Q4_K/Q6_K pairs; "
            f"got w13={qweight_type}, w2={qweight_type2}"
        )
    tensors = {
        "activations": x,
        "w13": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
    }
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors.values()):
        raise TypeError("Direct grouped BF16 prefill requires torch.Tensor inputs")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Direct grouped BF16 prefill requires BF16 activations, got {x.dtype}")
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise ValueError("Direct grouped BF16 prefill requires packed uint8 w13/w2")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Direct grouped BF16 prefill requires int32/int64 topk_ids, got {topk_ids.dtype}")
    if topk_weights.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(
            "Direct grouped BF16 prefill requires float32/float16/bfloat16 topk_weights, " f"got {topk_weights.dtype}"
        )
    if any(not tensor.is_cuda for tensor in tensors.values()):
        raise ValueError("Direct grouped BF16 prefill requires all inputs on CUDA")
    if any(tensor.device != x.device for tensor in tensors.values()):
        raise ValueError("Direct grouped BF16 prefill requires all inputs on one CUDA device")
    noncontiguous = [name for name, tensor in tensors.items() if not tensor.is_contiguous()]
    if noncontiguous:
        raise ValueError(f"Direct grouped BF16 prefill requires contiguous inputs: {noncontiguous}")
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Direct grouped BF16 prefill expects x[M,H], w13[E,2I,packed_H], " "and w2[E,H,packed_I]")
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("Direct grouped BF16 prefill requires matching 2D topk ids/weights")
    num_tokens, hidden_size = x.shape
    num_experts, intermediate_times_two, packed_hidden = w1.shape
    if num_tokens < DIRECT_PREFILL_GROUPED_BF16_MIN_ALLOWED:
        raise ValueError("Direct grouped BF16 prefill requires at least two tokens; M=1 stays on v7")
    if hidden_size == 0 or intermediate_times_two == 0 or intermediate_times_two % 2:
        raise ValueError("Direct grouped BF16 prefill rejects empty or odd logical dimensions")
    intermediate_size = intermediate_times_two // 2
    if w2.shape[0] != num_experts or w2.shape[1] != hidden_size:
        raise ValueError(
            "Direct grouped BF16 prefill expert/hidden shape mismatch: "
            f"x={tuple(x.shape)}, w13={tuple(w1.shape)}, w2={tuple(w2.shape)}"
        )
    if topk_ids.shape[0] != num_tokens or not (0 < topk_ids.shape[1] <= num_experts):
        raise ValueError(
            "Direct grouped BF16 prefill route shape mismatch: "
            f"routes={tuple(topk_ids.shape)}, M={num_tokens}, E={num_experts}"
        )
    w13_block, w13_bytes = _DIRECT_PREFILL_GROUPED_BF16_PACKING[qtype_pair[0]]
    w2_block, w2_bytes = _DIRECT_PREFILL_GROUPED_BF16_PACKING[qtype_pair[1]]
    if hidden_size % w13_block or intermediate_size % w2_block:
        raise ValueError(
            "Direct grouped BF16 prefill logical widths are not aligned to GGUF blocks: "
            f"H={hidden_size}, I={intermediate_size}"
        )
    expected_packed_hidden = hidden_size // w13_block * w13_bytes
    expected_packed_intermediate = intermediate_size // w2_block * w2_bytes
    if packed_hidden != expected_packed_hidden or w2.shape[2] != expected_packed_intermediate:
        raise ValueError(
            "Direct grouped BF16 prefill packed shape/qtype mismatch: "
            f"w13_packed={packed_hidden}, expected={expected_packed_hidden}; "
            f"w2_packed={w2.shape[2]}, expected={expected_packed_intermediate}"
        )


def _run_grouped_bf16_moe(
    *,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation_fn: Any,
) -> torch.Tensor:
    num_tokens = x.shape[0]
    num_experts, intermediate_times_two, _ = w1.shape
    top_k = topk_ids.shape[1]
    # KTEP masks non-GPU routes with -1.  The alignment kernel consumes
    # non-negative expert ids, so reserve num_experts as a zero-output
    # sentinel group. The alignment kernel represents that group as expert -1,
    # which the packed grouped kernel explicitly skips.
    align_topk_ids = torch.where(
        topk_ids >= 0,
        topk_ids,
        torch.full_like(topk_ids, num_experts),
    ).contiguous()
    sorted_pair_ids, expert_ids, num_tokens_post_padded = _align_moe_block_size(
        align_topk_ids,
        16,
        num_experts,
        round_capacity=True,
    )
    out = torch.ops.sgl_kernel.ggml_moe_bf16_grouped(
        x,
        w1,
        sorted_pair_ids,
        expert_ids,
        num_tokens_post_padded,
        None,
        top_k,
        qweight_type,
        intermediate_times_two,
    )
    out = activation_fn(out)
    out = torch.ops.sgl_kernel.ggml_moe_bf16_grouped(
        out,
        w2,
        sorted_pair_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights.contiguous(),
        1,
        qweight_type2,
        w2.shape[1],
    )
    out_hidden_states = torch.empty_like(x)
    moe_sum(out.reshape(num_tokens, top_k, w2.shape[1]), out_hidden_states)
    return out_hidden_states


def _run_regular_a8_moe(
    *,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation_fn: Any,
    expert_grouped: bool,
) -> torch.Tensor:
    num_tokens = x.shape[0]
    num_experts, intermediate_times_two, _ = w1.shape
    top_k = topk_ids.shape[1]
    out_hidden_states = torch.empty_like(x)
    if expert_grouped:
        block_size = _get_moe_block_size(qweight_type)
        sorted_token_ids, expert_ids, num_tokens_post_padded = _align_moe_block_size(
            topk_ids,
            block_size,
            num_experts,
        )
        out = ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            intermediate_times_two,
            top_k,
            num_tokens,
        )
        out = activation_fn(out)
        out = ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
    else:
        out = ggml_moe_a8_vec(
            x,
            w1,
            topk_ids,
            top_k,
            qweight_type,
            intermediate_times_two,
            num_tokens,
        )
        out = activation_fn(out)
        out = ggml_moe_a8_vec(
            out,
            w2,
            topk_ids,
            1,
            qweight_type2,
            w2.shape[1],
            num_tokens * top_k,
        )
    out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(topk_weights.view(num_tokens, top_k, 1))
    moe_sum(out, out_hidden_states)
    return out_hidden_states


def fused_mul_mat_gguf(x: torch.Tensor, qweight: torch.Tensor, qweight_type: int) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16
    if qweight_type in UNQUANTIZED_TYPES:
        return x @ qweight.T
    # enable MMVQ in contiguous batching with batch_size=1
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        y = ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants)
    elif qweight_type in MMQ_QUANT_TYPES:
        y = ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel, fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
        weight = ggml_dequantize(qweight, qweight_type, *shape, x.dtype)
        y = x @ weight.T
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


def fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    use_residual_q8: bool = False,
    use_direct_bf16: bool = False,
    use_cpu_q8k_compat: bool = False,
    direct_prefill_a8_min_tokens: int = 0,
    direct_prefill_grouped_bf16_min_tokens: int = 0,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    direct_prefill_a8_min_tokens = _validate_direct_prefill_a8_min_tokens(
        direct_prefill_a8_min_tokens,
        source="direct_prefill_a8_min_tokens",
    )
    direct_prefill_grouped_bf16_min_tokens = _validate_direct_prefill_grouped_bf16_min_tokens(
        direct_prefill_grouped_bf16_min_tokens,
        source="direct_prefill_grouped_bf16_min_tokens",
    )
    if use_direct_bf16 and use_residual_q8:
        raise ValueError("GGUF direct BF16 and residual Q8 execution modes are mutually exclusive")
    if use_cpu_q8k_compat and not use_direct_bf16:
        raise ValueError("CPU-compatible Q8_K MoE requires the direct packed execution library")
    if output_dtype is not None and not use_cpu_q8k_compat:
        raise ValueError("Explicit MoE output dtype is supported only by the CPU-compatible Q8_K path")
    if direct_prefill_a8_min_tokens and not use_direct_bf16:
        raise ValueError("Direct prefill A8 canary requires use_direct_bf16=True")
    if direct_prefill_grouped_bf16_min_tokens and not use_direct_bf16:
        raise ValueError("Direct grouped BF16 prefill requires use_direct_bf16=True")
    if direct_prefill_a8_min_tokens and direct_prefill_grouped_bf16_min_tokens:
        raise ValueError("Direct prefill A8 and direct grouped BF16 prefill are mutually exclusive")
    if use_direct_bf16:
        if qweight_type not in _DIRECT_BF16_MOE_TYPES or qweight_type2 not in _DIRECT_BF16_MOE_TYPES:
            raise NotImplementedError(
                "Direct BF16 GGUF MoE supports only Q4_K/Q6_K packed weights; "
                f"got w13={qweight_type}, w2={qweight_type2}"
            )
        if x.dtype != torch.bfloat16:
            raise ValueError(f"Direct BF16 GGUF MoE requires bfloat16 activations, got {x.dtype}")
    if x.shape[0] == 0:
        return torch.empty_like(x)

    def act(x: torch.Tensor):
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        if activation == "silu":
            silu_and_mul(x, out=out)
        elif activation == "gelu":
            gelu_and_mul(x, out=out)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        return out

    out_hidden_states = torch.empty_like(x)
    use_direct_prefill_a8 = bool(
        use_direct_bf16 and direct_prefill_a8_min_tokens and x.shape[0] >= direct_prefill_a8_min_tokens
    )
    use_direct_prefill_grouped_bf16 = bool(
        use_direct_bf16
        and direct_prefill_grouped_bf16_min_tokens
        and x.shape[0] >= direct_prefill_grouped_bf16_min_tokens
        and x.shape[0] > 1
    )
    if use_direct_prefill_grouped_bf16:
        _validate_direct_prefill_grouped_bf16_inputs(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=qweight_type,
            qweight_type2=qweight_type2,
        )
        out_hidden_states = _run_grouped_bf16_moe(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=qweight_type,
            qweight_type2=qweight_type2,
            activation_fn=act,
        )
    elif use_direct_prefill_a8:
        _validate_direct_prefill_a8_inputs(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=qweight_type,
            qweight_type2=qweight_type2,
        )
        out_hidden_states = _run_regular_a8_moe(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=qweight_type,
            qweight_type2=qweight_type2,
            activation_fn=act,
            expert_grouped=x.shape[0] >= 65,
        )
    elif use_cpu_q8k_compat:
        if activation != "silu":
            raise NotImplementedError("CPU-compatible Q8_K MoE currently supports only SiLU")
        num_tokens, _ = x.shape
        _, intermediate_times_two, _ = w1.shape
        top_k = topk_ids.shape[1]
        direct_topk_ids = topk_ids.to(dtype=torch.int32).contiguous()
        out = torch.ops.sgl_kernel.ggml_moe_q8k_vec(
            x,
            w1,
            direct_topk_ids,
            top_k,
            qweight_type,
            intermediate_times_two,
            num_tokens,
        )
        gate, up = out.chunk(2, dim=-1)
        out = F.silu(gate) * up
        out = torch.ops.sgl_kernel.ggml_moe_q8k_vec(
            out.contiguous(),
            w2,
            direct_topk_ids,
            1,
            qweight_type2,
            w2.shape[1],
            num_tokens * top_k,
        )
        target_dtype = x.dtype if output_dtype is None else output_dtype
        out_hidden_states = (
            out.reshape(num_tokens, top_k, w2.shape[1])
            .mul_(topk_weights.reshape(num_tokens, top_k, 1))
            .sum(dim=1)
            .to(dtype=target_dtype)
        )
    elif use_direct_bf16:
        num_tokens, _ = x.shape
        _, intermediate_times_two, _ = w1.shape
        top_k = topk_ids.shape[1]
        direct_topk_ids = topk_ids.contiguous()
        out = torch.ops.sgl_kernel.ggml_moe_bf16_vec(
            x,
            w1,
            direct_topk_ids,
            None,
            top_k,
            qweight_type,
            intermediate_times_two,
            num_tokens,
        )
        out = act(out)
        direct_topk_weights = topk_weights.contiguous()
        out = torch.ops.sgl_kernel.ggml_moe_bf16_vec(
            out,
            w2,
            direct_topk_ids,
            direct_topk_weights,
            1,
            qweight_type2,
            w2.shape[1],
            num_tokens * top_k,
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1])
        moe_sum(out, out_hidden_states)
    elif use_residual_q8:
        residual_types = {int(WeightType.Q4_K), int(WeightType.Q6_K)}
        if qweight_type not in residual_types or qweight_type2 not in residual_types:
            raise NotImplementedError(
                "Residual Q8 GGUF MoE supports only Q4_K/Q6_K packed weights; "
                f"got w13={qweight_type}, w2={qweight_type2}"
            )
        num_tokens, _ = x.shape
        _, intermediate_times_two, _ = w1.shape
        top_k = topk_ids.shape[1]
        out = torch.ops.sgl_kernel.ggml_moe_a8_vec_residual(
            x,
            w1,
            topk_ids,
            top_k,
            qweight_type,
            intermediate_times_two,
            num_tokens,
        )
        out = act(out)
        out = torch.ops.sgl_kernel.ggml_moe_a8_vec_residual(
            out,
            w2,
            topk_ids,
            1,
            qweight_type2,
            w2.shape[1],
            num_tokens * top_k,
        )
        out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(topk_weights.view(num_tokens, top_k, 1))
        moe_sum(out, out_hidden_states)
    # unless we decent expert reuse we are better off running moe_vec kernel
    elif qweight_type2 in MMQ_QUANT_TYPES and qweight_type in MMQ_QUANT_TYPES and x.shape[0] > 64:
        out_hidden_states = _run_regular_a8_moe(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=qweight_type,
            qweight_type2=qweight_type2,
            activation_fn=act,
            expert_grouped=True,
        )
    elif qweight_type2 in MMVQ_QUANT_TYPES and qweight_type in MMVQ_QUANT_TYPES:
        out_hidden_states = _run_regular_a8_moe(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=qweight_type,
            qweight_type2=qweight_type2,
            activation_fn=act,
            expert_grouped=False,
        )
    else:
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                expert_up = w1[ii]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[ii]
                current_state = fused_mul_mat_gguf(out, expert_down, qweight_type2).mul_(ww)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ggml_dequantize(quant, qweight_type, hidden_size, x_flat.shape[0], dtype)
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        (
            self.use_direct_bf16,
            _,
            self.use_dequant_bf16_reference,
        ) = _get_gguf_execution_modes(quant_config)
        self.dequant_bf16_reference_ops = (
            _get_dequant_bf16_reference_ops(quant_config) if self.use_dequant_bf16_reference else None
        )

    def _apply_weight(
        self,
        x: torch.Tensor,
        qweight: torch.Tensor,
        qweight_type: int,
    ) -> torch.Tensor:
        if self.use_dequant_bf16_reference:
            return _apply_dequant_bf16_reference_linear(
                x,
                qweight,
                qweight_type,
                self.dequant_bf16_reference_ops,
            )
        if self.use_direct_bf16:
            if x.dtype != torch.bfloat16:
                raise ValueError(f"Direct BF16 GGUF linear requires bfloat16 activations, got {x.dtype}")
            if qweight_type not in _DIRECT_BF16_LINEAR_TYPES:
                raise NotImplementedError(
                    "Direct BF16 GGUF linear supports only Q8_0/Q4_K/Q6_K packed weights; " f"got qtype={qweight_type}"
                )
            flat_x = x.reshape(-1, x.shape[-1]).contiguous()
            out = torch.ops.sgl_kernel.ggml_mul_mat_vec_bf16(
                qweight,
                flat_x,
                qweight_type,
                qweight.shape[0],
            )
            return out.reshape(*x.shape[:-1], qweight.shape[0])
        return fused_mul_mat_gguf(x, qweight, qweight_type)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            qweight_type = WeightType(qweight_type)
            raise ValueError(f"Unsupported GGUF quantization type {qweight_type} in layer {layer}.")
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(f"Data container has mixed dtypes: {dtype}")
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros((concat_side, padded_side), dtype=dtype, device=qweight.device)
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            for idx in shard_id:
                id_in_container = shard_id_map[idx]
                start = sum(x.size(0) for x in data_container[:id_in_container])
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shard_id = layer.qweight.shard_id

        if shard_id:
            # dequantize shard weights respectively
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            qweight = layer.qweight
            result = []
            for idx in shard_id:
                start, end, offset = layer.qweight.shard_offset_map[idx]
                qweight_type = layer.qweight_type.shard_weight_type[idx]
                result.append(self._apply_weight(x, qweight[start:end, :offset].contiguous(), qweight_type))
            out = torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = self._apply_weight(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self.fused_experts = None
        (
            self.use_direct_bf16,
            self.use_residual_q8,
            self.use_dequant_bf16_reference,
        ) = _get_gguf_execution_modes(quant_config)
        self.use_cpu_q8k_compat = bool(getattr(quant_config, "use_cpu_q8k_compat", False))
        if self.use_cpu_q8k_compat and not self.use_direct_bf16:
            raise ValueError("CPU-compatible Q8_K MoE requires direct packed execution")
        configured_prefill_a8_min_tokens = getattr(
            quant_config,
            "direct_prefill_a8_min_tokens",
            None,
        )
        if configured_prefill_a8_min_tokens is None:
            configured_prefill_a8_min_tokens = get_direct_prefill_a8_min_tokens()
        configured_prefill_a8_min_tokens = _validate_direct_prefill_a8_min_tokens(
            configured_prefill_a8_min_tokens,
            source="quant_config.direct_prefill_a8_min_tokens",
        )
        configured_prefill_grouped_bf16_min_tokens = getattr(
            quant_config,
            "direct_prefill_grouped_bf16_min_tokens",
            None,
        )
        if configured_prefill_grouped_bf16_min_tokens is None:
            configured_prefill_grouped_bf16_min_tokens = get_direct_prefill_grouped_bf16_min_tokens()
        configured_prefill_grouped_bf16_min_tokens = _validate_direct_prefill_grouped_bf16_min_tokens(
            configured_prefill_grouped_bf16_min_tokens,
            source="quant_config.direct_prefill_grouped_bf16_min_tokens",
        )
        if configured_prefill_a8_min_tokens and configured_prefill_grouped_bf16_min_tokens:
            raise ValueError("Direct prefill A8 and direct grouped BF16 prefill are mutually exclusive")
        self.direct_prefill_a8_min_tokens = configured_prefill_a8_min_tokens if self.use_direct_bf16 else 0
        self.direct_prefill_grouped_bf16_min_tokens = (
            configured_prefill_grouped_bf16_min_tokens if self.use_direct_bf16 else 0
        )
        self.dequant_bf16_reference_ops = (
            _get_dequant_bf16_reference_ops(quant_config) if self.use_dequant_bf16_reference else None
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig):
        self.moe_runner_config = moe_runner_config

    def _apply_impl(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
        *,
        output_dtype: Optional[torch.dtype] = None,
    ) -> CombineInput:
        assert self.fused_experts is None

        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        assert self.moe_runner_config.activation == "silu", "Only SiLU activation is supported."

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        if self.use_dequant_bf16_reference:
            if output_dtype is not None:
                raise ValueError("Dequant BF16 reference MoE does not expose FP32 partial outputs")
            output = dequant_bf16_reference_moe(
                hidden_states=x,
                w13_qweight=layer.w13_qweight,
                w2_qweight=layer.w2_qweight,
                w13_qweight_type=layer.w13_qweight_type.weight_type,
                w2_qweight_type=layer.w2_qweight_type.weight_type,
                topk_output=topk_output,
                moe_runner_config=moe_runner_config,
                reference_ops=self.dequant_bf16_reference_ops,
            )
        else:
            topk_weights, topk_ids, _ = topk_output
            output = fused_moe_gguf(
                x=x,
                w1=layer.w13_qweight,
                w2=layer.w2_qweight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                qweight_type=layer.w13_qweight_type.weight_type,
                qweight_type2=layer.w2_qweight_type.weight_type,
                activation=moe_runner_config.activation,
                use_residual_q8=self.use_residual_q8,
                use_direct_bf16=self.use_direct_bf16,
                use_cpu_q8k_compat=self.use_cpu_q8k_compat,
                direct_prefill_a8_min_tokens=self.direct_prefill_a8_min_tokens,
                direct_prefill_grouped_bf16_min_tokens=self.direct_prefill_grouped_bf16_min_tokens,
                output_dtype=output_dtype,
            )
        return StandardCombineInput(hidden_states=output)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        return self._apply_impl(layer, dispatch_output)

    def apply_partial_fp32(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if not self.use_cpu_q8k_compat:
            raise RuntimeError("FP32 MoE partials require the CPU-compatible Q8_K packed adapter")
        return self._apply_impl(layer, dispatch_output, output_dtype=torch.float32)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]

        return apply_gguf_embedding(x, qweight, qweight_type, hidden_size, dtype=self.params_dtype)


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]
