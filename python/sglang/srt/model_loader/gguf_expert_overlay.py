"""Strict GGUF routed-expert overlay loading for selected Qwen MoE models.

This module deliberately keeps the regular Hugging Face checkpoint as the
source of all non-expert weights. Routed FusedMoE parameters are always packed
GGUF tensors; the explicit shared-expert arm also packs shared MLP projections.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch
from torch.nn.parameter import UninitializedParameter

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.gguf import (
    CPU_Q8K_COMPAT_ENV,
    CPU_Q8K_COMPAT_POLICY,
    DIRECT_PREFILL_A8_ENV,
    DIRECT_PREFILL_A8_POLICY,
    DIRECT_PREFILL_GROUPED_BF16_ENV,
    DIRECT_PREFILL_GROUPED_BF16_POLICY,
    GGUFConfig,
    GGUFLinearMethod,
    GGUFMoEMethod,
    get_cpu_q8k_compat_enabled,
    get_direct_prefill_a8_min_tokens,
    get_direct_prefill_grouped_bf16_min_tokens,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.server_args import get_global_server_args

logger = logging.getLogger(__name__)

F32 = 0
Q8_0 = 8
Q4_K = 12
Q6_K = 14
_SUPPORTED_QTYPES = {Q4_K, Q6_K}
_SUPPORTED_SHARED_QTYPES = {Q8_0, Q6_K}
_GGUF_QUANT_SIZES = {
    Q8_0: (32, 34),
    Q4_K: (256, 144),
    Q6_K: (256, 210),
}
_QTYPE_NAMES = {
    F32: "F32",
    Q8_0: "Q8_0",
    Q4_K: "Q4_K",
    Q6_K: "Q6_K",
}
_SHARED_LINEAR_MODULE = re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.(gate_up_proj|down_proj)$")
_RESIDUAL_Q8_OPS = (
    "ggml_moe_a8_vec_residual",
    "ggml_mul_mat_vec_a8_residual",
)
_RESIDUAL_Q8_LOAD_LOCK = threading.Lock()
_LOADED_RESIDUAL_Q8_LIBRARY_PATH: Optional[str] = None
_LOADED_RESIDUAL_Q8_LIBRARY_SHA256: Optional[str] = None
_DIRECT_BF16_ROUTED_OPS = ("ggml_moe_bf16_vec",)
_CPU_Q8K_COMPAT_ROUTED_OPS = ("ggml_moe_q8k_vec",)
_DIRECT_BF16_SHARED_OPS = ("ggml_mul_mat_vec_bf16",)
_DIRECT_BF16_ALL_OPS = _DIRECT_BF16_ROUTED_OPS + _DIRECT_BF16_SHARED_OPS
_DIRECT_PREFILL_GROUPED_BF16_OPS = ("ggml_moe_bf16_grouped",)
_DIRECT_BF16_STATUS_OPS = (
    _DIRECT_BF16_ALL_OPS
    + _DIRECT_PREFILL_GROUPED_BF16_OPS
    + _CPU_Q8K_COMPAT_ROUTED_OPS
)
_DIRECT_BF16_LOAD_LOCK = threading.Lock()
_LOADED_DIRECT_BF16_LIBRARY_PATH: Optional[str] = None
_DEQUANT_BF16_REFERENCE_ROUTED_OPS = (
    "dequantize_q4_k_to_buffer_bf16",
    "dequantize_q6_k_to_buffer_bf16",
)
_DEQUANT_BF16_REFERENCE_SHARED_OPS = ("dequantize_q8_0_to_buffer_bf16",)
_DEQUANT_BF16_REFERENCE_ALL_OPS = _DEQUANT_BF16_REFERENCE_ROUTED_OPS + _DEQUANT_BF16_REFERENCE_SHARED_OPS
_DEQUANT_BF16_REFERENCE_LOAD_LOCK = threading.Lock()
_LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH: Optional[str] = None
_LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_SHA256: Optional[str] = None
_LOADED_DEQUANT_BF16_REFERENCE_OPS: Optional[Any] = None
_LOADED_DIRECT_BF16_LIBRARY_SHA256: Optional[str] = None

GPU_EXPERT_CACHE_BUDGET_ENV = "GPU_EXPERT_CACHE_BUDGET_BYTES"


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _missing_residual_q8_ops() -> list[str]:
    namespace = torch.ops.sgl_kernel
    return [name for name in _RESIDUAL_Q8_OPS if not hasattr(namespace, name)]


def _load_residual_q8_library(path: str) -> str:
    global _LOADED_RESIDUAL_Q8_LIBRARY_PATH
    global _LOADED_RESIDUAL_Q8_LIBRARY_SHA256

    digest = _sha256_file(path)
    with _RESIDUAL_Q8_LOAD_LOCK:
        if _LOADED_RESIDUAL_Q8_LIBRARY_PATH is not None:
            if path != _LOADED_RESIDUAL_Q8_LIBRARY_PATH:
                raise RuntimeError(
                    "A different residual Q8 library is already loaded in this "
                    f"process: loaded={_LOADED_RESIDUAL_Q8_LIBRARY_PATH!r}, "
                    f"requested={path!r}"
                )
            if digest != _LOADED_RESIDUAL_Q8_LIBRARY_SHA256:
                raise RuntimeError(
                    "The loaded residual Q8 library changed on disk: "
                    f"path={path!r}, loaded_sha256="
                    f"{_LOADED_RESIDUAL_Q8_LIBRARY_SHA256}, current_sha256={digest}"
                )
            missing = _missing_residual_q8_ops()
            if missing:
                raise RuntimeError(f"Loaded residual Q8 library lost required ops: {missing}")
            return digest

        try:
            torch.ops.load_library(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load residual Q8 library {path!r}: {exc}") from exc
        missing = _missing_residual_q8_ops()
        if missing:
            raise RuntimeError(f"Residual Q8 library {path!r} did not register required ops: {missing}")
        _LOADED_RESIDUAL_Q8_LIBRARY_PATH = path
        _LOADED_RESIDUAL_Q8_LIBRARY_SHA256 = digest
        return digest


def _residual_q8_audit(spec: "GGUFExpertOverlaySpec") -> dict[str, Any]:
    _validate_execution_library_exclusivity(spec)
    path = spec.residual_q8_library
    if path is None:
        return {"use_residual": False, "path": None, "sha256": None}
    digest = _load_residual_q8_library(path)
    return {"use_residual": True, "path": path, "sha256": digest}


def _direct_bf16_required_ops(include_shared_expert: bool) -> tuple[str, ...]:
    required = list(_DIRECT_BF16_ROUTED_OPS)
    if get_cpu_q8k_compat_enabled():
        required.extend(_CPU_Q8K_COMPAT_ROUTED_OPS)
    if include_shared_expert:
        required.extend(_DIRECT_BF16_SHARED_OPS)
    if get_direct_prefill_grouped_bf16_min_tokens() > 0:
        required.extend(_DIRECT_PREFILL_GROUPED_BF16_OPS)
    return tuple(required)


def _direct_bf16_op_status() -> dict[str, bool]:
    namespace = torch.ops.sgl_kernel
    return {name: hasattr(namespace, name) for name in _DIRECT_BF16_STATUS_OPS}


def _direct_prefill_a8_audit(spec: "GGUFExpertOverlaySpec") -> dict[str, Any]:
    min_tokens = get_direct_prefill_a8_min_tokens()
    direct_candidate = spec.direct_bf16_library is not None
    return {
        "environment": DIRECT_PREFILL_A8_ENV,
        "environment_value": os.environ.get(DIRECT_PREFILL_A8_ENV),
        "enabled": min_tokens > 0,
        "min_tokens": min_tokens,
        "policy": DIRECT_PREFILL_A8_POLICY,
        "effective": bool(direct_candidate and min_tokens > 0),
        "direct_candidate": direct_candidate,
        "reference_effective": False,
        "shared_linear_effective": False,
        "residual_effective": False,
    }


def _direct_prefill_grouped_bf16_audit(
    spec: "GGUFExpertOverlaySpec",
) -> dict[str, Any]:
    min_tokens = get_direct_prefill_grouped_bf16_min_tokens()
    direct_candidate = spec.direct_bf16_library is not None
    enabled = min_tokens > 0
    required_ops = list(_DIRECT_PREFILL_GROUPED_BF16_OPS) if enabled else []
    status = _direct_bf16_op_status() if direct_candidate and enabled else {}
    registered_ops = {name: bool(status.get(name, False)) for name in required_ops}
    missing = [name for name, registered in registered_ops.items() if not registered]
    if missing:
        raise RuntimeError(
            "Direct grouped-BF16 prefill audit found missing required ops: "
            f"{missing}"
        )
    return {
        "environment": DIRECT_PREFILL_GROUPED_BF16_ENV,
        "environment_value": os.environ.get(DIRECT_PREFILL_GROUPED_BF16_ENV),
        "enabled": enabled,
        "min_tokens": min_tokens,
        "policy": DIRECT_PREFILL_GROUPED_BF16_POLICY,
        "effective": bool(direct_candidate and enabled),
        "direct_candidate": direct_candidate,
        "reference_effective": False,
        "shared_linear_effective": False,
        "residual_effective": False,
        "required_ops": required_ops,
        "registered_ops": registered_ops,
    }


def _load_direct_bf16_library(path: str, *, include_shared_expert: bool) -> str:
    global _LOADED_DIRECT_BF16_LIBRARY_PATH
    global _LOADED_DIRECT_BF16_LIBRARY_SHA256

    digest = _sha256_file(path)
    required_ops = _direct_bf16_required_ops(include_shared_expert)
    with _DIRECT_BF16_LOAD_LOCK:
        if _LOADED_DIRECT_BF16_LIBRARY_PATH is not None:
            if path != _LOADED_DIRECT_BF16_LIBRARY_PATH:
                raise RuntimeError(
                    "A different direct BF16 library is already loaded in this "
                    f"process: loaded={_LOADED_DIRECT_BF16_LIBRARY_PATH!r}, "
                    f"requested={path!r}"
                )
            if digest != _LOADED_DIRECT_BF16_LIBRARY_SHA256:
                raise RuntimeError(
                    "The loaded direct BF16 library changed on disk: "
                    f"path={path!r}, loaded_sha256="
                    f"{_LOADED_DIRECT_BF16_LIBRARY_SHA256}, current_sha256={digest}"
                )
            status = _direct_bf16_op_status()
            missing = [name for name in required_ops if not status.get(name, False)]
            if missing:
                raise RuntimeError(f"Loaded direct BF16 library lost required ops: {missing}")
            return digest

        try:
            torch.ops.load_library(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load direct BF16 library {path!r}: {exc}") from exc
        _LOADED_DIRECT_BF16_LIBRARY_PATH = path
        _LOADED_DIRECT_BF16_LIBRARY_SHA256 = digest
        status = _direct_bf16_op_status()
        missing = [name for name in required_ops if not status.get(name, False)]
        if missing:
            raise RuntimeError(f"Direct BF16 library {path!r} did not register required ops: {missing}")
        return digest


def _direct_bf16_audit(spec: "GGUFExpertOverlaySpec") -> dict[str, Any]:
    _validate_execution_library_exclusivity(spec)
    path = spec.direct_bf16_library
    cpu_q8k_enabled = get_cpu_q8k_compat_enabled()
    cpu_q8k_compat = {
        "environment": CPU_Q8K_COMPAT_ENV,
        "environment_value": os.environ.get(CPU_Q8K_COMPAT_ENV),
        "enabled": cpu_q8k_enabled,
        "effective": bool(path is not None and cpu_q8k_enabled),
        "policy": CPU_Q8K_COMPAT_POLICY,
        "required_ops": list(_CPU_Q8K_COMPAT_ROUTED_OPS) if cpu_q8k_enabled else [],
    }
    prefill_a8 = _direct_prefill_a8_audit(spec)
    if path is None:
        prefill_grouped_bf16 = _direct_prefill_grouped_bf16_audit(spec)
        return {
            "use_direct": False,
            "path": None,
            "sha256": None,
            "required_ops": [],
            "registered_ops": {},
            "prefill_a8": prefill_a8,
            "prefill_grouped_bf16": prefill_grouped_bf16,
            "cpu_q8k_compat": cpu_q8k_compat,
        }
    digest = _load_direct_bf16_library(
        path,
        include_shared_expert=spec.include_shared_expert,
    )
    prefill_grouped_bf16 = _direct_prefill_grouped_bf16_audit(spec)
    required_ops = _direct_bf16_required_ops(spec.include_shared_expert)
    status = _direct_bf16_op_status()
    missing = [name for name in required_ops if not status.get(name, False)]
    if missing:
        raise RuntimeError(f"Direct BF16 audit found missing required ops: {missing}")
    return {
        "use_direct": True,
        "path": path,
        "sha256": digest,
        "required_ops": list(required_ops),
        "registered_ops": status,
        "prefill_a8": prefill_a8,
        "prefill_grouped_bf16": prefill_grouped_bf16,
        "cpu_q8k_compat": cpu_q8k_compat,
    }


def _validate_execution_library_exclusivity(
    spec: "GGUFExpertOverlaySpec",
) -> None:
    enabled = [
        name
        for name, path in (
            ("residual_q8_library", spec.residual_q8_library),
            ("direct_bf16_library", spec.direct_bf16_library),
            (
                "dequant_bf16_reference_library",
                spec.dequant_bf16_reference_library,
            ),
        )
        if path is not None
    ]
    if len(enabled) > 1:
        raise ValueError("GGUF execution libraries are mutually exclusive: " f"{enabled}")


def _dequant_bf16_reference_required_ops(
    include_shared_expert: bool,
) -> tuple[str, ...]:
    if include_shared_expert:
        return _DEQUANT_BF16_REFERENCE_ALL_OPS
    return _DEQUANT_BF16_REFERENCE_ROUTED_OPS


def _dequant_bf16_reference_op_status(ops: Any) -> dict[str, bool]:
    return {name: callable(getattr(ops, name, None)) for name in _DEQUANT_BF16_REFERENCE_ALL_OPS}


def _import_ktransformers_ops(path: str) -> Any:
    # torch is intentionally imported before loading this Python extension.
    import importlib.util
    import sys

    existing = sys.modules.get("KTransformersOps")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is None:
            raise RuntimeError(
                "Existing KTransformersOps module has no __file__; refusing "
                f"absolute-path reference load from {path!r}"
            )
        existing_path = str(Path(existing_file).resolve(strict=True))
        if existing_path != path:
            raise RuntimeError(
                "A different KTransformersOps Python extension is already "
                f"loaded: loaded={existing_path!r}, requested={path!r}"
            )
        return existing

    spec = importlib.util.spec_from_file_location("KTransformersOps", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot create KTransformersOps import spec for {path!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["KTransformersOps"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if sys.modules.get("KTransformersOps") is module:
            del sys.modules["KTransformersOps"]
        raise
    return module


def _load_dequant_bf16_reference_library(
    path: str,
    *,
    include_shared_expert: bool,
) -> tuple[Any, str]:
    global _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH
    global _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_SHA256
    global _LOADED_DEQUANT_BF16_REFERENCE_OPS

    digest = _sha256_file(path)
    required_ops = _dequant_bf16_reference_required_ops(include_shared_expert)
    with _DEQUANT_BF16_REFERENCE_LOAD_LOCK:
        if _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH is not None:
            if path != _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH:
                raise RuntimeError(
                    "A different dequant-BF16 reference library is already "
                    f"loaded: loaded="
                    f"{_LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH!r}, "
                    f"requested={path!r}"
                )
            if digest != _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_SHA256:
                raise RuntimeError(
                    "The loaded dequant-BF16 reference library changed on "
                    f"disk: path={path!r}, loaded_sha256="
                    f"{_LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_SHA256}, "
                    f"current_sha256={digest}"
                )
            ops = _LOADED_DEQUANT_BF16_REFERENCE_OPS
            if ops is None:
                raise RuntimeError("Loaded dequant-BF16 reference module disappeared")
        else:
            try:
                ops = _import_ktransformers_ops(path)
            except Exception as exc:
                raise RuntimeError(
                    "Failed to load correctness-only KTransformersOps " f"reference library {path!r}: {exc}"
                ) from exc
            _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH = path
            _LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_SHA256 = digest
            _LOADED_DEQUANT_BF16_REFERENCE_OPS = ops

        status = _dequant_bf16_reference_op_status(ops)
        missing = [name for name in required_ops if not status.get(name, False)]
        if missing:
            raise RuntimeError("Dequant-BF16 reference library did not register required " f"ops: {missing}")
        return ops, digest


def _dequant_bf16_reference_audit(
    spec: "GGUFExpertOverlaySpec",
    *,
    packed_source_bytes: Optional[int] = None,
) -> dict[str, Any]:
    _validate_execution_library_exclusivity(spec)
    path = spec.dequant_bf16_reference_library
    if path is None:
        return {
            "correctness_only_reference": False,
            "use_reference": False,
            "path": None,
            "sha256": None,
            "required_ops": [],
            "registered_ops": {},
            "packed_source_bytes": 0,
            "transient_full_layer_bf16": False,
            "performance_eligible": False,
            "full_model_bf16_cached": False,
            "fallback_allowed": False,
            "fallback_count": 0,
            "direct_prefill_a8_effective": False,
            "direct_prefill_grouped_bf16_effective": False,
        }
    _, digest = _load_dequant_bf16_reference_library(
        path,
        include_shared_expert=spec.include_shared_expert,
    )
    required_ops = _dequant_bf16_reference_required_ops(spec.include_shared_expert)
    ops = _LOADED_DEQUANT_BF16_REFERENCE_OPS
    if ops is None:
        raise RuntimeError("Dequant-BF16 reference ops missing after load")
    return {
        "correctness_only_reference": True,
        "use_reference": True,
        "path": path,
        "sha256": digest,
        "required_ops": list(required_ops),
        "registered_ops": _dequant_bf16_reference_op_status(ops),
        "packed_source_bytes": packed_source_bytes,
        "transient_full_layer_bf16": True,
        "performance_eligible": False,
        "full_model_bf16_cached": False,
        "fallback_allowed": False,
        "fallback_count": 0,
        "direct_prefill_a8_effective": False,
        "direct_prefill_grouped_bf16_effective": False,
    }


@dataclass(frozen=True)
class GGUFExpertOverlaySpec:
    path: str
    audit_path: Optional[str] = None
    include_shared_expert: bool = False
    residual_q8_library: Optional[str] = None
    direct_bf16_library: Optional[str] = None
    dequant_bf16_reference_library: Optional[str] = None

    @classmethod
    def from_extra(cls, value: Any) -> "GGUFExpertOverlaySpec":
        if not isinstance(value, dict):
            raise TypeError("model_loader_extra_config.gguf_expert_overlay must be an object")
        allowed_keys = {
            "path",
            "audit_path",
            "include_shared_expert",
            "residual_q8_library",
            "direct_bf16_library",
            "dequant_bf16_reference_library",
        }
        unexpected_keys = set(value) - allowed_keys
        if unexpected_keys:
            raise ValueError("Unexpected gguf_expert_overlay keys: " f"{sorted(unexpected_keys)}")
        path_value = value.get("path")
        if not isinstance(path_value, str) or not path_value:
            raise ValueError("gguf_expert_overlay.path must be a non-empty string")
        path = Path(path_value).expanduser()
        if not path.is_absolute():
            raise ValueError("gguf_expert_overlay.path must be absolute")
        if not path.is_file():
            raise ValueError(f"GGUF expert overlay file does not exist: {path}")
        if path.suffix.lower() != ".gguf":
            raise ValueError(f"GGUF expert overlay must be a .gguf file: {path}")

        audit_value = value.get("audit_path")
        audit_path = None
        if audit_value is not None:
            if not isinstance(audit_value, str) or not audit_value:
                raise ValueError("gguf_expert_overlay.audit_path must be a non-empty string")
            audit = Path(audit_value).expanduser()
            if not audit.is_absolute():
                raise ValueError("gguf_expert_overlay.audit_path must be absolute")
            audit_path = str(audit)

        include_shared_expert = value.get("include_shared_expert", False)
        if not isinstance(include_shared_expert, bool):
            raise ValueError("gguf_expert_overlay.include_shared_expert must be a boolean")

        residual_value = value.get("residual_q8_library")
        residual_q8_library = None
        if residual_value is not None:
            if not isinstance(residual_value, str) or not residual_value:
                raise ValueError("gguf_expert_overlay.residual_q8_library must be a non-empty string")
            residual_path = Path(residual_value).expanduser()
            if not residual_path.is_absolute():
                raise ValueError("gguf_expert_overlay.residual_q8_library must be absolute")
            if not residual_path.is_file():
                raise ValueError(f"Residual Q8 library does not exist: {residual_path}")
            residual_q8_library = str(residual_path.resolve(strict=True))

        direct_value = value.get("direct_bf16_library")
        direct_bf16_library = None
        if direct_value is not None:
            if not isinstance(direct_value, str) or not direct_value:
                raise ValueError("gguf_expert_overlay.direct_bf16_library must be a non-empty string")
            direct_path = Path(direct_value).expanduser()
            if not direct_path.is_absolute():
                raise ValueError("gguf_expert_overlay.direct_bf16_library must be absolute")
            if not direct_path.is_file():
                raise ValueError(f"Direct BF16 library does not exist: {direct_path}")
            direct_bf16_library = str(direct_path.resolve(strict=True))

        reference_value = value.get("dequant_bf16_reference_library")
        dequant_bf16_reference_library = None
        if reference_value is not None:
            if not isinstance(reference_value, str) or not reference_value:
                raise ValueError("gguf_expert_overlay.dequant_bf16_reference_library " "must be a non-empty string")
            reference_path = Path(reference_value).expanduser()
            if not reference_path.is_absolute():
                raise ValueError("gguf_expert_overlay.dequant_bf16_reference_library " "must be absolute")
            if not reference_path.is_file():
                raise ValueError("Dequant-BF16 reference library does not exist: " f"{reference_path}")
            dequant_bf16_reference_library = str(reference_path.resolve(strict=True))

        result = cls(
            path=str(path.resolve(strict=True)),
            audit_path=audit_path,
            include_shared_expert=include_shared_expert,
            residual_q8_library=residual_q8_library,
            direct_bf16_library=direct_bf16_library,
            dequant_bf16_reference_library=dequant_bf16_reference_library,
        )
        _validate_execution_library_exclusivity(result)
        return result


class GGUFExpertOverlayConfig(GGUFConfig):
    """Quantize routed MoE and, when requested, exact shared MLP prefixes."""

    def __init__(self, spec: GGUFExpertOverlaySpec):
        _validate_execution_library_exclusivity(spec)
        super().__init__(modules_to_not_convert=[])
        self.spec = spec
        self.direct_prefill_a8_min_tokens = get_direct_prefill_a8_min_tokens()
        self.direct_prefill_grouped_bf16_min_tokens = (
            get_direct_prefill_grouped_bf16_min_tokens()
        )
        if (
            self.direct_prefill_a8_min_tokens > 0
            and self.direct_prefill_grouped_bf16_min_tokens > 0
        ):
            raise ValueError(
                "Direct prefill A8 and direct grouped BF16 prefill are mutually exclusive"
            )
        self.residual_q8_library_sha256 = (
            _load_residual_q8_library(spec.residual_q8_library) if spec.residual_q8_library is not None else None
        )
        self.use_residual_q8 = spec.residual_q8_library is not None
        self.direct_bf16_library_sha256 = (
            _load_direct_bf16_library(
                spec.direct_bf16_library,
                include_shared_expert=spec.include_shared_expert,
            )
            if spec.direct_bf16_library is not None
            else None
        )
        self.use_direct_bf16 = spec.direct_bf16_library is not None
        self.use_cpu_q8k_compat = bool(self.use_direct_bf16 and get_cpu_q8k_compat_enabled())
        self.direct_prefill_a8_effective = bool(
            self.use_direct_bf16 and self.direct_prefill_a8_min_tokens > 0
        )
        self.direct_prefill_grouped_bf16_effective = bool(
            self.use_direct_bf16
            and self.direct_prefill_grouped_bf16_min_tokens > 0
        )
        self.direct_bf16_ops = (
            list(_direct_bf16_required_ops(spec.include_shared_expert)) if self.use_direct_bf16 else []
        )
        reference_loaded = (
            _load_dequant_bf16_reference_library(
                spec.dequant_bf16_reference_library,
                include_shared_expert=spec.include_shared_expert,
            )
            if spec.dequant_bf16_reference_library is not None
            else None
        )
        self.use_dequant_bf16_reference = reference_loaded is not None
        self.dequant_bf16_reference_ops = reference_loaded[0] if reference_loaded is not None else None
        self.dequant_bf16_reference_library_sha256 = reference_loaded[1] if reference_loaded is not None else None
        self.dequant_bf16_reference_required_ops = (
            list(_dequant_bf16_reference_required_ops(spec.include_shared_expert))
            if reference_loaded is not None
            else []
        )
        self.correctness_only_reference = self.use_dequant_bf16_reference
        self.performance_eligible = not self.use_dequant_bf16_reference

    def __repr__(self) -> str:
        return (
            f"GGUFExpertOverlayConfig(path={self.spec.path!r}, "
            f"include_shared_expert={self.spec.include_shared_expert!r}, "
            f"use_residual_q8={self.use_residual_q8!r}, "
            f"use_direct_bf16={self.use_direct_bf16!r}, "
            f"use_cpu_q8k_compat={self.use_cpu_q8k_compat!r}, "
            f"direct_prefill_a8_min_tokens={self.direct_prefill_a8_min_tokens!r}, "
            "direct_prefill_grouped_bf16_min_tokens="
            f"{self.direct_prefill_grouped_bf16_min_tokens!r}, "
            f"use_dequant_bf16_reference={self.use_dequant_bf16_reference!r})"
        )

    def get_name(self) -> str:
        return "gguf_expert_overlay"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GGUFExpertOverlayConfig":
        return cls(GGUFExpertOverlaySpec.from_extra(config))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional[torch.nn.Module]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            return GGUFMoEMethod(self)
        if (
            isinstance(layer, LinearBase)
            and self.spec.include_shared_expert
            and _SHARED_LINEAR_MODULE.fullmatch(prefix)
        ):
            return GGUFLinearMethod(self)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


@dataclass(frozen=True)
class _SupportedModelSpec:
    model_type: str
    gguf_architecture: str
    hf_filter_mode: str
    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    shared_intermediate_size: int


_SUPPORTED_MODELS = {
    "qwen3_moe": _SupportedModelSpec(
        model_type="qwen3_moe",
        gguf_architecture="qwen3moe",
        hf_filter_mode="split",
        num_layers=48,
        num_experts=128,
        hidden_size=2048,
        intermediate_size=768,
        shared_intermediate_size=0,
    ),
    "qwen3_5_moe": _SupportedModelSpec(
        model_type="qwen3_5_moe",
        gguf_architecture="qwen35moe",
        hf_filter_mode="fused",
        num_layers=40,
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        shared_intermediate_size=512,
    ),
}


def get_gguf_expert_overlay_spec(load_config) -> Optional[GGUFExpertOverlaySpec]:
    extra_config = load_config.model_loader_extra_config or {}
    if "gguf_expert_overlay" not in extra_config:
        return None
    return GGUFExpertOverlaySpec.from_extra(extra_config["gguf_expert_overlay"])


def _resolve_supported_model(model_config) -> _SupportedModelSpec:
    hf_config = model_config.hf_config
    model_type = getattr(hf_config, "model_type", None)
    if model_type not in _SUPPORTED_MODELS:
        raise ValueError("GGUF expert overlay supports only qwen3_moe and qwen3_5_moe; " f"got {model_type!r}")
    expected = _SUPPORTED_MODELS[model_type]
    shape_config = getattr(hf_config, "text_config", None) if model_type == "qwen3_5_moe" else hf_config
    if shape_config is None:
        raise ValueError(f"Missing text_config for {model_type}")
    actual = (
        int(shape_config.num_hidden_layers),
        int(shape_config.num_experts),
        int(shape_config.hidden_size),
        int(shape_config.moe_intermediate_size),
    )
    wanted = (
        expected.num_layers,
        expected.num_experts,
        expected.hidden_size,
        expected.intermediate_size,
    )
    if actual != wanted:
        raise ValueError(
            f"Unsupported {model_type} shape for GGUF expert overlay: " f"actual={actual}, expected={wanted}"
        )
    return expected


@dataclass(frozen=True)
class _LayerPlan:
    layer_id: int
    gate: Any
    up: Any
    down: Any
    w13_qtype: int
    w2_qtype: int
    w13_shape: tuple[int, int, int]
    w2_shape: tuple[int, int, int]
    gate_bytes: int
    up_bytes: int
    down_bytes: int


@dataclass(frozen=True)
class _SharedLayerPlan:
    layer_id: int
    gate: Any
    up: Any
    down: Any
    router: Any
    qtype: int
    w13_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    gate_bytes: int
    up_bytes: int
    down_bytes: int
    router_bytes: int


def _packed_width(logical_width: int, qtype: int) -> int:
    if qtype not in _GGUF_QUANT_SIZES:
        raise ValueError(f"Unsupported routed expert qtype: {qtype}")
    block_size, type_size = _GGUF_QUANT_SIZES[qtype]
    if logical_width % block_size != 0:
        raise ValueError(f"Logical width {logical_width} is not divisible by {block_size}")
    return logical_width // block_size * type_size


def _validate_tensor(
    tensor: Any,
    *,
    expected_logical_shape: tuple[int, ...],
    expected_data_shape: tuple[int, ...],
) -> int:
    logical_shape = tuple(int(x) for x in tensor.shape)
    if logical_shape != expected_logical_shape:
        raise ValueError(
            f"GGUF logical shape mismatch for {tensor.name}: "
            f"actual={logical_shape}, expected={expected_logical_shape}"
        )
    data_shape = tuple(int(x) for x in tensor.data.shape)
    if data_shape != expected_data_shape:
        raise ValueError(
            f"GGUF packed shape mismatch for {tensor.name}: " f"actual={data_shape}, expected={expected_data_shape}"
        )
    if str(tensor.data.dtype) != "uint8":
        raise ValueError(f"GGUF packed tensor {tensor.name} must be uint8, " f"got {tensor.data.dtype}")
    flags = getattr(tensor.data, "flags", None)
    if flags is not None and not bool(flags.c_contiguous):
        raise ValueError(f"GGUF routed tensor is not contiguous: {tensor.name}")
    expected_bytes = math.prod(expected_data_shape)
    actual_bytes = int(tensor.data.nbytes)
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"GGUF byte size mismatch for {tensor.name}: " f"actual={actual_bytes}, expected={expected_bytes}"
        )
    return actual_bytes


def _build_layer_plans(tensors: Iterable[Any], model_spec: _SupportedModelSpec) -> list[_LayerPlan]:
    routed_tensors = {tensor.name: tensor for tensor in tensors if "_exps" in tensor.name}
    expected_names = {
        f"blk.{layer_id}.ffn_{kind}_exps.weight"
        for layer_id in range(model_spec.num_layers)
        for kind in ("gate", "up", "down")
    }
    actual_names = set(routed_tensors)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)[:8]
        unexpected = sorted(actual_names - expected_names)[:8]
        raise ValueError("GGUF routed expert tensor set mismatch: " f"missing={missing}, unexpected={unexpected}")

    plans: list[_LayerPlan] = []
    e = model_spec.num_experts
    h = model_spec.hidden_size
    i = model_spec.intermediate_size
    for layer_id in range(model_spec.num_layers):
        gate = routed_tensors[f"blk.{layer_id}.ffn_gate_exps.weight"]
        up = routed_tensors[f"blk.{layer_id}.ffn_up_exps.weight"]
        down = routed_tensors[f"blk.{layer_id}.ffn_down_exps.weight"]
        gate_qtype = int(gate.tensor_type)
        up_qtype = int(up.tensor_type)
        down_qtype = int(down.tensor_type)
        if gate_qtype != up_qtype:
            raise ValueError(f"Layer {layer_id} gate/up qtype mismatch: " f"gate={gate_qtype}, up={up_qtype}")
        if gate_qtype not in _SUPPORTED_QTYPES or down_qtype not in _SUPPORTED_QTYPES:
            raise ValueError(
                f"Layer {layer_id} supports only Q4_K/Q6_K routed weights: " f"w13={gate_qtype}, w2={down_qtype}"
            )

        packed_h = _packed_width(h, gate_qtype)
        packed_i = _packed_width(i, down_qtype)
        gate_bytes = _validate_tensor(
            gate,
            expected_logical_shape=(h, i, e),
            expected_data_shape=(e, i, packed_h),
        )
        up_bytes = _validate_tensor(
            up,
            expected_logical_shape=(h, i, e),
            expected_data_shape=(e, i, packed_h),
        )
        down_bytes = _validate_tensor(
            down,
            expected_logical_shape=(i, h, e),
            expected_data_shape=(e, h, packed_i),
        )
        plans.append(
            _LayerPlan(
                layer_id=layer_id,
                gate=gate,
                up=up,
                down=down,
                w13_qtype=gate_qtype,
                w2_qtype=down_qtype,
                w13_shape=(e, 2 * i, packed_h),
                w2_shape=(e, h, packed_i),
                gate_bytes=gate_bytes,
                up_bytes=up_bytes,
                down_bytes=down_bytes,
            )
        )
    return plans


def _validate_shared_router_tensor(tensor: Any, model_spec: _SupportedModelSpec) -> int:
    logical_shape = tuple(int(x) for x in tensor.shape)
    expected_shape = (model_spec.hidden_size,)
    if logical_shape != expected_shape:
        raise ValueError(
            f"GGUF shared router logical shape mismatch for {tensor.name}: "
            f"actual={logical_shape}, expected={expected_shape}"
        )
    data_shape = tuple(int(x) for x in tensor.data.shape)
    if data_shape != expected_shape:
        raise ValueError(
            f"GGUF shared router data shape mismatch for {tensor.name}: "
            f"actual={data_shape}, expected={expected_shape}"
        )
    if int(tensor.tensor_type) != F32 or str(tensor.data.dtype) != "float32":
        raise ValueError(
            f"GGUF shared router {tensor.name} must remain F32 metadata: "
            f"qtype={int(tensor.tensor_type)} dtype={tensor.data.dtype}"
        )
    expected_bytes = model_spec.hidden_size * 4
    actual_bytes = int(tensor.data.nbytes)
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"GGUF shared router byte size mismatch for {tensor.name}: "
            f"actual={actual_bytes}, expected={expected_bytes}"
        )
    return actual_bytes


def _build_shared_layer_plans(tensors: Iterable[Any], model_spec: _SupportedModelSpec) -> list[_SharedLayerPlan]:
    shared_tensors = {tensor.name: tensor for tensor in tensors if "_shexp" in tensor.name}
    if model_spec.shared_intermediate_size == 0:
        if shared_tensors:
            raise ValueError(
                "GGUF contains shared-expert tensors for a model without shared "
                f"experts: {sorted(shared_tensors)[:8]}"
            )
        return []

    expected_names = {
        f"blk.{layer_id}.ffn_{kind}_shexp.weight"
        for layer_id in range(model_spec.num_layers)
        for kind in ("gate", "up", "down", "gate_inp")
    }
    actual_names = set(shared_tensors)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)[:8]
        unexpected = sorted(actual_names - expected_names)[:8]
        raise ValueError("GGUF shared expert tensor set mismatch: " f"missing={missing}, unexpected={unexpected}")

    plans: list[_SharedLayerPlan] = []
    h = model_spec.hidden_size
    i = model_spec.shared_intermediate_size
    for layer_id in range(model_spec.num_layers):
        gate = shared_tensors[f"blk.{layer_id}.ffn_gate_shexp.weight"]
        up = shared_tensors[f"blk.{layer_id}.ffn_up_shexp.weight"]
        down = shared_tensors[f"blk.{layer_id}.ffn_down_shexp.weight"]
        router = shared_tensors[f"blk.{layer_id}.ffn_gate_inp_shexp.weight"]
        qtypes = {int(gate.tensor_type), int(up.tensor_type), int(down.tensor_type)}
        if len(qtypes) != 1:
            raise ValueError(
                f"Layer {layer_id} shared projection qtype mismatch: "
                f"gate={int(gate.tensor_type)}, up={int(up.tensor_type)}, "
                f"down={int(down.tensor_type)}"
            )
        qtype = qtypes.pop()
        if qtype not in _SUPPORTED_SHARED_QTYPES:
            raise ValueError(f"Layer {layer_id} supports only Q8_0/Q6_K shared projections: " f"qtype={qtype}")

        packed_h = _packed_width(h, qtype)
        packed_i = _packed_width(i, qtype)
        gate_bytes = _validate_tensor(
            gate,
            expected_logical_shape=(h, i),
            expected_data_shape=(i, packed_h),
        )
        up_bytes = _validate_tensor(
            up,
            expected_logical_shape=(h, i),
            expected_data_shape=(i, packed_h),
        )
        down_bytes = _validate_tensor(
            down,
            expected_logical_shape=(i, h),
            expected_data_shape=(h, packed_i),
        )
        router_bytes = _validate_shared_router_tensor(router, model_spec)
        plans.append(
            _SharedLayerPlan(
                layer_id=layer_id,
                gate=gate,
                up=up,
                down=down,
                router=router,
                qtype=qtype,
                w13_shape=(2 * i, packed_h),
                w2_shape=(h, packed_i),
                gate_bytes=gate_bytes,
                up_bytes=up_bytes,
                down_bytes=down_bytes,
                router_bytes=router_bytes,
            )
        )
    return plans


def _read_gguf_architecture(reader: Any) -> str:
    field = reader.fields.get("general.architecture")
    if field is None or not field.data:
        raise ValueError("GGUF is missing general.architecture")
    part_index = int(field.data[0])
    try:
        return bytes(field.parts[part_index]).decode("utf-8")
    except (IndexError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError("Invalid GGUF general.architecture field") from exc


_ROUTED_HF_PREFIX = re.compile(r"^model(?:\.language_model)?\.layers\.\d+\.mlp\.experts(?:\.|$)")
_SPLIT_HF_WEIGHT = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\." r"(gate_proj|up_proj|down_proj)\.weight$")
_FUSED_HF_WEIGHT = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\." r"(gate_up_proj|down_proj)$")
_SHARED_HF_PREFIX = re.compile(r"^model\.language_model\.layers\.\d+\.mlp\.shared_expert(?:\.|$)")
_SHARED_HF_WEIGHT = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\." r"(gate_proj|up_proj|down_proj)\.weight$"
)


class RoutedExpertWeightFilter:
    def __init__(
        self,
        model_spec: _SupportedModelSpec,
        *,
        include_shared_expert: bool = False,
    ):
        self.model_spec = model_spec
        self.seen: set[tuple[Any, ...]] = set()
        self.include_shared_expert = include_shared_expert
        self.shared_seen: set[tuple[int, str]] = set()
        self.skipped_count = 0
        self.shared_skipped_count = 0
        self.passed_count = 0
        self.exhausted = False

    def _record(self, name: str) -> None:
        pattern = _SPLIT_HF_WEIGHT if self.model_spec.hf_filter_mode == "split" else _FUSED_HF_WEIGHT
        match = pattern.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected routed HF expert weight name: {name}")
        if self.model_spec.hf_filter_mode == "split":
            layer_id, expert_id, projection = match.groups()
            item = (int(layer_id), int(expert_id), projection)
            if not 0 <= item[0] < self.model_spec.num_layers:
                raise ValueError(f"HF expert layer out of range: {name}")
            if not 0 <= item[1] < self.model_spec.num_experts:
                raise ValueError(f"HF expert id out of range: {name}")
        else:
            layer_id, projection = match.groups()
            item = (int(layer_id), projection)
            if not 0 <= item[0] < self.model_spec.num_layers:
                raise ValueError(f"HF expert layer out of range: {name}")
        if item in self.seen:
            raise ValueError(f"Duplicate routed HF expert weight: {name}")
        self.seen.add(item)
        self.skipped_count += 1

    def _record_shared(self, name: str) -> None:
        if not self.include_shared_expert:
            raise ValueError("Unexpected shared HF expert weight while " f"include_shared_expert is false: {name}")
        if self.model_spec.shared_intermediate_size == 0:
            raise ValueError(f"Unexpected shared HF expert weight for {self.model_spec.model_type}: " f"{name}")
        match = _SHARED_HF_WEIGHT.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected shared HF expert weight name: {name}")
        layer_id, projection = match.groups()
        item = (int(layer_id), projection)
        if not 0 <= item[0] < self.model_spec.num_layers:
            raise ValueError(f"HF shared expert layer out of range: {name}")
        if item in self.shared_seen:
            raise ValueError(f"Duplicate shared HF expert weight: {name}")
        self.shared_seen.add(item)
        self.shared_skipped_count += 1

    def filter(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            if _ROUTED_HF_PREFIX.match(name):
                self._record(name)
                continue
            if self.include_shared_expert and _SHARED_HF_PREFIX.match(name):
                self._record_shared(name)
                continue
            self.passed_count += 1
            yield name, tensor
        self.exhausted = True

    def validate_complete(self) -> None:
        if not self.exhausted:
            raise RuntimeError("HF weight iterator was not fully consumed")
        if self.model_spec.hf_filter_mode == "split":
            expected = {
                (layer_id, expert_id, projection)
                for layer_id in range(self.model_spec.num_layers)
                for expert_id in range(self.model_spec.num_experts)
                for projection in ("gate_proj", "up_proj", "down_proj")
            }
        else:
            expected = {
                (layer_id, projection)
                for layer_id in range(self.model_spec.num_layers)
                for projection in ("gate_up_proj", "down_proj")
            }
        if self.seen != expected:
            missing = sorted(expected - self.seen)[:8]
            unexpected = sorted(self.seen - expected)[:8]
            raise ValueError("HF routed expert skip set mismatch: " f"missing={missing}, unexpected={unexpected}")
        if self.include_shared_expert:
            expected_shared = {
                (layer_id, projection)
                for layer_id in range(self.model_spec.num_layers)
                for projection in ("gate_proj", "up_proj", "down_proj")
            }
        else:
            expected_shared = set()
        if self.shared_seen != expected_shared:
            missing = sorted(expected_shared - self.shared_seen)[:8]
            unexpected = sorted(self.shared_seen - expected_shared)[:8]
            raise ValueError("HF shared expert skip set mismatch: " f"missing={missing}, unexpected={unexpected}")


@dataclass(frozen=True)
class _PointerRecord:
    name: str
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


def _make_pointer_record(name: str, parameter: torch.nn.Parameter) -> _PointerRecord:
    return _PointerRecord(
        name=name,
        data_ptr=int(parameter.data_ptr()),
        shape=tuple(parameter.shape),
        dtype=parameter.dtype,
        device=parameter.device,
    )


def _validate_pointer_stability(model: torch.nn.Module, records: Iterable[_PointerRecord]) -> None:
    params = dict(model.named_parameters())
    for record in records:
        parameter = params.get(record.name)
        if parameter is None:
            raise RuntimeError(f"Packed routed parameter disappeared: {record.name}")
        current = _make_pointer_record(record.name, parameter)
        if current != record:
            raise RuntimeError(f"Packed routed parameter changed after HF load: " f"before={record}, after={current}")


class GGUFExpertOverlayLoadState:
    def __init__(
        self,
        *,
        overlay_spec: GGUFExpertOverlaySpec,
        model_spec: _SupportedModelSpec,
        gguf_architecture: str,
        weight_filter: RoutedExpertWeightFilter,
        pointer_records: list[_PointerRecord],
        target_prefixes: list[str],
        shared_target_prefixes: list[str],
        layer_audits: list[dict[str, Any]],
        shared_layer_audits: list[dict[str, Any]],
        total_packed_bytes: int,
        total_shared_packed_bytes: int,
        runtime_audit: dict[str, Any],
    ):
        self.overlay_spec = overlay_spec
        self.model_spec = model_spec
        self.gguf_architecture = gguf_architecture
        self.weight_filter = weight_filter
        self.pointer_records = pointer_records
        self.target_prefixes = target_prefixes
        self.shared_target_prefixes = shared_target_prefixes
        self.layer_audits = layer_audits
        self.shared_layer_audits = shared_layer_audits
        self.total_packed_bytes = total_packed_bytes
        self.total_shared_packed_bytes = total_shared_packed_bytes
        self.runtime_audit = runtime_audit

    def filter_hf_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        return self.weight_filter.filter(weights)

    def finalize(self, model: torch.nn.Module) -> dict[str, Any]:
        self.weight_filter.validate_complete()
        _validate_pointer_stability(model, self.pointer_records)

        params = dict(model.named_parameters())
        routed_bf16_names = []
        floating_types = {torch.float16, torch.bfloat16, torch.float32}
        for prefix in self.target_prefixes:
            prefix_with_dot = prefix + "."
            for name, parameter in params.items():
                if (
                    name.startswith(prefix_with_dot)
                    and parameter.dtype in floating_types
                    and parameter.ndim >= 3
                    and parameter.shape[0] == self.model_spec.num_experts
                ):
                    routed_bf16_names.append(name)
        if routed_bf16_names:
            raise RuntimeError("Found full routed floating-point expert materialization: " f"{routed_bf16_names}")

        shared_floating_names = []
        for prefix in self.shared_target_prefixes:
            prefix_with_dot = prefix + "."
            for name, parameter in params.items():
                if name.startswith(prefix_with_dot) and parameter.dtype in floating_types:
                    shared_floating_names.append(name)
        if shared_floating_names:
            raise RuntimeError(
                "Found full shared floating-point expert projection materialization: " f"{shared_floating_names}"
            )

        shared_parameters = []
        shared_bf16_bytes = 0
        for name, parameter in params.items():
            if ".mlp.shared_expert." not in name:
                continue
            num_bytes = parameter.numel() * parameter.element_size()
            if parameter.dtype == torch.bfloat16:
                shared_bf16_bytes += num_bytes
            shared_parameters.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "dtype": str(parameter.dtype),
                    "bytes": num_bytes,
                    "data_ptr": int(parameter.data_ptr()),
                }
            )

        gguf_stat = os.stat(self.overlay_spec.path)
        residual_q8 = _residual_q8_audit(self.overlay_spec)
        direct_bf16 = _direct_bf16_audit(self.overlay_spec)
        dequant_bf16_reference = _dequant_bf16_reference_audit(
            self.overlay_spec,
            packed_source_bytes=(self.total_packed_bytes + self.total_shared_packed_bytes),
        )
        self.runtime_audit["dequant_bf16_reference"] = dequant_bf16_reference
        audit = {
            "schema_version": "sglang.gguf_expert_overlay.v1",
            "model_type": self.model_spec.model_type,
            "gguf_architecture": self.gguf_architecture,
            "gguf_path": self.overlay_spec.path,
            "gguf_file_size_bytes": gguf_stat.st_size,
            "gguf_file_mtime_ns": gguf_stat.st_mtime_ns,
            "hf_filter_mode": self.model_spec.hf_filter_mode,
            "hf_routed_weights_skipped": self.weight_filter.skipped_count,
            "include_shared_expert": self.overlay_spec.include_shared_expert,
            "residual_q8": residual_q8,
            "direct_bf16": direct_bf16,
            "dequant_bf16_reference": dequant_bf16_reference,
            "hf_shared_projection_weights_skipped": (self.weight_filter.shared_skipped_count),
            "hf_non_routed_weights_passed": self.weight_filter.passed_count,
            "runtime": self.runtime_audit,
            "routed_residency_mode": self.runtime_audit.get(
                "routed_residency_mode"
            ),
            "gpu_expert_cache_budget_bytes": self.runtime_audit.get(
                "gpu_expert_cache_budget_bytes"
            ),
            "gpu_expert_cache_allocated_bytes": self.runtime_audit.get(
                "gpu_expert_cache_allocated_bytes"
            ),
            "gpu_expert_cache_budget_compliant": self.runtime_audit.get(
                "gpu_expert_cache_budget_compliant"
            ),
            "full_packed_routed_source_bytes": self.runtime_audit.get(
                "full_packed_routed_source_bytes"
            ),
            "full_packed_resident_upper_bound_only": self.runtime_audit.get(
                "full_packed_resident_upper_bound_only"
            ),
            "packed_routed_expert_bytes": self.total_packed_bytes,
            "packed_shared_expert_projection_bytes": self.total_shared_packed_bytes,
            "packed_parameter_pointer_count": len(self.pointer_records),
            "packed_routed_parameter_pointer_count": 2 * len(self.layer_audits),
            "packed_shared_parameter_pointer_count": 2 * len(self.shared_layer_audits),
            "packed_parameter_addresses_stable_after_hf_load": True,
            "full_routed_bf16_materialization": 0,
            "routed_bf16_parameter_names": routed_bf16_names,
            "full_shared_projection_bf16_materialization": (0 if self.overlay_spec.include_shared_expert else None),
            "full_shared_projection_bf16_materialization_audited": (self.overlay_spec.include_shared_expert),
            "shared_projection_floating_parameter_names": shared_floating_names,
            "shared_expert_router_excluded_from_projection_audit": True,
            "shared_expert_bf16_bytes": shared_bf16_bytes,
            "shared_expert_parameters": shared_parameters,
            "layers": self.layer_audits,
            "shared_layers": self.shared_layer_audits,
        }
        if self.overlay_spec.audit_path is not None:
            audit_path = Path(self.overlay_spec.audit_path)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = audit_path.with_name(f".{audit_path.name}.tmp.{os.getpid()}")
            temp_path.write_text(
                json.dumps(audit, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temp_path, audit_path)
        logger.info(
            "GGUF expert overlay ready: model=%s routed_bytes=%d "
            "shared_bytes=%d routed_skipped=%d shared_skipped=%d "
            "shared_bf16_bytes=%d use_direct_bf16=%s "
            "direct_bf16_sha256=%s audit=%s",
            self.model_spec.model_type,
            self.total_packed_bytes,
            self.total_shared_packed_bytes,
            self.weight_filter.skipped_count,
            self.weight_filter.shared_skipped_count,
            shared_bf16_bytes,
            direct_bf16["use_direct"],
            direct_bf16["sha256"],
            self.overlay_spec.audit_path,
        )
        return audit


def _parse_positive_budget(environment_name: str) -> int:
    raw_value = os.environ.get(environment_name)
    if raw_value is None:
        raise ValueError(f"{environment_name} must be set for capacity-limited packed KTEP")
    try:
        value = int(raw_value, 10)
    except ValueError as exc:
        raise ValueError(f"{environment_name} must be a base-10 integer, got {raw_value!r}") from exc
    if value <= 0:
        raise ValueError(f"{environment_name} must be positive, got {value}")
    return value


def _validate_runtime(
    load_config,
    target_device: torch.device,
    overlay_spec: GGUFExpertOverlaySpec,
) -> dict[str, Any]:
    from sglang.srt.configs.load_config import LoadFormat

    if target_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GGUF expert overlay requires a CUDA target device")
    if load_config.load_format not in {LoadFormat.AUTO, LoadFormat.SAFETENSORS}:
        raise ValueError("GGUF expert overlay requires load_format auto or safetensors")
    extra_config = load_config.model_loader_extra_config or {}
    if extra_config.get("enable_multithread_load"):
        raise ValueError(
            "GGUF expert overlay forbids multithread HF loading to avoid " "materializing routed BF16 shards"
        )

    server_args = get_global_server_args()
    if server_args is None:
        raise RuntimeError("Global ServerArgs must be initialized")
    kt_weight_path = getattr(server_args, "kt_weight_path", None)
    kt_runtime_enabled = kt_weight_path is not None
    scalar_gates = {
        "tp_size": 1,
        "ep_size": 1,
        "pp_size": 1,
        "dp_size": 1,
        "ep_num_redundant_experts": 0,
        "moe_a2a_backend": "none",
    }
    if not kt_runtime_enabled:
        scalar_gates["init_expert_location"] = "trivial"
    for name, expected in scalar_gates.items():
        actual = getattr(server_args, name, None)
        if actual != expected:
            raise ValueError(f"GGUF expert overlay requires {name}={expected!r}, got {actual!r}")
    if getattr(server_args, "enable_eplb", False):
        raise ValueError("GGUF expert overlay forbids EPLB")
    if getattr(server_args, "weight_loader_disable_mmap", False):
        raise ValueError("GGUF expert overlay requires mmap HF loading")
    kt_environment = sorted(name for name in os.environ if name.startswith("KT_"))
    if kt_environment and not kt_runtime_enabled:
        raise ValueError("GGUF expert overlay forbids inherited KT_* environment variables: " f"{kt_environment}")
    gpu_cache_budget_bytes = None
    if kt_runtime_enabled:
        if Path(kt_weight_path).resolve(strict=True) != Path(overlay_spec.path).resolve(strict=True):
            raise ValueError(
                "Capacity-limited packed KTEP requires --kt-weight-path and "
                f"gguf_expert_overlay.path to identify the same GGUF: kt={kt_weight_path!r}, "
                f"overlay={overlay_spec.path!r}"
            )
        if str(getattr(server_args, "kt_method", "")).upper() != "LLAMAFILE":
            raise ValueError("Capacity-limited packed KTEP requires --kt-method LLAMAFILE")
        if int(getattr(server_args, "kt_gpu_prefill_token_threshold", 0) or 0) != 0:
            raise ValueError(
                "Capacity-limited packed KTEP forbids full-GPU prefill fallback; "
                "--kt-gpu-prefill-token-threshold must be 0"
            )
        gpu_cache_budget_bytes = _parse_positive_budget(GPU_EXPERT_CACHE_BUDGET_ENV)
    return {
        "kt_runtime_enabled": kt_runtime_enabled,
        "kt_weight_path": kt_weight_path,
        "gpu_expert_cache_budget_environment": GPU_EXPERT_CACHE_BUDGET_ENV,
        "gpu_expert_cache_budget_bytes": gpu_cache_budget_bytes,
        "kt_environment": kt_environment,
        "inert_kt_method_default": getattr(server_args, "kt_method", None),
        "tp_size": server_args.tp_size,
        "ep_size": server_args.ep_size,
        "pp_size": server_args.pp_size,
        "dp_size": server_args.dp_size,
        "ep_num_redundant_experts": server_args.ep_num_redundant_experts,
        "init_expert_location": server_args.init_expert_location,
        "moe_a2a_backend": server_args.moe_a2a_backend,
    }


def _validate_identity_expert_map(
    model_spec: _SupportedModelSpec,
    *,
    require_identity: bool,
) -> dict[str, Any]:
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return {
            "mode": "implicit_identity",
            "identity": True,
            "stable": True,
        }

    mapping_cpu = metadata.physical_to_logical_map_cpu.detach().cpu().contiguous()
    expected = torch.arange(model_spec.num_experts, dtype=mapping_cpu.dtype).repeat(model_spec.num_layers, 1)
    expected_shape = (model_spec.num_layers, model_spec.num_experts)
    identity = tuple(mapping_cpu.shape) == expected_shape and torch.equal(mapping_cpu, expected)
    if require_identity and not identity:
        raise RuntimeError(
            "GGUF expert overlay requires a trivial identity expert map: "
            f"actual_shape={tuple(mapping_cpu.shape)}, expected_shape={expected_shape}"
        )
    mapping_device = metadata.physical_to_logical_map
    return {
        "mode": "trivial_identity",
        "identity": identity,
        "stable": True,
        "shape": list(mapping_cpu.shape),
        "dtype": str(mapping_cpu.dtype),
        "cpu_sha256": hashlib.sha256(mapping_cpu.numpy().tobytes()).hexdigest(),
        "device": str(mapping_device.device),
        "device_data_ptr": int(mapping_device.data_ptr()),
    }


def _materialize_parameter(
    parameter: torch.nn.Parameter,
    shape: tuple[int, ...],
    target_device: torch.device,
    name: str,
) -> None:
    if not isinstance(parameter, UninitializedParameter):
        raise RuntimeError(f"Packed overlay parameter was already materialized: {name}")
    parameter.materialize(shape, device=target_device, dtype=torch.uint8)
    if parameter.dtype != torch.uint8 or parameter.device != target_device:
        raise RuntimeError(f"Failed to materialize {name} as uint8 on {target_device}")


def _set_qtype(
    parameter: torch.nn.Parameter,
    qtype: int,
    target_device: torch.device,
    name: str,
) -> None:
    if parameter.dtype != torch.uint8 or tuple(parameter.shape) != (1,) or parameter.device != target_device:
        raise RuntimeError(
            f"Invalid GGUF qtype parameter {name}: "
            f"shape={tuple(parameter.shape)} dtype={parameter.dtype} "
            f"device={parameter.device}"
        )
    parameter.data.fill_(qtype)
    parameter.weight_type = qtype


def _set_linear_qtype(
    parameter: torch.nn.Parameter,
    qtype: int,
    expected_shards: int,
    target_device: torch.device,
    name: str,
) -> None:
    if (
        parameter.dtype != torch.uint8
        or tuple(parameter.shape) != (expected_shards,)
        or parameter.device != target_device
    ):
        raise RuntimeError(
            f"Invalid GGUF linear qtype parameter {name}: "
            f"shape={tuple(parameter.shape)} dtype={parameter.dtype} "
            f"device={parameter.device}"
        )
    parameter.data.fill_(qtype)
    parameter.weight_type = qtype
    if hasattr(parameter, "shard_weight_type"):
        parameter.shard_weight_type.clear()


def _clear_linear_shards(parameter: torch.nn.Parameter, name: str) -> None:
    for attr_name in ("data_container", "shard_id", "shard_id_map"):
        value = getattr(parameter, attr_name, None)
        if value is None:
            raise RuntimeError(f"Missing GGUF linear attribute {attr_name}: {name}")
        value.clear()
    if parameter.shard_id:
        raise RuntimeError(f"Failed to clear GGUF linear shards: {name}")


def prepare_gguf_expert_overlay(
    *,
    model: torch.nn.Module,
    model_config,
    load_config,
    target_device: torch.device,
    overlay_spec: GGUFExpertOverlaySpec,
) -> GGUFExpertOverlayLoadState:
    if target_device.type == "cuda" and target_device.index is None:
        target_device = torch.device("cuda", torch.cuda.current_device())
    runtime_audit = _validate_runtime(load_config, target_device, overlay_spec)
    runtime_audit["residual_q8"] = _residual_q8_audit(overlay_spec)
    runtime_audit["direct_bf16"] = _direct_bf16_audit(overlay_spec)
    runtime_audit["dequant_bf16_reference"] = _dequant_bf16_reference_audit(overlay_spec)
    model_spec = _resolve_supported_model(model_config)
    runtime_audit["expert_map"] = _validate_identity_expert_map(
        model_spec,
        require_identity=not runtime_audit["kt_runtime_enabled"],
    )

    import gguf

    reader = gguf.GGUFReader(overlay_spec.path, mode="r")
    gguf_architecture = _read_gguf_architecture(reader)
    if gguf_architecture != model_spec.gguf_architecture:
        raise ValueError(
            "GGUF architecture mismatch for expert overlay: "
            f"actual={gguf_architecture!r}, "
            f"expected={model_spec.gguf_architecture!r}"
        )
    plans = _build_layer_plans(reader.tensors, model_spec)
    if overlay_spec.include_shared_expert:
        if model_spec.shared_intermediate_size == 0:
            raise ValueError(f"{model_spec.model_type} has no shared expert to include")
        shared_plans = _build_shared_layer_plans(reader.tensors, model_spec)
    else:
        shared_plans = []

    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod

    module_pattern = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts$")
    target_modules: dict[
        int,
        tuple[str, FusedMoE, GGUFMoEMethod, torch.Tensor, str],
    ] = {}
    fused_modules = [(name, module) for name, module in model.named_modules() if isinstance(module, FusedMoE)]
    if len(fused_modules) != model_spec.num_layers:
        raise RuntimeError(
            "Unexpected FusedMoE module count: " f"actual={len(fused_modules)}, expected={model_spec.num_layers}"
        )
    for name, module in fused_modules:
        match = module_pattern.fullmatch(name)
        if match is None:
            raise RuntimeError(f"Unexpected FusedMoE module path: {name}")
        layer_id = int(match.group(1))
        if layer_id != int(module.layer_id):
            raise RuntimeError(f"FusedMoE layer id mismatch: path={name}, module={module.layer_id}")
        if layer_id in target_modules:
            raise RuntimeError(f"Duplicate FusedMoE layer id: {layer_id}")
        quant_method = module.quant_method
        if isinstance(quant_method, GGUFMoEMethod):
            gpu_method = quant_method
            slot_to_logical = torch.arange(
                model_spec.num_experts,
                dtype=torch.int64,
                device="cpu",
            )
            residency_mode = "full_packed_resident_upper_bound"
        elif isinstance(quant_method, KTEPWrapperMethod):
            gpu_method = quant_method.gpu_method
            if not isinstance(gpu_method, GGUFMoEMethod):
                raise RuntimeError(
                    f"Layer {layer_id} KTEP GPU method is not GGUFMoEMethod: "
                    f"{type(gpu_method).__name__}"
                )
            slot_to_logical = (
                quant_method.gpu_index_to_logical.detach()
                .to(dtype=torch.int64, device="cpu")
                .reshape(-1)
                .contiguous()
            )
            residency_mode = "capacity_limited_static_packed_cache"
        else:
            raise RuntimeError(
                f"Layer {layer_id} did not select GGUFMoEMethod or its KTEP wrapper: "
                f"{type(quant_method).__name__}"
            )
        if module.num_experts != model_spec.num_experts:
            raise RuntimeError(f"Layer {layer_id} expert count mismatch: {module.num_experts}")
        if module.num_local_experts != model_spec.num_experts:
            raise RuntimeError(f"Layer {layer_id} local expert count mismatch: " f"{module.num_local_experts}")
        if module.num_fused_shared_experts != 0:
            raise RuntimeError(f"Layer {layer_id} fused shared experts are unsupported")
        if module.moe_ep_size != 1 or module.moe_tp_size != 1:
            raise RuntimeError(
                f"Layer {layer_id} requires MoE EP=TP=1, got " f"EP={module.moe_ep_size}, TP={module.moe_tp_size}"
            )
        if slot_to_logical.numel() <= 0:
            raise RuntimeError(f"Layer {layer_id} has no packed GPU slots")
        if torch.unique(slot_to_logical).numel() != slot_to_logical.numel():
            raise RuntimeError(f"Layer {layer_id} slot_to_logical contains duplicates")
        if int(slot_to_logical.min().item()) < 0 or int(slot_to_logical.max().item()) >= model_spec.num_experts:
            raise RuntimeError(
                f"Layer {layer_id} slot_to_logical contains out-of-range logical ids"
            )
        if isinstance(quant_method, KTEPWrapperMethod):
            if int(quant_method.num_gpu_experts) != int(slot_to_logical.numel()):
                raise RuntimeError(
                    f"Layer {layer_id} KTEP slot count mismatch: method={quant_method.num_gpu_experts}, "
                    f"mapping={slot_to_logical.numel()}"
                )
        target_modules[layer_id] = (
            name,
            module,
            gpu_method,
            slot_to_logical,
            residency_mode,
        )
    if set(target_modules) != set(range(model_spec.num_layers)):
        raise RuntimeError("FusedMoE layer ids are not contiguous and complete")

    shared_target_modules: dict[tuple[int, str], tuple[str, LinearBase]] = {}
    if overlay_spec.include_shared_expert:
        matching_shared_modules = []
        for name, module in model.named_modules():
            match = _SHARED_LINEAR_MODULE.fullmatch(name)
            if match is not None:
                matching_shared_modules.append((name, module, match))
        expected_count = 2 * model_spec.num_layers
        if len(matching_shared_modules) != expected_count:
            raise RuntimeError(
                "Unexpected shared expert linear module count: "
                f"actual={len(matching_shared_modules)}, expected={expected_count}"
            )
        for name, module, match in matching_shared_modules:
            if not isinstance(module, LinearBase):
                raise RuntimeError(f"Shared expert target is not LinearBase: {name} " f"({type(module).__name__})")
            layer_id = int(match.group(1))
            projection = match.group(2)
            key = (layer_id, projection)
            if key in shared_target_modules:
                raise RuntimeError(f"Duplicate shared expert linear target: {name}")
            if not isinstance(module.quant_method, GGUFLinearMethod):
                raise RuntimeError(
                    f"Shared target {name} did not select GGUFLinearMethod: " f"{type(module.quant_method).__name__}"
                )
            if module.bias is not None:
                raise RuntimeError(f"Shared target unexpectedly has bias: {name}")
            if projection == "gate_up_proj":
                expected_shape = (
                    model_spec.hidden_size,
                    2 * model_spec.shared_intermediate_size,
                )
            else:
                expected_shape = (
                    model_spec.shared_intermediate_size,
                    model_spec.hidden_size,
                )
            actual_shape = (int(module.input_size), int(module.output_size))
            if actual_shape != expected_shape:
                raise RuntimeError(
                    f"Shared target logical shape mismatch for {name}: "
                    f"actual={actual_shape}, expected={expected_shape}"
                )
            shared_target_modules[key] = (name, module)
        expected_keys = {
            (layer_id, projection)
            for layer_id in range(model_spec.num_layers)
            for projection in ("gate_up_proj", "down_proj")
        }
        if set(shared_target_modules) != expected_keys:
            raise RuntimeError("Shared expert linear targets are not complete")

    pointer_records: list[_PointerRecord] = []
    layer_audits: list[dict[str, Any]] = []
    target_prefixes: list[str] = []
    total_packed_bytes = 0
    full_packed_source_bytes = sum(
        plan.gate_bytes + plan.up_bytes + plan.down_bytes for plan in plans
    )
    residency_modes = set()
    for plan in plans:
        (
            module_name,
            module,
            _gpu_method,
            slot_to_logical,
            residency_mode,
        ) = target_modules[plan.layer_id]
        residency_modes.add(residency_mode)
        target_prefixes.append(module_name)
        w13_name = f"{module_name}.w13_qweight"
        w2_name = f"{module_name}.w2_qweight"
        slot_count = int(slot_to_logical.numel())
        w13_shape = (slot_count, plan.w13_shape[1], plan.w13_shape[2])
        w2_shape = (slot_count, plan.w2_shape[1], plan.w2_shape[2])
        _materialize_parameter(module.w13_qweight, w13_shape, target_device, w13_name)
        _materialize_parameter(module.w2_qweight, w2_shape, target_device, w2_name)

        intermediate_size = model_spec.intermediate_size
        logical_ids = slot_to_logical.numpy()
        module.w13_qweight.data[:, :intermediate_size, :].copy_(
            torch.from_numpy(plan.gate.data[logical_ids]),
            non_blocking=False,
        )
        module.w13_qweight.data[:, intermediate_size:, :].copy_(
            torch.from_numpy(plan.up.data[logical_ids]),
            non_blocking=False,
        )
        module.w2_qweight.data.copy_(
            torch.from_numpy(plan.down.data[logical_ids]),
            non_blocking=False,
        )
        module.w13_qweight.tensor_shape = (
            slot_count,
            2 * model_spec.intermediate_size,
            model_spec.hidden_size,
        )
        module.w2_qweight.tensor_shape = (
            slot_count,
            model_spec.hidden_size,
            model_spec.intermediate_size,
        )
        if hasattr(module.w13_qweight, "data_container"):
            module.w13_qweight.data_container.clear()
        if hasattr(module.w2_qweight, "data_container"):
            module.w2_qweight.data_container.clear()

        _set_qtype(
            module.w13_qweight_type,
            plan.w13_qtype,
            target_device,
            f"{module_name}.w13_qweight_type",
        )
        _set_qtype(
            module.w2_qweight_type,
            plan.w2_qtype,
            target_device,
            f"{module_name}.w2_qweight_type",
        )
        w13_record = _make_pointer_record(w13_name, module.w13_qweight)
        w2_record = _make_pointer_record(w2_name, module.w2_qweight)
        pointer_records.extend((w13_record, w2_record))
        if plan.gate_bytes % model_spec.num_experts:
            raise RuntimeError(f"Layer {plan.layer_id} gate bytes are not expert-divisible")
        if plan.up_bytes % model_spec.num_experts:
            raise RuntimeError(f"Layer {plan.layer_id} up bytes are not expert-divisible")
        if plan.down_bytes % model_spec.num_experts:
            raise RuntimeError(f"Layer {plan.layer_id} down bytes are not expert-divisible")
        source_layer_bytes = plan.gate_bytes + plan.up_bytes + plan.down_bytes
        layer_bytes = source_layer_bytes // model_spec.num_experts * slot_count
        materialized_bytes = module.w13_qweight.numel() + module.w2_qweight.numel()
        if materialized_bytes != layer_bytes:
            raise RuntimeError(
                f"Layer {plan.layer_id} packed byte mismatch: "
                f"materialized={materialized_bytes}, source={layer_bytes}"
            )
        total_packed_bytes += layer_bytes
        layer_audits.append(
            {
                "layer_id": plan.layer_id,
                "module_name": module_name,
                "residency_mode": residency_mode,
                "gpu_slot_count": slot_count,
                "logical_expert_count": model_spec.num_experts,
                "slot_to_logical": [int(value) for value in slot_to_logical.tolist()],
                "slot_to_logical_sha256": hashlib.sha256(
                    slot_to_logical.numpy().tobytes()
                ).hexdigest(),
                "w13_qtype": _QTYPE_NAMES[plan.w13_qtype],
                "w13_qtype_id": plan.w13_qtype,
                "w13_shape": list(w13_shape),
                "w13_bytes": (
                    (plan.gate_bytes + plan.up_bytes)
                    // model_spec.num_experts
                    * slot_count
                ),
                "w13_data_ptr": w13_record.data_ptr,
                "w2_qtype": _QTYPE_NAMES[plan.w2_qtype],
                "w2_qtype_id": plan.w2_qtype,
                "w2_shape": list(w2_shape),
                "w2_bytes": plan.down_bytes // model_spec.num_experts * slot_count,
                "w2_data_ptr": w2_record.data_ptr,
                "full_packed_source_layer_bytes": source_layer_bytes,
                "full_packed_source_materialized": residency_mode
                == "full_packed_resident_upper_bound",
            }
        )
        if isinstance(module.quant_method, KTEPWrapperMethod):
            # KTEP's normal post-load hook runs before this overlay has
            # materialized the uint8 parameters. Attach Path B only now, when
            # stable packed slot addresses and initial bytes are final.
            module.quant_method._try_attach_path_b_layer(module)

    if len(residency_modes) != 1:
        raise RuntimeError(f"Mixed GGUF routed residency modes are unsupported: {sorted(residency_modes)}")
    residency_mode = next(iter(residency_modes))
    gpu_cache_budget_bytes = runtime_audit["gpu_expert_cache_budget_bytes"]
    if residency_mode == "capacity_limited_static_packed_cache":
        if gpu_cache_budget_bytes is None:
            raise RuntimeError("Capacity-limited packed cache is missing its GPU byte budget")
        if total_packed_bytes > gpu_cache_budget_bytes:
            raise RuntimeError(
                "Packed GPU slots exceed GPU_EXPERT_CACHE_BUDGET_BYTES: "
                f"allocated={total_packed_bytes}, budget={gpu_cache_budget_bytes}"
            )
        if total_packed_bytes >= full_packed_source_bytes:
            raise RuntimeError(
                "Capacity-limited packed cache must allocate fewer than all routed experts: "
                f"allocated={total_packed_bytes}, full={full_packed_source_bytes}"
            )
    runtime_audit["routed_residency_mode"] = residency_mode
    runtime_audit["gpu_expert_cache_allocated_bytes"] = total_packed_bytes
    runtime_audit["gpu_expert_cache_budget_compliant"] = (
        gpu_cache_budget_bytes is None or total_packed_bytes <= gpu_cache_budget_bytes
    )
    runtime_audit["full_packed_routed_source_bytes"] = full_packed_source_bytes
    runtime_audit["full_packed_resident_upper_bound_only"] = (
        residency_mode == "full_packed_resident_upper_bound"
    )

    shared_target_prefixes: list[str] = []
    shared_layer_audits: list[dict[str, Any]] = []
    total_shared_packed_bytes = 0
    for plan in shared_plans:
        gate_up_name, gate_up_module = shared_target_modules[(plan.layer_id, "gate_up_proj")]
        down_name, down_module = shared_target_modules[(plan.layer_id, "down_proj")]
        shared_target_prefixes.extend((gate_up_name, down_name))
        gate_up_qweight_name = f"{gate_up_name}.qweight"
        down_qweight_name = f"{down_name}.qweight"

        _materialize_parameter(
            gate_up_module.qweight,
            plan.w13_shape,
            target_device,
            gate_up_qweight_name,
        )
        _materialize_parameter(
            down_module.qweight,
            plan.w2_shape,
            target_device,
            down_qweight_name,
        )
        shared_intermediate_size = model_spec.shared_intermediate_size
        gate_up_module.qweight.data[:shared_intermediate_size, :].copy_(
            torch.from_numpy(plan.gate.data), non_blocking=False
        )
        gate_up_module.qweight.data[shared_intermediate_size:, :].copy_(
            torch.from_numpy(plan.up.data), non_blocking=False
        )
        down_module.qweight.data.copy_(torch.from_numpy(plan.down.data), non_blocking=False)
        gate_up_module.qweight.tensor_shape = (
            2 * model_spec.shared_intermediate_size,
            model_spec.hidden_size,
        )
        down_module.qweight.tensor_shape = (
            model_spec.hidden_size,
            model_spec.shared_intermediate_size,
        )
        _clear_linear_shards(gate_up_module.qweight, gate_up_qweight_name)
        _clear_linear_shards(down_module.qweight, down_qweight_name)
        _set_linear_qtype(
            gate_up_module.qweight_type,
            plan.qtype,
            2,
            target_device,
            f"{gate_up_name}.qweight_type",
        )
        _set_linear_qtype(
            down_module.qweight_type,
            plan.qtype,
            1,
            target_device,
            f"{down_name}.qweight_type",
        )

        gate_up_record = _make_pointer_record(gate_up_qweight_name, gate_up_module.qweight)
        down_record = _make_pointer_record(down_qweight_name, down_module.qweight)
        pointer_records.extend((gate_up_record, down_record))
        layer_bytes = plan.gate_bytes + plan.up_bytes + plan.down_bytes
        materialized_bytes = gate_up_module.qweight.numel() + down_module.qweight.numel()
        if materialized_bytes != layer_bytes:
            raise RuntimeError(
                f"Shared layer {plan.layer_id} packed byte mismatch: "
                f"materialized={materialized_bytes}, source={layer_bytes}"
            )
        total_shared_packed_bytes += layer_bytes
        shared_layer_audits.append(
            {
                "layer_id": plan.layer_id,
                "qtype": _QTYPE_NAMES[plan.qtype],
                "qtype_id": plan.qtype,
                "gate_up_module_name": gate_up_name,
                "gate_up_shape": list(plan.w13_shape),
                "gate_up_bytes": plan.gate_bytes + plan.up_bytes,
                "gate_up_data_ptr": gate_up_record.data_ptr,
                "gate_up_single_quantized_matmul": True,
                "gate_up_shard_id_cleared": not bool(gate_up_module.qweight.shard_id),
                "down_module_name": down_name,
                "down_shape": list(plan.w2_shape),
                "down_bytes": plan.down_bytes,
                "down_data_ptr": down_record.data_ptr,
                "router": {
                    "gguf_name": plan.router.name,
                    "qtype": _QTYPE_NAMES[F32],
                    "qtype_id": F32,
                    "bytes": plan.router_bytes,
                    "copied_to_gpu": False,
                    "counted_as_shared_projection": False,
                    "hf_weight_preserved": True,
                },
                "source_bytes_requantized": False,
            }
        )

    torch.cuda.synchronize(target_device)
    return GGUFExpertOverlayLoadState(
        overlay_spec=overlay_spec,
        model_spec=model_spec,
        gguf_architecture=gguf_architecture,
        weight_filter=RoutedExpertWeightFilter(
            model_spec,
            include_shared_expert=overlay_spec.include_shared_expert,
        ),
        pointer_records=pointer_records,
        target_prefixes=target_prefixes,
        shared_target_prefixes=shared_target_prefixes,
        layer_audits=layer_audits,
        shared_layer_audits=shared_layer_audits,
        total_packed_bytes=total_packed_bytes,
        total_shared_packed_bytes=total_shared_packed_bytes,
        runtime_audit=runtime_audit,
    )
