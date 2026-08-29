import hashlib
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sglang.srt.model_loader.loader as loader_module
import sglang.srt.model_loader.gguf_expert_overlay as overlay
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.gguf_expert_overlay import (
    F32,
    Q8_0,
    GGUFExpertOverlayConfig,
    GGUFExpertOverlayLoadState,
    GGUFExpertOverlaySpec,
    Q4_K,
    Q6_K,
    RoutedExpertWeightFilter,
    _SUPPORTED_MODELS,
    _build_layer_plans,
    _build_shared_layer_plans,
    _make_pointer_record,
    _validate_pointer_stability,
    prepare_gguf_expert_overlay,
)


class _FakeData:
    def __init__(self, shape, dtype="uint8"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.nbytes = math.prod(shape) * (4 if dtype == "float32" else 1)
        self.flags = SimpleNamespace(c_contiguous=True)


class _FakeTensor:
    def __init__(self, name, logical_shape, data_shape, qtype, dtype="uint8"):
        self.name = name
        self.shape = tuple(logical_shape)
        self.data = _FakeData(data_shape, dtype=dtype)
        self.tensor_type = qtype


def _fake_gguf_tensors(model_spec):
    tensors = []
    e = model_spec.num_experts
    h = model_spec.hidden_size
    i = model_spec.intermediate_size
    q4_h = h // 256 * 144
    for layer_id in range(model_spec.num_layers):
        down_qtype = Q4_K if layer_id % 2 else Q6_K
        down_width = i // 256 * (144 if down_qtype == Q4_K else 210)
        tensors.extend(
            [
                _FakeTensor(
                    f"blk.{layer_id}.ffn_gate_exps.weight",
                    (h, i, e),
                    (e, i, q4_h),
                    Q4_K,
                ),
                _FakeTensor(
                    f"blk.{layer_id}.ffn_up_exps.weight",
                    (h, i, e),
                    (e, i, q4_h),
                    Q4_K,
                ),
                _FakeTensor(
                    f"blk.{layer_id}.ffn_down_exps.weight",
                    (i, h, e),
                    (e, h, down_width),
                    down_qtype,
                ),
            ]
        )
    return tensors


def _fake_shared_gguf_tensors(model_spec):
    tensors = []
    h = model_spec.hidden_size
    i = model_spec.shared_intermediate_size
    for layer_id in range(model_spec.num_layers):
        qtype = Q8_0 if layer_id % 2 == 0 else Q6_K
        block_size, type_size = {Q8_0: (32, 34), Q6_K: (256, 210)}[qtype]
        packed_h = h // block_size * type_size
        packed_i = i // block_size * type_size
        tensors.extend(
            [
                _FakeTensor(
                    f"blk.{layer_id}.ffn_gate_shexp.weight",
                    (h, i),
                    (i, packed_h),
                    qtype,
                ),
                _FakeTensor(
                    f"blk.{layer_id}.ffn_up_shexp.weight",
                    (h, i),
                    (i, packed_h),
                    qtype,
                ),
                _FakeTensor(
                    f"blk.{layer_id}.ffn_down_shexp.weight",
                    (i, h),
                    (h, packed_i),
                    qtype,
                ),
                _FakeTensor(
                    f"blk.{layer_id}.ffn_gate_inp_shexp.weight",
                    (h,),
                    (h,),
                    F32,
                    dtype="float32",
                ),
            ]
        )
    return tensors


def _split_hf_names(model_spec):
    for layer_id in range(model_spec.num_layers):
        for expert_id in range(model_spec.num_experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                yield (f"model.layers.{layer_id}.mlp.experts.{expert_id}." f"{projection}.weight")


def _fused_hf_names(model_spec):
    for layer_id in range(model_spec.num_layers):
        for projection in ("gate_up_proj", "down_proj"):
            yield (f"model.language_model.layers.{layer_id}.mlp.experts." f"{projection}")


def _shared_hf_names(model_spec):
    for layer_id in range(model_spec.num_layers):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            yield (f"model.language_model.layers.{layer_id}.mlp.shared_expert." f"{projection}.weight")


def _consume_filter(weight_filter, names, passed_names=()):
    marker = torch.empty(0)
    stream = ((name, marker) for name in [*names, *passed_names])
    return [name for name, _ in weight_filter.filter(stream)]


def test_spec_validation_is_strict(tmp_path):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    audit_path = tmp_path / "audit.json"
    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "audit_path": str(audit_path)})
    assert spec.path == str(gguf_path.resolve())
    assert spec.audit_path == str(audit_path)
    assert spec.include_shared_expert is False
    assert spec.direct_bf16_library is None
    assert spec.dequant_bf16_reference_library is None

    shared_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "include_shared_expert": True})
    assert shared_spec.include_shared_expert is True

    residual_path = tmp_path / "residual.so"
    residual_path.touch()
    residual_spec = GGUFExpertOverlaySpec.from_extra(
        {"path": str(gguf_path), "residual_q8_library": str(residual_path)}
    )
    assert residual_spec.residual_q8_library == str(residual_path.resolve())

    direct_path = tmp_path / "direct.so"
    direct_path.touch()
    direct_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "direct_bf16_library": str(direct_path)})
    assert direct_spec.direct_bf16_library == str(direct_path.resolve())
    reference_path = tmp_path / "KTransformersOps.so"
    reference_path.touch()
    reference_spec = GGUFExpertOverlaySpec.from_extra(
        {
            "path": str(gguf_path),
            "dequant_bf16_reference_library": str(reference_path),
        }
    )
    assert reference_spec.dequant_bf16_reference_library == str(reference_path.resolve())

    with pytest.raises(ValueError, match="mutually exclusive"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "residual_q8_library": str(residual_path),
                "direct_bf16_library": str(direct_path),
            }
        )
    with pytest.raises(ValueError, match="Unexpected"):
        GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "allow_fallback": True})
    with pytest.raises(ValueError, match="mutually exclusive"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "direct_bf16_library": str(direct_path),
                "dequant_bf16_reference_library": str(reference_path),
            }
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "residual_q8_library": str(residual_path),
                "dequant_bf16_reference_library": str(reference_path),
            }
        )
    with pytest.raises(ValueError, match="absolute"):
        GGUFExpertOverlaySpec.from_extra({"path": "relative.gguf"})
    with pytest.raises(ValueError, match="does not exist"):
        GGUFExpertOverlaySpec.from_extra({"path": str(tmp_path / "missing.gguf")})
    with pytest.raises(ValueError, match="audit_path must be absolute"):
        GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "audit_path": "audit.json"})
    with pytest.raises(ValueError, match="must be a boolean"):
        GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "include_shared_expert": 1})
    with pytest.raises(ValueError, match="residual_q8_library must be absolute"):
        GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "residual_q8_library": "residual.so"})
    with pytest.raises(ValueError, match="Residual Q8 library does not exist"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "residual_q8_library": str(tmp_path / "missing.so"),
            }
        )
    with pytest.raises(ValueError, match="direct_bf16_library must be absolute"):
        GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "direct_bf16_library": "direct.so"})
    with pytest.raises(ValueError, match="Direct BF16 library does not exist"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "direct_bf16_library": str(tmp_path / "missing-direct.so"),
            }
        )

    with pytest.raises(ValueError, match="dequant_bf16_reference_library must be absolute"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "dequant_bf16_reference_library": "KTransformersOps.so",
            }
        )
    with pytest.raises(ValueError, match="reference library does not exist"):
        GGUFExpertOverlaySpec.from_extra(
            {
                "path": str(gguf_path),
                "dequant_bf16_reference_library": str(tmp_path / "missing-KTransformersOps.so"),
            }
        )


def _reset_dequant_bf16_reference_loader(monkeypatch):
    monkeypatch.setattr(overlay, "_LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_DEQUANT_BF16_REFERENCE_LIBRARY_SHA256", None)
    monkeypatch.setattr(overlay, "_LOADED_DEQUANT_BF16_REFERENCE_OPS", None)


def test_config_loads_correctness_only_dequant_bf16_reference(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    reference_path = tmp_path / "KTransformersOps.so"
    reference_path.write_bytes(b"kt-reference-v1")
    load_calls = []
    fake_ops = SimpleNamespace(
        dequantize_q4_k_to_buffer_bf16=lambda *args: None,
        dequantize_q6_k_to_buffer_bf16=lambda *args: None,
    )
    _reset_dequant_bf16_reference_loader(monkeypatch)
    monkeypatch.setenv("SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS", "32")
    monkeypatch.setattr(
        overlay,
        "_import_ktransformers_ops",
        lambda path: load_calls.append(path) or fake_ops,
    )

    spec = GGUFExpertOverlaySpec.from_extra(
        {
            "path": str(gguf_path),
            "dequant_bf16_reference_library": str(reference_path),
        }
    )
    config = GGUFExpertOverlayConfig(spec)
    expected_sha = hashlib.sha256(b"kt-reference-v1").hexdigest()
    assert config.use_dequant_bf16_reference is True
    assert config.dequant_bf16_reference_ops is fake_ops
    assert config.dequant_bf16_reference_library_sha256 == expected_sha
    assert config.dequant_bf16_reference_required_ops == [
        "dequantize_q4_k_to_buffer_bf16",
        "dequantize_q6_k_to_buffer_bf16",
    ]
    assert config.correctness_only_reference is True
    assert config.performance_eligible is False
    assert config.direct_prefill_a8_min_tokens == 32
    assert config.direct_prefill_a8_effective is False
    assert config.direct_prefill_grouped_bf16_min_tokens == 0
    assert config.direct_prefill_grouped_bf16_effective is False
    assert load_calls == [str(reference_path.resolve())]

    reference_audit = overlay._dequant_bf16_reference_audit(spec, packed_source_bytes=123)
    assert reference_audit == {
        "correctness_only_reference": True,
        "use_reference": True,
        "path": str(reference_path.resolve()),
        "sha256": expected_sha,
        "required_ops": [
            "dequantize_q4_k_to_buffer_bf16",
            "dequantize_q6_k_to_buffer_bf16",
        ],
        "registered_ops": {
            "dequantize_q4_k_to_buffer_bf16": True,
            "dequantize_q6_k_to_buffer_bf16": True,
            "dequantize_q8_0_to_buffer_bf16": False,
        },
        "packed_source_bytes": 123,
        "transient_full_layer_bf16": True,
        "performance_eligible": False,
        "full_model_bf16_cached": False,
        "fallback_allowed": False,
        "fallback_count": 0,
        "direct_prefill_a8_effective": False,
        "direct_prefill_grouped_bf16_effective": False,
    }

    same_config = GGUFExpertOverlayConfig(spec)
    assert same_config.dequant_bf16_reference_ops is fake_ops
    assert load_calls == [str(reference_path.resolve())]


@pytest.mark.parametrize(
    ("include_shared_expert", "available_ops", "missing_op"),
    (
        (
            False,
            ("dequantize_q4_k_to_buffer_bf16",),
            "dequantize_q6_k_to_buffer_bf16",
        ),
        (
            True,
            (
                "dequantize_q4_k_to_buffer_bf16",
                "dequantize_q6_k_to_buffer_bf16",
            ),
            "dequantize_q8_0_to_buffer_bf16",
        ),
    ),
)
def test_dequant_bf16_reference_fails_closed_on_missing_ops(
    tmp_path,
    monkeypatch,
    include_shared_expert,
    available_ops,
    missing_op,
):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    reference_path = tmp_path / "KTransformersOps.so"
    reference_path.touch()
    fake_ops = SimpleNamespace(**{name: (lambda *args: None) for name in available_ops})
    _reset_dequant_bf16_reference_loader(monkeypatch)
    monkeypatch.setattr(overlay, "_import_ktransformers_ops", lambda _: fake_ops)
    spec = GGUFExpertOverlaySpec.from_extra(
        {
            "path": str(gguf_path),
            "include_shared_expert": include_shared_expert,
            "dequant_bf16_reference_library": str(reference_path),
        }
    )
    with pytest.raises(RuntimeError, match=missing_op):
        GGUFExpertOverlayConfig(spec)


def test_dequant_bf16_reference_rejects_different_loaded_path(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    paths = [tmp_path / "KTransformersOps-a.so", tmp_path / "KTransformersOps-b.so"]
    for path in paths:
        path.write_bytes(b"same")
    fake_ops = SimpleNamespace(
        dequantize_q4_k_to_buffer_bf16=lambda *args: None,
        dequantize_q6_k_to_buffer_bf16=lambda *args: None,
    )
    _reset_dequant_bf16_reference_loader(monkeypatch)
    monkeypatch.setattr(overlay, "_import_ktransformers_ops", lambda _: fake_ops)
    first = GGUFExpertOverlaySpec.from_extra(
        {
            "path": str(gguf_path),
            "dequant_bf16_reference_library": str(paths[0]),
        }
    )
    GGUFExpertOverlayConfig(first)
    second = GGUFExpertOverlaySpec.from_extra(
        {
            "path": str(gguf_path),
            "dequant_bf16_reference_library": str(paths[1]),
        }
    )
    with pytest.raises(RuntimeError, match="different dequant-BF16"):
        GGUFExpertOverlayConfig(second)


def test_config_loads_one_residual_library_and_fails_closed(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    residual_path = tmp_path / "residual.so"
    residual_path.write_bytes(b"residual-v1")
    other_path = tmp_path / "other.so"
    other_path.write_bytes(b"residual-v1")
    load_calls = []

    monkeypatch.setattr(overlay, "_LOADED_RESIDUAL_Q8_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_RESIDUAL_Q8_LIBRARY_SHA256", None)
    monkeypatch.setattr(torch.ops, "load_library", load_calls.append)
    monkeypatch.setattr(overlay, "_missing_residual_q8_ops", lambda: [])

    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "residual_q8_library": str(residual_path)})
    config = GGUFExpertOverlayConfig(spec)
    assert config.use_residual_q8 is True
    expected_sha = hashlib.sha256(b"residual-v1").hexdigest()
    assert config.residual_q8_library_sha256 == expected_sha
    assert load_calls == [str(residual_path.resolve())]

    same_config = GGUFExpertOverlayConfig(spec)
    assert same_config.residual_q8_library_sha256 == expected_sha
    assert load_calls == [str(residual_path.resolve())]

    other_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "residual_q8_library": str(other_path)})
    with pytest.raises(RuntimeError, match="different residual Q8 library"):
        GGUFExpertOverlayConfig(other_spec)


def test_config_rejects_library_missing_required_ops(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    residual_path = tmp_path / "residual.so"
    residual_path.touch()
    monkeypatch.setattr(overlay, "_LOADED_RESIDUAL_Q8_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_RESIDUAL_Q8_LIBRARY_SHA256", None)
    monkeypatch.setattr(torch.ops, "load_library", lambda _: None)
    monkeypatch.setattr(
        overlay,
        "_missing_residual_q8_ops",
        lambda: ["ggml_moe_a8_vec_residual"],
    )
    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "residual_q8_library": str(residual_path)})
    with pytest.raises(RuntimeError, match="did not register required ops"):
        GGUFExpertOverlayConfig(spec)


def test_config_loads_one_direct_bf16_library_and_audits_ops(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    direct_path = tmp_path / "direct.so"
    direct_path.write_bytes(b"direct-v1")
    other_path = tmp_path / "other-direct.so"
    other_path.write_bytes(b"direct-v1")
    load_calls = []
    op_status = {
        "ggml_moe_bf16_vec": True,
        "ggml_mul_mat_vec_bf16": True,
    }

    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_SHA256", None)
    monkeypatch.setattr(torch.ops, "load_library", load_calls.append)
    monkeypatch.setattr(overlay, "_direct_bf16_op_status", lambda: op_status.copy())
    monkeypatch.setenv("SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS", "32")

    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "direct_bf16_library": str(direct_path)})
    config = GGUFExpertOverlayConfig(spec)
    expected_sha = hashlib.sha256(b"direct-v1").hexdigest()
    assert config.use_direct_bf16 is True
    assert config.use_residual_q8 is False
    assert config.direct_bf16_library_sha256 == expected_sha
    assert config.direct_bf16_ops == ["ggml_moe_bf16_vec"]
    assert config.direct_prefill_a8_min_tokens == 32
    assert config.direct_prefill_a8_effective is True
    assert config.direct_prefill_grouped_bf16_min_tokens == 0
    assert config.direct_prefill_grouped_bf16_effective is False
    assert load_calls == [str(direct_path.resolve())]

    direct_audit = overlay._direct_bf16_audit(spec)
    assert direct_audit == {
        "use_direct": True,
        "path": str(direct_path.resolve()),
        "sha256": expected_sha,
        "required_ops": ["ggml_moe_bf16_vec"],
        "registered_ops": op_status,
        "prefill_a8": {
            "environment": "SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS",
            "environment_value": "32",
            "enabled": True,
            "min_tokens": 32,
            "policy": overlay.DIRECT_PREFILL_A8_POLICY,
            "effective": True,
            "direct_candidate": True,
            "reference_effective": False,
            "shared_linear_effective": False,
            "residual_effective": False,
        },
        "prefill_grouped_bf16": {
            "environment": "SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS",
            "environment_value": None,
            "enabled": False,
            "min_tokens": 0,
            "policy": overlay.DIRECT_PREFILL_GROUPED_BF16_POLICY,
            "effective": False,
            "direct_candidate": True,
            "reference_effective": False,
            "shared_linear_effective": False,
            "residual_effective": False,
            "required_ops": [],
            "registered_ops": {},
        },
    }
    same_config = GGUFExpertOverlayConfig(spec)
    assert same_config.direct_bf16_library_sha256 == expected_sha
    assert load_calls == [str(direct_path.resolve())]

    direct_path.write_bytes(b"direct-v2")
    with pytest.raises(RuntimeError, match="changed on disk"):
        GGUFExpertOverlayConfig(spec)
    direct_path.write_bytes(b"direct-v1")

    other_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "direct_bf16_library": str(other_path)})
    with pytest.raises(RuntimeError, match="different direct BF16 library"):
        GGUFExpertOverlayConfig(other_spec)


def test_direct_bf16_library_fails_closed_on_missing_routed_op(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    direct_path = tmp_path / "direct.so"
    direct_path.touch()

    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_SHA256", None)
    monkeypatch.setattr(torch.ops, "load_library", lambda _: None)
    monkeypatch.setattr(
        overlay,
        "_direct_bf16_op_status",
        lambda: {
            "ggml_moe_bf16_vec": False,
            "ggml_mul_mat_vec_bf16": True,
        },
    )
    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "direct_bf16_library": str(direct_path)})
    with pytest.raises(RuntimeError, match="ggml_moe_bf16_vec"):
        GGUFExpertOverlayConfig(spec)
    other_path = tmp_path / "other-direct.so"
    other_path.touch()
    other_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "direct_bf16_library": str(other_path)})
    with pytest.raises(RuntimeError, match="different direct BF16 library"):
        GGUFExpertOverlayConfig(other_spec)


@pytest.mark.parametrize("raw_value", ("", "1", "31", "-1", "invalid"))
def test_overlay_config_rejects_invalid_direct_prefill_a8_env(tmp_path, monkeypatch, raw_value):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    monkeypatch.setenv("SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS", raw_value)
    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path)})
    with pytest.raises(ValueError, match="SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS"):
        GGUFExpertOverlayConfig(spec)


@pytest.mark.parametrize("raw_value", ("", "1", "-1", "invalid"))
def test_overlay_config_rejects_invalid_direct_prefill_grouped_bf16_env(
    tmp_path, monkeypatch, raw_value
):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    monkeypatch.setenv(
        "SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS", raw_value
    )
    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path)})
    with pytest.raises(
        ValueError,
        match="SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS",
    ):
        GGUFExpertOverlayConfig(spec)


def test_overlay_config_rejects_a8_and_grouped_prefill_together(
    tmp_path, monkeypatch
):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    monkeypatch.setenv("SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS", "32")
    monkeypatch.setenv(
        "SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS", "16"
    )
    spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path)})
    with pytest.raises(ValueError, match="mutually exclusive"):
        GGUFExpertOverlayConfig(spec)


def test_grouped_prefill_requires_registered_op(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    direct_path = tmp_path / "direct.so"
    direct_path.touch()
    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_SHA256", None)
    monkeypatch.setattr(torch.ops, "load_library", lambda _: None)
    monkeypatch.setattr(
        overlay,
        "_direct_bf16_op_status",
        lambda: {
            "ggml_moe_bf16_vec": True,
            "ggml_mul_mat_vec_bf16": True,
            "ggml_moe_bf16_grouped": False,
        },
    )
    monkeypatch.setenv(
        "SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS", "16"
    )
    spec = GGUFExpertOverlaySpec.from_extra(
        {"path": str(gguf_path), "direct_bf16_library": str(direct_path)}
    )
    with pytest.raises(RuntimeError, match="ggml_moe_bf16_grouped"):
        GGUFExpertOverlayConfig(spec)


def test_direct_bf16_shared_requires_linear_op(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    direct_path = tmp_path / "direct.so"
    direct_path.touch()

    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_PATH", None)
    monkeypatch.setattr(overlay, "_LOADED_DIRECT_BF16_LIBRARY_SHA256", None)
    monkeypatch.setattr(torch.ops, "load_library", lambda _: None)
    monkeypatch.setattr(
        overlay,
        "_direct_bf16_op_status",
        lambda: {
            "ggml_moe_bf16_vec": True,
            "ggml_mul_mat_vec_bf16": False,
        },
    )
    spec = GGUFExpertOverlaySpec.from_extra(
        {
            "path": str(gguf_path),
            "include_shared_expert": True,
            "direct_bf16_library": str(direct_path),
        }
    )
    with pytest.raises(RuntimeError, match="ggml_mul_mat_vec_bf16"):
        GGUFExpertOverlayConfig(spec)


def test_config_rejects_manual_direct_and_residual_combination(tmp_path):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    residual_path = tmp_path / "residual.so"
    residual_path.touch()
    direct_path = tmp_path / "direct.so"
    direct_path.touch()
    spec = GGUFExpertOverlaySpec(
        path=str(gguf_path),
        residual_q8_library=str(residual_path),
        direct_bf16_library=str(direct_path),
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        GGUFExpertOverlayConfig(spec)


def test_config_selects_shared_linear_only_with_explicit_flag(tmp_path, monkeypatch):
    class FakeLinear(torch.nn.Module):
        pass

    class FakeFusedMoE(torch.nn.Module):
        pass

    class FakeGGUFLinearMethod:
        def __init__(self, config):
            self.config = config

    class FakeUnquantizedLinearMethod:
        pass

    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    monkeypatch.setattr(overlay, "LinearBase", FakeLinear)
    monkeypatch.setattr(overlay, "GGUFLinearMethod", FakeGGUFLinearMethod)
    monkeypatch.setattr(overlay, "UnquantizedLinearMethod", FakeUnquantizedLinearMethod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.moe.fused_moe_triton",
        SimpleNamespace(FusedMoE=FakeFusedMoE),
    )

    disabled = GGUFExpertOverlayConfig(GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path)}))
    enabled = GGUFExpertOverlayConfig(
        GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "include_shared_expert": True})
    )
    assert disabled.use_direct_bf16 is False
    assert disabled.direct_bf16_library_sha256 is None
    assert disabled.direct_bf16_ops == []
    assert disabled.direct_prefill_a8_min_tokens == 0
    assert disabled.direct_prefill_a8_effective is False
    assert disabled.direct_prefill_grouped_bf16_min_tokens == 0
    assert disabled.direct_prefill_grouped_bf16_effective is False
    assert disabled.use_dequant_bf16_reference is False
    assert disabled.dequant_bf16_reference_ops is None
    assert disabled.dequant_bf16_reference_library_sha256 is None
    assert disabled.dequant_bf16_reference_required_ops == []
    assert disabled.correctness_only_reference is False
    assert disabled.performance_eligible is True
    target = FakeLinear()
    prefix = "model.layers.0.mlp.shared_expert.gate_up_proj"
    assert isinstance(disabled.get_quant_method(target, prefix), FakeUnquantizedLinearMethod)
    assert isinstance(enabled.get_quant_method(target, prefix), FakeGGUFLinearMethod)
    assert isinstance(
        enabled.get_quant_method(target, "mtp.layers.0.mlp.shared_expert.gate_up_proj"),
        FakeUnquantizedLinearMethod,
    )


def test_runtime_allows_inert_method_when_weight_path_is_absent(monkeypatch):
    from sglang.srt.configs.load_config import LoadFormat

    server_args = SimpleNamespace(
        tp_size=1,
        ep_size=1,
        pp_size=1,
        dp_size=1,
        ep_num_redundant_experts=0,
        init_expert_location="trivial",
        moe_a2a_backend="none",
        enable_eplb=False,
        kt_weight_path=None,
        kt_method="AMXINT4",
        weight_loader_disable_mmap=False,
    )
    load_config = SimpleNamespace(
        load_format=LoadFormat.AUTO,
        model_loader_extra_config={"gguf_expert_overlay": {}},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(overlay, "get_global_server_args", lambda: server_args)
    for name in list(overlay.os.environ):
        if name.startswith("KT_"):
            monkeypatch.delenv(name)
    audit = overlay._validate_runtime(load_config, torch.device("cuda:0"))
    assert audit["kt_runtime_enabled"] is False
    assert audit["kt_weight_path"] is None
    assert audit["inert_kt_method_default"] == "AMXINT4"


def test_identity_expert_map_audit(monkeypatch):
    import sglang.srt.eplb.expert_location as expert_location

    model_spec = _SUPPORTED_MODELS["qwen3_moe"]
    monkeypatch.setattr(
        expert_location,
        "get_global_expert_location_metadata",
        lambda: None,
    )
    implicit = overlay._validate_identity_expert_map(model_spec)
    assert implicit == {
        "mode": "implicit_identity",
        "identity": True,
        "stable": True,
    }

    mapping = torch.arange(model_spec.num_experts).repeat(model_spec.num_layers, 1)
    metadata = SimpleNamespace(
        physical_to_logical_map_cpu=mapping.clone(),
        physical_to_logical_map=mapping,
    )
    monkeypatch.setattr(
        expert_location,
        "get_global_expert_location_metadata",
        lambda: metadata,
    )
    explicit = overlay._validate_identity_expert_map(model_spec)
    assert explicit["mode"] == "trivial_identity"
    assert explicit["identity"] is True
    assert explicit["shape"] == [48, 128]


def test_qwen3_filter_exact_split_set():
    model_spec = _SUPPORTED_MODELS["qwen3_moe"]
    weight_filter = RoutedExpertWeightFilter(model_spec)
    passed = _consume_filter(
        weight_filter,
        _split_hf_names(model_spec),
        passed_names=("model.embed_tokens.weight",),
    )
    weight_filter.validate_complete()
    assert passed == ["model.embed_tokens.weight"]
    assert weight_filter.skipped_count == 48 * 128 * 3


def test_qwen35_filter_default_preserves_mtp_and_shared():
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    weight_filter = RoutedExpertWeightFilter(model_spec)
    passed_names = (
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    )
    passed = _consume_filter(
        weight_filter,
        _fused_hf_names(model_spec),
        passed_names=passed_names,
    )
    weight_filter.validate_complete()
    assert passed == list(passed_names)
    assert weight_filter.skipped_count == 40 * 2
    assert weight_filter.shared_skipped_count == 0


def test_qwen35_filter_explicit_shared_skips_exact_120_and_preserves_router_mtp():
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    weight_filter = RoutedExpertWeightFilter(model_spec, include_shared_expert=True)
    passed_names = (
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.gate.weight",
    )
    passed = _consume_filter(
        weight_filter,
        [*_fused_hf_names(model_spec), *_shared_hf_names(model_spec)],
        passed_names=passed_names,
    )
    weight_filter.validate_complete()
    assert passed == list(passed_names)
    assert weight_filter.skipped_count == 40 * 2
    assert weight_filter.shared_skipped_count == 40 * 3


def test_shared_filter_rejects_missing_and_unexpected_projection_names():
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    routed = list(_fused_hf_names(model_spec))
    shared = list(_shared_hf_names(model_spec))
    missing_filter = RoutedExpertWeightFilter(model_spec, include_shared_expert=True)
    _consume_filter(missing_filter, [*routed, *shared[:-1]])
    with pytest.raises(ValueError, match="shared expert skip set mismatch"):
        missing_filter.validate_complete()

    unexpected_filter = RoutedExpertWeightFilter(model_spec, include_shared_expert=True)
    with pytest.raises(ValueError, match="Unexpected shared HF"):
        _consume_filter(
            unexpected_filter,
            ("model.language_model.layers.0.mlp.shared_expert." "gate_up_proj.weight",),
        )


def test_filter_rejects_missing_and_unexpected_routed_names():
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    names = list(_fused_hf_names(model_spec))
    missing_filter = RoutedExpertWeightFilter(model_spec)
    _consume_filter(missing_filter, names[:-1])
    with pytest.raises(ValueError, match="skip set mismatch"):
        missing_filter.validate_complete()

    unexpected_filter = RoutedExpertWeightFilter(model_spec)
    with pytest.raises(ValueError, match="Unexpected routed HF"):
        _consume_filter(
            unexpected_filter,
            ("model.language_model.layers.0.mlp.experts." "gate_up_proj.weight",),
        )


def test_layer_plan_accepts_q4_q6_and_exact_shapes():
    model_spec = _SUPPORTED_MODELS["qwen3_moe"]
    plans = _build_layer_plans(_fake_gguf_tensors(model_spec), model_spec)
    assert len(plans) == 48
    assert plans[0].w13_qtype == Q4_K
    assert plans[0].w2_qtype == Q6_K
    assert plans[0].w13_shape == (128, 1536, 1152)
    assert plans[0].w2_shape == (128, 2048, 630)
    assert plans[1].w2_shape == (128, 2048, 432)


def test_layer_plan_rejects_bad_shape():
    model_spec = _SUPPORTED_MODELS["qwen3_moe"]
    tensors = _fake_gguf_tensors(model_spec)
    tensors[0].data.shape = (128, 768, 1151)
    with pytest.raises(ValueError, match="packed shape mismatch"):
        _build_layer_plans(tensors, model_spec)


def test_layer_plan_rejects_bad_qtype():
    model_spec = _SUPPORTED_MODELS["qwen3_moe"]
    tensors = _fake_gguf_tensors(model_spec)
    tensors[0].tensor_type = 8
    with pytest.raises(ValueError, match="gate/up qtype mismatch"):
        _build_layer_plans(tensors, model_spec)


def test_shared_layer_plan_accepts_native_q8_q6_and_exact_shapes():
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    plans = _build_shared_layer_plans(_fake_shared_gguf_tensors(model_spec), model_spec)
    assert len(plans) == 40
    assert plans[0].qtype == Q8_0
    assert plans[0].w13_shape == (1024, 2176)
    assert plans[0].w2_shape == (2048, 544)
    assert plans[0].router_bytes == 8192
    assert plans[1].qtype == Q6_K
    assert plans[1].w13_shape == (1024, 1680)
    assert plans[1].w2_shape == (2048, 420)


def test_shared_layer_plan_rejects_mixed_projection_qtype_and_non_f32_router():
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    tensors = _fake_shared_gguf_tensors(model_spec)
    tensors[1].tensor_type = Q6_K
    with pytest.raises(ValueError, match="shared projection qtype mismatch"):
        _build_shared_layer_plans(tensors, model_spec)

    tensors = _fake_shared_gguf_tensors(model_spec)
    tensors[3].tensor_type = Q8_0
    with pytest.raises(ValueError, match="must remain F32 metadata"):
        _build_shared_layer_plans(tensors, model_spec)


def test_finalize_audits_zero_routed_bf16_and_pointer_stability(tmp_path):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    audit_path = tmp_path / "audit.json"
    overlay_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "audit_path": str(audit_path)})
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]

    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    packed = torch.nn.Parameter(torch.empty((256, 2, 2), dtype=torch.uint8), requires_grad=False)
    model.experts.register_parameter("w13_qweight", packed)
    record = _make_pointer_record("experts.w13_qweight", packed)

    weight_filter = RoutedExpertWeightFilter(model_spec)
    _consume_filter(weight_filter, _fused_hf_names(model_spec))
    state = GGUFExpertOverlayLoadState(
        overlay_spec=overlay_spec,
        model_spec=model_spec,
        gguf_architecture="qwen35moe",
        weight_filter=weight_filter,
        pointer_records=[record],
        target_prefixes=["experts"],
        shared_target_prefixes=[],
        layer_audits=[],
        shared_layer_audits=[],
        total_packed_bytes=packed.numel(),
        total_shared_packed_bytes=0,
        runtime_audit={"kt_runtime_enabled": False},
    )
    audit = state.finalize(model)
    assert audit["full_routed_bf16_materialization"] == 0
    assert audit["hf_routed_weights_skipped"] == 80
    assert audit["direct_bf16"] == {
        "use_direct": False,
        "path": None,
        "sha256": None,
        "required_ops": [],
        "registered_ops": {},
        "prefill_a8": {
            "environment": "SGLANG_GGUF_DIRECT_PREFILL_A8_MIN_TOKENS",
            "environment_value": None,
            "enabled": False,
            "min_tokens": 0,
            "policy": overlay.DIRECT_PREFILL_A8_POLICY,
            "effective": False,
            "direct_candidate": False,
            "reference_effective": False,
            "shared_linear_effective": False,
            "residual_effective": False,
        },
        "prefill_grouped_bf16": {
            "environment": "SGLANG_GGUF_DIRECT_PREFILL_GROUPED_BF16_MIN_TOKENS",
            "environment_value": None,
            "enabled": False,
            "min_tokens": 0,
            "policy": overlay.DIRECT_PREFILL_GROUPED_BF16_POLICY,
            "effective": False,
            "direct_candidate": False,
            "reference_effective": False,
            "shared_linear_effective": False,
            "residual_effective": False,
            "required_ops": [],
            "registered_ops": {},
        },
    }
    assert audit["dequant_bf16_reference"] == {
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
    assert audit["runtime"]["dequant_bf16_reference"] == audit["dequant_bf16_reference"]
    assert audit["include_shared_expert"] is False
    assert audit["hf_shared_projection_weights_skipped"] == 0
    assert audit["full_shared_projection_bf16_materialization"] is None
    assert audit["full_shared_projection_bf16_materialization_audited"] is False
    assert json.loads(audit_path.read_text()) == audit

    replacement = torch.nn.Parameter(torch.empty_like(packed), requires_grad=False)
    model.experts.register_parameter("w13_qweight", replacement)
    with pytest.raises(RuntimeError, match="changed after HF load"):
        _validate_pointer_stability(model, [record])


def test_finalize_explicit_shared_audits_zero_float_and_exact_skip(tmp_path):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    overlay_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "include_shared_expert": True})
    model_spec = _SUPPORTED_MODELS["qwen3_5_moe"]
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].mlp = torch.nn.Module()
    model.model.layers[0].mlp.shared_expert = torch.nn.Module()
    model.model.layers[0].mlp.shared_expert.gate_up_proj = torch.nn.Module()
    packed = torch.nn.Parameter(torch.empty((2, 2), dtype=torch.uint8), requires_grad=False)
    model.model.layers[0].mlp.shared_expert.gate_up_proj.register_parameter("qweight", packed)
    name = "model.layers.0.mlp.shared_expert.gate_up_proj.qweight"
    record = _make_pointer_record(name, packed)

    weight_filter = RoutedExpertWeightFilter(model_spec, include_shared_expert=True)
    _consume_filter(
        weight_filter,
        [*_fused_hf_names(model_spec), *_shared_hf_names(model_spec)],
    )
    state = GGUFExpertOverlayLoadState(
        overlay_spec=overlay_spec,
        model_spec=model_spec,
        gguf_architecture="qwen35moe",
        weight_filter=weight_filter,
        pointer_records=[record],
        target_prefixes=[],
        shared_target_prefixes=["model.layers.0.mlp.shared_expert.gate_up_proj"],
        layer_audits=[],
        shared_layer_audits=[{"layer_id": 0}],
        total_packed_bytes=0,
        total_shared_packed_bytes=packed.numel(),
        runtime_audit={"kt_runtime_enabled": False},
    )
    audit = state.finalize(model)
    assert audit["include_shared_expert"] is True
    assert audit["hf_shared_projection_weights_skipped"] == 120
    assert audit["packed_shared_expert_projection_bytes"] == packed.numel()
    assert audit["full_shared_projection_bf16_materialization"] == 0
    assert audit["full_shared_projection_bf16_materialization_audited"] is True
    assert audit["shared_expert_bf16_bytes"] == 0

    model.model.layers[0].mlp.shared_expert.gate_up_proj.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16)),
    )
    with pytest.raises(RuntimeError, match="shared floating-point"):
        state.finalize(model)


def test_prepare_materializes_final_parameters_with_mock_reader(tmp_path, monkeypatch):
    class FakeGGUFMethod:
        pass

    class FakeFusedMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_id = 0
            self.num_experts = 1
            self.num_local_experts = 1
            self.num_fused_shared_experts = 0
            self.moe_ep_size = 1
            self.moe_tp_size = 1
            self.quant_method = FakeGGUFMethod()
            self.register_parameter(
                "w13_qweight",
                torch.nn.parameter.UninitializedParameter(requires_grad=False),
            )
            self.register_parameter(
                "w2_qweight",
                torch.nn.parameter.UninitializedParameter(requires_grad=False),
            )
            self.w13_qweight.data_container = []
            self.w2_qweight.data_container = []
            self.register_parameter(
                "w13_qweight_type",
                torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False),
            )
            self.register_parameter(
                "w2_qweight_type",
                torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False),
            )

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].mlp = torch.nn.Module()
    model.model.layers[0].mlp.experts = FakeFusedMoE()

    tiny_spec = overlay._SupportedModelSpec(
        model_type="qwen3_moe",
        gguf_architecture="fake_arch",
        hf_filter_mode="split",
        num_layers=1,
        num_experts=1,
        hidden_size=1,
        intermediate_size=1,
        shared_intermediate_size=0,
    )
    gate = SimpleNamespace(data=np.array([[[1]]], dtype=np.uint8))
    up = SimpleNamespace(data=np.array([[[2]]], dtype=np.uint8))
    down = SimpleNamespace(data=np.array([[[3]]], dtype=np.uint8))
    plan = overlay._LayerPlan(
        layer_id=0,
        gate=gate,
        up=up,
        down=down,
        w13_qtype=Q4_K,
        w2_qtype=Q6_K,
        w13_shape=(1, 2, 1),
        w2_shape=(1, 1, 1),
        gate_bytes=1,
        up_bytes=1,
        down_bytes=1,
    )
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    overlay_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path)})

    import gguf

    monkeypatch.setattr(
        overlay,
        "_validate_runtime",
        lambda *args: {"kt_runtime_enabled": False},
    )
    monkeypatch.setattr(overlay, "_resolve_supported_model", lambda _: tiny_spec)
    monkeypatch.setattr(overlay, "_read_gguf_architecture", lambda _: "fake_arch")
    monkeypatch.setattr(overlay, "_build_layer_plans", lambda *_: [plan])
    monkeypatch.setattr(overlay, "GGUFMoEMethod", FakeGGUFMethod)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.moe.fused_moe_triton",
        SimpleNamespace(FusedMoE=FakeFusedMoE),
    )
    monkeypatch.setattr(gguf, "GGUFReader", lambda *args, **kwargs: SimpleNamespace(tensors=[]))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)

    state = prepare_gguf_expert_overlay(
        model=model,
        model_config=object(),
        load_config=object(),
        target_device=torch.device("cpu"),
        overlay_spec=overlay_spec,
    )
    experts = model.model.layers[0].mlp.experts
    assert experts.w13_qweight.tolist() == [[[1], [2]]]
    assert experts.w2_qweight.tolist() == [[[3]]]
    assert experts.w13_qweight_type.weight_type == Q4_K
    assert experts.w2_qweight_type.weight_type == Q6_K
    assert state.total_packed_bytes == 3


def test_prepare_explicit_shared_materializes_merged_packed_weights(tmp_path, monkeypatch):
    class FakeGGUFMethod:
        pass

    class FakeGGUFLinearMethod:
        pass

    class FakeFusedMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_id = 0
            self.num_experts = 1
            self.num_local_experts = 1
            self.num_fused_shared_experts = 0
            self.moe_ep_size = 1
            self.moe_tp_size = 1
            self.quant_method = FakeGGUFMethod()
            for name in ("w13_qweight", "w2_qweight"):
                parameter = torch.nn.parameter.UninitializedParameter(requires_grad=False)
                parameter.data_container = []
                self.register_parameter(name, parameter)
            for name in ("w13_qweight_type", "w2_qweight_type"):
                self.register_parameter(
                    name,
                    torch.nn.Parameter(torch.empty(1, dtype=torch.uint8), requires_grad=False),
                )

    class FakeLinear(torch.nn.Module):
        def __init__(self, input_size, output_size, qtype_shards):
            super().__init__()
            self.input_size = input_size
            self.output_size = output_size
            self.bias = None
            self.quant_method = FakeGGUFLinearMethod()
            qweight = torch.nn.parameter.UninitializedParameter(requires_grad=False)
            qweight.data_container = []
            qweight.shard_id = []
            qweight.shard_id_map = {}
            self.register_parameter("qweight", qweight)
            qweight_type = torch.nn.Parameter(torch.empty(qtype_shards, dtype=torch.uint8), requires_grad=False)
            qweight_type.shard_weight_type = {}
            self.register_parameter("qweight_type", qweight_type)

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].mlp = torch.nn.Module()
    model.model.layers[0].mlp.experts = FakeFusedMoE()
    model.model.layers[0].mlp.shared_expert = torch.nn.Module()
    model.model.layers[0].mlp.shared_expert.gate_up_proj = FakeLinear(1, 2, 2)
    model.model.layers[0].mlp.shared_expert.down_proj = FakeLinear(1, 1, 1)

    tiny_spec = overlay._SupportedModelSpec(
        model_type="qwen3_5_moe",
        gguf_architecture="fake_arch",
        hf_filter_mode="fused",
        num_layers=1,
        num_experts=1,
        hidden_size=1,
        intermediate_size=1,
        shared_intermediate_size=1,
    )
    routed_plan = overlay._LayerPlan(
        layer_id=0,
        gate=SimpleNamespace(data=np.array([[[1]]], dtype=np.uint8)),
        up=SimpleNamespace(data=np.array([[[2]]], dtype=np.uint8)),
        down=SimpleNamespace(data=np.array([[[3]]], dtype=np.uint8)),
        w13_qtype=Q4_K,
        w2_qtype=Q6_K,
        w13_shape=(1, 2, 1),
        w2_shape=(1, 1, 1),
        gate_bytes=1,
        up_bytes=1,
        down_bytes=1,
    )
    shared_plan = overlay._SharedLayerPlan(
        layer_id=0,
        gate=SimpleNamespace(data=np.array([[4]], dtype=np.uint8)),
        up=SimpleNamespace(data=np.array([[5]], dtype=np.uint8)),
        down=SimpleNamespace(data=np.array([[6]], dtype=np.uint8)),
        router=SimpleNamespace(name="blk.0.ffn_gate_inp_shexp.weight"),
        qtype=Q8_0,
        w13_shape=(2, 1),
        w2_shape=(1, 1),
        gate_bytes=1,
        up_bytes=1,
        down_bytes=1,
        router_bytes=4,
    )
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    overlay_spec = GGUFExpertOverlaySpec.from_extra({"path": str(gguf_path), "include_shared_expert": True})

    import gguf

    monkeypatch.setattr(
        overlay,
        "_validate_runtime",
        lambda *args: {"kt_runtime_enabled": False},
    )
    monkeypatch.setattr(overlay, "_resolve_supported_model", lambda _: tiny_spec)
    monkeypatch.setattr(overlay, "_read_gguf_architecture", lambda _: "fake_arch")
    monkeypatch.setattr(overlay, "_build_layer_plans", lambda *_: [routed_plan])
    monkeypatch.setattr(overlay, "_build_shared_layer_plans", lambda *_: [shared_plan])
    monkeypatch.setattr(overlay, "GGUFMoEMethod", FakeGGUFMethod)
    monkeypatch.setattr(overlay, "GGUFLinearMethod", FakeGGUFLinearMethod)
    monkeypatch.setattr(overlay, "LinearBase", FakeLinear)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.moe.fused_moe_triton",
        SimpleNamespace(FusedMoE=FakeFusedMoE),
    )
    monkeypatch.setattr(gguf, "GGUFReader", lambda *args, **kwargs: SimpleNamespace(tensors=[]))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)

    state = prepare_gguf_expert_overlay(
        model=model,
        model_config=object(),
        load_config=object(),
        target_device=torch.device("cpu"),
        overlay_spec=overlay_spec,
    )
    shared = model.model.layers[0].mlp.shared_expert
    assert shared.gate_up_proj.qweight.tolist() == [[4], [5]]
    assert shared.down_proj.qweight.tolist() == [[6]]
    assert shared.gate_up_proj.qweight.shard_id == []
    assert shared.gate_up_proj.qweight_type.weight_type == Q8_0
    assert shared.down_proj.qweight_type.weight_type == Q8_0
    assert state.total_packed_bytes == 3
    assert state.total_shared_packed_bytes == 3
    assert len(state.pointer_records) == 4


def test_default_loader_calls_prepare_filter_and_finalize_in_order(tmp_path, monkeypatch):
    gguf_path = tmp_path / "experts.gguf"
    gguf_path.touch()
    load_config = LoadConfig(
        load_format="auto",
        model_loader_extra_config={"gguf_expert_overlay": {"path": str(gguf_path)}},
    )
    loader = DefaultModelLoader(load_config)
    events = []
    model = torch.nn.Module()

    class FakeState:
        def filter_hf_weights(self, weights):
            events.append("filter")
            yield from weights

        def finalize(self, finalized_model):
            assert finalized_model is model
            events.append("finalize")

    def fake_initialize(model_config, actual_load_config):
        assert actual_load_config is load_config
        events.append("initialize")
        return model

    def fake_prepare(**kwargs):
        assert kwargs["model"] is model
        assert kwargs["load_config"] is load_config
        assert kwargs["target_device"] == torch.device("cpu")
        events.append("prepare")
        return FakeState()

    def fake_load_weights_and_postprocess(loaded_model, weights, target_device):
        assert loaded_model is model
        assert target_device == torch.device("cpu")
        assert list(weights)[0][0] == "model.embed_tokens.weight"
        events.append("load")

    monkeypatch.setattr(loader_module, "_initialize_model", fake_initialize)
    monkeypatch.setattr(overlay, "prepare_gguf_expert_overlay", fake_prepare)
    monkeypatch.setattr(
        loader,
        "_get_all_weights",
        lambda *args: iter([("model.embed_tokens.weight", torch.empty(0))]),
    )
    monkeypatch.setattr(
        loader,
        "load_weights_and_postprocess",
        fake_load_weights_and_postprocess,
    )

    result = loader.load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert result is model
    assert events == ["initialize", "prepare", "filter", "load", "finalize"]
