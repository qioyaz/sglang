from types import SimpleNamespace

import pytest
import torch
from gguf import GGMLQuantizationType as WeightType

import sglang.srt.layers.quantization.gguf as gguf_module


def _fail_if_called(*args, **kwargs):
    raise AssertionError("CUDA operation must not be called")


def _moe_inputs(num_tokens: int):
    hidden_size = 4
    intermediate_size = 2
    num_experts = 2
    top_k = 2
    x = torch.arange(num_tokens * hidden_size, dtype=torch.float32).reshape(num_tokens, hidden_size)
    w1 = torch.empty(num_experts, 2 * intermediate_size, 1)
    w2 = torch.empty(num_experts, hidden_size, 1)
    topk_weights = torch.full((num_tokens, top_k), 1.0 / top_k)
    topk_ids = torch.arange(num_tokens * top_k, dtype=torch.int64).reshape(num_tokens, top_k) % num_experts
    return x, w1, w2, topk_weights, topk_ids


def _packed_direct_moe_inputs(
    num_tokens: int,
    qweight_type: WeightType = WeightType.Q4_K,
    qweight_type2: WeightType = WeightType.Q6_K,
):
    hidden_size = 256
    intermediate_size = 256
    num_experts = 2
    top_k = 2
    w13_block, w13_bytes = gguf_module._DIRECT_PREFILL_A8_PACKING[int(qweight_type)]
    w2_block, w2_bytes = gguf_module._DIRECT_PREFILL_A8_PACKING[int(qweight_type2)]
    x = torch.arange(num_tokens * hidden_size, dtype=torch.float32).reshape(num_tokens, hidden_size)
    x = x.to(torch.bfloat16).contiguous()
    w1 = torch.empty(
        num_experts,
        2 * intermediate_size,
        hidden_size // w13_block * w13_bytes,
        dtype=torch.uint8,
    )
    w2 = torch.empty(
        num_experts,
        hidden_size,
        intermediate_size // w2_block * w2_bytes,
        dtype=torch.uint8,
    )
    topk_weights = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32)
    topk_ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32).reshape(num_tokens, top_k)
        % num_experts
    )
    return x, w1, w2, topk_weights, topk_ids


def _install_sum_mock(monkeypatch):
    def fake_moe_sum(input_tensor, output_tensor):
        output_tensor.copy_(input_tensor.sum(dim=1))

    monkeypatch.setattr(gguf_module, "moe_sum", fake_moe_sum, raising=False)


def _pretend_cpu_tensors_are_cuda(monkeypatch):
    monkeypatch.setattr(
        torch.Tensor,
        "is_cuda",
        property(lambda self: True),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(cuda_stream=12345),
    )


def test_empty_input_returns_without_calling_any_op(monkeypatch):
    for name in (
        "silu_and_mul",
        "gelu_and_mul",
        "_align_moe_block_size",
        "moe_sum",
        "ggml_moe_a8",
        "ggml_moe_a8_vec",
    ):
        monkeypatch.setattr(gguf_module, name, _fail_if_called, raising=False)

    x, w1, w2, topk_weights, topk_ids = _moe_inputs(0)
    output = gguf_module.fused_moe_gguf(
        x=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation="silu",
    )

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device


@pytest.mark.parametrize(
    ("activation", "activation_name"),
    (("silu", "silu_and_mul"), ("gelu", "gelu_and_mul")),
)
def test_activation_receives_input_before_output(monkeypatch, activation, activation_name):
    calls = []

    def fake_activation(input_tensor, out=None):
        calls.append((input_tensor.shape, out.shape if out is not None else None))
        assert out is not None
        assert input_tensor.shape[-1] == 2 * out.shape[-1]
        out.copy_(input_tensor[..., : out.shape[-1]])
        return out

    def fake_moe_vec(input_tensor, weight, topk_ids, top_k, qtype, row, tokens):
        del weight, topk_ids, qtype
        return torch.ones((tokens * top_k, row), dtype=input_tensor.dtype, device=input_tensor.device)

    for name in ("silu_and_mul", "gelu_and_mul"):
        monkeypatch.setattr(
            gguf_module,
            name,
            fake_activation if name == activation_name else _fail_if_called,
            raising=False,
        )
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", fake_moe_vec, raising=False)
    _install_sum_mock(monkeypatch)

    x, w1, w2, topk_weights, topk_ids = _moe_inputs(1)
    output = gguf_module.fused_moe_gguf(
        x=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation=activation,
    )

    assert calls == [(torch.Size([2, 4]), torch.Size([2, 2]))]
    assert output.shape == x.shape


def test_strict_cuda_block_size_map():
    assert gguf_module._get_moe_block_size(int(WeightType.Q4_K)) == 4
    assert gguf_module._get_moe_block_size(int(WeightType.Q6_K)) == 4
    with pytest.raises(NotImplementedError, match="block-size"):
        gguf_module._get_moe_block_size(int(WeightType.Q5_K))
    with pytest.raises(NotImplementedError, match="block-size"):
        gguf_module._get_moe_block_size(255)


def test_alignment_wrapper_calls_raw_eight_argument_op(monkeypatch):
    calls = []

    def fake_raw(*args):
        (
            topk_ids,
            num_expert_ids,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            stable,
        ) = args
        calls.append((topk_ids.shape, num_expert_ids, block_size, stable))
        assert sorted_ids.shape == (8,)
        assert expert_ids.shape == (2,)
        assert cumsum_buffer.shape == (4,)
        num_tokens_post_pad.fill_(topk_ids.numel())

    monkeypatch.setattr(gguf_module, "sgl_moe_align_block_size", fake_raw)
    topk_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    sorted_ids, expert_ids, num_tokens_post_pad = gguf_module._align_moe_block_size(topk_ids, 4, 2)
    assert calls == [(torch.Size([1, 2]), 3, 4, True)]
    assert sorted_ids.shape == (8,)
    assert expert_ids.shape == (2,)
    assert num_tokens_post_pad.item() == 2


def test_mmq_uses_three_argument_alignment_wrapper(monkeypatch):
    align_calls = []
    mmq_calls = []

    def fake_align(topk_ids, block_size, num_experts):
        align_calls.append((topk_ids.shape, block_size, num_experts))
        num_routes = topk_ids.numel()
        return (
            torch.empty(num_routes, dtype=torch.int32),
            torch.empty(1, dtype=torch.int32),
            torch.tensor([num_routes], dtype=torch.int32),
        )

    def fake_moe_a8(
        input_tensor,
        weight,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        qtype,
        row,
        top_k,
        tokens,
    ):
        del weight, sorted_token_ids, expert_ids, num_tokens_post_padded, qtype
        mmq_calls.append((top_k, tokens, row))
        return torch.ones((tokens * top_k, row), dtype=input_tensor.dtype, device=input_tensor.device)

    def fake_activation(input_tensor, out=None):
        assert out is not None
        out.copy_(input_tensor[..., : out.shape[-1]])
        return out

    monkeypatch.setattr(gguf_module, "_align_moe_block_size", fake_align, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8", fake_moe_a8, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "silu_and_mul", fake_activation, raising=False)
    _install_sum_mock(monkeypatch)

    x, w1, w2, topk_weights, topk_ids = _moe_inputs(65)
    output = gguf_module.fused_moe_gguf(
        x=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation="silu",
    )

    assert align_calls == [(torch.Size([65, 2]), 4, 2)]
    assert mmq_calls == [(2, 65, 4), (1, 130, 4)]
    assert output.shape == x.shape


@pytest.mark.parametrize("num_tokens", (1, 65))
def test_residual_q8_forces_vec_kernel_for_decode_and_prefill(monkeypatch, num_tokens):
    calls = []

    def fake_residual(input_tensor, weight, topk_ids, top_k, qtype, row, tokens):
        del weight, topk_ids
        calls.append((top_k, qtype, row, tokens, input_tensor.shape[0]))
        return torch.ones(
            (tokens * top_k, row),
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )

    def fake_activation(input_tensor, out=None):
        assert out is not None
        out.copy_(input_tensor[..., : out.shape[-1]])
        return out

    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_moe_a8_vec_residual",
        fake_residual,
        raising=False,
    )
    monkeypatch.setattr(gguf_module, "ggml_moe_a8", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "_align_moe_block_size", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "silu_and_mul", fake_activation, raising=False)
    _install_sum_mock(monkeypatch)

    x, w1, w2, topk_weights, topk_ids = _moe_inputs(num_tokens)
    output = gguf_module.fused_moe_gguf(
        x=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation="silu",
        use_residual_q8=True,
    )

    assert calls == [
        (2, int(WeightType.Q4_K), 4, num_tokens, num_tokens),
        (1, int(WeightType.Q6_K), 4, num_tokens * 2, num_tokens * 2),
    ]
    assert output.shape == x.shape


def test_residual_q8_rejects_unsupported_qtype(monkeypatch):
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_moe_a8_vec_residual",
        _fail_if_called,
        raising=False,
    )
    x, w1, w2, topk_weights, topk_ids = _moe_inputs(1)
    with pytest.raises(NotImplementedError, match="Q4_K/Q6_K"):
        gguf_module.fused_moe_gguf(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=int(WeightType.Q5_K),
            qweight_type2=int(WeightType.Q6_K),
            activation="silu",
            use_residual_q8=True,
        )


def test_direct_bf16_applies_route_weights_inside_down_projection(monkeypatch):
    calls = []
    observed_route_weights = []

    def fake_direct(input_tensor, weight, topk_ids, route_weights, top_k, qtype, row, tokens):
        assert topk_ids.is_contiguous()
        calls.append((input_tensor.shape, weight.shape, top_k, qtype, row, tokens))
        if route_weights is None:
            return torch.ones(
                (tokens * top_k, row),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
        assert route_weights.is_contiguous()
        observed_route_weights.append(route_weights.clone())
        return route_weights.reshape(-1, 1).expand(tokens * top_k, row).to(input_tensor.dtype)

    def fake_activation(input_tensor, out=None):
        assert out is not None
        out.copy_(input_tensor[..., : out.shape[-1]])
        return out

    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_moe_bf16_vec",
        fake_direct,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_moe_a8_vec_residual",
        _fail_if_called,
        raising=False,
    )
    monkeypatch.setattr(gguf_module, "ggml_moe_a8", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "_align_moe_block_size", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "silu_and_mul", fake_activation, raising=False)
    _install_sum_mock(monkeypatch)

    x, w1, w2, _, _ = _moe_inputs(1)
    x = x.to(torch.bfloat16)
    topk_ids = torch.tensor([[0, -1, 1, -1]], dtype=torch.int32)[:, ::2]
    topk_weights = torch.tensor([[0.25, -1.0, 0.75, -1.0]], dtype=torch.float32)[:, ::2]
    assert not topk_ids.is_contiguous()
    assert not topk_weights.is_contiguous()
    output = gguf_module.fused_moe_gguf(
        x=x,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation="silu",
        use_direct_bf16=True,
    )

    assert calls == [
        (torch.Size([1, 4]), torch.Size([2, 4, 1]), 2, int(WeightType.Q4_K), 4, 1),
        (torch.Size([2, 2]), torch.Size([2, 4, 1]), 1, int(WeightType.Q6_K), 4, 2),
    ]
    assert len(observed_route_weights) == 1
    torch.testing.assert_close(observed_route_weights[0], topk_weights)
    torch.testing.assert_close(output, torch.ones_like(output))


def test_direct_bf16_empty_input_returns_without_calling_op(monkeypatch):
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_moe_bf16_vec",
        _fail_if_called,
        raising=False,
    )
    x, w1, w2, topk_weights, topk_ids = _moe_inputs(0)
    output = gguf_module.fused_moe_gguf(
        x=x.to(torch.bfloat16),
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids.to(torch.int32),
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation="silu",
        use_direct_bf16=True,
    )
    assert output.shape == x.shape
    assert output.dtype == torch.bfloat16


def test_direct_bf16_rejects_unsupported_qtype_and_dtype(monkeypatch):
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_moe_bf16_vec",
        _fail_if_called,
        raising=False,
    )
    x, w1, w2, topk_weights, topk_ids = _moe_inputs(1)
    with pytest.raises(NotImplementedError, match="Q4_K/Q6_K"):
        gguf_module.fused_moe_gguf(
            x=x.to(torch.bfloat16),
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=int(WeightType.Q5_K),
            qweight_type2=int(WeightType.Q6_K),
            activation="silu",
            use_direct_bf16=True,
        )
    with pytest.raises(ValueError, match="bfloat16"):
        gguf_module.fused_moe_gguf(
            x=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=int(WeightType.Q4_K),
            qweight_type2=int(WeightType.Q6_K),
            activation="silu",
            use_direct_bf16=True,
        )


@pytest.mark.parametrize(
    ("num_tokens", "expected_branch"),
    ((1, "direct"), (31, "direct"), (32, "vec"), (64, "vec"), (65, "grouped")),
)
def test_direct_prefill_a8_threshold_dispatch_is_fail_closed(
    monkeypatch,
    num_tokens,
    expected_branch,
):
    _pretend_cpu_tensors_are_cuda(monkeypatch)
    calls = []

    def fake_direct(input_tensor, weight, topk_ids, route_weights, top_k, qtype, row, tokens):
        del weight, topk_ids, route_weights
        calls.append(("direct", qtype, top_k, tokens))
        return torch.ones((tokens * top_k, row), dtype=input_tensor.dtype)

    def fake_vec(input_tensor, weight, topk_ids, top_k, qtype, row, tokens):
        del weight, topk_ids
        calls.append(("vec", qtype, top_k, tokens))
        return torch.ones((tokens * top_k, row), dtype=input_tensor.dtype)

    def fake_grouped(
        input_tensor,
        weight,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        qtype,
        row,
        top_k,
        tokens,
    ):
        del weight, sorted_token_ids, expert_ids, num_tokens_post_padded
        calls.append(("grouped", qtype, top_k, tokens))
        return torch.ones((tokens * top_k, row), dtype=input_tensor.dtype)

    def fake_align(topk_ids, block_size, num_experts):
        calls.append(("align", block_size, num_experts, topk_ids.shape[0]))
        return (
            torch.empty(topk_ids.numel(), dtype=torch.int32),
            torch.empty(1, dtype=torch.int32),
            torch.tensor([topk_ids.numel()], dtype=torch.int32),
        )

    def fake_activation(input_tensor, out=None):
        assert out is not None
        out.copy_(input_tensor[..., : out.shape[-1]])
        return out

    monkeypatch.setattr(torch.ops.sgl_kernel, "ggml_moe_bf16_vec", fake_direct, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", fake_vec, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8", fake_grouped, raising=False)
    monkeypatch.setattr(gguf_module, "_align_moe_block_size", fake_align, raising=False)
    monkeypatch.setattr(gguf_module, "silu_and_mul", fake_activation, raising=False)
    _install_sum_mock(monkeypatch)

    inputs = _packed_direct_moe_inputs(num_tokens)
    output = gguf_module.fused_moe_gguf(
        x=inputs[0],
        w1=inputs[1],
        w2=inputs[2],
        topk_weights=inputs[3],
        topk_ids=inputs[4],
        qweight_type=int(WeightType.Q4_K),
        qweight_type2=int(WeightType.Q6_K),
        activation="silu",
        use_direct_bf16=True,
        direct_prefill_a8_min_tokens=32,
    )

    assert output.shape == (num_tokens, 256)
    branches = [call[0] for call in calls]
    if expected_branch == "grouped":
        assert branches == ["align", "grouped", "grouped"]
    else:
        assert branches == [expected_branch, expected_branch]


@pytest.mark.parametrize(
    ("qweight_type", "qweight_type2"),
    (
        (WeightType.Q4_K, WeightType.Q4_K),
        (WeightType.Q4_K, WeightType.Q6_K),
        (WeightType.Q6_K, WeightType.Q4_K),
        (WeightType.Q6_K, WeightType.Q6_K),
    ),
)
def test_direct_prefill_a8_preserves_each_routed_qtype(monkeypatch, qweight_type, qweight_type2):
    _pretend_cpu_tensors_are_cuda(monkeypatch)
    observed_qtypes = []

    def fake_vec(input_tensor, weight, topk_ids, top_k, qtype, row, tokens):
        del weight, topk_ids
        observed_qtypes.append(qtype)
        return torch.ones((tokens * top_k, row), dtype=input_tensor.dtype)

    def fake_activation(input_tensor, out=None):
        assert out is not None
        out.copy_(input_tensor[..., : out.shape[-1]])
        return out

    monkeypatch.setattr(torch.ops.sgl_kernel, "ggml_moe_bf16_vec", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", fake_vec, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "_align_moe_block_size", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "silu_and_mul", fake_activation, raising=False)
    _install_sum_mock(monkeypatch)

    inputs = _packed_direct_moe_inputs(32, qweight_type, qweight_type2)
    gguf_module.fused_moe_gguf(
        x=inputs[0],
        w1=inputs[1],
        w2=inputs[2],
        topk_weights=inputs[3],
        topk_ids=inputs[4],
        qweight_type=int(qweight_type),
        qweight_type2=int(qweight_type2),
        activation="silu",
        use_direct_bf16=True,
        direct_prefill_a8_min_tokens=32,
    )
    assert observed_qtypes == [int(qweight_type), int(qweight_type2)]


@pytest.mark.parametrize("raw_value", ("", "-1", "1", "31", "32.0", "invalid"))
def test_direct_prefill_a8_invalid_env_fails_closed(monkeypatch, raw_value):
    monkeypatch.setenv(gguf_module.DIRECT_PREFILL_A8_ENV, raw_value)
    with pytest.raises(ValueError, match=gguf_module.DIRECT_PREFILL_A8_ENV):
        gguf_module.get_direct_prefill_a8_min_tokens()
    with pytest.raises(ValueError, match=gguf_module.DIRECT_PREFILL_A8_ENV):
        gguf_module.GGUFMoEMethod(SimpleNamespace(use_direct_bf16=True))


def test_direct_prefill_a8_env_unset_zero_and_32(monkeypatch):
    monkeypatch.delenv(gguf_module.DIRECT_PREFILL_A8_ENV, raising=False)
    assert gguf_module.get_direct_prefill_a8_min_tokens() == 0
    monkeypatch.setenv(gguf_module.DIRECT_PREFILL_A8_ENV, "0")
    assert gguf_module.get_direct_prefill_a8_min_tokens() == 0
    monkeypatch.setenv(gguf_module.DIRECT_PREFILL_A8_ENV, "32")
    assert gguf_module.get_direct_prefill_a8_min_tokens() == 32
    direct = gguf_module.GGUFMoEMethod(SimpleNamespace(use_direct_bf16=True))
    reference = gguf_module.GGUFMoEMethod(
        SimpleNamespace(
            use_dequant_bf16_reference=True,
            dequant_bf16_reference_ops=object(),
        )
    )
    assert direct.direct_prefill_a8_min_tokens == 32
    assert reference.direct_prefill_a8_min_tokens == 0


def test_direct_prefill_a8_never_changes_shared_linear(monkeypatch):
    monkeypatch.setenv(gguf_module.DIRECT_PREFILL_A8_ENV, "32")
    calls = []

    def fake_linear(weight, input_tensor, qtype, row):
        calls.append((weight, input_tensor.shape, qtype, row))
        return torch.ones((input_tensor.shape[0], row), dtype=torch.bfloat16)

    monkeypatch.setattr(torch.ops.sgl_kernel, "ggml_mul_mat_vec_bf16", fake_linear, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8", _fail_if_called, raising=False)
    monkeypatch.setattr(gguf_module, "ggml_moe_a8_vec", _fail_if_called, raising=False)
    method = gguf_module.GGUFLinearMethod(SimpleNamespace(use_direct_bf16=True))
    qweight = torch.empty((5, 1), dtype=torch.uint8)
    qweight.shard_id = []
    layer = SimpleNamespace(
        qweight=qweight,
        qweight_type=SimpleNamespace(weight_type=int(WeightType.Q8_0)),
    )
    output = method.apply(layer, torch.ones((32, 4), dtype=torch.bfloat16))
    assert output.shape == (32, 5)
    assert calls == [(qweight, torch.Size([32, 4]), int(WeightType.Q8_0), 5)]


@pytest.mark.parametrize(
    "qweight_type",
    (WeightType.Q8_0, WeightType.Q4_K, WeightType.Q6_K),
)
def test_linear_direct_bf16_flattens_and_restores_shape(monkeypatch, qweight_type):
    calls = []

    def fake_linear(weight, input_tensor, qtype, row):
        calls.append((weight, input_tensor.clone(), qtype, row))
        values = torch.arange(input_tensor.shape[0] * row, dtype=torch.float32).reshape(input_tensor.shape[0], row)
        return values.to(torch.bfloat16)

    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_mul_mat_vec_bf16",
        fake_linear,
        raising=False,
    )
    monkeypatch.setattr(gguf_module, "fused_mul_mat_gguf", _fail_if_called)

    method = gguf_module.GGUFLinearMethod(type("Config", (), {"use_direct_bf16": True})())
    qweight = torch.empty((5, 1), dtype=torch.uint8)
    qweight.shard_id = []
    layer = type(
        "Layer",
        (),
        {
            "qweight": qweight,
            "qweight_type": type("QType", (), {"weight_type": int(qweight_type)})(),
        },
    )()
    x = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3).transpose(1, 2).to(torch.bfloat16)
    bias = torch.arange(5, dtype=torch.bfloat16)
    output = method.apply(layer, x, bias=bias)

    assert len(calls) == 1
    weight_arg, input_arg, qtype_arg, row_arg = calls[0]
    assert weight_arg is qweight
    assert input_arg.shape == (6, 4)
    assert input_arg.is_contiguous()
    assert qtype_arg == int(qweight_type)
    assert row_arg == 5
    expected = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5).to(torch.bfloat16)
    expected.add_(bias)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("dtype", "qweight_type"),
    ((torch.bfloat16, WeightType.Q4_K), (torch.float32, WeightType.Q5_K)),
)
def test_linear_direct_disabled_preserves_fallback(monkeypatch, dtype, qweight_type):
    calls = []

    def fake_fallback(input_tensor, weight, qtype):
        calls.append((input_tensor, weight, qtype))
        return torch.ones((input_tensor.shape[0], weight.shape[0]), dtype=input_tensor.dtype)

    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_mul_mat_vec_bf16",
        _fail_if_called,
        raising=False,
    )
    monkeypatch.setattr(gguf_module, "fused_mul_mat_gguf", fake_fallback)

    method = gguf_module.GGUFLinearMethod(type("Config", (), {"use_direct_bf16": False})())
    qweight = torch.empty((3, 1), dtype=torch.uint8)
    qweight.shard_id = []
    layer = type(
        "Layer",
        (),
        {
            "qweight": qweight,
            "qweight_type": type("QType", (), {"weight_type": int(qweight_type)})(),
        },
    )()
    x = torch.ones((2, 4), dtype=dtype)
    output = method.apply(layer, x)

    assert calls == [(x, qweight, int(qweight_type))]
    assert output.shape == (2, 3)


@pytest.mark.parametrize(
    ("dtype", "qweight_type", "error", "match"),
    (
        (torch.float32, WeightType.Q4_K, ValueError, "bfloat16"),
        (torch.bfloat16, WeightType.Q5_K, NotImplementedError, "Q8_0/Q4_K/Q6_K"),
    ),
)
def test_linear_direct_bf16_is_fail_closed(monkeypatch, dtype, qweight_type, error, match):
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "ggml_mul_mat_vec_bf16",
        _fail_if_called,
        raising=False,
    )
    monkeypatch.setattr(gguf_module, "fused_mul_mat_gguf", _fail_if_called)

    method = gguf_module.GGUFLinearMethod(type("Config", (), {"use_direct_bf16": True})())
    qweight = torch.empty((3, 1), dtype=torch.uint8)
    qweight.shard_id = []
    layer = type(
        "Layer",
        (),
        {
            "qweight": qweight,
            "qweight_type": type("QType", (), {"weight_type": int(qweight_type)})(),
        },
    )()
    with pytest.raises(error, match=match):
        method.apply(layer, torch.ones((2, 4), dtype=dtype))


@pytest.mark.parametrize(
    "enabled_modes",
    (
        {"use_direct_bf16": True, "use_residual_q8": True},
        {"use_direct_bf16": True, "use_dequant_bf16_reference": True},
        {"use_residual_q8": True, "use_dequant_bf16_reference": True},
    ),
)
def test_gguf_execution_modes_are_mutually_exclusive(enabled_modes):
    config = type("Config", (), enabled_modes)()
    with pytest.raises(ValueError, match="mutually exclusive"):
        gguf_module.GGUFMoEMethod(config)
    with pytest.raises(ValueError, match="mutually exclusive"):
        gguf_module.GGUFLinearMethod(config)


def test_moe_method_initializes_fused_experts_guard():
    method = gguf_module.GGUFMoEMethod(quant_config=object())
    assert method.fused_experts is None
    assert method.use_residual_q8 is False
    assert method.use_direct_bf16 is False
    assert method.use_dequant_bf16_reference is False
    assert method.dequant_bf16_reference_ops is None

    residual_method = gguf_module.GGUFMoEMethod(quant_config=type("Config", (), {"use_residual_q8": True})())
    assert residual_method.use_residual_q8 is True

    direct_method = gguf_module.GGUFMoEMethod(quant_config=type("Config", (), {"use_direct_bf16": True})())
    assert direct_method.use_direct_bf16 is True
    assert direct_method.use_residual_q8 is False
    assert direct_method.use_dequant_bf16_reference is False


@pytest.mark.parametrize(
    ("qweight_type", "row_bytes", "logical_width", "op_name"),
    (
        (WeightType.Q8_0, 68, 64, "dequantize_q8_0_to_buffer_bf16"),
        (WeightType.Q4_K, 288, 512, "dequantize_q4_k_to_buffer_bf16"),
        (WeightType.Q6_K, 420, 512, "dequantize_q6_k_to_buffer_bf16"),
    ),
)
def test_dequant_bf16_reference_uses_exact_op_and_flat_output(
    monkeypatch,
    qweight_type,
    row_bytes,
    logical_width,
    op_name,
):
    _pretend_cpu_tensors_are_cuda(monkeypatch)
    calls = []

    def fake_dequant(data, output, block_bytes, elements_per_block, stream):
        calls.append(
            (
                data.shape,
                data.dtype,
                output.shape,
                output.dtype,
                block_bytes,
                elements_per_block,
                stream,
            )
        )
        output.fill_(7)

    reference_ops = SimpleNamespace(**{op_name: fake_dequant})
    qweight = torch.arange(2 * row_bytes, dtype=torch.uint8).reshape(2, row_bytes)
    output = gguf_module._dequantize_gguf_bf16_reference(
        qweight,
        int(qweight_type),
        reference_ops,
    )

    block_bytes, elements_per_block = gguf_module._DEQUANT_BF16_REFERENCE_SPECS[int(qweight_type)][1:]
    assert calls == [
        (
            torch.Size([2, row_bytes]),
            torch.int8,
            torch.Size([2 * logical_width]),
            torch.bfloat16,
            block_bytes,
            elements_per_block,
            12345,
        )
    ]
    assert output.shape == (2, logical_width)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, torch.full_like(output, 7))


def test_dequant_bf16_reference_rejects_unsupported_qtype_before_launch():
    with pytest.raises(NotImplementedError, match="Q8_0/Q4_K/Q6_K"):
        gguf_module._dequantize_gguf_bf16_reference(
            torch.empty((2, 144), dtype=torch.uint8),
            int(WeightType.Q5_K),
            SimpleNamespace(),
        )


def test_dequant_bf16_reference_rejects_missing_op_before_launch():
    with pytest.raises(RuntimeError, match="dequantize_q4_k_to_buffer_bf16"):
        gguf_module._dequantize_gguf_bf16_reference(
            torch.empty((2, 144), dtype=torch.uint8),
            int(WeightType.Q4_K),
            SimpleNamespace(),
        )


@pytest.mark.parametrize(
    ("qweight", "match"),
    (
        (torch.empty((2, 144), dtype=torch.int8), "CUDA uint8"),
        (torch.empty((0, 144), dtype=torch.uint8), "empty packed"),
        (torch.empty((2, 145), dtype=torch.uint8), "not aligned"),
        (torch.empty((288, 2), dtype=torch.uint8).t(), "contiguous"),
    ),
)
def test_dequant_bf16_reference_packed_input_is_fail_closed(
    monkeypatch,
    qweight,
    match,
):
    _pretend_cpu_tensors_are_cuda(monkeypatch)
    reference_ops = SimpleNamespace(dequantize_q4_k_to_buffer_bf16=_fail_if_called)
    with pytest.raises(ValueError, match=match):
        gguf_module._dequantize_gguf_bf16_reference(
            qweight,
            int(WeightType.Q4_K),
            reference_ops,
        )


def test_linear_dequant_bf16_reference_flattens_and_restores_shape(monkeypatch):
    reference_ops = object()
    qweight = torch.empty((5, 1), dtype=torch.uint8)
    dense_weight = torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)
    dequant_calls = []
    linear_calls = []

    def fake_dequant(weight, qtype, ops):
        dequant_calls.append((weight, qtype, ops))
        return dense_weight

    def fake_linear(input_tensor, weight):
        linear_calls.append((input_tensor.clone(), weight))
        return (
            torch.arange(input_tensor.shape[0] * weight.shape[0], dtype=torch.float32)
            .reshape(input_tensor.shape[0], weight.shape[0])
            .to(torch.bfloat16)
        )

    monkeypatch.setattr(
        gguf_module,
        "_dequantize_gguf_bf16_reference",
        fake_dequant,
    )
    monkeypatch.setattr(gguf_module.F, "linear", fake_linear)
    monkeypatch.setattr(gguf_module, "fused_mul_mat_gguf", _fail_if_called)

    method = gguf_module.GGUFLinearMethod(
        SimpleNamespace(
            use_dequant_bf16_reference=True,
            dequant_bf16_reference_ops=reference_ops,
        )
    )
    qweight.shard_id = []
    layer = SimpleNamespace(
        qweight=qweight,
        qweight_type=SimpleNamespace(weight_type=int(WeightType.Q4_K)),
    )
    x = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3).transpose(1, 2).to(torch.bfloat16)
    bias = torch.arange(5, dtype=torch.bfloat16)
    output = method.apply(layer, x, bias=bias)

    assert dequant_calls == [(qweight, int(WeightType.Q4_K), reference_ops)]
    assert len(linear_calls) == 1
    assert linear_calls[0][0].shape == (6, 4)
    assert linear_calls[0][0].is_contiguous()
    assert linear_calls[0][1] is dense_weight
    expected = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5).to(torch.bfloat16)
    expected.add_(bias)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    "x",
    (
        torch.empty((2, 0), dtype=torch.bfloat16),
        torch.empty((2, 4), dtype=torch.float32),
    ),
)
def test_linear_dequant_bf16_reference_activation_is_fail_closed(monkeypatch, x):
    monkeypatch.setattr(
        gguf_module,
        "_dequantize_gguf_bf16_reference",
        _fail_if_called,
    )
    match = "bfloat16" if x.dtype != torch.bfloat16 else "empty"
    with pytest.raises(ValueError, match=match):
        gguf_module._apply_dequant_bf16_reference_linear(
            x,
            torch.empty((2, 144), dtype=torch.uint8),
            int(WeightType.Q4_K),
            object(),
        )


def test_linear_dequant_bf16_reference_empty_m_returns_exact_empty(monkeypatch):
    monkeypatch.setattr(gguf_module, "_dequantize_gguf_bf16_reference", _fail_if_called)
    output = gguf_module._apply_dequant_bf16_reference_linear(
        torch.empty((2, 0, 4), dtype=torch.bfloat16),
        torch.empty((5, 144), dtype=torch.uint8),
        int(WeightType.Q4_K),
        object(),
    )
    assert output.shape == (2, 0, 5)
    assert output.dtype == torch.bfloat16


@pytest.mark.parametrize("method_class", (gguf_module.GGUFLinearMethod, gguf_module.GGUFMoEMethod))
def test_dequant_bf16_reference_mode_requires_loaded_ops(method_class):
    with pytest.raises(ValueError, match="dequant_bf16_reference_ops"):
        method_class(SimpleNamespace(use_dequant_bf16_reference=True))


def test_moe_dequant_bf16_reference_materializes_only_local_layer(monkeypatch):
    w13_qweight = torch.empty((2, 4, 1), dtype=torch.uint8)
    w2_qweight = torch.empty((2, 4, 1), dtype=torch.uint8)
    w13_weight = torch.empty((2, 4, 4), dtype=torch.bfloat16)
    w2_weight = torch.empty((2, 4, 2), dtype=torch.bfloat16)
    reference_ops = object()
    topk_output = object()
    runner_config = object()
    sentinel = torch.full((3, 4), 9, dtype=torch.bfloat16)
    hidden_states = torch.ones((3, 4), dtype=torch.bfloat16)
    dequant_calls = []
    fused_calls = []

    def fake_dequant(weight, qtype, ops):
        dequant_calls.append((weight, qtype, ops))
        return w13_weight if weight is w13_qweight else w2_weight

    def fake_fused(**kwargs):
        fused_calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(
        gguf_module,
        "_dequantize_gguf_bf16_reference",
        fake_dequant,
    )
    monkeypatch.setattr(
        gguf_module,
        "_run_unquantized_triton_fused_experts",
        fake_fused,
    )
    output = gguf_module.dequant_bf16_reference_moe(
        hidden_states=hidden_states,
        w13_qweight=w13_qweight,
        w2_qweight=w2_qweight,
        w13_qweight_type=int(WeightType.Q4_K),
        w2_qweight_type=int(WeightType.Q6_K),
        topk_output=topk_output,
        moe_runner_config=runner_config,
        reference_ops=reference_ops,
    )

    assert dequant_calls == [
        (w13_qweight, int(WeightType.Q4_K), reference_ops),
        (w2_qweight, int(WeightType.Q6_K), reference_ops),
    ]
    assert fused_calls == [
        {
            "hidden_states": hidden_states,
            "w13_weight": w13_weight,
            "w2_weight": w2_weight,
            "topk_output": topk_output,
            "moe_runner_config": runner_config,
        }
    ]
    assert output is sentinel


@pytest.mark.parametrize(
    ("hidden_states", "w13_qtype", "match"),
    (
        (torch.empty((1, 4), dtype=torch.float32), WeightType.Q4_K, "bfloat16"),
        (torch.empty((1, 4), dtype=torch.bfloat16), WeightType.Q8_0, "Q4_K/Q6_K"),
    ),
)
def test_moe_dequant_bf16_reference_is_fail_closed(
    monkeypatch,
    hidden_states,
    w13_qtype,
    match,
):
    monkeypatch.setattr(
        gguf_module,
        "_dequantize_gguf_bf16_reference",
        _fail_if_called,
    )
    with pytest.raises((ValueError, NotImplementedError), match=match):
        gguf_module.dequant_bf16_reference_moe(
            hidden_states=hidden_states,
            w13_qweight=torch.empty((2, 4, 1), dtype=torch.uint8),
            w2_qweight=torch.empty((2, 4, 1), dtype=torch.uint8),
            w13_qweight_type=int(w13_qtype),
            w2_qweight_type=int(WeightType.Q6_K),
            topk_output=object(),
            moe_runner_config=object(),
            reference_ops=object(),
        )


def test_moe_dequant_bf16_reference_empty_m_returns_exact_empty(monkeypatch):
    monkeypatch.setattr(gguf_module, "_dequantize_gguf_bf16_reference", _fail_if_called)
    monkeypatch.setattr(gguf_module, "_run_unquantized_triton_fused_experts", _fail_if_called)
    hidden_states = torch.empty((0, 4), dtype=torch.bfloat16)
    output = gguf_module.dequant_bf16_reference_moe(
        hidden_states=hidden_states,
        w13_qweight=torch.empty((2, 4, 1), dtype=torch.uint8),
        w2_qweight=torch.empty((2, 4, 1), dtype=torch.uint8),
        w13_qweight_type=int(WeightType.Q4_K),
        w2_qweight_type=int(WeightType.Q6_K),
        topk_output=object(),
        moe_runner_config=object(),
        reference_ops=object(),
    )
    assert output.shape == hidden_states.shape
    assert output.dtype == hidden_states.dtype
    assert output.device == hidden_states.device


def test_moe_method_routes_reference_without_native_kernel(monkeypatch):
    reference_ops = object()
    calls = []
    output = torch.full((1, 4), 3, dtype=torch.bfloat16)

    def fake_reference(**kwargs):
        calls.append(kwargs)
        return output

    monkeypatch.setattr(
        gguf_module,
        "dequant_bf16_reference_moe",
        fake_reference,
    )
    monkeypatch.setattr(gguf_module, "fused_moe_gguf", _fail_if_called)
    method = gguf_module.GGUFMoEMethod(
        SimpleNamespace(
            use_dequant_bf16_reference=True,
            dequant_bf16_reference_ops=reference_ops,
        )
    )
    runner_config = SimpleNamespace(activation="silu")
    method.create_moe_runner(None, runner_config)
    x = torch.ones((1, 4), dtype=torch.bfloat16)
    topk_output = (
        torch.ones((1, 2)),
        torch.tensor([[0, 1]], dtype=torch.int32),
        None,
    )
    dispatch_output = SimpleNamespace(hidden_states=x, topk_output=topk_output)
    w13_qweight = torch.empty((2, 4, 1), dtype=torch.uint8)
    w2_qweight = torch.empty((2, 4, 1), dtype=torch.uint8)
    layer = SimpleNamespace(
        w13_qweight=w13_qweight,
        w2_qweight=w2_qweight,
        w13_qweight_type=SimpleNamespace(weight_type=int(WeightType.Q4_K)),
        w2_qweight_type=SimpleNamespace(weight_type=int(WeightType.Q6_K)),
    )
    combine_input = method.apply(layer, dispatch_output)

    assert combine_input.hidden_states is output
    assert len(calls) == 1
    assert calls[0] == {
        "hidden_states": x,
        "w13_qweight": w13_qweight,
        "w2_qweight": w2_qweight,
        "w13_qweight_type": int(WeightType.Q4_K),
        "w2_qweight_type": int(WeightType.Q6_K),
        "topk_output": topk_output,
        "moe_runner_config": runner_config,
        "reference_ops": reference_ops,
    }
