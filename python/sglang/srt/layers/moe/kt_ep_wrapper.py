# SPDX-License-Identifier: Apache-2.0
"""
KT Expert Parallelism Wrapper for MoE layers.

This module provides a generic wrapper that enables CPU-GPU expert parallelism
for any MoE quantization method. It coordinates parallel execution of GPU experts
(using any quantization method) and CPU experts (using AMX/AVX instructions).
"""

import copy
import ctypes
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, replace
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

import torch
import torch.distributed as dist

from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.layers.quantization.marlin_utils import marlin_permute_scales
from sglang.srt.utils import get_compiler_backend, is_cuda

if is_cuda():
    from sgl_kernel import gptq_marlin_repack

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.server_args import ServerArgs

try:
    from kt_kernel import KTMoEWrapper, generate_gpu_experts_masks

    KTRANSFORMERS_AVAILABLE = True
except ImportError:
    KTRANSFORMERS_AVAILABLE = False


# ---- Path B (kt-kernel) reshuffle integration — opt-in via
# ---- KT_PATH_B_RESHUFFLE=1 + KT_PATH_B_GGUF_PATH. Separate from the
# ---- legacy active-substitution path in qwen3_moe.py's forward_normal.
# ---- Under this flag, SGLang's KTEPWrapperMethod keeps handling forward
# ---- normally; Path B just dynamically chooses WHICH experts are
# ---- resident, via EMA-driven reshuffle at configurable cadence.
try:
    import sys as _path_b_sys
    _KT_PY = os.environ.get(
        "KT_PATH_B_KT_KERNEL_PY",
        "/home4T/zqy/ktransformers/kt-kernel/python",
    )
    if _KT_PY not in _path_b_sys.path:
        _path_b_sys.path.insert(0, _KT_PY)
    import sglang_integration as _path_b_int  # noqa: N816
    _HAS_PATH_B = True
except ImportError as _path_b_ie:
    _path_b_int = None
    _HAS_PATH_B = False
    if os.environ.get("KT_PATH_B_GGUF_PATH") and os.environ.get(
        "KT_PATH_B_RESHUFFLE", ""
    ).strip().lower() in ("1", "true", "yes", "on"):
        raise RuntimeError(
            f"KT_PATH_B_RESHUFFLE is set but `sglang_integration` could "
            f"not be imported from {_KT_PY!r}: {_path_b_ie}. Either fix "
            f"KT_PATH_B_KT_KERNEL_PY or unset KT_PATH_B_RESHUFFLE."
        ) from _path_b_ie

_PATH_B_RESHUFFLE_ENABLED = (
    _HAS_PATH_B and os.environ.get("KT_PATH_B_RESHUFFLE", "").strip().lower()
    in ("1", "true", "yes", "on")
)


def _parse_path_b_layer_allowlist(raw: str) -> Optional[Set[int]]:
    raw = raw.strip()
    if not raw:
        return None
    layers: Set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            lo_s, hi_s = item.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                lo, hi = hi, lo
            layers.update(range(lo, hi + 1))
        else:
            layers.add(int(item))
    return layers


_PATH_B_CAPTURE_LAYER_ALLOWLIST = (
    _parse_path_b_layer_allowlist(
        os.environ.get("KT_PATH_B_PROFILE_GUARDED_LAYER_ALLOWLIST", "")
    )
    if os.environ.get("KT_PATH_B_PROFILE_GUARDED", "").strip().lower()
    in ("1", "true", "yes", "on")
    else None
)


def _path_b_capture_enabled_for_layer(layer_idx: int) -> bool:
    return (
        _PATH_B_RESHUFFLE_ENABLED
        and (
            _PATH_B_CAPTURE_LAYER_ALLOWLIST is None
            or int(layer_idx) in _PATH_B_CAPTURE_LAYER_ALLOWLIST
        )
    )


logger = logging.getLogger(__name__)

# Global cache for GPU experts masks (initialized once per session)
_KT_GPU_EXPERTS_MASKS: Optional[torch.Tensor] = None
_KT_CPU_WARM_ORDERS: Optional[torch.Tensor] = None


@dataclass
class KTConfig:
    """Configuration for KTransformers heterogeneous computing CPU part.

    Args:
        layer_idx: Layer index in the model
        gpu_experts_mask: Boolean tensor of shape [num_experts] indicating which experts are on GPU
        cpuinfer_threads: Number of CPU inference threads
        threadpool_count: Number of thread pools for CPU computation
        weight_path: Path to CPU quantized weights
        chunked_prefill_size: Chunk size for prefill computation
        method: CPU computation method (e.g., "int4")
        num_layers: Total number of layers in the model (optional)
        gpu_prefill_token_threshold: token threshold for enabling full GPU fallback
        kt_enable_dynamic_expert_update: Enable dynamic GPU expert updates based on runtime statistics
    """

    layer_idx: int
    gpu_experts_mask: torch.Tensor  # bool tensor of shape [num_experts]
    cpuinfer_threads: int
    threadpool_count: int
    weight_path: str
    chunked_prefill_size: int
    max_deferred_experts_per_token: int
    method: str
    num_layers: Optional[int] = None
    gpu_prefill_token_threshold: Optional[int] = None
    kt_enable_dynamic_expert_update: bool = False
    cpu_warm_order: Optional[torch.Tensor] = None


_SHARED_FULL_CONTEXT = None
_SHARED_STAGING_BUFFER = None  # Global shared staging buffer for all MoE layers


def _resolve_staging_buffer_max_size(chunked_prefill_size: int) -> int:
    """Return a positive staging capacity when chunked prefill is disabled."""

    return int(chunked_prefill_size) if int(chunked_prefill_size) > 0 else 8192


class SharedStagingBuffer:
    """Global shared staging buffer for CPU expert input across all MoE layers.

    This avoids allocating a separate staging buffer per layer, which would
    consume significant GPU memory (chunked_prefill_size * hidden_size * N_layers).
    Instead, all layers share a single buffer since MoE layers are processed
    sequentially, not in parallel.
    """

    def __init__(
        self,
        max_tokens: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.max_tokens = max_tokens
        self.hidden_size = hidden_size
        self.buffer = torch.empty(
            (max_tokens, hidden_size),
            dtype=dtype,
            device=device,
        )
        buffer_size_mb = self.buffer.numel() * self.buffer.element_size() / 1024**2
        logger.info(
            f"[KT] Created shared staging buffer: {buffer_size_mb:.1f} MiB "
            f"(shape={self.buffer.shape}, dtype={dtype})"
        )

    def get_slice(self, num_tokens: int) -> torch.Tensor:
        """Get a slice of the buffer for the given number of tokens."""
        assert num_tokens <= self.max_tokens, (
            f"Batch size {num_tokens} exceeds staging buffer max size {self.max_tokens}"
        )
        return self.buffer[:num_tokens]


def get_or_create_shared_staging_buffer(
    max_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> SharedStagingBuffer:
    """Get or create the global shared staging buffer."""
    global _SHARED_STAGING_BUFFER
    if _SHARED_STAGING_BUFFER is None:
        _SHARED_STAGING_BUFFER = SharedStagingBuffer(
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            dtype=dtype,
            device=device,
        )
    return _SHARED_STAGING_BUFFER


class SharedFullContext:
    def __init__(
        self,
        layer: torch.nn.Module,
        init_args: tuple,
        global_num_experts: int,
        moe_runner_config: "MoeRunnerConfig",
    ):
        self._build_layers(layer, init_args, global_num_experts, moe_runner_config)

        # Capture original tensors to support restoration before loading
        self.original_params = {
            name: param for name, param in self.gpu_layer.named_parameters()
        }
        self.original_buffers = {
            name: buf for name, buf in self.gpu_layer.named_buffers()
        }

        # Create CPU buffers once for weight loading (shared across layers)
        self._create_cpu_buffers()

    def _build_layers(self, layer, init_args, global_num_experts, moe_runner_config):
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            UnquantizedFusedMoEMethod,
        )

        hidden_size, intermediate_size_per_partition, params_dtype = init_args
        target_device = next(layer.parameters()).device

        # Create gpu_layer as a shallow copy, then override specific attributes
        self.gpu_layer = copy.copy(layer)
        # Clear module state that shouldn't be shared
        self.gpu_layer._parameters = {}
        self.gpu_layer._buffers = {}
        self.gpu_layer._modules = {}

        # Override expert counts for full GPU execution
        self.gpu_layer.num_experts = global_num_experts
        self.gpu_layer.num_local_experts = global_num_experts
        self.gpu_layer.num_gpu_experts = global_num_experts

        # Create quant_method for gpu_layer
        if self.gpu_layer.quant_config is not None:
            self.gpu_method = self.gpu_layer.quant_config.get_quant_method(
                self.gpu_layer, prefix=""
            )
        else:
            self.gpu_method = UnquantizedFusedMoEMethod(
                self.gpu_layer.use_triton_kernels
            )
        self.gpu_layer.quant_method = self.gpu_method

        # Detect quantization type for weight loading
        self.is_fp8_quant = self._detect_fp8_quant()
        self.is_fp8_channel_quant = self._detect_fp8_channel_quant()
        self.is_bf16_quant = self._detect_bf16_quant()

        self.gpu_method.create_weights(
            layer=self.gpu_layer,
            num_experts=global_num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
        )

        # Move all parameters to target device
        for param in self.gpu_layer.parameters():
            if param.device != target_device:
                param.data = param.data.to(target_device)

        # Create runner config - update both num_experts and num_local_experts for full GPU fallback
        # Set routed_scaling_factor=None to avoid double scaling:
        # - moe_sum_reduce would apply routed_scaling_factor internally
        # - deepseek_v2.py forward_normal also applies routed_scaling_factor for KTEPWrapperMethod
        # By setting it to None here, we ensure it's only applied once in forward_normal
        runner_config = replace(
            moe_runner_config,
            num_experts=global_num_experts,
            num_local_experts=global_num_experts,
            routed_scaling_factor=None,
        )
        self.gpu_layer.moe_runner_config = runner_config
        self.gpu_method.create_moe_runner(self.gpu_layer, runner_config)

    def _detect_fp8_quant(self) -> bool:
        """Detect if the quantization method is FP8 block quant.

        Returns:
            True if FP8 block quant, False otherwise (INT4 Marlin, BF16, etc.)
        """
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

        method = self.gpu_method
        # Check for Fp8MoEMethod with block_quant
        if isinstance(method, Fp8MoEMethod) and getattr(method, "block_quant", False):
            return True

        # Check for CompressedTensorsW8A8Fp8MoEMethod with block_quant
        method_name = method.__class__.__name__
        if "W8A8Fp8" in method_name and getattr(method, "block_quant", False):
            return True

        return False

    def _detect_fp8_channel_quant(self) -> bool:
        """Detect if the quantization method is FP8 per-channel quant.

        Per-channel FP8 differs from block FP8:
        - Per-channel: scale shape is (num_experts, output_dim, 1), weight_scale name
        - Block FP8: scale shape is (num_experts, blocks_n, blocks_k), weight_scale_inv name

        Returns:
            True if FP8 per-channel quant, False otherwise
        """
        try:
            from compressed_tensors.quantization import QuantizationStrategy
        except ImportError:
            return False

        method = self.gpu_method
        method_name = method.__class__.__name__

        # Check for CompressedTensorsW8A8Fp8MoEMethod with channel strategy
        if "W8A8Fp8" in method_name:
            weight_quant = getattr(method, "weight_quant", None)
            if weight_quant is not None:
                if weight_quant.strategy == QuantizationStrategy.CHANNEL:
                    return True

        return False

    def _detect_bf16_quant(self) -> bool:
        """Detect if the quantization method is BF16/unquantized.

        Returns:
            True if BF16/unquantized, False otherwise (INT4 Marlin, FP8, etc.)
        """
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            UnquantizedFusedMoEMethod,
        )

        method = self.gpu_method
        # Check for UnquantizedFusedMoEMethod
        if isinstance(method, UnquantizedFusedMoEMethod):
            return True

        return False

    @property
    def weight_names(self) -> list:
        """Get weight names based on quantization type."""
        if self.is_fp8_quant:
            return self.WEIGHT_NAMES_FP8
        elif self.is_fp8_channel_quant:
            return self.WEIGHT_NAMES_FP8_CHANNEL
        elif self.is_bf16_quant:
            return self.WEIGHT_NAMES_BF16
        else:
            return self.WEIGHT_NAMES_INT4

    # Weight names for shared memory buffers (INT4 Marlin format)
    WEIGHT_NAMES_INT4 = [
        "w13_weight_packed",
        "w13_weight_scale",
        "w2_weight_packed",
        "w2_weight_scale",
    ]

    # Weight names for FP8 block quant format
    WEIGHT_NAMES_FP8 = [
        "w13_weight",
        "w13_weight_scale_inv",
        "w2_weight",
        "w2_weight_scale_inv",
    ]

    # Weight names for FP8 per-channel quant format
    # Per-channel differs from block quant:
    # - Scale shape: (num_experts, output_dim, 1) vs (num_experts, blocks_n, blocks_k)
    # - Weight name: w13_weight_scale vs w13_weight_scale_inv
    WEIGHT_NAMES_FP8_CHANNEL = [
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    ]

    # Weight names for BF16/unquantized format (no scales)
    WEIGHT_NAMES_BF16 = [
        "w13_weight",
        "w2_weight",
    ]

    def _create_cpu_buffers(self):
        """Create CPU buffers in POSIX shared memory and register as pinned memory.

        Uses double buffering (2 experts) to reduce memory usage while maintaining
        pipeline efficiency: write(e+1) || copy(e) only needs 2 buffers.
        """
        # Set NUMA local allocation policy to allocate on local NUMA node
        libnuma = ctypes.CDLL("libnuma.so.1")
        if libnuma.numa_available() < 0:
            raise RuntimeError("NUMA is not available on this system")
        libnuma.numa_set_localalloc()

        self.cpu_buffers = {}
        self.shm_handles: Dict[str, shared_memory.SharedMemory] = {}
        tp_rank = get_tensor_model_parallel_rank()
        num_experts = self.gpu_layer.num_experts

        # Generate unique ID on rank 0 and broadcast to all ranks
        if tp_rank == 0:
            self.shm_unique_id = uuid.uuid4().hex[:8]
        else:
            self.shm_unique_id = None
        if dist.is_initialized():
            unique_id_list = [self.shm_unique_id]
            dist.broadcast_object_list(
                unique_id_list, src=0, group=get_tp_group().cpu_group
            )
            self.shm_unique_id = unique_id_list[0]

        for name in self.weight_names:
            gpu_tensor = getattr(self.gpu_layer, name)
            # Only allocate 2 experts worth of buffer (double buffering)
            expert_shape = gpu_tensor.shape[1:]  # Shape per expert
            expert_nbytes = (
                gpu_tensor.numel() // num_experts * gpu_tensor.element_size()
            )
            double_buf_nbytes = expert_nbytes * 2

            shm_name = f"kt_buf_{name}_r{tp_rank}_{self.shm_unique_id}"
            shm = shared_memory.SharedMemory(
                name=shm_name, create=True, size=double_buf_nbytes
            )
            self.shm_handles[name] = shm

            # Shape: [2, ...expert_shape...]
            cpu_buffer = torch.frombuffer(shm.buf, dtype=gpu_tensor.dtype).reshape(
                (2,) + expert_shape
            )

            # Register as pinned memory for fast DMA
            if torch.cuda.is_available():
                torch.cuda.cudart().cudaHostRegister(
                    cpu_buffer.data_ptr(), double_buf_nbytes, 0
                )

            self.cpu_buffers[name] = cpu_buffer

        if dist.is_initialized():
            dist.barrier(group=get_tp_group().device_group)

        self.all_rank_buffer_ptrs = self._collect_all_rank_buffer_pointers()

        # Unlink shared memory after all ranks have collected pointers.
        # The memory remains accessible as long as we hold references via mmap.
        if dist.is_initialized():
            dist.barrier(group=get_tp_group().device_group)
        for shm in self.shm_handles.values():
            shm.unlink()

    def _collect_all_rank_buffer_pointers(self) -> Dict[str, List[int]]:
        """Collect CPU buffer pointers from all ranks."""
        tp_rank = get_tensor_model_parallel_rank()
        tp_world_size = get_tensor_model_parallel_world_size()
        buffer_names = list(self.cpu_buffers.keys())
        all_rank_ptrs: Dict[str, List[int]] = {name: [] for name in buffer_names}
        self._opened_shm_refs: Dict[str, shared_memory.SharedMemory] = {}

        for rank in range(tp_world_size):
            for name in buffer_names:
                if rank == tp_rank:
                    ptr = self.cpu_buffers[name].data_ptr()
                elif tp_rank == 0:
                    shm_name = f"kt_buf_{name}_r{rank}_{self.shm_unique_id}"
                    try:
                        shm = shared_memory.SharedMemory(name=shm_name)
                        self._opened_shm_refs[f"{name}_r{rank}"] = shm
                        ptr = ctypes.addressof(ctypes.c_char.from_buffer(shm.buf))
                    except FileNotFoundError:
                        logger.error(
                            "Rank %d: Failed to open shared memory '%s'",
                            tp_rank,
                            shm_name,
                        )
                        ptr = 0
                else:
                    ptr = 0
                all_rank_ptrs[name].append(ptr)

        return all_rank_ptrs

    def _prepare_weight_int4(self, wrapper):
        """Prepare INT4 Marlin weights by writing from KT, copying to GPU, and postprocessing.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        Postprocessing extracted from CompressedTensorsWNA16MoEMethod.process_weights_after_loading
        in python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        method = self.gpu_method

        num_bits = method.num_bits
        packed_factor = method.packed_factor
        group_size = method.group_size
        actorder = getattr(method, "actorder", None)
        num_experts = layer.num_experts
        device = layer.w13_weight_packed.device

        # Create empty g_idx tensors for non-grouped actorder
        if actorder != "group":
            for name in [
                "w13_weight_g_idx",
                "w2_weight_g_idx",
                "w13_g_idx_sort_indices",
                "w2_g_idx_sort_indices",
            ]:
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(
                        torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                        requires_grad=False,
                    ),
                )

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_INT4:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            # Reshape gpu_t to match expert shape for per-expert copy
            expert_shape = cpu_buf.shape[1:]
            gpu_t.set_(gpu_t.view((num_experts,) + expert_shape))
            weight_infos.append((cpu_buf, gpu_t))

        w13_p, w13_s = layer.w13_weight_packed, layer.w13_weight_scale
        w2_p, w2_s = layer.w2_weight_packed, layer.w2_weight_scale
        w13_k, w13_n = w13_p.shape[1] * packed_factor, w13_p.shape[2]
        w2_k, w2_n = w2_p.shape[1] * packed_factor, w2_p.shape[2]
        w2_sk = w2_s.shape[1] * (group_size if group_size != -1 else packed_factor)
        perm = torch.empty(0, dtype=torch.int32, device=device)

        # Tmp buffers for transpose
        tmp_bufs = [
            torch.empty(t.size(1), t.size(2), dtype=t.dtype, device=device)
            for _, t in weight_infos
        ]

        def postprocess_expert(e):
            # Transpose
            for (_, gpu_t), tmp in zip(weight_infos, tmp_bufs):
                d1, d2 = gpu_t.size(1), gpu_t.size(2)
                tmp.copy_(gpu_t[e].reshape(d2, d1).T, non_blocking=True)
                gpu_t[e].copy_(tmp, non_blocking=True)
            # Repack weights
            w13_p[e].copy_(
                gptq_marlin_repack(w13_p[e], perm, w13_k, w13_n, num_bits).view(
                    w13_p[e].shape
                )
            )
            w2_p[e].copy_(
                gptq_marlin_repack(w2_p[e], perm, w2_k, w2_n, num_bits).view(
                    w2_p[e].shape
                )
            )
            # Permute scales
            w13_s[e].copy_(
                marlin_permute_scales(w13_s[e], w13_n, w13_s.shape[2], group_size).view(
                    w13_s[e].shape
                )
            )
            w2_s[e].copy_(
                marlin_permute_scales(w2_s[e], w2_sk, w2_s.shape[2], group_size).view(
                    w2_s[e].shape
                )
            )

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        events = [torch.cuda.Event() for _ in range(num_experts)]

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_packed_buf = self.cpu_buffers["w13_weight_packed"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale"]
            w2_packed_buf = self.cpu_buffers["w2_weight_packed"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_packed_expert_nbytes = (
                w13_packed_buf.numel() // 2 * w13_packed_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // 2 * w13_scale_buf.element_size()
            )
            w2_packed_expert_nbytes = (
                w2_packed_buf.numel() // 2 * w2_packed_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // 2 * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id):
                # Use expert_id % 2 for double buffering slot selection
                slot = expert_id % 2
                w13_packed_ptrs = [
                    ptr + slot * w13_packed_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_packed"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale"]
                ]
                w2_packed_ptrs = [
                    ptr + slot * w2_packed_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_packed"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_packed_ptrs,
                    w13_scale_ptrs,
                    w2_packed_ptrs,
                    w2_scale_ptrs,
                )

            # Submit expert 0 ahead of time
            submit_write_expert(0)

        for e in range(num_experts):
            # Sync write for expert e, submit write for expert e+1
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if e + 1 < num_experts:
                    submit_write_expert(e + 1)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                slot = e % 2  # Double buffering
                for cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[e].record(copy_stream)

            if e > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[e - 1])
                    postprocess_expert(e - 1)

        with torch.cuda.stream(post_stream):
            post_stream.wait_event(events[-1])
            postprocess_expert(num_experts - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

        # Reshape to final shape
        w13_p.set_(w13_p.view(num_experts, w13_k // 16, w13_n * (num_bits // 2)))
        w2_p.set_(w2_p.view(num_experts, w2_k // 16, w2_n * (num_bits // 2)))

    def _prepare_weight_fp8(self, wrapper, original_layer=None, gpu_experts_mask=None,
                            logical_to_gpu_index=None):
        """Prepare FP8 block quant weights by writing from KT and copying to GPU.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        FP8 block quant is simpler than INT4 Marlin:
        - No transpose needed (weight layout is already correct)
        - No marlin_repack needed (only INT4 Marlin needs this)
        - No permute_scales needed (only Marlin format needs this)

        The postprocess stage is a no-op for FP8 but provides pipeline synchronization
        to ensure copy(e-2) completes before write(e) overwrites the same slot.

        Optional DeepGemm ue8m0 conversion is handled after all experts are loaded.

        Optimization: If original_layer and gpu_experts_mask are provided, experts
        already on GPU are copied directly (fast GPU-to-GPU), while CPU experts
        use the KT wrapper pipeline.
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_experts = layer.num_experts
        device = layer.w13_weight.device

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_FP8:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            weight_infos.append((name, cpu_buf, gpu_t))

        # Separate GPU experts (direct copy) from CPU experts (KT transfer)
        gpu_expert_ids = []
        cpu_expert_ids = []
        if gpu_experts_mask is not None and original_layer is not None and logical_to_gpu_index is not None:
            for e in range(num_experts):
                if gpu_experts_mask[e].item():
                    gpu_expert_ids.append(e)
                else:
                    cpu_expert_ids.append(e)
        else:
            # Fallback: all experts from CPU
            cpu_expert_ids = list(range(num_experts))

        # --- Phase 1: Copy GPU experts directly (fast GPU-to-GPU) ---
        if gpu_expert_ids:
            for e in gpu_expert_ids:
                gpu_idx = logical_to_gpu_index[e].item()
                for name, _, dst in weight_infos:
                    src = getattr(original_layer, name)  # [num_gpu_experts, ...]
                    dst[e].copy_(src[gpu_idx], non_blocking=True)

        # --- Phase 2: Transfer CPU experts via KT pipeline ---
        if not cpu_expert_ids:
            # All experts are on GPU, nothing more to do
            return

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        # Events indexed by position in cpu_expert_ids
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]

        def postprocess_expert(idx):
            # FP8 doesn't need actual postprocessing (no repack/permute).
            # This function provides a pipeline synchronization point and
            # can be extended for future FP8-specific processing if needed.
            pass

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_weight_buf = self.cpu_buffers["w13_weight"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale_inv"]
            w2_weight_buf = self.cpu_buffers["w2_weight"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale_inv"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_weight_expert_nbytes = (
                w13_weight_buf.numel() // 2 * w13_weight_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // 2 * w13_scale_buf.element_size()
            )
            w2_weight_expert_nbytes = (
                w2_weight_buf.numel() // 2 * w2_weight_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // 2 * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                # Use provided slot for double buffering
                w13_weight_ptrs = [
                    ptr + slot * w13_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale_inv"]
                ]
                w2_weight_ptrs = [
                    ptr + slot * w2_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale_inv"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_weight_ptrs,
                    w13_scale_ptrs,
                    w2_weight_ptrs,
                    w2_scale_ptrs,
                )

            # Submit first CPU expert ahead of time
            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % 2  # Double buffering based on iteration index

            # Sync write for expert e, submit write for next CPU expert
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if idx + 1 < len(cpu_expert_ids):
                    next_slot = (idx + 1) % 2
                    # Before writing to next_slot, ensure copy from that slot is complete.
                    if idx > 0:
                        events[idx - 1].synchronize()
                    submit_write_expert(cpu_expert_ids[idx + 1], next_slot)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

            # Postprocess expert idx-1: provides pipeline structure for future extensions
            if idx > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[idx - 1])
                    postprocess_expert(idx - 1)

        # Process last CPU expert
        if cpu_expert_ids:
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(events[-1])
                postprocess_expert(len(cpu_expert_ids) - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

    # NOTE: DeepGemm ue8m0 conversion is not used in KT fallback path.
    # The conversion is handled separately in the normal weight loading path.

    def _prepare_weight_fp8_channel(self, wrapper, original_layer=None, gpu_experts_mask=None,
                                     logical_to_gpu_index=None):
        """Prepare FP8 per-channel quant weights by writing from KT and copying to GPU.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        FP8 per-channel quant differs from FP8 block quant:
        - Per-channel scale shape: (num_experts, output_dim, 1) vs (num_experts, blocks_n, blocks_k)
        - Weight name: w13_weight_scale vs w13_weight_scale_inv
        - Both use float8_e4m3fn weights

        Similar to block FP8:
        - No transpose needed (weight layout is already correct)
        - No marlin_repack needed (only INT4 Marlin needs this)
        - No permute_scales needed (only Marlin format needs this)

        The postprocess stage is a no-op for FP8 but provides pipeline synchronization
        to ensure copy(e-2) completes before write(e) overwrites the same slot.

        Optimization: If original_layer and gpu_experts_mask are provided, experts
        already on GPU are copied directly (fast GPU-to-GPU), while CPU experts
        use the KT wrapper pipeline.
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_experts = layer.num_experts
        device = layer.w13_weight.device

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_FP8_CHANNEL:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            weight_infos.append((name, cpu_buf, gpu_t))

        # Separate GPU experts (direct copy) from CPU experts (KT transfer)
        gpu_expert_ids = []
        cpu_expert_ids = []
        if gpu_experts_mask is not None and original_layer is not None and logical_to_gpu_index is not None:
            for e in range(num_experts):
                if gpu_experts_mask[e].item():
                    gpu_expert_ids.append(e)
                else:
                    cpu_expert_ids.append(e)
        else:
            # Fallback: all experts from CPU
            cpu_expert_ids = list(range(num_experts))

        # --- Phase 1: Copy GPU experts directly (fast GPU-to-GPU) ---
        if gpu_expert_ids:
            for e in gpu_expert_ids:
                gpu_idx = logical_to_gpu_index[e].item()
                for name, _, dst in weight_infos:
                    src = getattr(original_layer, name)  # [num_gpu_experts, ...]
                    dst[e].copy_(src[gpu_idx], non_blocking=True)

        # --- Phase 2: Transfer CPU experts via KT pipeline ---
        if not cpu_expert_ids:
            # All experts are on GPU, nothing more to do
            return

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        # Events indexed by position in cpu_expert_ids
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]

        def postprocess_expert(idx):
            # FP8 per-channel doesn't need actual postprocessing (no repack/permute).
            # This function provides a pipeline synchronization point and
            # can be extended for future FP8-specific processing if needed.
            pass

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_weight_buf = self.cpu_buffers["w13_weight"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale"]
            w2_weight_buf = self.cpu_buffers["w2_weight"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_weight_expert_nbytes = (
                w13_weight_buf.numel() // 2 * w13_weight_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // 2 * w13_scale_buf.element_size()
            )
            w2_weight_expert_nbytes = (
                w2_weight_buf.numel() // 2 * w2_weight_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // 2 * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                # Use provided slot for double buffering
                w13_weight_ptrs = [
                    ptr + slot * w13_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale"]
                ]
                w2_weight_ptrs = [
                    ptr + slot * w2_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_weight_ptrs,
                    w13_scale_ptrs,
                    w2_weight_ptrs,
                    w2_scale_ptrs,
                )

            # Submit first CPU expert ahead of time
            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % 2  # Double buffering based on iteration index

            # Sync write for expert e, submit write for next CPU expert
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if idx + 1 < len(cpu_expert_ids):
                    next_slot = (idx + 1) % 2
                    # Before writing to next_slot, ensure copy from that slot is complete.
                    if idx > 0:
                        events[idx - 1].synchronize()
                    submit_write_expert(cpu_expert_ids[idx + 1], next_slot)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

            # Postprocess expert idx-1: provides pipeline structure for future extensions
            if idx > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[idx - 1])
                    postprocess_expert(idx - 1)

        # Process last CPU expert
        if cpu_expert_ids:
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(events[-1])
                postprocess_expert(len(cpu_expert_ids) - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

    def _prepare_weight_bf16(self, wrapper, original_layer=None, gpu_experts_mask=None,
                             logical_to_gpu_index=None):
        """Prepare BF16/unquantized weights by writing from KT and copying to GPU.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        BF16/unquantized is similar to FP8 block quant:
        - No transpose needed (weight layout is already correct)
        - No marlin_repack needed (only INT4 Marlin needs this)
        - No permute_scales needed (only Marlin format needs this)
        - No scales at all (unlike FP8 which has scale_inv)

        The postprocess stage is a no-op for BF16 but provides pipeline synchronization
        to ensure copy(e-2) completes before write(e) overwrites the same slot.

        Optimization: If original_layer and gpu_experts_mask are provided, experts
        already on GPU are copied directly (fast GPU-to-GPU), while CPU experts
        use the KT wrapper pipeline.
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_experts = layer.num_experts
        device = layer.w13_weight.device

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_BF16:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            weight_infos.append((name, cpu_buf, gpu_t))

        # Separate GPU experts (direct copy) from CPU experts (KT transfer)
        gpu_expert_ids = []
        cpu_expert_ids = []
        if gpu_experts_mask is not None and original_layer is not None and logical_to_gpu_index is not None:
            for e in range(num_experts):
                if gpu_experts_mask[e].item():
                    gpu_expert_ids.append(e)
                else:
                    cpu_expert_ids.append(e)
        else:
            # Fallback: all experts from CPU
            cpu_expert_ids = list(range(num_experts))

        # --- Phase 1: Copy GPU experts directly (fast GPU-to-GPU) ---
        if gpu_expert_ids:
            for e in gpu_expert_ids:
                gpu_idx = logical_to_gpu_index[e].item()
                for name, _, dst in weight_infos:
                    src = getattr(original_layer, name)  # [num_gpu_experts, ...]
                    dst[e].copy_(src[gpu_idx], non_blocking=True)

        # --- Phase 2: Transfer CPU experts via KT pipeline ---
        if not cpu_expert_ids:
            # All experts are on GPU, nothing more to do
            return

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        # Events indexed by position in cpu_expert_ids
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]

        def postprocess_expert(idx):
            # BF16 doesn't need actual postprocessing (no repack/permute/transpose).
            # This function provides a pipeline synchronization point and
            # can be extended for future BF16-specific processing if needed.
            pass

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_weight_buf = self.cpu_buffers["w13_weight"]
            w2_weight_buf = self.cpu_buffers["w2_weight"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_weight_expert_nbytes = (
                w13_weight_buf.numel() // 2 * w13_weight_buf.element_size()
            )
            w2_weight_expert_nbytes = (
                w2_weight_buf.numel() // 2 * w2_weight_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                # Use provided slot for double buffering
                w13_weight_ptrs = [
                    ptr + slot * w13_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight"]
                ]
                w2_weight_ptrs = [
                    ptr + slot * w2_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight"]
                ]
                # For BF16, we pass empty scale pointer lists (no scales)
                w13_scale_ptrs = [0] * tp_world_size
                w2_scale_ptrs = [0] * tp_world_size
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_weight_ptrs,
                    w13_scale_ptrs,
                    w2_weight_ptrs,
                    w2_scale_ptrs,
                )

            # Submit first CPU expert ahead of time
            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % 2  # Double buffering based on iteration index

            # Sync write for expert e, submit write for next CPU expert
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if idx + 1 < len(cpu_expert_ids):
                    next_slot = (idx + 1) % 2
                    # Before writing to next_slot, ensure copy from that slot is complete.
                    if idx > 0:
                        events[idx - 1].synchronize()
                    submit_write_expert(cpu_expert_ids[idx + 1], next_slot)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

            # Postprocess expert idx-1: provides pipeline structure for future extensions
            if idx > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[idx - 1])
                    postprocess_expert(idx - 1)

        # Process last CPU expert
        if cpu_expert_ids:
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(events[-1])
                postprocess_expert(len(cpu_expert_ids) - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

    def load(self, layer_idx, wrapper, original_layer=None, gpu_experts_mask=None,
             logical_to_gpu_index=None):
        """Load weights from disk to GPU via shared memory.

        Args:
            layer_idx: Layer index in the model
            wrapper: KT wrapper for CPU expert weight loading
            original_layer: Original MoE layer with GPU experts (optional)
            gpu_experts_mask: bool tensor [num_experts], True = on GPU (optional)
            logical_to_gpu_index: int tensor [num_experts], maps logical ID to GPU index (optional)
        """
        for name, param in self.original_params.items():
            setattr(self.gpu_layer, name, param)
        for name, buf in self.original_buffers.items():
            self.gpu_layer.register_buffer(name, buf)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        tp_rank = get_tensor_model_parallel_rank()
        t0 = time.perf_counter()

        # Select appropriate prepare_weight method based on quantization type
        # FP8/BF16 methods support GPU expert optimization; INT4 uses full CPU pipeline
        if self.is_fp8_quant:
            self._prepare_weight_fp8(wrapper, original_layer, gpu_experts_mask,
                                     logical_to_gpu_index)
        elif self.is_fp8_channel_quant:
            self._prepare_weight_fp8_channel(wrapper, original_layer, gpu_experts_mask,
                                             logical_to_gpu_index)
        elif self.is_bf16_quant:
            self._prepare_weight_bf16(wrapper, original_layer, gpu_experts_mask,
                                      logical_to_gpu_index)
        else:
            # INT4 Marlin format: write(e+1) || copy(e) || postprocess(e-1)
            self._prepare_weight_int4(wrapper)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time = (time.perf_counter() - t0) * 1000.0

        if tp_rank == 0:
            logger.info(
                "KT fallback: layer %d prepare weight = %.2f ms",
                layer_idx,
                total_time,
            )


def generate_front_loading_masks(
    num_layers: int,
    num_experts: int,
    num_gpu_experts: int,
    first_k_dense_replace: int,
    moe_layer_freq: int,
) -> torch.Tensor:
    """Generate masks by filling layers from first MoE layer onwards.

    Args:
        num_layers: Total number of layers in the model
        num_experts: Number of experts per layer
        num_gpu_experts: Total number of GPU experts to allocate
        first_k_dense_replace: Layer index where MoE layers start
        moe_layer_freq: Frequency of MoE layers (e.g., 1 = every layer, 2 = every other layer)

    Returns:
        Boolean mask tensor of shape [num_layers, num_experts]
    """
    masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")
    remaining = num_gpu_experts

    for layer_idx in range(num_layers):
        is_moe = layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0
        if not is_moe:
            # Dense layer - set all True (bypass KT wrapper)
            masks[layer_idx, :] = True
        elif remaining > 0:
            # MoE layer - allocate GPU experts
            num_for_this_layer = min(remaining, num_experts)
            masks[layer_idx, :num_for_this_layer] = True
            remaining -= num_for_this_layer

    return masks


def generate_uniform_masks(
    num_layers: int,
    num_experts: int,
    num_gpu_experts: int,
    first_k_dense_replace: int,
    moe_layer_freq: int,
) -> torch.Tensor:
    """Generate masks with equal GPU experts per MoE layer.

    Args:
        num_layers: Total number of layers in the model
        num_experts: Number of experts per layer
        num_gpu_experts: Total number of GPU experts to allocate
        first_k_dense_replace: Layer index where MoE layers start
        moe_layer_freq: Frequency of MoE layers

    Returns:
        Boolean mask tensor of shape [num_layers, num_experts]
    """
    masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    # Identify MoE layers
    moe_layers = [
        i for i in range(num_layers)
        if i >= first_k_dense_replace and i % moe_layer_freq == 0
    ]
    num_moe_layers = len(moe_layers)

    if num_moe_layers == 0:
        return masks

    # Distribute GPU experts evenly
    experts_per_layer = num_gpu_experts // num_moe_layers
    remainder = num_gpu_experts % num_moe_layers

    for idx, layer_idx in enumerate(moe_layers):
        # First 'remainder' layers get one extra expert
        num_for_this_layer = experts_per_layer + (1 if idx < remainder else 0)
        num_for_this_layer = min(num_for_this_layer, num_experts)
        masks[layer_idx, :num_for_this_layer] = True

    # Set non-MoE layers to all True
    for layer_idx in range(num_layers):
        if layer_idx < first_k_dense_replace or layer_idx % moe_layer_freq != 0:
            masks[layer_idx, :] = True

    return masks


def generate_random_masks(
    num_layers: int,
    num_experts: int,
    num_gpu_experts: int,
    first_k_dense_replace: int,
    moe_layer_freq: int,
    seed: int = 42,
) -> torch.Tensor:
    """Generate masks by randomly selecting GPU experts (fixed seed).

    Args:
        num_layers: Total number of layers in the model
        num_experts: Number of experts per layer
        num_gpu_experts: Total number of GPU experts to allocate
        first_k_dense_replace: Layer index where MoE layers start
        moe_layer_freq: Frequency of MoE layers
        seed: Random seed for reproducibility

    Returns:
        Boolean mask tensor of shape [num_layers, num_experts]
    """
    masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    # Collect all MoE (layer, expert) positions
    moe_positions = []
    for layer_idx in range(num_layers):
        is_moe = layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0
        if is_moe:
            for expert_idx in range(num_experts):
                moe_positions.append((layer_idx, expert_idx))

    # Randomly select positions
    if len(moe_positions) > 0:
        rng = torch.Generator(device='cpu')
        rng.manual_seed(seed)
        num_to_select = min(num_gpu_experts, len(moe_positions))
        selected_indices = torch.randperm(len(moe_positions), generator=rng, device='cpu')[:num_to_select]

        for idx in selected_indices:
            layer_idx, expert_idx = moe_positions[idx]
            masks[layer_idx, expert_idx] = True

    # Set non-MoE layers to all True
    for layer_idx in range(num_layers):
        if layer_idx < first_k_dense_replace or layer_idx % moe_layer_freq != 0:
            masks[layer_idx, :] = True

    return masks


def _normalize_cpu_warm_order_tensor(
    cpu_warm_order: torch.Tensor,
    *,
    num_layers: int,
    num_experts: int,
) -> torch.Tensor:
    order = torch.as_tensor(cpu_warm_order, dtype=torch.long, device="cpu").contiguous()
    if order.dim() != 2:
        raise ValueError(
            f"Expected cpu_warm_order with 2 dims [num_layers, order_len], "
            f"got {order.dim()} dims with shape {tuple(order.shape)}"
        )
    if int(order.shape[0]) != int(num_layers):
        raise ValueError(
            f"cpu_warm_order num_layers ({order.shape[0]}) doesn't match model num_layers ({num_layers})"
        )
    if int(order.shape[1]) > int(num_experts):
        raise ValueError(
            f"cpu_warm_order width ({order.shape[1]}) cannot exceed num_experts ({num_experts})"
        )
    if order.numel() > 0:
        min_id = int(order.min().item())
        max_id = int(order.max().item())
        if min_id < 0 or max_id >= int(num_experts):
            raise ValueError(
                f"cpu_warm_order contains expert id outside [0, {num_experts}): "
                f"min={min_id}, max={max_id}"
            )
    return order


def _cpu_warm_order_from_mask(
    cpu_warm_mask: torch.Tensor,
    *,
    activation_freq: torch.Tensor,
    gpu_masks: torch.Tensor,
    num_layers: int,
    num_experts: int,
) -> torch.Tensor:
    mask = torch.as_tensor(cpu_warm_mask, dtype=torch.bool, device="cpu")
    if tuple(mask.shape) != (int(num_layers), int(num_experts)):
        raise ValueError(
            f"cpu_warm_mask shape {tuple(mask.shape)} doesn't match "
            f"expected ({num_layers}, {num_experts})"
        )
    scores = activation_freq.to(dtype=torch.float32, device="cpu")
    gpu_masks = gpu_masks.to(dtype=torch.bool, device="cpu")
    rows: List[List[int]] = []
    for layer_idx in range(num_layers):
        freq_order = torch.argsort(scores[layer_idx], descending=True, stable=True).tolist()
        warm = [
            expert
            for expert in freq_order
            if bool(mask[layer_idx, expert]) and not bool(gpu_masks[layer_idx, expert])
        ]
        non_gpu_tail = [
            expert
            for expert in freq_order
            if not bool(mask[layer_idx, expert]) and not bool(gpu_masks[layer_idx, expert])
        ]
        gpu_tail = [expert for expert in freq_order if bool(gpu_masks[layer_idx, expert])]
        rows.append(warm + non_gpu_tail + gpu_tail)
    return torch.tensor(rows, dtype=torch.long, device="cpu")


def _extract_cpu_warm_orders_from_profile(
    loaded_data,
    *,
    activation_freq: torch.Tensor,
    gpu_masks: torch.Tensor,
    num_layers: int,
    num_experts: int,
) -> Optional[torch.Tensor]:
    if not isinstance(loaded_data, dict):
        return None
    if "cpu_warm_order" in loaded_data:
        order = _normalize_cpu_warm_order_tensor(
            loaded_data["cpu_warm_order"],
            num_layers=num_layers,
            num_experts=num_experts,
        )
        logger.info(
            "Loaded KT CPU warm order from profile: shape=%s",
            tuple(order.shape),
        )
        return order
    if "cpu_warm_mask" in loaded_data:
        order = _cpu_warm_order_from_mask(
            loaded_data["cpu_warm_mask"],
            activation_freq=activation_freq,
            gpu_masks=gpu_masks,
            num_layers=num_layers,
            num_experts=num_experts,
        )
        logger.info(
            "Derived KT CPU warm order from cpu_warm_mask: shape=%s",
            tuple(order.shape),
        )
        return order
    return None


def _init_kt_gpu_experts_masks(server_args: "ServerArgs") -> Optional[torch.Tensor]:
    """Initialize GPU experts masks from activation frequency data.

    Args:
        server_args: Global server arguments

    Returns:
        Masks tensor of shape [num_layers, num_experts], or None if KT not configured
    """
    global _KT_GPU_EXPERTS_MASKS, _KT_CPU_WARM_ORDERS

    if _KT_GPU_EXPERTS_MASKS is not None:
        return _KT_GPU_EXPERTS_MASKS

    # Get model config
    hf_config = server_args.get_hf_config()

    # fix for kimi-k2.5 models where text_config holds the actual config
    if getattr(hf_config, "text_config", None) is not None:
        hf_config = hf_config.text_config

    num_layers = getattr(hf_config, "num_hidden_layers", None)
    # Try different attribute names for num_experts
    num_experts = getattr(hf_config, "num_local_experts", None)
    if num_experts is None:
        num_experts = getattr(hf_config, "num_experts", None)
    if num_experts is None:
        num_experts = getattr(hf_config, "n_routed_experts", None)

    if num_layers is None or num_experts is None:
        logger.warning(
            "Could not determine num_layers or num_experts from model config."
        )
        return None

    # Get first_k_dense_replace to identify which layers are MoE layers
    first_k_dense_replace = getattr(hf_config, "first_k_dense_replace", 0)
    moe_layer_freq = getattr(hf_config, "moe_layer_freq", 1)

    # Count actual MoE layers
    num_moe_layers = sum(
        1 for i in range(num_layers)
        if i >= first_k_dense_replace and i % moe_layer_freq == 0
    )
    total_experts = num_moe_layers * num_experts

    # Determine GPU expert budgets.  The frequency strategy consumes a fixed
    # per-layer budget; the legacy non-frequency strategies consume a total
    # budget across all MoE layers.
    if server_args.kt_gpu_experts_ratio is not None:
        num_gpu_experts_total = int(total_experts * server_args.kt_gpu_experts_ratio)
        num_gpu_experts_per_layer = int(num_experts * server_args.kt_gpu_experts_ratio)
        if server_args.kt_num_gpu_experts is not None:
            logger.warning(
                f"--kt-gpu-experts-ratio={server_args.kt_gpu_experts_ratio} is set, "
                f"ignoring --kt-num-gpu-experts={server_args.kt_num_gpu_experts}. "
                f"Actual total GPU experts: {num_gpu_experts_total} "
                f"(= {total_experts} total experts × {server_args.kt_gpu_experts_ratio})"
            )
        else:
            logger.info(
                f"Using kt_gpu_experts_ratio={server_args.kt_gpu_experts_ratio}, "
                f"total GPU experts: {num_gpu_experts_total} "
                f"(= {total_experts} total experts × {server_args.kt_gpu_experts_ratio})"
            )
    elif server_args.kt_num_gpu_experts is not None:
        num_gpu_experts_per_layer = int(server_args.kt_num_gpu_experts)
        num_gpu_experts_total = num_gpu_experts_per_layer * num_moe_layers
        logger.info(
            f"Using kt_num_gpu_experts={server_args.kt_num_gpu_experts} per layer, "
            f"total GPU experts: {num_gpu_experts_total} "
            f"(= {server_args.kt_num_gpu_experts} × {num_moe_layers} MoE layers)"
        )
    else:
        logger.warning("Either kt_num_gpu_experts or kt_gpu_experts_ratio is required but not set.")
        return None

    # Get GPU expert placement strategy
    strategy = server_args.kt_expert_placement_strategy

    # Generate masks based on strategy
    tp_rank = get_tensor_model_parallel_rank()
    _KT_CPU_WARM_ORDERS = None

    if strategy == "frequency":
        # Load activation frequency from init_expert_location if it's a .pt file
        init_loc = server_args.init_expert_location
        has_activation_freq = init_loc and init_loc.endswith(".pt")
        loaded_profile_data = None

        if has_activation_freq:
            logger.info("Loading activation frequency from %s", init_loc)
            loaded_data = torch.load(init_loc, map_location="cpu", weights_only=True)
            loaded_profile_data = loaded_data
            # Handle both dict format (from ExpertDistributionRecorder) and raw tensor
            if isinstance(loaded_data, dict):
                if "logical_count" in loaded_data:
                    activation_counts = loaded_data["logical_count"]
                else:
                    raise ValueError(
                        f"Loaded dict does not contain 'logical_count' key. "
                        f"Available keys: {list(loaded_data.keys())}"
                    )
            else:
                activation_counts = loaded_data
            # Expected shape: [buffer_size, num_layers, num_experts]
            if activation_counts.dim() != 3:
                raise ValueError(
                    f"Expected activation counts tensor with 3 dims [buffer_size, num_layers, num_experts], "
                    f"got {activation_counts.dim()} dims with shape {activation_counts.shape}"
                )
            _, file_num_layers, file_num_experts = activation_counts.shape
            if file_num_layers != num_layers:
                raise ValueError(
                    f"Activation counts num_layers ({file_num_layers}) doesn't match "
                    f"model num_layers ({num_layers})"
                )
            if file_num_experts != num_experts:
                raise ValueError(
                    f"Activation counts num_experts ({file_num_experts}) doesn't match "
                    f"model num_experts ({num_experts})"
                )
            # Sum across buffer_size (dim0) to get total activation counts per expert
            activation_freq = activation_counts.sum(dim=0).float()  # [num_layers, num_experts]
            logger.info("Using frequency-based strategy with activation frequency data")
        else:
            # No activation frequency file, use zeros (uniform distribution)
            logger.warning(
                "Using frequency-based strategy WITHOUT activation frequency data "
                "(uniform distribution fallback)"
            )
            activation_freq = torch.zeros(num_layers, num_experts, dtype=torch.float32)
            # For layers that are actually MoE layers, set uniform distribution
            for layer_idx in range(num_layers):
                if layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0:
                    activation_freq[layer_idx, :] = 1.0

        # Generate masks on rank 0
        if tp_rank == 0:
            masks = generate_gpu_experts_masks(activation_freq, num_gpu_experts_per_layer)
            # For non-MoE layers, set all experts to GPU
            for layer_idx in range(num_layers):
                if layer_idx < first_k_dense_replace or layer_idx % moe_layer_freq != 0:
                    masks[layer_idx, :] = True
            _KT_CPU_WARM_ORDERS = _extract_cpu_warm_orders_from_profile(
                loaded_profile_data,
                activation_freq=activation_freq,
                gpu_masks=masks,
                num_layers=num_layers,
                num_experts=num_experts,
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")
            _KT_CPU_WARM_ORDERS = None

    elif strategy == "front-loading":
        if tp_rank == 0:
            logger.info("Using front-loading strategy for GPU expert placement")
            masks = generate_front_loading_masks(
                num_layers, num_experts, num_gpu_experts_total,
                first_k_dense_replace, moe_layer_freq
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    elif strategy == "uniform":
        if tp_rank == 0:
            logger.info("Using uniform strategy for GPU expert placement")
            masks = generate_uniform_masks(
                num_layers, num_experts, num_gpu_experts_total,
                first_k_dense_replace, moe_layer_freq
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    elif strategy == "random":
        if tp_rank == 0:
            logger.info("Using random strategy for GPU expert placement (seed=42)")
            masks = generate_random_masks(
                num_layers, num_experts, num_gpu_experts_total,
                first_k_dense_replace, moe_layer_freq, seed=42
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    else:
        raise ValueError(f"Unknown kt_expert_placement_strategy: {strategy}")

    if dist.is_initialized():
        dist.broadcast(masks, src=0, group=get_tp_group().cpu_group)

    _KT_GPU_EXPERTS_MASKS = masks

    # Log per-layer GPU expert counts (rank 0 only, MoE layers only)
    if tp_rank == 0:
        per_layer_gpu_experts = masks.sum(dim=1).cpu().tolist()
        for layer_idx, num_gpu in enumerate(per_layer_gpu_experts):
            is_moe_layer = (
                layer_idx >= first_k_dense_replace
                and layer_idx % moe_layer_freq == 0
            )
            # Only log for actual MoE layers
            if is_moe_layer:
                logger.info(
                    "KT GPU experts: layer %d (MoE) has %d GPU experts",
                    layer_idx,
                    int(num_gpu),
                )

        # Count total GPU experts only for actual MoE layers
        total_moe_gpu_experts = sum(
            masks[i].sum().item()
            for i in range(num_layers)
            if i >= first_k_dense_replace and i % moe_layer_freq == 0
        )
        num_moe_layers = sum(
            1 for i in range(num_layers)
            if i >= first_k_dense_replace and i % moe_layer_freq == 0
        )
        logger.info(
            "Generated KT GPU experts masks using '%s' strategy: %d MoE layers (out of %d total layers) x %d experts, "
            "total GPU experts in MoE layers = %d",
            strategy, num_moe_layers, num_layers, num_experts, total_moe_gpu_experts
        )

    return _KT_GPU_EXPERTS_MASKS


def create_kt_config_from_server_args(
    server_args: "ServerArgs", layer_idx: int
) -> Optional[KTConfig]:
    """Create KTConfig from ServerArgs if KT is configured.

    Args:
        server_args: Global server arguments
        layer_idx: Layer index in the model

    Returns:
        KTConfig if KT is configured, None otherwise
    """
    if server_args.kt_weight_path is None:
        return None

    # Get GPU experts masks (initializes if needed)
    masks = _init_kt_gpu_experts_masks(server_args)
    if masks is None:
        return None

    # Get mask for this specific layer
    gpu_experts_mask = masks[layer_idx]
    cpu_warm_order = None
    if _KT_CPU_WARM_ORDERS is not None:
        cpu_warm_order = _KT_CPU_WARM_ORDERS[layer_idx].contiguous()

    # Get num_layers from model config
    hf_config = server_args.get_hf_config()
    num_layers = getattr(hf_config, "num_hidden_layers", None)

    return KTConfig(
        layer_idx=layer_idx,
        gpu_experts_mask=gpu_experts_mask,
        cpuinfer_threads=server_args.kt_cpuinfer,
        threadpool_count=server_args.kt_threadpool_count,
        weight_path=server_args.kt_weight_path,
        chunked_prefill_size=server_args.chunked_prefill_size,
        method=server_args.kt_method,
        max_deferred_experts_per_token=server_args.kt_max_deferred_experts_per_token,
        num_layers=num_layers,
        gpu_prefill_token_threshold=server_args.kt_gpu_prefill_token_threshold,
        kt_enable_dynamic_expert_update=server_args.kt_enable_dynamic_expert_update,
        cpu_warm_order=cpu_warm_order,
    )


@torch.compile(dynamic=True, backend=get_compiler_backend())
def mask_and_remap_expert_ids(
    topk_ids: torch.Tensor,
    gpu_experts_mask: torch.Tensor,
    logical_to_gpu_index: torch.Tensor,
) -> torch.Tensor:
    """Mask CPU expert IDs and remap GPU expert IDs to weight indices.

    This function:
    1. Sets CPU expert IDs (gpu_experts_mask=False) to -1 so GPU kernel skips them
    2. Remaps GPU expert IDs to GPU weight indices (0 to num_gpu_experts-1)

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing logical expert IDs
        gpu_experts_mask: Boolean tensor of shape [num_experts] where True indicates GPU expert
        logical_to_gpu_index: Int tensor of shape [num_experts] mapping logical ID to GPU index

    Returns:
        Remapped topk_ids tensor with GPU indices for GPU experts, -1 for CPU experts
    """
    is_gpu_expert = gpu_experts_mask[topk_ids]
    # For GPU experts: remap to GPU weight index; for CPU experts: set to -1
    remapped_ids = torch.where(is_gpu_expert, logical_to_gpu_index[topk_ids], -1)
    return remapped_ids


def find_cpu_slot_misses_for_topk(
    topk_ids: torch.Tensor,
    gpu_experts_mask_cpu: torch.Tensor,
    logical_to_cpu_slot_cpu: Optional[torch.Tensor],
) -> List[int]:
    """Return logical experts requiring PIM because neither GPU nor CPU slot is ready."""
    if logical_to_cpu_slot_cpu is None:
        return []
    flat_ids = topk_ids.detach().cpu().reshape(-1)
    gpu_mask = gpu_experts_mask_cpu.detach().cpu().bool()
    slot_map = logical_to_cpu_slot_cpu.detach().cpu()
    misses = []
    seen = set()
    for expert in flat_ids.tolist():
        expert = int(expert)
        if expert in seen:
            continue
        if expert < 0 or expert >= int(gpu_mask.numel()):
            continue
        if bool(gpu_mask[expert].item()):
            continue
        if expert >= int(slot_map.numel()) or int(slot_map[expert].item()) < 0:
            misses.append(expert)
            seen.add(expert)
    return misses


@dataclass
class PIMFunctionalResult:
    combine_input: Any
    event: Dict[str, Any]


class PIMFunctionalBackend:
    """Functional cold expert backend.

    This backend family owns tensor correctness only. It must not report its
    compute wall-clock as PIM latency; timing is supplied by PIMTimingBackend.
    """

    backend_type = "abstract"
    functional_source = "abstract"
    timing_source = "not_pim_timing"

    def compute(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        misses: List[int],
    ) -> Optional[PIMFunctionalResult]:
        raise NotImplementedError


class PIMTimingBackend:
    """Timing-only backend for cold expert events.

    Runtime calls may record event metadata here, but this backend never
    computes FFN tensor output.
    """

    backend_type = "abstract"
    timing_source = "abstract"

    def record_cold_event(self, event: Dict[str, Any]) -> None:
        raise NotImplementedError


class Ramulator2TimingBackend(PIMTimingBackend):
    """Record cold events for offline Ramulator2 cycle-level projection."""

    backend_type = "Ramulator2TimingBackend"
    timing_source = "ramulator2_cycle_projected"

    def __init__(self, event_log_path: str = ""):
        self.event_log_path = str(event_log_path or "")

    def record_cold_event(self, event: Dict[str, Any]) -> None:
        if not self.event_log_path:
            return
        rows = self._event_rows(event)
        parent = os.path.dirname(self.event_log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.event_log_path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")

    def _event_rows(self, event: Dict[str, Any]) -> List[Dict[str, Any]]:
        expert_counts = event.get("cold_expert_token_counts")
        if not isinstance(expert_counts, dict):
            rows = [dict(event)]
        else:
            rows = []
            hidden_size = int(event.get("hidden_size", 0))
            dtype_bytes = int(event.get("activation_dtype_bytes", 2))
            for expert, count in sorted(expert_counts.items(), key=lambda item: int(item[0])):
                token_count = int(count)
                if token_count <= 0:
                    continue
                row = dict(event)
                row["expert"] = int(expert)
                row["token_count"] = token_count
                row["activation_traffic_bytes"] = token_count * hidden_size * dtype_bytes
                rows.append(row)
        for row in rows:
            source_evidence_class = row.get("evidence_class", "")
            for tensor_field in (
                "functional_execution",
                "functional_backend",
                "functional_source",
                "tensor_output_backend",
                "tensor_output_source",
            ):
                row.pop(tensor_field, None)
            row["source_tensor_event_evidence_class"] = source_evidence_class
            row["evidence_class"] = "ramulator2_pim_compute_projected"
            row["produces_tensor_output"] = False
            row["projection_only"] = True
            row["timing_backend"] = self.backend_type
            row["timing_source"] = self.timing_source
            row["timing_caveat"] = "not measured PIM serving"
            row["ramulator2_role"] = "cycle_level_memory_timing_projection_only"
        return rows


class ReferenceColdFFNBackend(PIMFunctionalBackend):
    """Reference cold output from bounded reserved packed CPU slots.

    It computes real FFN tensor output for correctness and event collection.
    It is not a PIM performance backend and does not provide PIM latency.
    """

    backend_type = "ReferenceColdFFNBackend"
    functional_source = "functional_reference_not_pim_perf"
    timing_source = "emulated"
    execute_method_name = "execute_functional_cold_batch"
    evidence_class = "functional_reference_cold_ffn"
    measured_direct_cpu = False

    def __init__(self, owner: "KTEPWrapperMethod"):
        self.owner = owner

    def compute(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        misses: List[int],
    ) -> Optional[PIMFunctionalResult]:
        owner = self.owner
        if not misses or owner.tp_rank != 0 or owner.wrapper is None:
            return None
        execute_cold = getattr(owner.wrapper, self.execute_method_name, None)
        if execute_cold is None:
            return None

        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        cuda_stream = torch.cuda.current_stream(x.device).cuda_stream

        cold_topk_ids = owner._mask_topk_to_experts(topk_ids, misses, keep=True)

        # All warm and current-token cold CPU routes execute in one native call
        # so accumulation order matches the normal LLAMAFILE path. Cold packed
        # bytes occupy budgeted reserved slots only for this call; the mapping
        # is unpublished immediately after sync and never mutates warm slots.
        cpu_output, functional_execution = execute_cold(
            x,
            topk_ids,
            topk_weights,
            misses,
            cuda_stream,
        )

        masked_topk_ids = mask_and_remap_expert_ids(
            topk_ids, owner.gpu_experts_mask_cuda, owner.logical_to_gpu_index_cuda
        )
        masked_topk_output = topk_output._replace(topk_ids=masked_topk_ids)
        masked_dispatch_output = dispatch_output._replace(topk_output=masked_topk_output)
        gpu_combine_input = owner._apply_gpu_for_hybrid(layer, masked_dispatch_output)
        output = gpu_combine_input.hidden_states + cpu_output
        if owner._hybrid_fp32_partials_enabled():
            output = output.to(dtype=x.dtype)

        cold_mask = cold_topk_ids >= 0
        cold_route_hits = int(cold_mask.sum().item())
        cold_token_hits = int(cold_mask.any(dim=-1).sum().item()) if cold_mask.dim() > 1 else cold_route_hits
        activation_traffic_bytes = cold_route_hits * int(x.shape[-1]) * int(x.element_size())
        computed_cpu_experts = (
            sorted(int(v) for v in torch.unique(cold_topk_ids[cold_mask]).tolist())
            if cold_route_hits
            else []
        )
        cold_expert_token_counts = {
            int(expert): int((cold_topk_ids == int(expert)).sum().item())
            for expert in computed_cpu_experts
        }
        flat_topk_cpu = topk_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        gpu_mask_cpu = owner.gpu_experts_mask.detach().to(device="cpu", dtype=torch.bool)
        cpu_slot_map = owner._cxl_pim_logical_to_cpu_slot_cpu()
        gpu_route_hits = 0
        cpu_ready_route_hits = 0
        for expert in flat_topk_cpu.tolist():
            expert = int(expert)
            if expert < 0 or expert >= int(gpu_mask_cpu.numel()):
                continue
            if bool(gpu_mask_cpu[expert].item()):
                gpu_route_hits += 1
            elif cpu_slot_map is not None and int(cpu_slot_map[expert].item()) >= 0:
                cpu_ready_route_hits += 1
        measured_tier_hits = {
            "gpu_ready": gpu_route_hits,
            "cpu_ready": cpu_ready_route_hits,
        }
        tier_route_hits: Dict[str, Any] = {
            "measured_live_l40s_gpu_cpu": measured_tier_hits,
        }
        if self.measured_direct_cpu:
            measured_tier_hits["cpu_direct_cold"] = cold_route_hits
        else:
            tier_route_hits["functional_reference_cold_ffn"] = cold_route_hits
        event = {
            "schema": "kt_cxl_pim_runtime_cold_event_v1",
            "evidence_class": self.evidence_class,
            "layer": int(owner.kt_config.layer_idx),
            "missing_experts": [int(e) for e in misses],
            "computed_cpu_experts": computed_cpu_experts,
            "cold_expert_token_counts": cold_expert_token_counts,
            "cold_token_hits": cold_token_hits,
            "cold_route_hits": cold_route_hits,
            "measured_live_gpu_route_hits": gpu_route_hits,
            "measured_live_cpu_ready_route_hits": cpu_ready_route_hits,
            "tier_route_hits": tier_route_hits,
            "token_count": cold_token_hits,
            "activation_traffic_bytes": activation_traffic_bytes,
            "activation_dtype_bytes": int(x.element_size()),
            "hidden_size": int(x.shape[-1]),
            "tensor_output_backend": self.backend_type,
            "tensor_output_source": self.functional_source,
            "timing_source": self.timing_source,
            "cpu_warm_slots_immutable": True,
            "cold_fill_or_evict_cpu_warm_slots": False,
            "current_token_waited_for_promotion": False,
            "functional_execution": functional_execution,
            "full_cpu_reference_wrapper_materialized": False,
            "caveat": (
                "measured live packed CPU cold FFN output; not measured CXL-PIM serving"
                if self.measured_direct_cpu
                else "functional reference cold FFN output; not measured PIM serving"
            ),
        }
        if not self.measured_direct_cpu:
            event["functional_backend"] = self.backend_type
            event["functional_source"] = self.functional_source
        logger.info(
            "KT cold tensor backend: evidence_class=%s layer=%d "
            "missing_experts=%s computed_cpu_experts=%s cold_token_hits=%d "
            "cold_route_hits=%d activation_traffic_bytes=%d backend=%s "
            "source=%s timing_source=%s measured_pim=false",
            self.evidence_class,
            owner.kt_config.layer_idx,
            misses[:16],
            computed_cpu_experts[:32],
            cold_token_hits,
            cold_route_hits,
            activation_traffic_bytes,
            self.backend_type,
            self.functional_source,
            self.timing_source,
        )

        if owner.tp_rank == 0:
            recorder = get_global_expert_distribution_recorder()
            recorder.on_gpu_expert_mask(
                owner.kt_config.layer_idx, owner.gpu_experts_mask_cuda
            )
        if _path_b_capture_enabled_for_layer(owner.kt_config.layer_idx) and owner.tp_rank == 0:
            _path_b_int.path_b_capture_observation(
                owner.kt_config.layer_idx,
                topk_ids,
                topk_weights=topk_weights,
                gate_input=x,
            )
        return PIMFunctionalResult(
            combine_input=StandardCombineInput(hidden_states=output),
            event=event,
        )


class DirectPackedColdCPUBackend(ReferenceColdFFNBackend):
    """Measured current-token CPU output from immutable packed GGUF backing.

    This backend is not a PIM implementation.  It uses the same real
    LLAMAFILE Q4_K/Q6_K CPU kernel as READY warm slots, with bounded reserved
    cold slots and transactional publication.  Ramulator2 timing remains a
    separate timing-only projection fed from the emitted cold event.
    """

    backend_type = "DirectPackedColdCPUBackend"
    functional_source = "direct_packed_cpu_from_immutable_backing"
    timing_source = "measured_cpu_wall"
    execute_method_name = "execute_direct_packed_cold_batch"
    evidence_class = "measured_live_l40s_gpu_cpu"
    measured_direct_cpu = True


def select_top_experts_from_batch(
    topk_ids: torch.Tensor,
    num_experts: int,
    num_gpu_experts: int,
) -> torch.Tensor:
    """Select top N most frequently activated experts from batch routing results.

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing logical expert IDs
        num_experts: Total number of experts in the layer
        num_gpu_experts: Number of experts to select for GPU

    Returns:
        Tensor of shape [num_gpu_experts] containing selected expert IDs (sorted)

    Edge cases:
        - If batch has fewer unique experts than num_gpu_experts, fills remaining
          slots with least-activated experts (maintaining determinism)
        - Handles ties by preferring lower expert IDs (deterministic)
    """
    # Count activation frequency for each expert in this batch
    expert_counts = torch.zeros(num_experts, dtype=torch.int64, device=topk_ids.device)

    # Flatten topk_ids and count occurrences
    flat_ids = topk_ids.flatten()
    # Filter out invalid IDs (< 0 or >= num_experts)
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    valid_ids = flat_ids[valid_mask]

    if valid_ids.numel() > 0:
        expert_counts.index_add_(0, valid_ids, torch.ones_like(valid_ids, dtype=torch.int64))

    # Select top num_gpu_experts by frequency
    # For ties, torch.topk with sorted=True will prefer earlier indices (deterministic)
    _, selected_indices = torch.topk(
        expert_counts,
        k=min(num_gpu_experts, num_experts),
        largest=True,
        sorted=True  # Ensures deterministic tie-breaking
    )

    # Sort selected indices for easier debugging and consistent ordering
    selected_experts = selected_indices.sort()[0]

    return selected_experts


def copy_experts_weights_int4(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy INT4 Marlin expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight_packed: Packed INT4 weights for gate+up projection
        - w13_weight_scale: FP16 scales for w13
        - w2_weight_packed: Packed INT4 weights for down projection
        - w2_weight_scale: FP16 scales for w2
    """
    weight_names = ["w13_weight_packed", "w13_weight_scale", "w2_weight_packed", "w2_weight_scale"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            # In src_layer, expert at logical_id is at index logical_id
            # In dst_layer, we write to gpu_index dst_idx
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def copy_experts_weights_fp8(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy FP8 block quant expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight: FP8 weights for gate+up projection
        - w13_weight_scale_inv: FP32 inverse scales for w13
        - w2_weight: FP8 weights for down projection
        - w2_weight_scale_inv: FP32 inverse scales for w2
    """
    weight_names = ["w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def copy_experts_weights_fp8_channel(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy FP8 per-channel quant expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight: FP8 weights for gate+up projection
        - w13_weight_scale: FP32 per-channel scales for w13
        - w2_weight: FP8 weights for down projection
        - w2_weight_scale: FP32 per-channel scales for w2
    """
    weight_names = ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def copy_experts_weights_bf16(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy BF16/unquantized expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight: BF16 weights for gate+up projection
        - w2_weight: BF16 weights for down projection
    """
    weight_names = ["w13_weight", "w2_weight"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def update_gpu_expert_mappings(
    selected_experts: torch.Tensor,
    num_experts: int,
    device: torch.device,
):
    """Update GPU expert mapping tables based on newly selected experts.

    Args:
        selected_experts: Tensor of logical expert IDs now on GPU (shape: [num_gpu_experts])
        num_experts: Total number of experts in layer
        device: Target CUDA device for mapping tensors

    Returns:
        Tuple of (gpu_experts_mask, logical_to_gpu_index, gpu_index_to_logical):
            - gpu_experts_mask: CPU bool tensor [num_experts], True = on GPU
            - logical_to_gpu_index: CUDA int32 tensor [num_experts], maps logical -> GPU index
            - gpu_index_to_logical: CPU int32 tensor [num_gpu_experts], reverse mapping
    """
    num_gpu_experts = len(selected_experts)

    # Create new mask (CPU tensor)
    gpu_experts_mask_cpu = torch.zeros(num_experts, dtype=torch.bool, device='cpu')
    gpu_experts_mask_cpu[selected_experts.cpu()] = True

    # Create logical_to_gpu_index (CUDA tensor)
    logical_to_gpu_index = torch.full(
        (num_experts,), -1, dtype=torch.int32, device=device
    )
    for gpu_idx, logical_id in enumerate(selected_experts):
        logical_to_gpu_index[logical_id] = gpu_idx

    # Create gpu_index_to_logical (CPU tensor for weight loading)
    gpu_index_to_logical_cpu = selected_experts.cpu().to(torch.int32)

    return gpu_experts_mask_cpu, logical_to_gpu_index, gpu_index_to_logical_cpu


def update_kt_wrapper_masks(
    wrapper: Optional["KTMoEWrapper"],
    gpu_experts_mask_cpu: torch.Tensor,
) -> None:
    """Update KT wrapper's internal GPU experts mask (rank 0 only).

    Args:
        wrapper: KTMoEWrapper instance (None if not rank 0)
        gpu_experts_mask_cpu: New GPU experts mask to apply

    The wrapper needs updated masks to correctly route tokens to CPU vs GPU experts.
    This is called on rank 0 only since only rank 0 has the wrapper instance.

    CRITICAL: wrapper.gpu_experts_mask is a pinned memory tensor whose pointer is shared
    with C++ code. We MUST use .copy_() to update in-place, not replace the reference.
    """
    if wrapper is None:
        return

    if hasattr(wrapper, "update_gpu_experts_mask"):
        wrapper.update_gpu_experts_mask(gpu_experts_mask_cpu)
        return

    # Fallback for older kt-kernel builds. Update wrapper's internal mask
    # IN-PLACE: the C++ code holds a pointer to this tensor's memory.
    wrapper.gpu_experts_mask.copy_(gpu_experts_mask_cpu)
    wrapper.num_gpu_experts = int(wrapper.gpu_experts_mask.sum().item())
    wrapper._gpu_experts_mask_gpu = None


class KTEPWrapperMethod(FusedMoEMethodBase):
    """Wrapper for any MoE quantization method to enable CPU-GPU expert parallelism.

    This wrapper coordinates parallel execution of:
    - GPU experts (identified by gpu_experts_mask=True) using any quantization method
    - CPU experts (identified by gpu_experts_mask=False) using AMX/AVX instructions

    The wrapper implements the submit-compute-sync pattern:
    1. Submit CPU expert computation (non-blocking)
    2. Execute GPU expert computation in parallel
    3. Synchronize and merge CPU+GPU results

    Example:
        # Wrap any GPU method with AMX/AVX CPU expert support
        gpu_method = CompressedTensorsWNA16MoEMethod(quant_config, prefix)
        kt_config = KTConfig(layer_idx=0, gpu_experts_mask=mask, ...)
        method = KTEPWrapperMethod(gpu_method, kt_config)
    """

    def __init__(
        self,
        gpu_method: FusedMoEMethodBase,
        kt_config: KTConfig,
    ):
        """Initialize the KT EP wrapper.

        Args:
            gpu_method: The quantization method to use for GPU experts
            kt_config: Configuration for KT CPU expert computation
        """
        if not KTRANSFORMERS_AVAILABLE:
            raise ImportError(
                "kt_kernel is not installed. To use KTransformers EP wrapper, please install kt_kernel."
            )

        self.gpu_method = gpu_method
        self.kt_config = kt_config
        self.gpu_experts_mask = kt_config.gpu_experts_mask  # bool tensor [num_experts], on CPU
        self.num_gpu_experts = int(self.gpu_experts_mask.sum().item())
        self.override_num_local_experts = True
        self.gpu_method.num_gpu_experts = self.num_gpu_experts
        self.tp_rank = get_tensor_model_parallel_rank()

        # Mapping tables for non-contiguous GPU expert allocation (CPU tensors)
        # Used by weight_loader to remap expert_id when loading weights
        gpu_expert_indices = torch.where(self.gpu_experts_mask)[0]
        self.logical_to_gpu_index = torch.full(
            (len(self.gpu_experts_mask),), -1, dtype=torch.int32
        )
        self.logical_to_gpu_index[gpu_expert_indices] = torch.arange(
            len(gpu_expert_indices), dtype=torch.int32
        )
        self.gpu_index_to_logical = gpu_expert_indices.to(torch.int32)

        # CUDA tensors for inference (will be set in create_weights)
        self.gpu_experts_mask_cuda = None
        self.logical_to_gpu_index_cuda = None
        self._path_b_install_stream: Optional[torch.cuda.Stream] = None
        self._path_b_install_event: Optional[torch.cuda.Event] = None
        self._path_b_async_install = os.environ.get(
            "KT_HSPB_ASYNC_INSTALL", "0"
        ).strip().lower() not in ("0", "false", "no", "off")

        self.gpu_prefill_token_threshold = kt_config.gpu_prefill_token_threshold or 0
        self._full_init_args = None
        self.wrapper: Optional[KTMoEWrapper] = None

        # Dual-stream parallelism: cpu_stream for CPU expert operations,
        # main stream for GPU computation (initialized in create_weights)
        self._cpu_stream: Optional[torch.cuda.Stream] = None
        self._sync_done_event: Optional[torch.cuda.Event] = None  # CPU computation done

        # Shared staging buffer reference (initialized in create_weights, shared across all layers)
        self._shared_staging_buffer: Optional[SharedStagingBuffer] = None
        # ``chunked_prefill_size=-1`` is SGLang's explicit "disabled"
        # contract.  The CPU/GPU hybrid path still needs one bounded staging
        # tensor for the unchunked request, so use the runner's 8192-token
        # max-total-tokens bound instead of propagating a negative dimension.
        self._staging_buffer_max_size: int = _resolve_staging_buffer_max_size(
            kt_config.chunked_prefill_size
        )
        self._cxl_pim_fills_per_full_gpu_step = int(
            os.environ.get("KT_CXL_PIM_FILLS_PER_FULL_GPU_STEP", "1")
        )
        self._cxl_pim_reference_cold_fallback = os.environ.get(
            "KT_CXL_PIM_REFERENCE_COLD_FALLBACK", "0"
        ).strip().lower() not in ("0", "false", "no", "off")
        self._cxl_pim_direct_packed_cpu_cold = os.environ.get(
            "KT_CXL_PIM_DIRECT_PACKED_CPU_COLD", "0"
        ).strip().lower() not in ("0", "false", "no", "off")
        if self._cxl_pim_reference_cold_fallback and self._cxl_pim_direct_packed_cpu_cold:
            raise ValueError(
                "reference cold fallback and measured direct packed CPU cold "
                "execution are mutually exclusive"
            )
        self._pim_functional_backend: Optional[PIMFunctionalBackend] = None
        if self._cxl_pim_direct_packed_cpu_cold:
            self._pim_functional_backend = DirectPackedColdCPUBackend(self)
        elif self._cxl_pim_reference_cold_fallback:
            self._pim_functional_backend = ReferenceColdFFNBackend(self)
        self._pim_timing_backend: Optional[PIMTimingBackend] = Ramulator2TimingBackend(
            os.environ.get("KT_CXL_PIM_COLD_EVENT_LOG", "")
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
        """Create weights for both GPU and CPU experts.

        Args:
            layer: The MoE layer module
            num_experts: Total number of experts (GPU + CPU)
            hidden_size: Hidden dimension size
            intermediate_size_per_partition: Intermediate size per TP partition
            params_dtype: Data type for parameters
            **extra_weight_attrs: Additional weight attributes
        """
        self.global_num_experts = num_experts
        self._hidden_size = hidden_size
        self._full_init_args = (
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
        )

        # Get required parameters from layer object
        # top_k: number of experts selected per token
        num_experts_per_tok = layer.top_k

        # intermediate_size_full: full intermediate size before TP partitioning
        intermediate_size_full = (
            layer.intermediate_size_per_partition * layer.moe_tp_size
        )

        layer_max_deferred = self.kt_config.max_deferred_experts_per_token or 0
        if (
            self.kt_config.max_deferred_experts_per_token is not None
            and self.kt_config.num_layers is not None
            and self.kt_config.layer_idx == self.kt_config.num_layers - 1
        ):
            layer_max_deferred = 0

        # 1. Create weights for GPU experts using the wrapped method
        # GPU weights are indexed by gpu_index (0 to num_gpu_experts-1), not logical expert ID
        # The mapping logical_to_gpu_index is used to remap IDs during weight loading and inference
        self.gpu_method.create_weights(
            layer=layer,
            num_experts=self.num_gpu_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

        # Move mask and mapping tables to GPU for inference
        target_device = next(layer.parameters()).device
        self.gpu_experts_mask_cuda = self.gpu_experts_mask.to(device=target_device)
        self.logical_to_gpu_index_cuda = self.logical_to_gpu_index.to(device=target_device)

        # Initialize dual-stream for CPU-GPU parallelism (rank 0 only)
        if self.tp_rank == 0:
            self._cpu_stream = torch.cuda.Stream(device=target_device)
            self._sync_done_event = torch.cuda.Event()

            # Get or create shared staging buffer (shared across all MoE layers to save GPU memory)
            self._shared_staging_buffer = get_or_create_shared_staging_buffer(
                max_tokens=self._staging_buffer_max_size,
                hidden_size=hidden_size,
                dtype=params_dtype,
                device=target_device,
            )

        # 2. Initialize KT wrapper for CPU experts
        # CPU experts are identified by gpu_experts_mask=False
        if self.tp_rank == 0:
            self.wrapper = KTMoEWrapper(
                layer_idx=self.kt_config.layer_idx,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                moe_intermediate_size=intermediate_size_full,
                gpu_experts_mask=self.gpu_experts_mask,
                cpuinfer_threads=self.kt_config.cpuinfer_threads,
                threadpool_count=self.kt_config.threadpool_count,
                weight_path=self.kt_config.weight_path,
                # SGLang uses -1 to disable scheduler chunking.  The native
                # LLAMAFILE wrapper still requires a positive bounded batch
                # capacity, independent of the scheduler policy.
                chunked_prefill_size=self._staging_buffer_max_size,
                method=self.kt_config.method,
                max_deferred_experts_per_token=layer_max_deferred,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process weights after loading from checkpoint.

        Args:
            layer: The MoE layer module
        """
        # 1. Process GPU weights
        if hasattr(self.gpu_method, "process_weights_after_loading"):
            self.gpu_method.process_weights_after_loading(layer)

        # 2. Load CPU weights using KT wrapper
        if self.tp_rank == 0 and self.wrapper is not None:
            torch.cuda.synchronize()

            # Get expert location metadata for CPU expert mapping
            from sglang.srt.eplb.expert_location_dispatch import (
                get_global_expert_location_metadata,
            )

            physical_to_logical_map_cpu = (
                get_global_expert_location_metadata()
                .physical_to_logical_map_cpu[self.kt_config.layer_idx]
                .contiguous()
            )
            self._cxl_pim_reference_physical_to_logical_map_cpu = (
                physical_to_logical_map_cpu.detach().to(dtype=torch.int64, device="cpu").clone().contiguous()
            )
            cpu_warm_order = self.kt_config.cpu_warm_order
            if cpu_warm_order is not None and str(self.kt_config.method).upper() == "LLAMAFILE":
                logger.info(
                    "Passing KT CPU warm order to Llamafile load_weights for layer %d: order_len=%d",
                    self.kt_config.layer_idx,
                    int(cpu_warm_order.numel()),
                )
                self.wrapper.load_weights(
                    physical_to_logical_map_cpu,
                    cpu_warm_order=cpu_warm_order,
                )
            else:
                if cpu_warm_order is not None:
                    logger.warning(
                        "Ignoring KT CPU warm order for layer %d because method=%s is not LLAMAFILE",
                        self.kt_config.layer_idx,
                        self.kt_config.method,
                    )
                self.wrapper.load_weights(physical_to_logical_map_cpu)

            if _PATH_B_RESHUFFLE_ENABLED and _path_b_int is not None:
                _path_b_int.path_b_notify_packed_source_native_ready(
                    self.kt_config.layer_idx
                )

        # 3. Path B reshuffle integration: hand this layer's final GPU
        # expert BF16 tensors to Path B as per-slot {gate, up, down}
        # slices. Under A (aliased), the pool writes through directly.
        # Under B (KT_PATH_B_COPYOUT=1), the pool owns its own memory
        # and copies out to these slices post-reshuffle — SGLang code
        # here is unaware of the mode switch.
        if _PATH_B_RESHUFFLE_ENABLED and self.tp_rank == 0:
            self._try_attach_path_b_layer(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        """Create MoE runner for computation.

        Args:
            layer: The MoE layer module
            moe_runner_config: Configuration for MoE runner
        """
        self.moe_runner_config = moe_runner_config

        # Create a separate config for GPU method without routed_scaling_factor.
        # This is because:
        # 1. GPU method's moe_sum_reduce would apply routed_scaling_factor internally
        # 2. KT CPU kernel does NOT apply routed_scaling_factor
        # 3. The combined output (GPU + CPU) would have inconsistent scaling
        # 4. routed_scaling_factor is applied uniformly in deepseek_v2.py forward_normal
        # So we disable it in GPU method to avoid double scaling on GPU part.
        gpu_runner_config = replace(moe_runner_config, routed_scaling_factor=None)
        if self.override_num_local_experts:
            gpu_runner_config = replace(
                gpu_runner_config, num_local_experts=self.num_gpu_experts
            )

        # Delegate to GPU method to create its runner
        self.gpu_method.create_moe_runner(layer, gpu_runner_config)

    def submit(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Submit CPU expert computation asynchronously (non-blocking).

        This method submits the CPU expert computation to AMX/AVX without waiting
        for completion, allowing GPU computation to proceed in parallel.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
        """
        assert (
            self.moe_runner_config.activation == "silu"
        ), "Only SiLU activation is supported."

        if self.tp_rank != 0 or self.wrapper is None:
            return

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # Submit forward task to CPU (non-blocking)
        self.wrapper.submit_forward(
            x, topk_ids, topk_weights, torch.cuda.current_stream(x.device).cuda_stream
        )

    def sync(self, x: torch.Tensor) -> torch.Tensor:
        """Synchronize and retrieve CPU expert computation results.

        This method waits for the CPU computation to complete and returns the results.

        Args:
            x: Reference tensor for shape and device information

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(x)

        # Wait for CPU computation and retrieve results
        return self.wrapper.sync_forward(
            x, torch.cuda.current_stream(x.device).cuda_stream
        )

    def _cxl_pim_slot_mode_enabled(self) -> bool:
        return (
            self.tp_rank == 0
            and self.wrapper is not None
            and getattr(self.wrapper, "cxl_pim_cpu_cache", None) is not None
        )

    def _cxl_pim_logical_to_cpu_slot_cpu(self) -> Optional[torch.Tensor]:
        if not self._cxl_pim_slot_mode_enabled():
            return None
        return getattr(self.wrapper, "cxl_pim_logical_to_cpu_slot", None)

    def _cxl_pim_runtime_misses(self, topk_ids: torch.Tensor) -> List[int]:
        return find_cpu_slot_misses_for_topk(
            topk_ids,
            self.gpu_experts_mask,
            self._cxl_pim_logical_to_cpu_slot_cpu(),
        )

    def _path_b_exact_routed_experts(self, topk_ids: torch.Tensor) -> List[int]:
        """Materialize the exact current-layer route set for the model-thread gate."""

        flat_ids = topk_ids.detach().cpu().reshape(-1)
        expert_limit = int(self.gpu_experts_mask.numel())
        routed: Set[int] = set()
        for raw_expert in flat_ids.tolist():
            expert = int(raw_expert)
            if expert < 0 or expert >= expert_limit:
                raise RuntimeError(
                    "KT Path B current-layer route is outside the logical expert range: "
                    f"layer={self.kt_config.layer_idx}, expert={expert}, "
                    f"expert_limit={expert_limit}"
                )
            routed.add(expert)
        return sorted(routed)

    def _gate_path_b_cpu_admission_for_current_routes(
        self, topk_ids: torch.Tensor
    ) -> Optional[Dict[str, Any]]:
        if (
            self.tp_rank != 0
            or not self._cxl_pim_slot_mode_enabled()
            or not _HAS_PATH_B
            or _path_b_int is None
        ):
            return None
        required = getattr(
            _path_b_int,
            "path_b_cpu_admission_route_gate_required",
            None,
        )
        if not callable(required):
            raise RuntimeError(
                "KT Path B CPU-admission route-gate predicate unavailable"
            )
        if not required(int(self.kt_config.layer_idx)):
            return None
        return _path_b_int.path_b_gate_cpu_admission_bundles_for_layer_routes(
            int(self.kt_config.layer_idx),
            self._path_b_exact_routed_experts(topk_ids),
        )

    def _settle_path_b_cpu_admission_after_cpuinfer_drain(
        self,
        *,
        drain_proven: bool,
    ) -> Optional[Dict[str, Any]]:
        if (
            self.tp_rank != 0
            or not self._cxl_pim_slot_mode_enabled()
            or not _HAS_PATH_B
            or _path_b_int is None
        ):
            return None
        return _path_b_int.path_b_settle_cpu_admission_bundles_after_cpuinfer_drain(
            int(self.kt_config.layer_idx), drain_proven=drain_proven
        )

    def _cpuinfer_sync_proves_host_drain(self) -> bool:
        """Whether BaseMoEWrapper.sync_forward blocks on CPUInfer.sync()."""

        cpu_infer = None if self.wrapper is None else getattr(
            self.wrapper, "cpu_infer", None
        )
        return bool(
            cpu_infer is not None
            and not hasattr(cpu_infer, "sync_with_cuda_stream")
        )

    def _acquire_cxl_pim_cpu_slot_leases(self, topk_ids: torch.Tensor) -> List[object]:
        if not self._cxl_pim_slot_mode_enabled():
            return []
        cache = getattr(self.wrapper, "cxl_pim_cpu_cache", None)
        if cache is None or not hasattr(cache, "acquire"):
            return []

        flat_ids = topk_ids.detach().cpu().reshape(-1)
        gpu_mask = self.gpu_experts_mask.detach().cpu().bool()
        leases: List[object] = []
        seen = set()
        try:
            for expert in flat_ids.tolist():
                expert = int(expert)
                if expert in seen:
                    continue
                seen.add(expert)
                if expert < 0 or expert >= int(gpu_mask.numel()):
                    continue
                if bool(gpu_mask[expert].item()):
                    continue
                lease = cache.acquire(self.kt_config.layer_idx, expert)
                if lease is None:
                    raise RuntimeError(
                        "KT CXL-PIM slot mode lost a READY CPU slot before "
                        f"submit: layer={self.kt_config.layer_idx}, expert={expert}"
                    )
                leases.append(lease)
        except Exception:
            self._release_cxl_pim_cpu_slot_leases(leases)
            raise
        return leases

    def _release_cxl_pim_cpu_slot_leases(self, leases: List[object]) -> None:
        if not leases or not self._cxl_pim_slot_mode_enabled():
            return
        cache = getattr(self.wrapper, "cxl_pim_cpu_cache", None)
        if cache is None or not hasattr(cache, "release"):
            return
        for lease in reversed(leases):
            cache.release(lease)
        leases.clear()

    def _sync_cxl_pim_staged_cpu_work_for_release(
        self, staged_hidden_states: Optional[torch.Tensor]
    ) -> bool:
        if staged_hidden_states is None or self.tp_rank != 0 or self._cpu_stream is None:
            return True
        try:
            with torch.cuda.stream(self._cpu_stream):
                self._sync_with_staged_input(staged_hidden_states)
                self._sync_done_event.record(self._cpu_stream)
            torch.cuda.current_stream(staged_hidden_states.device).wait_event(self._sync_done_event)
            return True
        except Exception:
            logger.exception(
                "KT CXL-PIM failed to sync staged CPU work during cleanup; "
                "leaving CPU slot leases held to avoid evicting in-flight slots"
            )
            return False

    def _guard_cxl_pim_runtime_misses(self, topk_ids: torch.Tensor) -> None:
        misses = self._cxl_pim_runtime_misses(topk_ids)
        if not misses:
            return
        raise RuntimeError(
            "KT CXL-PIM slot mode routed experts that are not resident on GPU "
            "or in a READY immutable CPU warm slot. Cold experts cannot be "
            "loaded into the CPU warm slot cache because that would mutate the "
            "GPU128+CPU64 tri_tier placement; separate reference cold compute "
            "is not wired for this live path. "
            f"layer={self.kt_config.layer_idx}, missing_experts={misses[:16]}"
        )

    def _mask_topk_to_experts(self, topk_ids: torch.Tensor, experts: List[int], keep: bool) -> torch.Tensor:
        if not experts:
            return topk_ids
        selected = torch.zeros_like(topk_ids, dtype=torch.bool)
        for expert in experts:
            selected |= topk_ids == int(expert)
        mask = selected if keep else ~selected
        return topk_ids.masked_fill(~mask, -1)

    def _try_cxl_pim_reference_fallback(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        misses: List[int],
    ) -> Optional["CombineInput"]:
        """Run functional cold reference compute without mutating CPU warm slots.

        The capacity-limited compact-slot wrapper computes GPU and READY warm
        CPU contributions. Cold experts absent from the warm slot map reuse
        the same wrapper's budgeted functional packed slots in bounded batches.
        Those ephemeral mappings publish only after load completion and are
        removed after synchronization; they never fill or evict warm slots.
        This is correctness and live-event evidence only;
        timing_source=emulated is not PIM performance evidence.
        """
        if not misses or self.tp_rank != 0 or self.wrapper is None:
            return None
        if not self._cxl_pim_reference_cold_fallback:
            return None
        if not self._cxl_pim_slot_mode_enabled():
            return None
        if self._pim_functional_backend is None:
            self._pim_functional_backend = ReferenceColdFFNBackend(self)
        result = self._pim_functional_backend.compute(layer, dispatch_output, misses)
        if result is None:
            return None
        if _HAS_PATH_B and _path_b_int is not None:
            try:
                decode_token = _path_b_int.get_global_path_b_decode_token()
            except Exception:
                decode_token = None
            if decode_token is not None:
                result.event.setdefault('decode_token', int(decode_token))
                result.event.setdefault('decode_token_source', 'path_b_global_tokens_seen')
        if self._pim_timing_backend is not None:
            self._pim_timing_backend.record_cold_event(result.event)
        return result.combine_input

    def _try_cxl_pim_direct_packed_cpu_cold(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        misses: List[int],
    ) -> Optional["CombineInput"]:
        """Run measured bounded direct-from-backing packed CPU cold output."""

        if not misses or self.tp_rank != 0 or self.wrapper is None:
            return None
        if not self._cxl_pim_direct_packed_cpu_cold:
            return None
        if not self._cxl_pim_slot_mode_enabled():
            return None
        if not isinstance(self._pim_functional_backend, DirectPackedColdCPUBackend):
            self._pim_functional_backend = DirectPackedColdCPUBackend(self)
        result = self._pim_functional_backend.compute(layer, dispatch_output, misses)
        if result is None:
            return None
        if _HAS_PATH_B and _path_b_int is not None:
            try:
                decode_token = _path_b_int.get_global_path_b_decode_token()
            except Exception:
                decode_token = None
            if decode_token is not None:
                result.event.setdefault("decode_token", int(decode_token))
                result.event.setdefault("decode_token_source", "path_b_global_tokens_seen")
        if self._pim_timing_backend is not None:
            self._pim_timing_backend.record_cold_event(result.event)
        return result.combine_input

    def _sync_pending_cxl_pim_slot_fill(self) -> None:
        if not self._cxl_pim_slot_mode_enabled():
            return
        if getattr(self.wrapper, "_pending_cpu_slot_fill", None) is None:
            return
        handle = self.wrapper.poll_cpu_slot_fill()
        if handle is not None:
            logger.info(
                "KT packed CPU async slot fill polled READY for future tokens: "
                "layer=%d expert=%d slot=%d",
                self.kt_config.layer_idx,
                handle.expert,
                handle.slot,
            )

    def _fill_cxl_pim_slots_for_future(self, topk_ids: torch.Tensor) -> None:
        if self._cxl_pim_slot_mode_enabled() and self._cxl_pim_fills_per_full_gpu_step > 0:
            logger.debug(
                "KT CXL-PIM future CPU slot fill disabled: CPU warm slots are immutable "
                "for tri_tier serving. layer=%d",
                self.kt_config.layer_idx,
            )
        return

    def _submit_with_staged_input(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        staged_hidden_states: torch.Tensor,
    ) -> None:
        """Submit CPU expert computation using staged hidden states.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
            staged_hidden_states: Pre-copied hidden states in staging buffer
        """
        assert (
            self.moe_runner_config.activation == "silu"
        ), "Only SiLU activation is supported."

        if self.tp_rank != 0 or self.wrapper is None:
            return

        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # Submit forward task using staged buffer
        self.wrapper.submit_forward(
            staged_hidden_states,
            topk_ids,
            topk_weights,
            torch.cuda.current_stream(staged_hidden_states.device).cuda_stream,
        )

    def _sync_with_staged_input(
        self, staged_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Synchronize CPU computation using staged hidden states reference.

        Args:
            staged_hidden_states: Staged buffer used in submit

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(staged_hidden_states)

        return self.wrapper.sync_forward(
            staged_hidden_states,
            torch.cuda.current_stream(staged_hidden_states.device).cuda_stream,
        )

    def _hybrid_fp32_partials_enabled(self) -> bool:
        return bool(
            self.tp_rank == 0
            and self.wrapper is not None
            and getattr(self.wrapper, "cpu_output_dtype", None) == torch.float32
        )

    def _apply_gpu_for_hybrid(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        if not self._hybrid_fp32_partials_enabled():
            return self.gpu_method.apply(layer, dispatch_output)
        apply_partial_fp32 = getattr(self.gpu_method, "apply_partial_fp32", None)
        if apply_partial_fp32 is None:
            raise RuntimeError(
                "Packed LLAMAFILE FP32 partial mode requires a GPU quantization adapter "
                "with apply_partial_fp32()"
            )
        return apply_partial_fp32(layer, dispatch_output)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        """Execute hybrid CPU+GPU MoE forward pass with parallelism.

        This is the main computation method that coordinates:
        1. Submit CPU expert computation (non-blocking)
        2. Execute GPU expert computation in parallel
        3. Synchronize CPU results and merge with GPU results

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information

        Returns:
            Combined computation results from CPU and GPU experts
        """
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        install_event = self._path_b_install_event
        if install_event is not None and x.is_cuda:
            torch.cuda.current_stream(x.device).wait_event(install_event)
            self._path_b_install_event = None

        # Record GPU expert mask for distribution tracking (rank 0 only)
        # Use gpu_experts_mask_cuda which is already on GPU for CUDA graph compatibility
        if self.tp_rank == 0:
            recorder = get_global_expert_distribution_recorder()
            recorder.on_gpu_expert_mask(
                self.kt_config.layer_idx, self.gpu_experts_mask_cuda
            )

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        num_tokens = int(x.shape[0]) if x.dim() > 0 else 0
        self._sync_pending_cxl_pim_slot_fill()

        # Check for full GPU fallback
        if (
            self.gpu_prefill_token_threshold > 0
            and num_tokens >= self.gpu_prefill_token_threshold
        ):
            ctx = self._build_full_context(layer)

            t_compute = time.perf_counter()
            result = ctx.gpu_method.apply(ctx.gpu_layer, dispatch_output)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            # The device-wide synchronization proves any publish authorized
            # by the prior token has drained, but this full-GPU token must not
            # authorize a new bundle.
            self._settle_path_b_cpu_admission_after_cpuinfer_drain(
                drain_proven=True
            )
            compute_time = (time.perf_counter() - t_compute) * 1000.0

            # Dynamic expert update: analyze batch and update GPU experts
            if self.kt_config.kt_enable_dynamic_expert_update:
                t_update = time.perf_counter()
                self._update_gpu_experts_from_batch(
                    layer=layer,
                    ctx=ctx,
                    dispatch_output=dispatch_output,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                update_time = (time.perf_counter() - t_update) * 1000.0

                if self.tp_rank == 0:
                    logger.info(
                        "KT fallback: layer %d compute = %.2f ms, expert update = %.2f ms",
                        self.kt_config.layer_idx,
                        compute_time,
                        update_time,
                    )
            else:
                if self.tp_rank == 0:
                    logger.info(
                        "KT fallback: layer %d compute = %.2f ms",
                        self.kt_config.layer_idx,
                        compute_time,
                    )

            self._fill_cxl_pim_slots_for_future(topk_ids)
            return result

        # Exact-route CPU-admission gate.  This is deliberately after the
        # full-GPU fallback return (that path never authorizes a publish) and
        # before current-token cold classification, READY lease acquisition,
        # or any CPUInfer forward/direct-cold enqueue.  The source either
        # cuts off a conflicting whole bundle, holds a not-yet-loaded bundle,
        # or enqueues one native K1/K2 publish task.
        self._gate_path_b_cpu_admission_for_current_routes(topk_ids)

        cxl_pim_misses = self._cxl_pim_runtime_misses(topk_ids)
        if cxl_pim_misses:
            cold_result = None
            try:
                cold_result = self._try_cxl_pim_direct_packed_cpu_cold(
                    layer,
                    dispatch_output,
                    cxl_pim_misses,
                )
                if cold_result is None:
                    cold_result = self._try_cxl_pim_reference_fallback(
                        layer,
                        dispatch_output,
                        cxl_pim_misses,
                    )
            finally:
                # A non-None direct-cold/reference result proves that one of
                # those synchronous backends actually ran to completion.  If
                # both adapters declined the miss, no CPUInfer drain happened
                # and an authorized publish must remain pending until a later
                # explicit stream dependency proves completion.
                if cold_result is not None:
                    self._settle_path_b_cpu_admission_after_cpuinfer_drain(
                        drain_proven=True
                    )
            if cold_result is not None:
                self._fill_cxl_pim_slots_for_future(topk_ids)
                return cold_result
            self._guard_cxl_pim_runtime_misses(topk_ids)

        cxl_pim_cpu_slot_leases = self._acquire_cxl_pim_cpu_slot_leases(topk_ids)
        cpu_task_submitted = False
        cpu_task_synced = False
        cpu_admission_host_settled = False

        staging_buffer = None
        try:
            # Step 1: Copy hidden_states to staging buffer and submit CPU computation
            # Staging buffer allows GPU computation to proceed without waiting for D2H copy
            if self.tp_rank == 0 and self._cpu_stream is not None:
                # Use shared staging buffer (shared across all MoE layers to save GPU memory)
                assert self._shared_staging_buffer is not None, "Shared staging buffer not initialized"
                staging_buffer = self._shared_staging_buffer.get_slice(x.shape[0])

                # Copy to staging buffer on main stream
                staging_buffer.copy_(x, non_blocking=True)

                # Fork to cpu_stream (waits for staging copy to complete)
                self._cpu_stream.wait_stream(torch.cuda.current_stream(x.device))
                with torch.cuda.stream(self._cpu_stream):
                    # Submit uses staging_buffer, so GPU can modify original x freely
                    self._submit_with_staged_input(
                        layer, dispatch_output, staging_buffer
                    )
                    cpu_task_submitted = True

            # Step 2: Prepare GPU computation by masking and remapping expert IDs
            # CPU expert IDs are set to -1; GPU expert IDs are remapped to GPU weight indices
            masked_topk_ids = mask_and_remap_expert_ids(
                topk_ids, self.gpu_experts_mask_cuda, self.logical_to_gpu_index_cuda
            )

            # Create modified dispatch output for GPU computation
            masked_topk_output = topk_output._replace(topk_ids=masked_topk_ids)
            masked_dispatch_output = dispatch_output._replace(
                topk_output=masked_topk_output
            )

            # Step 3: Execute GPU expert computation on main stream
            # No wait needed - staging buffer decouples CPU and GPU data access
            gpu_combine_input = self._apply_gpu_for_hybrid(layer, masked_dispatch_output)

            # Step 4: Sync CPU results on cpu_stream, then synchronize streams
            output = gpu_combine_input.hidden_states
            if self.tp_rank == 0 and self._cpu_stream is not None:
                with torch.cuda.stream(self._cpu_stream):
                    # Use staging_buffer for sync to get correct buffer reference
                    cpu_output = self._sync_with_staged_input(staging_buffer)
                    cpu_task_synced = True
                    self._sync_done_event.record(self._cpu_stream)

                # Main stream waits for cpu_stream to complete before merging results
                torch.cuda.current_stream(x.device).wait_event(self._sync_done_event)
                output = output + cpu_output
                if self._hybrid_fp32_partials_enabled():
                    output = output.to(dtype=x.dtype)

            # CPU-only extensions fall back to CPUInfer.sync(), which is a
            # real host drain.  CUDA-aware extensions instead enqueue a host
            # callback and return immediately; those bundles remain pending
            # until the next same-layer D2H gate/tick proves completion.
            if cpu_task_synced and self._cpuinfer_sync_proves_host_drain():
                self._settle_path_b_cpu_admission_after_cpuinfer_drain(
                    drain_proven=True
                )
                cpu_admission_host_settled = True

            # Path B reshuffle hook — CUDA-graph-safe sampling only.
            # The full observe / decide / install loop lives OUTSIDE the
            # captured region (driven by ModelRunner._forward_raw via
            # `path_b_tick_before_forward`). Here we only record this
            # layer's topk_ids into a preallocated GPU observation buffer
            # via `.copy_` + `.fill_` — both graph-legal. The Python
            # branches that used to fire here now run once per decode step
            # in the runner-level tick.
            if _path_b_capture_enabled_for_layer(self.kt_config.layer_idx) and self.tp_rank == 0:
                _path_b_int.path_b_capture_observation(
                    self.kt_config.layer_idx,
                    dispatch_output.topk_output.topk_ids,
                    topk_weights=dispatch_output.topk_output.topk_weights,
                    gate_input=x,
                )

            return StandardCombineInput(hidden_states=output)
        finally:
            release_slots = True
            if cpu_task_submitted and not cpu_task_synced:
                release_slots = self._sync_cxl_pim_staged_cpu_work_for_release(staging_buffer)
            try:
                if (
                    cpu_task_submitted
                    and release_slots
                    and not cpu_admission_host_settled
                    and self._cpuinfer_sync_proves_host_drain()
                ):
                    self._settle_path_b_cpu_admission_after_cpuinfer_drain(
                        drain_proven=True
                    )
            finally:
                if release_slots:
                    self._release_cxl_pim_cpu_slot_leases(cxl_pim_cpu_slot_leases)

    # ------- Path B reshuffle helpers (see `_PATH_B_RESHUFFLE_ENABLED`) -------

    def _try_attach_path_b_layer(self, layer: torch.nn.Module) -> None:
        """Hand the Path B integration per-slot {gate, up, down} BF16 views
        of this layer's GPU expert tensors. Called from
        `process_weights_after_loading` on rank 0 only, after the wrapper
        has loaded CPU weights.

        Tensor layout contract (BF16 `UnquantizedFusedMoEMethod` only):
          - `layer.w13_weight`: [num_gpu_experts, 2I, H], gate=[:I], up=[I:]
          - `layer.w2_weight`:  [num_gpu_experts, H, I]
        For quantized GPU methods (FP8/INT4), weights are packed+scaled
        and not BF16-aliasable — we fail loudly rather than attempt a
        misshaped attach. Supporting those paths is future work.
        """
        if _path_b_int is None:
            return
        integ = _path_b_int.get_global_path_b_integration()
        if integ is None:
            return
        if integ.is_finalized:
            # Another layer on this rank raced us and finished everyone; this
            # shouldn't happen under the per-layer sequential init but is
            # defensive.
            return
        packed_w13 = getattr(layer, "w13_qweight", None)
        packed_w2 = getattr(layer, "w2_qweight", None)
        if packed_w13 is not None or packed_w2 is not None:
            if packed_w13 is None or packed_w2 is None:
                raise RuntimeError("Path B packed attach requires both w13_qweight and w2_qweight")
            if isinstance(packed_w13, torch.nn.parameter.UninitializedParameter) or isinstance(
                packed_w2, torch.nn.parameter.UninitializedParameter
            ):
                # DefaultModelLoader invokes this hook before GGUF overlay
                # finalization. The overlay calls us again after materializing
                # the stable-address packed slots.
                return
            if not bool(getattr(integ, "_packed_mode", False)):
                raise RuntimeError(
                    "GGUF packed expert overlay with Path B requires "
                    "KT_PATH_B_PACKED_SLOTS=1"
                )
            if packed_w13.dtype != torch.uint8 or packed_w2.dtype != torch.uint8:
                raise TypeError(
                    f"Path B packed slots must be uint8, got {packed_w13.dtype}/{packed_w2.dtype}"
                )
            if packed_w13.dim() != 3 or packed_w2.dim() != 3:
                raise RuntimeError(
                    f"Path B packed slot shapes must be rank 3, got "
                    f"{tuple(packed_w13.shape)}/{tuple(packed_w2.shape)}"
                )
            slot_count = int(packed_w13.shape[0])
            intermediate = int(packed_w13.shape[1]) // 2
            if int(packed_w13.shape[1]) != 2 * intermediate or int(packed_w2.shape[0]) != slot_count:
                raise RuntimeError("Path B packed w13/w2 slot dimensions do not match")
            if self.wrapper is None or not callable(
                getattr(self.wrapper, "begin_packed_gpu_promotion", None)
            ):
                raise RuntimeError(
                    "Path B packed attach requires the bounded LLAMAFILE CPU/backing adapter"
                )
            slot_tensors = [
                {
                    "gate": packed_w13[slot, :intermediate, :],
                    "up": packed_w13[slot, intermediate:, :],
                    "down": packed_w2[slot],
                }
                for slot in range(slot_count)
            ]
            integ.attach_layer(
                self.kt_config.layer_idx,
                slot_tensors,
                packed_source=self.wrapper,
            )
            self._finish_path_b_layer_attach(layer, packed_w13.device)
            return
        if not (hasattr(layer, "w13_weight") and hasattr(layer, "w2_weight")):
            raise RuntimeError(
                f"Path B reshuffle requires BF16 (UnquantizedFusedMoEMethod) "
                f"GPU expert weights, but layer {self.kt_config.layer_idx} "
                f"lacks w13_weight/w2_weight (likely a quantized gpu_method). "
                f"Unset KT_PATH_B_RESHUFFLE to run without Path B reshuffle."
            )
        w13 = layer.w13_weight  # [N, 2I, H]
        w2 = layer.w2_weight    # [N, H, I]
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            raise RuntimeError(
                f"Path B reshuffle expects BF16 GPU expert tensors, got "
                f"w13_weight.dtype={w13.dtype}, w2_weight.dtype={w2.dtype}. "
                f"Unset KT_PATH_B_RESHUFFLE."
            )
        if w13.dim() != 3 or w2.dim() != 3:
            raise RuntimeError(
                f"Path B: unexpected GPU expert weight shapes "
                f"w13={tuple(w13.shape)}, w2={tuple(w2.shape)} — expected "
                f"[N, 2I, H] and [N, H, I]."
            )
        N = w13.shape[0]
        I_half = w13.shape[1] // 2
        H = w13.shape[2]
        if w13.shape[1] != 2 * I_half or w2.shape != (N, H, I_half):
            raise RuntimeError(
                f"Path B: GPU expert weight shape mismatch w13={tuple(w13.shape)} "
                f"w2={tuple(w2.shape)}"
            )
        # Assemble per-slot dict of BF16 views. Under copy-out the pool
        # writes into its own tensors and copies here; under aliasing the
        # pool's dequant kernel writes directly into these views.
        slot_tensors = []
        for s in range(N):
            slot_tensors.append({
                "gate": w13[s][:I_half, :],
                "up":   w13[s][I_half:, :],
                "down": w2[s],
            })
        integ.attach_layer(self.kt_config.layer_idx, slot_tensors)

        self._finish_path_b_layer_attach(layer, w13.device)

    def _finish_path_b_layer_attach(
        self, layer: torch.nn.Module, slot_device: torch.device
    ) -> None:
        """Register graph-safe driver state and exact initial slot owners."""

        if _path_b_int is None:
            return
        integ = _path_b_int.get_global_path_b_integration()
        if integ is None:
            return

        # Register CUDA-graph-safe driver state for this layer:
        # obs buffer size comes from the server's max decode graph bs
        # (stashed on the layer by SGLang when --cuda-graph-max-bs is
        # honored); fall back to a conservative 256 (buffer is tiny,
        # ~8 KB/layer at K=8). Topk K is read from the model config
        # via layer.top_k.
        obs_max_B = getattr(layer, "cuda_graph_max_bs", None)
        if obs_max_B is None:
            # Try server-args stash that KTEPWrapperMethod sets up at init.
            obs_max_B = getattr(self, "_cuda_graph_max_bs", None)
        if obs_max_B is None:
            obs_max_B = 256
        obs_K = int(getattr(layer, "top_k", 8))
        hidden_dim = getattr(layer, "hidden_size", 0) or getattr(self, "_hidden_size", 0)
        integ.attach_layer_driver(
            layer_id=self.kt_config.layer_idx,
            num_gpu_experts=self.num_gpu_experts,
            device=slot_device,
            obs_max_B=int(obs_max_B),
            obs_K=obs_K,
            install_callback=self._install_path_b_update,
            hidden_dim=hidden_dim,
        )

        # Seed the pool with initial frequency-based placement so it knows
        # which experts are already on GPU (avoids unnecessary re-promotes).
        slot_to_logical = self.gpu_index_to_logical.detach().to(
            dtype=torch.int64, device="cpu"
        )
        expert_to_slot = {
            int(expert): int(slot)
            for slot, expert in enumerate(slot_to_logical.tolist())
            if int(expert) >= 0
        }
        integ.seed_pool_from_initial_placement(
            self.kt_config.layer_idx, expert_to_slot,
        )

    def _install_path_b_update(
        self,
        update: "_path_b_int.ReshuffleUpdate",
    ) -> None:
        """Install a Path B reshuffle update into wrapper + CPU-wrapper state.

        Called from `PathBIntegration.tick_between_forwards` (OUTSIDE any
        captured CUDA graph) via the install callback registered in
        `_try_attach_path_b_layer`. All writes are in-place `.copy_` into
        tensors whose addresses the captured graph already holds, so the
        NEXT graph replay reads the fresh mask / mapping / weights.

        Per-layer atomicity: the `update` object carries a self-consistent
        mask + mapping + resident triple built inside `maybe_reshuffle`;
        even if a later layer's install raises, this layer's state is
        left fully updated — never split mid-tensor.
        """
        # LOG_DEMOTED_FOR_OVERHEAD: was logger.info; 48 formatted log
        # writes per round is measurable. info-level still fires once at
        # first install per session via the debug handler if needed.
        logger.debug(
            "Path B reshuffle: layer %d installed (promoted=%d demoted=%d "
            "resident=%d alignments_total=%d)",
            self.kt_config.layer_idx,
            len(update.alignment_report.promoted),
            len(update.alignment_report.demoted),
            int(update.gpu_experts_mask_cpu.sum().item()),
            _path_b_int.get_global_path_b_integration().runtime._alignments_performed,
        )
        if getattr(update, "delta_install", False) and hasattr(self, "logical_to_gpu_index"):
            promoted = list(update.alignment_report.promoted)
            demoted = list(update.alignment_report.demoted)
            device = self.logical_to_gpu_index_cuda.device
            if demoted:
                demoted_cpu = torch.tensor(demoted, dtype=torch.long, device="cpu")
                demoted_cuda = demoted_cpu.to(device=device, non_blocking=True)
                self.gpu_experts_mask_cuda[demoted_cuda] = False
                self.logical_to_gpu_index_cuda[demoted_cuda] = -1
                mask_idx = demoted_cpu if self.gpu_experts_mask.device.type == "cpu" else demoted_cuda
                l2g_idx = demoted_cpu if self.logical_to_gpu_index.device.type == "cpu" else demoted_cuda
                self.gpu_experts_mask[mask_idx] = False
                self.logical_to_gpu_index[l2g_idx] = -1
                if self.wrapper is not None:
                    wrapper_mask = self.wrapper.gpu_experts_mask
                    wrapper_idx = demoted_cpu if wrapper_mask.device.type == "cpu" else demoted_cuda
                    wrapper_mask[wrapper_idx] = False
            if promoted:
                promoted_cpu = torch.tensor(promoted, dtype=torch.long, device="cpu")
                promoted_cuda = promoted_cpu.to(device=device, non_blocking=True)
                slot_list = getattr(update, "delta_promoted_slots", None)
                if slot_list is not None:
                    promoted_slots_cpu = torch.tensor(slot_list, dtype=torch.int32, device="cpu")
                    promoted_slots = promoted_slots_cpu.to(device=device, non_blocking=True)
                else:
                    promoted_slots = update.logical_to_gpu_index_cuda[promoted_cuda]
                    promoted_slots_cpu = promoted_slots.cpu()
                self.gpu_experts_mask_cuda[promoted_cuda] = True
                self.logical_to_gpu_index_cuda[promoted_cuda] = promoted_slots
                mask_idx = promoted_cpu if self.gpu_experts_mask.device.type == "cpu" else promoted_cuda
                l2g_idx = promoted_cpu if self.logical_to_gpu_index.device.type == "cpu" else promoted_cuda
                l2g_slots = promoted_slots_cpu if self.logical_to_gpu_index.device.type == "cpu" else promoted_slots
                self.gpu_experts_mask[mask_idx] = True
                self.logical_to_gpu_index[l2g_idx] = l2g_slots
                if self.wrapper is not None:
                    wrapper_mask = self.wrapper.gpu_experts_mask
                    wrapper_idx = promoted_cpu if wrapper_mask.device.type == "cpu" else promoted_cuda
                    wrapper_mask[wrapper_idx] = True
            self.gpu_index_to_logical = update.gpu_index_to_logical_cpu
            return

        _install_t0 = time.perf_counter_ns()
        _t_log = 0.0
        _t_mask = 0.0
        _t_l2g = 0.0
        _t_cpu = 0.0
        _t_wrapper = 0.0
        _async_enqueued = False
        if (
            self._path_b_async_install
            and self.gpu_experts_mask_cuda is not None
            and self.gpu_experts_mask_cuda.device.type == "cuda"
        ):
            device = self.gpu_experts_mask_cuda.device
            if self._path_b_install_stream is None:
                self._path_b_install_stream = torch.cuda.Stream(device=device)
            stream = self._path_b_install_stream
            with torch.cuda.stream(stream):
                _tm0 = time.perf_counter_ns()
                self.gpu_experts_mask_cuda.copy_(update.gpu_experts_mask_cpu, non_blocking=True)
                _t_mask = (time.perf_counter_ns() - _tm0) / 1e6
                _tl0 = time.perf_counter_ns()
                self.logical_to_gpu_index_cuda.copy_(update.logical_to_gpu_index_cuda, non_blocking=True)
                _t_l2g = (time.perf_counter_ns() - _tl0) / 1e6
            event = torch.cuda.Event()
            event.record(stream)
            self._path_b_install_event = event
            _async_enqueued = True
        else:
            _tm0 = time.perf_counter_ns()
            self.gpu_experts_mask_cuda.copy_(update.gpu_experts_mask_cpu)
            _t_mask = (time.perf_counter_ns() - _tm0) / 1e6
            _tl0 = time.perf_counter_ns()
            self.logical_to_gpu_index_cuda.copy_(update.logical_to_gpu_index_cuda)
            _t_l2g = (time.perf_counter_ns() - _tl0) / 1e6
        _tc0 = time.perf_counter_ns()
        self.gpu_experts_mask = update.gpu_experts_mask_cpu
        self.logical_to_gpu_index = update.logical_to_gpu_index_cuda.cpu()
        self.gpu_index_to_logical = update.gpu_index_to_logical_cpu
        _t_cpu = (time.perf_counter_ns() - _tc0) / 1e6
        _tw0 = time.perf_counter_ns()
        update_kt_wrapper_masks(self.wrapper, update.gpu_experts_mask_cpu)
        _t_wrapper = (time.perf_counter_ns() - _tw0) / 1e6
        update.install_timings_ms = {
            "poll_cb_log": _t_log,
            "poll_cb_mask_cuda": _t_mask,
            "poll_cb_l2g_cuda": _t_l2g,
            "poll_cb_cpu_state": _t_cpu,
            "poll_cb_wrapper_mask": _t_wrapper,
            "poll_cb_total_inner": (time.perf_counter_ns() - _install_t0) / 1e6,
            "poll_cb_async_enqueued": 1.0 if _async_enqueued else 0.0,
        }

    def _update_gpu_experts_from_batch(
        self,
        layer: torch.nn.Module,
        ctx: "SharedFullContext",
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Update original layer's GPU experts based on current batch statistics.

        This method:
        1. Analyzes topk_ids to find most frequently activated experts
        2. Copies selected expert weights from ctx.gpu_layer to layer
        3. Updates all mapping tables (gpu_experts_mask, logical_to_gpu_index, etc.)
        4. Broadcasts changes across TP ranks for consistency

        Args:
            layer: Original MoE layer with subset of GPU experts
            ctx: SharedFullContext containing temporary full GPU layer
            dispatch_output: Current batch dispatch output with routing information
        """
        # Step 1: Select top experts (rank 0 computes, broadcasts to all ranks)
        topk_ids = dispatch_output.topk_output.topk_ids
        device = topk_ids.device

        if self.tp_rank == 0:
            selected_experts = select_top_experts_from_batch(
                topk_ids=topk_ids,
                num_experts=self.global_num_experts,
                num_gpu_experts=self.num_gpu_experts,
            )
        else:
            # Create placeholder on other ranks
            selected_experts = torch.zeros(
                self.num_gpu_experts, dtype=torch.int64, device=device
            )

        # Broadcast selected experts to all ranks for consistent weight updates
        if dist.is_initialized():
            dist.broadcast(selected_experts, src=0, group=get_tp_group().device_group)

        # Step 2: Copy weights from temporary layer to original layer
        if ctx.is_fp8_quant:
            copy_experts_weights_fp8(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )
        elif ctx.is_fp8_channel_quant:
            copy_experts_weights_fp8_channel(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )
        elif ctx.is_bf16_quant:
            copy_experts_weights_bf16(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )
        else:
            copy_experts_weights_int4(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )

        # Step 3: Update mapping tables
        gpu_experts_mask_cpu, logical_to_gpu_index_cuda, gpu_index_to_logical_cpu = (
            update_gpu_expert_mappings(
                selected_experts=selected_experts,
                num_experts=self.global_num_experts,
                device=device,
            )
        )

        # Update instance variables (both CPU and CUDA versions)
        # CRITICAL: Use .copy_() for CUDA tensors to maintain same buffer for CUDA graph compatibility
        # CUDA graph captures tensor memory addresses during decode phase, so we must update
        # in-place rather than replacing the tensor reference
        self.gpu_experts_mask = gpu_experts_mask_cpu  # CPU tensor, safe to replace
        self.gpu_experts_mask_cuda.copy_(gpu_experts_mask_cpu)  # In-place update for CUDA graph
        self.logical_to_gpu_index = logical_to_gpu_index_cuda.cpu()  # CPU version for weight loading
        self.logical_to_gpu_index_cuda.copy_(logical_to_gpu_index_cuda)  # In-place update for CUDA graph
        self.gpu_index_to_logical = gpu_index_to_logical_cpu  # CPU tensor, safe to replace

        # Step 4: Update KT wrapper (rank 0 only)
        if self.tp_rank == 0:
            update_kt_wrapper_masks(self.wrapper, gpu_experts_mask_cpu)

        # Log expert changes (rank 0 only)
        if self.tp_rank == 0:
            logger.debug(
                "KT dynamic update: layer %d updated GPU experts to: %s",
                self.kt_config.layer_idx,
                selected_experts.cpu().tolist(),
            )

    def __getattr__(self, name: str):
        """Delegate attribute access to the wrapped GPU method.

        This allows the wrapper to transparently expose attributes and methods
        from the wrapped GPU quantization method.

        Args:
            name: Attribute name

        Returns:
            Attribute value from gpu_method
        """
        # Avoid infinite recursion for internal attributes
        if name in ("gpu_method", "wrapper", "kt_config"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        return getattr(self.gpu_method, name)

    def _build_full_context(self, layer: torch.nn.Module) -> "SharedFullContext":
        global _SHARED_FULL_CONTEXT

        if _SHARED_FULL_CONTEXT is None:
            _SHARED_FULL_CONTEXT = SharedFullContext(
                layer=layer,
                init_args=self._full_init_args,
                global_num_experts=self.global_num_experts,
                moe_runner_config=self.moe_runner_config,
            )

        _SHARED_FULL_CONTEXT.load(
            layer_idx=self.kt_config.layer_idx,
            wrapper=self.wrapper,
            original_layer=layer,
            gpu_experts_mask=self.gpu_experts_mask,
            logical_to_gpu_index=self.logical_to_gpu_index,
        )
        return _SHARED_FULL_CONTEXT
