# Copyright (c) 2025 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from enum import Enum, unique
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .utils import compute_hash


@unique
class CompileMode(Enum):
    """
    The compilation approach used for torch.compile-based compilation of the model.

    NONE: No torch.compile compilation is applied, model runs in fully eager pytorch mode. The model runs as-is.
    TORCH_COMPILE: The standard `torch.compile` compilation pipeline.
    MAGI_COMPILE: Custom Inductor-based backend with caching, piecewise compilation, shape specialization, and custom passes.
    """

    NONE = 'NONE'
    TORCH_COMPILE = 'TORCH_COMPILE'
    MAGI_COMPILE = 'MAGI_COMPILE'


@unique
class CudaGraphMode(Enum):
    """
    Constants for the cudagraph mode in CompileConfig.

    NONE: No cudagraph is used.
    PIECEWISE: Cudagraph is used for piecewise compilation.
    FULL: Cudagraph is used for full compilation.
    """

    NONE = 'NONE'
    PIECEWISE = 'PIECEWISE'
    FULL = 'FULL'


class PassConfig(BaseModel):
    """Configuration for custom Inductor passes."""

    # TODO: Add custom fusion passes (RMSNorm/SiluMul+quant, Attention+quant, AllReduce fusion).
    # TODO: Add no-op elimination pass.
    # TODO: Add sequence parallelism pass and async TP pass.
    # TODO: Add Ulysses overlap pass.
    enable_sage_attn: bool = Field(
        False,
        description=(
            "Whether to replace flash attention with sage attention. "
            "Env var: MAGI_COMPILE_PASS_CONFIG__ENABLE_SAGE_ATTN (1/0/true/false)."
        ),
    )
    enable_conv_channels_last: bool = Field(
        True,
        description=(
            "Forces channels-last (NHWC/NDHWC) inputs/weights at conv boundaries "
            "so cuDNN can select faster layout-optimized kernels. "
            "True (default): register and let its internal heuristics decide whether to "
            "apply (currently: static shapes AND conv-heavy graphs). "
            "False: do not register the pass at all. "
            "Env var: MAGI_COMPILE_PASS_CONFIG__ENABLE_CONV_CHANNELS_LAST (1/0/true/false)."
        ),
    )
    enable_nd_tiling_workaround: bool = Field(
        True,
        description=(
            "Triton ND-tiling workaround (prefer_nd_tiling + max_tiles=3 + tile_reductions) "
            "for Inductor's coalesce tiling bailing out under dynamic shapes. "
            "True (default): register the pass and let its internal heuristics decide whether to "
            "apply under dynamic shapes and conv-heavy graphs. "
            "False: do not register the pass at all. "
            "Env var: MAGI_COMPILE_PASS_CONFIG__ENABLE_ND_TILING_WORKAROUND (1/0/true/false)."
        ),
    )
    nd_tiling_max_tiles: int = Field(
        2,
        ge=1,
        le=3,
        description=(
            "max_tiles the ND-tiling workaround sets. 2 (default) is safe: Inductor's Grid2D "
            "folds a y-grid overflow into z. 3 is experimental -- Grid3D has no z-overflow "
            "handling, so a conv-heavy dynamic-shape graph (turbo VAE at 1080p) can exceed "
            "CUDA's 65535 z-grid limit. "
            "Env var: MAGI_COMPILE_PASS_CONFIG__ND_TILING_MAX_TILES."
        ),
    )
    enable_mm_epilogue_fusion: bool = Field(
        False,
        description=(
            "Whether to enable the matmul + elementwise epilogue fusion pass. "
            "On RTX 5090 (sm_120) this lowers fused chains to a CUTLASS Sm80EVT "
            "kernel via the fusion.MatmulEvtEpilogueFusionPass; on H100 "
            "(sm_90) the swiglu sub-path additionally uses the native Sm90 "
            "TMA + WGMMA DualGemm. The pass is a no-op on older architectures "
            "regardless of this flag, but the flag still controls whether it "
            "is registered at all. "
            "Settable via the MAGI_COMPILE_PASS_CONFIG__ENABLE_MM_EPILOGUE_FUSION env var."
        ),
    )
    force_int64_indexing_for_dynamic_shapes: bool = Field(
        True,
        description=(
            "Generate int64 indexing for every Triton kernel (pointwise, reduction and template) whose sizes depend "
            "on a dynamic dim. Inductor otherwise picks int32 whenever the first compile's example sizes fit, or "
            "whenever the guards recorded while tracing bound them, and MagiCompiler never checks those guards, so "
            "a graph first compiled on a small input overflows on a larger one. Static-shape kernels still use "
            "int32 when they fit. "
            "Part of the compile cache key, so artifacts built before the switch are not reused. "
            "Env var: MAGI_COMPILE_PASS_CONFIG__FORCE_INT64_INDEXING_FOR_DYNAMIC_SHAPES (1/0/true/false)."
        ),
    )

    _HASH_EXCLUDE_FIELDS = frozenset({"cache_root_dir", "disable_cache", "assert_cache_hit"})

    @property
    def hash(self) -> str:
        data = {k: v for k, v in self.model_dump(mode="json").items() if k not in self._HASH_EXCLUDE_FIELDS}
        if self.force_int64_indexing_for_dynamic_shapes:
            # Artifacts of the earlier rule, which still trusted the traced guards, must not be reused.
            data["int64_indexing_rule"] = "any_free_symbol"
        return compute_hash(data)

    # Compatible with torch pass
    def uuid(self) -> str:
        return self.hash


@unique
class RecomputePolicy(Enum):
    """
    Defines the strategy for activation recomputation (rematerialization) to trade off
    memory usage against computational overhead.

    HANDCRAFT:
        A manual strategy where the user controls the trade-off via a `memory_budget`
        parameter. This parameter acts as a threshold (0.0 to 1.0) determining the
        target percentage of activations to save.

    HEURISTIC:
        A rule-based strategy that selectively saves activations from compute-bound
        operators (e.g., MatMul, Attention). Conversely, outputs from memory-bound
        or element-wise operators are prioritized for recomputation to save memory.

    AUTOSEARCH (Work In Progress):
        An automated strategy that searches for the optimal set of saved tensors based
        on available device memory. It prioritizes saving tensors with high computational
        cost relative to their memory footprint.
    """

    HANDCRAFT = "HANDCRAFT"
    HEURISTIC = "HEURISTIC"
    AUTOSEARCH = "AUTOSEARCH"


class RecomputeConfig(BaseModel):
    recompute_policy: RecomputePolicy = Field(RecomputePolicy.HEURISTIC, description="Recompute policy.")
    custom_compute_sensitive_ops: list[str] = Field(
        default_factory=list, description="Custom compute sensitive ops, registered by @magi_register_custom_op"
    )
    memory_budget: float = Field(0.5, description="Activation memory budget for recomputation, only used for handcraft.")


@unique
class OffloadPolicy(Enum):
    """
    The policy for offloading the model to CPU.

    BASE:
        The base policy for offloading the model to CPU.
        Offload all the submodules to CPU.
    COST_EFFECTIVE:
        The cost effective policy for offloading the model to CPU.
        Offload the submodules to CPU based on the cost effective policy.
    HEURISTIC:
        The heuristic policy for offloading the model to CPU.
        Offload the submodules to CPU based on the heuristic policy.
    """

    BASE = "BASE"
    COST_EFFECTIVE = "COST_EFFECTIVE"
    HEURISTIC = "HEURISTIC"


class OffloadConfig(BaseModel):
    model_cpu_offload: bool = Field(False, description="Whether to offload the model to CPU.")
    gpu_resident_weight_ratio: float = Field(
        0.3, description="The ratio of GPU memory to keep when offloading the model to CPU."
    )
    offload_policy: OffloadPolicy = Field(
        OffloadPolicy.COST_EFFECTIVE, description="The policy for offloading the model to CPU."
    )
    bandwidth_safety_factor: float = Field(0.9, description="The safety factor for the H2D bandwidth.")
    max_prefetch_lookahead: int = Field(2, description="Max layers to prefetch ahead. 0 disables prefetch to save GPU memory.")
    force_per_rank_weights: bool | None = Field(
        None,
        description=(
            "Override for per-rank shared memory mode.  When None (default), "
            "MagiCompiler compares each weight's fingerprint across the ranks of "
            "a host: weights identical on all of them (e.g. the dense weights "
            "under expert parallelism) share one mmap per host if its shared "
            "memory has room, the rest stay per rank.  Set to True to keep every "
            "weight per rank, or False to skip the fingerprints and the room check "
            "and share every weight.  Shared weights that differ from local rank "
            "0's byte for byte always stay per rank.  "
            "Env var: MAGI_COMPILE_OFFLOAD_CONFIG__FORCE_PER_RANK_WEIGHTS (1/0/true/false)."
        ),
    )
    graph_weight_offload: bool = Field(
        False,
        description=(
            "Compile-time CPU weight offload for inference with SimpleFSDP (NCCL) or unsharded parameters. "
            "Use no_grad or inference_mode; gradients for offloaded weights are unsupported. "
            "Requires MAGI_COMPILE, disable_graph_split=True and cudagraph_mode=NONE; "
            "incompatible with model_cpu_offload and aot. "
            "For host-built models, load checkpoints and finish dtype conversion before the first CUDA move. "
            "For meta-built models, finish dtype conversion before to_empty, then load checkpoints before handoff. "
            "Once parked, dtype conversions are unsupported. Checkpoint reloads after handoff are rejected; "
            "a parent load may modify earlier modules before reaching the guarded model. "
            "Handoff temporarily allocates one CUDA shard. "
            "In multi-rank WORLD, all ranks must compile the same graphs in the same order, including ranks "
            "without offloaded weights. With profile_sync, cache misses are synchronized across ranks. "
            "See offload_max_device_weight_mib for the device-weight scheduling budget."
        ),
    )
    offload_min_shard_mib: int = Field(1, ge=0, description="Minimum local-shard size in MiB for weight offload.")
    offload_keep_on_device_mib: int = Field(
        0,
        ge=0,
        description=(
            "Per-GPU MiB of offloadable weights, taken in parameter order up to the first that does not fit, that "
            "stay on the device with no host copy and never move. 0 offloads every eligible weight. Residents of "
            "offload_max_device_weight_mib instead keep their pinned host copy."
        ),
    )
    offload_host_weight_sharing: Literal["off", "per_numa_node", "per_host_interleaved"] = Field(
        "off",
        description=(
            "Share identical unsharded CPU weights across ranks on their first CUDA move. 'off': a private copy per "
            "rank; 'per_numa_node': one copy per GPU NUMA node, placed on that node; 'per_host_interleaved': one copy "
            "per host, interleaved over its NUMA nodes. NUMA placement is best effort. FSDP shards and to_empty weights "
            "stay private. When enabled, every WORLD rank must move the same compiled models to CUDA in the same order, "
            "and the ranks of a host must share a PID namespace."
        ),
    )
    defer_host_materialization: bool = Field(
        False,
        description=(
            "With graph_weight_offload on a host-built model: the first CUDA move only records each offloadable "
            "weight's CPU original (e.g. a checkpoint mmap) and binds its slot to a shared zero placeholder, so "
            "nothing is read or pinned yet. When the first compile of the model has chosen the resident weights, "
            "and before the compiled graph runs, every weight is copied once: resident ones into device memory "
            "with no host copy, the rest into pinned host memory (shared per offload_host_weight_sharing). Later "
            "compiles keep that resident set. Weights without a host copy cannot move back to the host, so the "
            "model must stay on CUDA. Meta-built (to_empty) models are refused. Unless offload_host_weight_sharing "
            "is 'off', every compile of the model is a collective over WORLD. "
            "Env var: MAGI_COMPILE_OFFLOAD_CONFIG__DEFER_HOST_MATERIALIZATION."
        ),
    )
    offload_max_device_weight_mib: int = Field(
        0,
        ge=0,
        description=(
            "Per-GPU scheduling budget in MiB for resident weights and in-flight H2D buffers. "
            "The unhoisted live-buffer peak is a minimum and may exceed the budget. "
            "This is not a total GPU-memory cap; other graph buffers and resident-load D2D outputs are excluded. "
            "0 disables residency and allows the unhoisted peak plus one largest load in flight."
        ),
    )
    offload_h2d_bandwidth_gbps: float = Field(
        0.0,
        ge=0.0,
        description=(
            "H2D bandwidth in GB/s for scheduling; 0 uses a process-cached rank-local pinned-memory probe. "
            "The probe does not account for contention between ranks sharing a host link."
        ),
    )


class FSDPConfig(BaseModel):
    """Whole-graph FSDP weight all-gather / compute overlap (SimpleFSDP models
    compiled with ``disable_graph_split=True``).
    """

    enable_fsdp: bool = Field(
        False,
        description=(
            "Lower SimpleFSDP weight prim_redistribute to explicit collectives, bucket them during scheduling "
            "(bucket_mode), "
            "and install the latest-safe-launch reorder pass that hoists each all-gather launch just far "
            "enough upstream for compute to hide it. Requires cudagraph_mode=NONE. Applies only to graphs compiled "
            "with disable_graph_split=True; split-graph compiles that share this flag (e.g. a VAE) skip it."
        ),
    )
    bucket_mode: Literal["none", "auto"] = Field(
        "auto",
        description=(
            "'none': one all-gather and wait per weight. 'auto': merge small weight gathers during Inductor "
            "scheduling using the cost model and auto_bucket_overhead_ratio. Supports NCCL and copy-engine gathers."
        ),
    )
    bucket_size_mib: int = Field(
        0, ge=0, description="bucket_mode='auto': merged local-shard MiB cap (0 = none); a single gather may exceed it."
    )
    auto_bucket_overhead_ratio: float | None = Field(
        None,
        gt=0.0,
        lt=1.0,
        description=(
            "Maximum fixed-launch-cost share used to size auto buckets. Smaller values merge more gathers "
            "and may allocate more weight memory early. None selects 0.1 for NCCL or 0.5 for copy-engine; "
            "an explicit value applies to both."
        ),
    )
    cost_mode: Literal["profile_sync", "analytical"] = Field(
        "profile_sync",
        description=(
            "Cost model for the reorder placement. "
            "'profile_sync' (default): real per-op profiling; entries shared across ranks "
            "are re-measured in rank-lockstep and max-reduced (works even when per-rank graphs diverge). "
            "'analytical': Inductor roofline -- rank-deterministic, less accurate, deadlock-free fallback."
        ),
    )
    gather_prefetch_depth: int = Field(
        1,
        ge=0,
        description=(
            "Gathers a launch may be hoisted ahead of its own position (0 = as far as its inputs allow). "
            "A hoisted gather holds its shard from the launch until the layer reads it, so depth is bought "
            "with resident memory; off graph weight offload, a 400B step has room for one."
        ),
    )
    max_inflight_gather_mib: int = Field(
        0,
        ge=0,
        description=(
            "Gathered MiB a hoisted launch may keep resident ahead of its consumer (0 = unbounded). "
            "A hoist buys overlap with memory: the shard is live from the launch until the layer reads it. "
            "Set it to the headroom the model leaves on the card."
        ),
    )
    comm_overlap_window_margin_ns: float = Field(
        5000.0,
        ge=0.0,
        description=(
            "Extra headroom (ns) added to each collective's runtime when sizing its compute window, "
            "absorbing estimator error + launch latency."
        ),
    )
    comm_overlap_window_scale: float = Field(
        1.1,
        ge=1.0,
        description=(
            "Multiplier on each collective's estimated runtime when sizing its compute window "
            "(need = comm * scale + margin): collectives are measured in isolation but run concurrent "
            "with the compute that hides them (~1.4-1.5x slower in-situ on 8xH100)."
        ),
    )
    transport: Literal["nccl", "copy_engine"] = Field(
        "nccl",
        description=(
            "Weight all-gather path. 'nccl': SM kernels. 'copy_engine': bind weights into "
            "symmetric memory and gather with peer copy-engine reads (0 SM, no per-step barrier). "
            "Needs NVLink on the FSDP mesh dim and static weights; unbound weights stay on NCCL."
        ),
    )
    symm_min_shard_mib: int = Field(
        0,
        ge=0,
        description=(
            "Minimum local-shard MiB to bind for copy_engine. Smaller shards stay on NCCL. " "0 = bind every eligible weight."
        ),
    )


def _find_cutlass_root() -> str:
    """Return the CUTLASS source root, or empty string if not found."""
    path = os.environ.get("MAGI_CUTLASS_ROOT", "/usr/local/cutlass")
    if os.path.isdir(path):
        return path
    return ""


class CompileConfig(BaseSettings):
    """Top-level configuration consumed by ``magi_compile`` and the MagiCompiler backend.

    All fields can be overridden via environment variables with a ``MAGI_COMPILE_``
    prefix (e.g. ``MAGI_COMPILE_AOT=1``, ``MAGI_COMPILE_BACKEND=eager``).
    Priority: user ``config_patch`` > env var > hardcoded default.
    """

    model_config = SettingsConfigDict(
        env_prefix="MAGI_COMPILE_",
        # Nested sub-configs (e.g. pass_config, offload_config) are reachable via
        # ``MAGI_COMPILE_<SUBCONFIG>__<FIELD>`` env vars, e.g.
        # ``MAGI_COMPILE_PASS_CONFIG__ENABLE_ND_TILING_WORKAROUND=1``.
        env_nested_delimiter="__",
        populate_by_name=True,
        cli_parse_args=True,
        cli_ignore_unknown_args=True,
        cli_implicit_flags=True,
    )

    # ---- Basic configs ----
    backend: Literal["inductor", "eager"] = Field(
        "inductor", description="TorchInductor backend to use. 'inductor' for optimized codegen, 'eager' for debugging."
    )
    compile_mode: CompileMode = Field(
        default=CompileMode.MAGI_COMPILE,
        description=(
            "Compilation strategy: NONE (eager), TORCH_COMPILE (vanilla torch.compile), "
            "or MAGI_COMPILE (piecewise compilation with caching and custom passes)."
        ),
    )
    cache_root_dir: str = Field(
        default=os.path.expanduser("~/.cache/magi_compiler"),
        description="Root directory for persisting compiled artifacts and debug dumps.",
    )
    cutlass_root: str = Field(
        default_factory=_find_cutlass_root,
        description="Path to the CUTLASS source tree. Default: $MAGI_CUTLASS_ROOT or /usr/local/cutlass.",
    )

    # ---- Compilation mode ----
    aot: bool = Field(
        default=False,
        description=(
            "Enable AOT (Ahead-Of-Time) compilation. Persists compiled artifacts to disk "
            "and loads from cache on startup to skip Dynamo tracing."
        ),
    )
    disable_cache: bool = Field(False, description="Force re-compilation by ignoring any cached piecewise compiled artifacts.")
    assert_cache_hit: bool = Field(
        False,
        description=(
            "When True, raise RuntimeError on compile cache miss instead of recompiling. "
            "Use to verify that a pre-baked compile cache covers all subgraphs. "
            "Env var: MAGI_COMPILE_ASSERT_CACHE_HIT."
        ),
    )

    # ---- CPU Offload ----
    offload_config: OffloadConfig = Field(
        OffloadConfig(), description="Configuration for CPU offloading of model weights and activations."
    )

    # ---- Inductor configs ----
    enable_inductor_max_autotune: bool = Field(False, description="Enable Inductor max_autotune for kernel selection.")
    enable_inductor_coordinate_descent_tuning: bool = Field(
        False, description="Enable Inductor coordinate_descent_tuning for kernel selection."
    )
    compile_sizes: list[int] = Field(
        default_factory=list,
        description=(
            "Explicit sequence lengths to pre-compile. An empty list means a single dynamic-shape compilation is used."
        ),
    )
    splitting_ops: list[str] = Field(
        default_factory=list,
        description=(
            "Custom operator names at which the FX graph is split into piecewise sub-graphs. "
            "Each sub-graph between two splitting ops is compiled independently by Inductor."
        ),
    )
    custom_collective_ops: list[str] = Field(
        default_factory=list,
        description=(
            "Custom operator names whose body talks to peer GPUs (an all-to-all, a gather) without the scheduler "
            "seeing a collective. Platforms that cannot keep two collectives in flight drain for them as well."
        ),
    )
    disable_graph_split: bool = Field(
        False,
        description=(
            "Skip FX-level splitting at the custom subgraph-boundary ops (splitting_ops) and hand the "
            "WHOLE graph to Inductor as a single piecewise submodule."
        ),
    )
    # ---- Whole-graph FSDP overlap ----
    fsdp_config: FSDPConfig = Field(
        FSDPConfig(),
        description=(
            "Whole-graph FSDP weight all-gather / compute overlap (lowering + bucketing + reorder + cost "
            "model). Fields reachable via MAGI_COMPILE_FSDP_CONFIG__<FIELD> env vars."
        ),
    )
    transfer_link_sharing: Literal["auto", "pcie", "nvlink", "off"] = Field(
        "auto",
        description=(
            "Which graph transfers take turns on a shared physical link, so none slows another down: FSDP weight "
            "all-gathers, all-to-alls issued in the graph (e.g. Ulysses attention) and graph weight loads. "
            "'pcie': without NVLink all three cross the GPU's PCIe link, so they queue on the H2D load stream "
            "one at a time. 'nvlink': all-gathers and all-to-alls share NVLink and queue on one stream of their own; "
            "loads overlap them freely. In both, a gather or load is placed only in the compute time the transfers "
            "it takes turns with leave free, never straddling one. 'off': every transfer keeps its own stream "
            "and is placed as if alone. 'auto' (default): 'nvlink' when NVML reports an active NVLink on this GPU, "
            "'pcie' when it reports none, 'off' when it cannot tell. Applies to graphs with FSDP gathers or "
            "graph weight loads."
        ),
    )

    # ---- torch.compile options keys ----
    post_grad_pass: str = Field(
        "post_grad_custom_post_pass", description="Key name in torch.compile options for the post-grad custom pass."
    )
    custom_partitioner_fn: str = Field(
        "custom_partitioner_fn", description="Key name in torch.compile options for the custom graph partitioner function."
    )

    # ---- Pass configs ----
    pass_config: PassConfig = Field(
        PassConfig(), description="Configuration for custom post-grad Inductor passes (e.g. sage attention replacement)."
    )

    # ---- Recompute configs ----
    recompute_config: RecomputeConfig = Field(
        RecomputeConfig(), description="Activation recomputation (rematerialization) strategy and budget."
    )

    # ---- CUDA Graph configs ----
    cudagraph_mode: CudaGraphMode = Field(
        CudaGraphMode.NONE,
        description=(
            "CUDA Graph capture mode. NONE disables capture, PIECEWISE captures each sub-graph independently, "
            "FULL captures the entire compiled graph as a single CUDA Graph."
        ),
    )

    @property
    def has_cutlass(self) -> bool:
        return bool(self.cutlass_root)

    _HASH_EXCLUDE_FIELDS = frozenset({"cache_root_dir", "disable_cache", "assert_cache_hit"})

    @property
    def hash(self) -> str:
        data = {k: v for k, v in self.model_dump(mode="json").items() if k not in self._HASH_EXCLUDE_FIELDS}
        return compute_hash(data)

    def __str__(self, indent: int = 4):
        data = self.model_dump(mode="json")
        formatted = json.dumps(data, indent=indent, ensure_ascii=False, sort_keys=False)

        # add configuration class name as title
        class_name = self.__class__.__name__
        return f"{class_name}:\n{formatted}".replace('"', "")

    def __repr__(self, indent: int = 4):
        return self.__str__(indent=indent)


def _get_parallel_topology() -> str:
    """Return a compact topology string for compile-cache keying.

    Different parallel topologies produce different tensor strides in custom-op
    meta functions and must not share cached artifacts.

    Resolution order:
    1. ``MAGI_COMPILE_TOPOLOGY_KEY`` env var, supplied by the caller
    2. ``ws{world_size}`` when torch.distributed is initialized
    3. ``ws1`` (single-process default)
    """
    topo = os.environ.get("MAGI_COMPILE_TOPOLOGY_KEY")
    if topo:
        return topo
    if not torch.distributed.is_initialized():
        return "ws1"
    return f"ws{torch.distributed.get_world_size()}"


def model_rank_dir_name(model_tag: str) -> str:
    """Directory name: ``model_{tag}_rank_{rank}_{topology}``.

    Callers can encode parallel dimensions in ``MAGI_COMPILE_TOPOLOGY_KEY``;
    otherwise only the distributed world size is used. Topologies that change
    custom-op tensor strides must not share cached artifacts.
    """
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    topo = _get_parallel_topology()
    return f"model_{model_tag}_rank_{rank}_{topo}"


def debug_dump_path(cache_root_dir: str, model_tag: str) -> Path:
    from datetime import datetime

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    return Path(cache_root_dir) / "magi_depyf" / run_id / model_rank_dir_name(model_tag)


def magi_cache_dump_path(cache_root_dir: str, model_tag: str) -> Path:
    return Path(cache_root_dir) / "magi_cache" / model_rank_dir_name(model_tag)


def triton_cache_dump_path(cache_root_dir: str) -> Path:
    return Path(cache_root_dir) / "triton_cache"


def inductor_cache_dump_path(cache_root_dir: str) -> Path:
    return Path(cache_root_dir) / "inductor_cache"


def inductor_compile_config_hash(inductor_compile_config: dict[str, Any]) -> str:
    """Hash covering an Inductor compile config dict (pass managers, etc.)."""
    if not inductor_compile_config:
        return ""
    serialized: dict[str, Any] = {}
    for key, value in inductor_compile_config.items():
        if hasattr(value, "uuid") and callable(getattr(value, "uuid", None)):
            try:
                serialized[key] = value.uuid()
            except (AttributeError, RuntimeError):
                serialized[key] = str(value)
        else:
            try:
                json.dumps(value)
                serialized[key] = value
            except (TypeError, ValueError):
                serialized[key] = str(value)
    return compute_hash(serialized)


_GLOBAL_COMPILE_CONFIG = None


def get_compile_config() -> CompileConfig:
    """Return the global default :class:`CompileConfig` singleton.

    This serves as the starting point for per-model configuration:
    * Users can modify it directly via ``get_compile_config().field = value``
      to change the default for all future models.
    * ``@magi_compile(config_patch=...)`` deep-copies this and applies
      per-model overrides.
    * ``@magi_register_custom_op`` registers splitting ops and compute-
      sensitive ops into this global config so they propagate to all models.
    """
    global _GLOBAL_COMPILE_CONFIG
    if _GLOBAL_COMPILE_CONFIG is None:
        _GLOBAL_COMPILE_CONFIG = CompileConfig()
    return _GLOBAL_COMPILE_CONFIG
