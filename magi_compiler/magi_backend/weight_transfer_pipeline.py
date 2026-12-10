# Copyright (c) 2026 SandAI. All Rights Reserved.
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

"""Whole-graph weight rewrites ahead of the graph split, and the passes that place them.

FSDP lowers weight redistributes to explicit gathers; graph weight offload binds
weights to host slots and splices in ``magi::h2d_load``.  Either way the
transfers are then placed behind compute when the backend compiles the graph,
which stays one piece: graph weight offload requires ``disable_graph_split`` and
FSDP overlap turns off without it.  Inductor's scheduler runs the passes on its
nodes, ``EagerAdaptor`` on the FX graph.
"""

from __future__ import annotations

import functools
from unittest import mock

import torch
import torch.distributed as dist
import torch.fx as fx
from torch._inductor import config as inductor_config
from torch.distributed.tensor import DTensor

from magi_compiler.config import CudaGraphMode, FSDPConfig, OffloadConfig
from magi_compiler.passes.eager_cost import EagerCostProfile, EagerCostTable
from magi_compiler.passes.fsdp_overlap import (
    FsdpAutoBucket,
    FsdpOverlapReorder,
    bind_weights_for_copy_engine,
    inline_checkpointed_redistributes,
    lower_prim_redistribute_to_collectives,
    rewrite_weight_ag_to_copy_engine,
)
from magi_compiler.passes.snode_cost import SnodeCostProfile, SnodeCostTable
from magi_compiler.passes.transfer_overlap import LinkSharing, rank_sync
from magi_compiler.passes.weight_offload import (
    FsdpShardSource,
    H2dLoadReorder,
    PlainParamSource,
    RouteCollectivesToLinkStream,
    bind_host_slots_to_graph,
    get_global_host_weight_store,
    insert_h2d_loads,
)
from magi_compiler.profiling import EagerProfilingRuntimeEstimator, SnodeProfilingRuntimeEstimator
from magi_compiler.utils import magi_logger
from magi_compiler.utils.device import has_active_nvlink

_MAX_LOGGED_WEIGHT_NAMES = 8
"""Arbitrary cap that keeps the restored-weights warning to one readable line."""


def _mib_to_bytes(mib: int) -> int:
    return int(mib) * 1024 * 1024


@functools.cache
def _allow_reorder_without_process_group() -> None:
    """Let Inductor's overlap reorder run in a process that never initialized torch.distributed."""
    from torch._inductor import comms

    reorder = comms.reorder_compute_and_comm_for_overlap

    @functools.wraps(reorder)
    def reorder_as_rank_0(snodes):
        if dist.is_initialized():
            return reorder(snodes)
        # Workaround: torch 2.9's reorder_compute_and_comm_for_overlap gates a debug dump on an
        # unguarded dist.get_rank(); drop once the minimum torch checks is_initialized() first.
        with mock.patch.object(dist, "get_rank", lambda group=None: 0):
            return reorder(snodes)

    comms.reorder_compute_and_comm_for_overlap = reorder_as_rank_0


def _any_rank_inserted_loads(*, offload_config: OffloadConfig, loads_inserted: bool) -> bool:
    if not offload_config.graph_weight_offload:
        return False
    # Overlap reorder must be on for every rank or none: PT 2.12 then gathers a graph hash over WORLD.
    return rank_sync.any_rank_has_flag(loads_inserted)


def _compiles_in_rank_lockstep(*, fsdp_config: FSDPConfig, offload_config: OffloadConfig) -> bool:
    """Whether Inductor issues WORLD collectives for this graph (the Inductor rows of the
    multi-rank contract table in ``transfer_overlap.rank_sync``).

    Only cache-miss ranks enter Inductor, so when this holds every rank must hit
    or miss the compile cache together.
    """
    # FSDP placement negotiates over WORLD in every cost mode; offload alone only through the lockstep estimator.
    profiles_offload_in_lockstep = offload_config.graph_weight_offload and fsdp_config.cost_mode == "profile_sync"
    return fsdp_config.enable_overlap or profiles_offload_in_lockstep


def build_transfer_overlap_passes(
    *,
    fsdp_config: FSDPConfig,
    offload_config: OffloadConfig,
    transfer_link_sharing: str,
    loads_inserted: bool,
    default_passes: list | None,
    backend: str = "inductor",
) -> list | None:
    """The passes ``backend`` runs on this graph; None leaves Inductor's own.

    Inductor's scheduler runs them as ``reorder_for_compute_comm_overlap_passes`` on its nodes,
    ``EagerAdaptor`` on the FX graph.  The cost profile runs first and fills the cost table every
    later pass reads.  Both backends run the FSDP reorder; auto-bucketing merges gathers in
    Inductor's IR and runs under Inductor only.
    """
    any_rank_inserted_loads = _any_rank_inserted_loads(offload_config=offload_config, loads_inserted=loads_inserted)
    if not (fsdp_config.enable_overlap or any_rank_inserted_loads):
        return None

    link_sharing = _resolve_link_sharing(transfer_link_sharing)
    sync_across_ranks = _compiles_in_rank_lockstep(fsdp_config=fsdp_config, offload_config=offload_config)
    passes: list = []
    if backend == "eager":
        costs = EagerCostTable()
        estimator = EagerProfilingRuntimeEstimator(
            sync_across_ranks=sync_across_ranks, link_bandwidth_bytes_per_ns=_eager_link_bandwidth_bytes_per_ns(offload_config)
        )
        passes.append(EagerCostProfile(costs, estimator))
        if fsdp_config.enable_overlap:
            _log_eager_fsdp_limits(fsdp_config)
            passes.append(_fsdp_overlap_reorder(fsdp_config=fsdp_config, link_sharing=link_sharing, costs=costs))
    else:
        costs = SnodeCostTable()
        # Custom ops count as internal collectives and stay at an analytical 0 until
        # warm_and_sync remeasures them. H2D placement reads those costs, so offload
        # needs the same lockstep estimator as FSDP.
        estimator = (
            None
            if fsdp_config.cost_mode == "analytical"
            else SnodeProfilingRuntimeEstimator(sync_across_ranks=sync_across_ranks)
        )
        passes.append(SnodeCostProfile(costs, estimator))
        passes += _inductor_reorders(
            fsdp_config=fsdp_config, link_sharing=link_sharing, costs=costs, default_passes=default_passes
        )

    if loads_inserted:
        # Last: loads are hoisted around the collectives' final positions.
        # Rank-local: placing loads issues no collective.
        passes.append(_h2d_load_reorder(offload_config=offload_config, link_sharing=link_sharing, runtime_ns_fn=costs))
    if link_sharing.collectives_take_turns:
        # After every placement: it rewrites only the collectives' kernel or op, not the order.
        passes.append(RouteCollectivesToLinkStream(link_sharing))
    return passes


def _inductor_reorders(
    *, fsdp_config: FSDPConfig, link_sharing: LinkSharing, costs: SnodeCostTable, default_passes: list | None
) -> list:
    """FSDP's reorders, which replace configured ones; offload alone keeps only explicitly configured ones.

    Inductor's ``raise_comms``/``sink_waits`` are never added: ``sink_waits`` treats H2D waits
    as collective waits and hoists every dependency-free ``empty`` to the graph start.
    """
    if not fsdp_config.enable_overlap:
        return list(default_passes or ())
    passes: list = []
    if fsdp_config.bucket_mode == "auto":
        # Ahead of the FSDP reorder, which places the merged gathers;
        # bucketing needs profiled costs and prices the nodes it creates.
        passes.append(
            FsdpAutoBucket(
                runtime_ns_fn=costs,
                max_bucket_bytes=_mib_to_bytes(fsdp_config.bucket_size_mib),
                overhead_ratio=fsdp_config.auto_bucket_overhead_ratio,
            )
        )
    passes.append(_fsdp_overlap_reorder(fsdp_config=fsdp_config, link_sharing=link_sharing, costs=costs))
    return passes


def _fsdp_overlap_reorder(*, fsdp_config: FSDPConfig, link_sharing: LinkSharing, costs) -> FsdpOverlapReorder:
    """The one gather placement both backends run: Inductor on its scheduler nodes, eager on its FX graph."""
    return FsdpOverlapReorder(
        comm_overlap_window_margin_ns=fsdp_config.comm_overlap_window_margin_ns,
        runtime_ns_fn=costs,
        comm_overlap_window_scale=fsdp_config.comm_overlap_window_scale,
        link_sharing=link_sharing,
    )


def _log_eager_fsdp_limits(fsdp_config: FSDPConfig) -> None:
    if fsdp_config.bucket_mode == "auto":
        magi_logger.info("FSDP overlap on the eager backend: bucket_mode='auto' needs Inductor; gathers stay one per weight")
    if fsdp_config.cost_mode == "analytical":
        magi_logger.info("FSDP overlap on the eager backend: no analytical estimate for FX nodes; profiling instead")


def _h2d_bandwidth_bytes_per_ns(offload_config: OffloadConfig) -> float:
    """The configured H2D bandwidth, or this rank's probe of it (measured once per process)."""
    return get_global_host_weight_store().h2d_bandwidth_bytes_per_ns(offload_config.offload_h2d_bandwidth_gbps)


def _eager_link_bandwidth_bytes_per_ns(offload_config: OffloadConfig) -> float:
    """What the eager estimator prices a collective it cannot replay at.

    The H2D bandwidth when the graph offloads, as the collectives may share PCIe with
    the loads; otherwise Inductor's intra-node bandwidth, the one its own NCCL estimate
    uses, so a graph without offload never probes H2D.
    """
    if offload_config.graph_weight_offload:
        return _h2d_bandwidth_bytes_per_ns(offload_config)
    return float(inductor_config.intra_node_bw)  # GB/s, which is bytes/ns


def _h2d_load_reorder(*, offload_config: OffloadConfig, link_sharing: LinkSharing, runtime_ns_fn=None) -> H2dLoadReorder:
    """The one load placement both backends run: Inductor on its scheduler nodes, eager on its FX graph."""
    return H2dLoadReorder(
        bandwidth_bytes_per_ns=_h2d_bandwidth_bytes_per_ns(offload_config),
        weight_budget_bytes=_mib_to_bytes(offload_config.offload_max_device_weight_mib),
        runtime_ns_fn=runtime_ns_fn,
        share_link_with_collectives=link_sharing.loads_take_turns_with_collectives,
    )


def _resolve_link_sharing(transfer_link_sharing: str) -> LinkSharing:
    """Resolve ``transfer_link_sharing``; 'auto' asks NVML whether this GPU has NVLink."""
    if transfer_link_sharing != "auto":
        return LinkSharing(transfer_link_sharing)
    device = torch.cuda.current_device()
    nvlink_active = has_active_nvlink(device)
    if nvlink_active is None:
        magi_logger.info("transfer link sharing: NVML cannot tell whether GPU %d has NVLink; leaving it off", device)
        return LinkSharing.OFF
    return LinkSharing.NVLINK if nvlink_active else LinkSharing.PCIE


def _validate_weight_transfer_config(
    *, fsdp_config: FSDPConfig, offload_config: OffloadConfig, cudagraph_mode: CudaGraphMode
) -> None:
    if fsdp_config.enable_overlap:
        assert cudagraph_mode == CudaGraphMode.NONE, "fsdp_config.enable_overlap requires cudagraph_mode=NONE"
    if offload_config.graph_weight_offload:
        assert (
            not offload_config.model_cpu_offload
        ), "offload_config.graph_weight_offload and offload_config.model_cpu_offload are mutually exclusive"
        assert cudagraph_mode == CudaGraphMode.NONE, (
            "offload_config.graph_weight_offload requires cudagraph_mode=NONE: "
            "magi::h2d_load uses a separate stream and CUDA events"
        )
        assert not (fsdp_config.enable_overlap and fsdp_config.transport == "copy_engine"), (
            "offload_config.graph_weight_offload requires fsdp_config.transport='nccl': "
            "copy-engine gathers require device-resident peer shards"
        )


def _make_weights_without_h2d_load_resident(example_inputs) -> None:
    """Restore this graph's parked weights that the offload rewrite left without loads."""
    # Other models' slots must stay parked until their own graphs compile.
    store = get_global_host_weight_store()
    input_local_tensors = (ex._local_tensor if isinstance(ex, DTensor) else ex for ex in example_inputs or ())
    input_host_slots = []
    for tensor in input_local_tensors:
        if not isinstance(tensor, torch.Tensor):
            continue
        host_slot = store.slot_for_standin(tensor)
        if host_slot is not None:
            input_host_slots.append(host_slot)
    # Exclude bytes made resident by other calls or passes.
    resident_bytes_before = store.resident_bytes()
    restored_weight_names = store.make_weights_without_h2d_load_resident(input_host_slots)
    if not restored_weight_names:
        return
    restored_bytes = store.resident_bytes() - resident_bytes_before
    shown_names = ", ".join(restored_weight_names[:_MAX_LOGGED_WEIGHT_NAMES])
    hidden_name_count = len(restored_weight_names) - _MAX_LOGGED_WEIGHT_NAMES
    if hidden_name_count > 0:
        shown_names += f", +{hidden_name_count} more"
    magi_logger.warning(
        "host offload: restored %d weight(s) without graph loads, %.1f MiB; weights: %s",
        len(restored_weight_names),
        restored_bytes / 2**20,
        shown_names,
    )


class WeightTransferPipeline:
    """FSDP and graph-weight-offload rewrites of one whole graph, and the scheduler passes that place them."""

    def __init__(
        self,
        *,
        fsdp_config: FSDPConfig,
        offload_config: OffloadConfig,
        transfer_link_sharing: str,
        cudagraph_mode: CudaGraphMode,
        disable_graph_split: bool,
        backend: str = "inductor",
    ) -> None:
        if fsdp_config.enable_overlap and not disable_graph_split:
            # enable_overlap is process-wide: split-graph models compiled beside a whole-graph FSDP one
            # share it, but whole-graph FSDP overlap only applies to fullgraph compiles.
            fsdp_config = fsdp_config.model_copy(update={"enable_overlap": False})
        # Only the overlap passes and graph weight offload read the lowered gathers; a lowered gather may land in
        # another submod than its wait once the graph is split.
        self._lowers_weight_gathers = disable_graph_split and (
            fsdp_config.enable_overlap or offload_config.graph_weight_offload
        )
        _validate_weight_transfer_config(fsdp_config=fsdp_config, offload_config=offload_config, cudagraph_mode=cudagraph_mode)
        self._fsdp_config = fsdp_config
        self._offload_config = offload_config
        self._transfer_link_sharing = transfer_link_sharing
        self._backend = backend
        # The compile-cache verdict must be OR-ed over WORLD exactly when this holds.
        self.compiles_in_rank_lockstep = _compiles_in_rank_lockstep(fsdp_config=fsdp_config, offload_config=offload_config)

    def rewrite_graph_and_build_scheduler_passes(
        self, graph: fx.GraphModule, example_inputs, *, default_passes: list | None
    ) -> list | None:
        """Rewrite ``graph`` in place; return the passes the backend runs on each split piece, or None to leave
        Inductor's own.  Inductor's scheduler runs them on its nodes; ``EagerAdaptor`` on the FX piece."""
        if self._lowers_weight_gathers:
            if self._backend == "eager":
                inline_checkpointed_redistributes(graph)
            lower_prim_redistribute_to_collectives(graph)
        if self._fsdp_config.enable_overlap:
            magi_logger.info(
                "FSDP fullgraph overlap: transport=%s bucket_mode=%s",
                self._fsdp_config.transport,
                self._fsdp_config.bucket_mode,
            )
        h2d_loads_inserted = self._rewrite_weight_transfers(graph=graph, example_inputs=example_inputs)
        passes = build_transfer_overlap_passes(
            fsdp_config=self._fsdp_config,
            offload_config=self._offload_config,
            transfer_link_sharing=self._transfer_link_sharing,
            loads_inserted=h2d_loads_inserted,
            default_passes=default_passes,
            backend=self._backend,
        )
        if self._offload_config.graph_weight_offload:
            # The compilation interpreter runs next and must not read storage-free weights.
            _make_weights_without_h2d_load_resident(example_inputs)
        if passes is not None and self._backend != "eager":
            _allow_reorder_without_process_group()
        return passes

    def _rewrite_weight_transfers(self, graph: fx.GraphModule, example_inputs) -> bool:
        """Rewrite copy-engine gathers or host-offload transfers; return True when H2D loads were inserted."""
        fsdp_config = self._fsdp_config
        if fsdp_config.enable_overlap and fsdp_config.transport == "copy_engine":
            bind_weights_for_copy_engine(
                graph=graph, example_inputs=example_inputs, min_shard_bytes=_mib_to_bytes(fsdp_config.symm_min_shard_mib)
            )
            rewrite_weight_ag_to_copy_engine(graph)
            return False
        if not self._offload_config.graph_weight_offload:
            return False
        # Only the lowered, tagged gathers lead to a SimpleFSDP weight's shard and its host slot.
        holds_shards = self._lowers_weight_gathers and any(isinstance(ex, DTensor) for ex in example_inputs or ())
        bound_weight_count = bind_host_slots_to_graph(
            graph=graph, example_inputs=example_inputs, source=FsdpShardSource() if holds_shards else PlainParamSource()
        )
        if bound_weight_count == 0:
            return False
        insert_h2d_loads(graph)
        return True
