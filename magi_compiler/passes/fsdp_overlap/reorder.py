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

"""Schedule FSDP gathers and shard preparation with shared ALAP placement.

Runs after cost profiling and optional bucketing on the unsplit graph.
Each task uses the original launch's next boundary as its deadline and
``transfer_duration_ns * scale + margin`` as its transfer window; gathers are never delayed.
Single and coalesced gathers share dependency validation and rank agreement.

When collectives take turns on a shared link (``LinkSharing``), the gathers queue on
one stream with the graph's other link collectives (all-to-alls above all), so they
are placed on the compute time those leave free and never straddle one.

Inductor calls it with a graph's snodes, ``EagerAdaptor`` with the FX piece; each
wraps its nodes in a ``GatherGraph``, the only place either kind is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import torch.fx as fx

from magi_compiler.passes.eager_utils import eager_weight_gathers
from magi_compiler.passes.snode_utils import weight_gathers
from magi_compiler.passes.transfer_overlap import (
    DEFAULT_WINDOW_MARGIN_NS,
    LinkSharing,
    OverlapCallState,
    OverlapPass,
    SnodeCostView,
    TransferGraph,
    TransferTask,
    enforce_launch_order,
    free_time_axis,
    link_busy_spans_ns,
    rank_sync,
    schedule_transfers_alap,
)
from magi_compiler.utils import magi_logger

from .gather_eager import EagerGatherGraph
from .gather_snode import SnodeGatherGraph


class GatherGraph(TransferGraph, Protocol):
    """A ``TransferGraph`` and the weight gathers in it: ``SnodeGatherGraph`` under Inductor, ``EagerGatherGraph`` under eager."""

    def weight_gathers(self) -> list:
        """The FSDP weight-gather launches in program order."""

    def collective_skeleton(self) -> tuple[list[int], list[tuple]]:
        """Indices (ascending) and rank-comparable signatures of every node that talks to peer GPUs."""

    def issues_collective(self, node) -> bool:
        """Whether ``node`` issues a collective a pinned gather must not hop."""

    def is_wait(self, node) -> bool:
        """Whether ``node`` waits on a collective's result."""

    def moving_nodes_of(self, launch, cost) -> list:
        """The launch and the nodes that move with it, its shard prep included."""

    def collect_classified_users(self, start, classify: Callable) -> list:
        """The readers reachable from ``start``, classified (see ``SnodeGraph.collect_classified_users``)."""


def _has_weight_gather(order: list) -> bool:
    return bool(eager_weight_gathers(order) if order and isinstance(order[0], fx.Node) else weight_gathers(order))


@dataclass
class FsdpOverlapCallState(OverlapCallState):
    """What ``build_transfer_tasks`` negotiates across ranks, for the later hooks."""

    # Every weight-gather launch in program order, planned or not: ranks align slots on this list.
    launches: list = field(default_factory=list)
    collective_indices: list[int] = field(default_factory=list)  # the collective skeleton, ascending
    placement_mode: str = "abort"  # "slot", "pinned" or "abort"; identical on every rank
    sync_group: object = None
    world_size: int = 1
    # Set by assign_launch_indices when gathers take turns with other link collectives.
    link_collective_count: int = 0
    link_collective_busy_ns: float = 0.0


class FsdpOverlapReorder(OverlapPass):
    """Callable reorder pass."""

    log_prefix = "FSDP overlap reorder"
    call_state_type = FsdpOverlapCallState
    snode_graph_type = SnodeGatherGraph
    eager_graph_type = EagerGatherGraph

    def __init__(
        self,
        comm_overlap_window_margin_ns: float = DEFAULT_WINDOW_MARGIN_NS,
        runtime_ns_fn=None,
        comm_overlap_window_scale: float = 1.0,
        link_sharing: LinkSharing = LinkSharing.OFF,
    ) -> None:
        super().__init__(runtime_ns_fn)
        self.comm_overlap_window_margin_ns = comm_overlap_window_margin_ns
        # required_overlap_ns = transfer_duration_ns * scale + margin: collectives are
        # measured in isolation but run concurrent with the compute that hides them.
        self.comm_overlap_window_scale = comm_overlap_window_scale
        self.link_sharing = link_sharing

    # -- OverlapPass hooks ------------------------------------------------
    def has_transfer_candidates(self, order: list) -> bool:
        # build_transfer_tasks() negotiates with a collective, so a rank without a
        # weight gather of its own still enters it whenever a peer has one.
        return rank_sync.any_rank_has_flag(_has_weight_gather(order))

    def build_transfer_tasks(
        self, graph: GatherGraph, cost: SnodeCostView, call_state: FsdpOverlapCallState
    ) -> list[TransferTask] | None:
        order, original_index_by_node = graph.order, graph.original_index_by_node
        launches = graph.weight_gathers()
        collective_indices, collective_signatures = graph.collective_skeleton()
        consensus = rank_sync.negotiate_placement_mode(
            candidate_count=len(launches),
            collective_signatures=collective_signatures,
            is_profiling_valid=cost.is_profiling_valid,
        )
        call_state.launches = launches
        call_state.collective_indices = collective_indices
        call_state.placement_mode = consensus.placement_mode
        call_state.sync_group = consensus.sync_group
        call_state.world_size = consensus.world_size
        if consensus.placement_mode == "abort":
            return None

        tasks: list[TransferTask] = []
        for launch in launches:
            moving_nodes = graph.moving_nodes_of(launch, cost)
            if not self._has_nontransparent_consumer(moving_nodes, graph, cost):
                continue
            transfer_duration_ns = cost(launch)
            earliest_launch_index = graph.earliest_legal_index(moving_nodes)
            if consensus.placement_mode == "pinned":
                # No skeleton to negotiate against: keep the AG between the same two
                # NCCL-issuing nodes it already sat between.
                earliest_launch_index = rank_sync.launch_floor_after_collectives(
                    earliest_launch_index, original_index_by_node[launch], order, graph.issues_collective
                )
            # A gather is never delayed past where it already sits: its own
            # position is the unhoisted one, so the deadline is the next index.
            tasks.append(
                TransferTask(
                    anchor=launch,
                    moving_nodes=tuple(moving_nodes),
                    earliest_launch_index=earliest_launch_index,
                    deadline_index=original_index_by_node[launch] + 1,
                    required_overlap_ns=transfer_duration_ns * self.comm_overlap_window_scale
                    + self.comm_overlap_window_margin_ns,
                )
            )
        return tasks

    def assign_launch_indices(
        self, graph: GatherGraph, cost: SnodeCostView, tasks: list[TransferTask], call_state: FsdpOverlapCallState
    ) -> dict:
        # A moving node (the shard prep above all) is rebuilt ahead of its own
        # launch, out of every window it sits in now: it hides no gather.
        moving_nodes = {m for t in tasks for m in t.moving_nodes}
        original_cost_view = cost
        overlap_cost_view = graph.cost_view(lambda s: 0.0 if s in moving_nodes else original_cost_view(s))
        placement_prefix_ns = overlap_cost_view.compute_prefix_ns(graph.order)
        blocked_windows_ns: list[tuple[float, float]] = []
        if self.link_sharing.collectives_take_turns:
            # Planned gathers are what is being placed; every other link collective stays put.
            busy_spans = link_busy_spans_ns(
                graph, overlap_cost_view, placement_prefix_ns, excluded_snodes={task.anchor for task in tasks}
            )
            placement_prefix_ns, blocked_windows_ns = free_time_axis(placement_prefix_ns, busy_spans)
            call_state.link_collective_count = len(busy_spans)
            call_state.link_collective_busy_ns = sum(end_ns - start_ns for start_ns, end_ns in busy_spans)
        # No in-flight byte budget on gathers.
        schedule_result = schedule_transfers_alap(
            tasks, placement_prefix_ns, graph.original_index_by_node, float("inf"), blocked_windows_ns=blocked_windows_ns
        )
        launch_index_by_anchor = schedule_result.launch_index_by_anchor
        if call_state.world_size > 1 and call_state.placement_mode != "pinned":
            launch_index_by_anchor = rank_sync.align_collective_slots(
                anchors_in_order=call_state.launches,
                task_by_anchor={task.anchor: task for task in tasks},
                launch_index_by_anchor=launch_index_by_anchor,
                collective_indices=call_state.collective_indices,
                original_index_by_node=graph.original_index_by_node,
                sync_group=call_state.sync_group,
                world_size=call_state.world_size,
            )
        return enforce_launch_order(tasks, launch_index_by_anchor)

    def can_commit_order(self, is_order_valid: bool, call_state: FsdpOverlapCallState) -> bool:
        committed = rank_sync.all_ranks_agree(is_order_valid, call_state.sync_group, call_state.world_size)
        if is_order_valid and not committed:
            magi_logger.warning(
                "FSDP overlap reorder: another rank did not commit its rebuilt order; "
                "leaving this rank's graph unchanged too"
            )
        return committed

    def log_reorder_summary(
        self,
        graph: GatherGraph,
        cost: SnodeCostView,
        tasks: list[TransferTask],
        launch_index_by_anchor: dict,
        committed: bool,
        call_state: FsdpOverlapCallState,
    ) -> None:
        moved_count = 0
        if committed:
            moved_count = sum(1 for t in tasks if graph.original_index_by_node[t.anchor] != launch_index_by_anchor[t.anchor])
        magi_logger.info(
            "FSDP overlap reorder: repositioned %d/%d weight all-gather launch(es)", moved_count, len(call_state.launches)
        )
        if self.link_sharing.collectives_take_turns and call_state.link_collective_count:
            magi_logger.info(
                "FSDP overlap reorder: gathers placed around %d other collective(s) on the %s link; "
                "those occupy %.1fms of compute",
                call_state.link_collective_count,
                self.link_sharing.value,
                call_state.link_collective_busy_ns / 1e6,
            )

    # -- consumer discovery ----------------------------------------------
    @staticmethod
    def _has_nontransparent_consumer(moving_nodes, graph: GatherGraph, cost: SnodeCostView) -> bool:
        """Whether the gather's result reaches a use that ``SnodeCostView.is_transparent``
        does not treat as a forwarder (waits, unpacks, ~zero-cost views).
        Skip waits among the moving nodes, including upstream H2D waits;
        otherwise the gather itself would be mistaken for its consumer.

        Gathers carry no byte budget, so only whether a use exists matters, not where."""
        members = set(moving_nodes)

        def classify_wait(u):
            if graph.is_wait(u) and u not in members:
                return "wait", False
            return None, u in members or cost.is_transparent(u)

        def classify_consumer(u):
            return (None, True) if cost.is_transparent(u) else ("use", False)

        waits = [u for _, u in graph.collect_classified_users(moving_nodes, classify_wait)]
        return any(graph.collect_classified_users([w], classify_consumer) for w in waits)
