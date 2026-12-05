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
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch._inductor.comms import _is_fake_dep
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.utils import contains_wait

from magi_compiler.passes.snode_utils import (
    COALESCED_ALL_GATHER_OP,
    is_ce_ag_coalesced_ir,
    is_ce_ag_ir,
    leaf_comm_node,
    moved_group_bytes,
    weight_gathers,
)
from magi_compiler.passes.transfer_overlap import (
    DEFAULT_WINDOW_MARGIN_NS,
    CostView,
    LinkSharing,
    OverlapCallState,
    OverlapPass,
    SnodeGraph,
    TransferTask,
    enforce_launch_order,
    free_time_axis,
    link_busy_spans_ns,
    rank_sync,
    schedule_transfers_alap,
)
from magi_compiler.utils import magi_logger


@dataclass
class FsdpOverlapCallState(OverlapCallState):
    """What ``build_transfer_tasks`` negotiates across ranks, for the later hooks."""

    # Every weight-gather launch in program order, planned or not: ranks align slots on this list.
    launches: list[BaseSchedulerNode] = field(default_factory=list)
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

    def __init__(
        self,
        comm_overlap_window_margin_ns: float = DEFAULT_WINDOW_MARGIN_NS,
        runtime_ns_fn=None,
        comm_overlap_window_scale: float = 1.0,
        link_sharing: LinkSharing = LinkSharing.OFF,
        max_inflight_gather_mib: int = 0,
        gather_prefetch_depth: int = 1,
    ) -> None:
        super().__init__(runtime_ns_fn)
        # A hoisted gather holds its shard from the launch to the consumer, so overlap is
        # bought with resident bytes; unbounded, 400B hoists its way out of memory.
        self.inflight_budget_bytes = float(max_inflight_gather_mib) * (1 << 20) or float("inf")
        self.gather_prefetch_depth = gather_prefetch_depth
        self.comm_overlap_window_margin_ns = comm_overlap_window_margin_ns
        # required_overlap_ns = transfer_duration_ns * scale + margin: collectives are
        # measured in isolation but run concurrent with the compute that hides them.
        self.comm_overlap_window_scale = comm_overlap_window_scale
        self.link_sharing = link_sharing

    # -- OverlapPass hooks ------------------------------------------------
    def has_transfer_candidates(self, order: list[BaseSchedulerNode]) -> bool:
        # build_transfer_tasks() negotiates with a collective, so a rank without a
        # weight gather of its own still enters it whenever a peer has one.
        return rank_sync.any_rank_has_flag(bool(weight_gathers(order)))

    def build_transfer_tasks(
        self, graph: SnodeGraph, cost: CostView, call_state: FsdpOverlapCallState
    ) -> list[TransferTask] | None:
        order, original_index_by_node = graph.order, graph.original_index_by_node
        launches = weight_gathers(order)
        collective_indices, collective_signatures = rank_sync.collective_skeleton(order)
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
        # The floor is the gather `depth` places back. Every gather hoisted as far as its own
        # inputs allow holds all of them resident at once, which a 400B step cannot afford off
        # weight offload; at depth 1 the compute between two gathers is all there is to hide
        # behind anyway, since only one gather is ever in flight. Depth 0 lifts the floor.
        launch_indices = [original_index_by_node[launch] for launch in launches]
        depth = self.gather_prefetch_depth
        for position, launch in enumerate(launches):
            moving_nodes = self._collect_moving_nodes(launch, graph, cost)
            launch_floor = launch_indices[position - depth] if depth and position >= depth else -1
            if not self._has_nontransparent_consumer(moving_nodes, graph, cost):
                continue
            transfer_duration_ns = cost(launch)
            earliest_launch_index = max(graph.earliest_legal_index(moving_nodes), launch_floor)
            if consensus.placement_mode == "pinned":
                # No skeleton to negotiate against: keep the AG between the same two
                # NCCL-issuing snodes it already sat between.
                earliest_launch_index = rank_sync.launch_floor_after_collectives(
                    earliest_launch_index, original_index_by_node[launch], order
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
                    transfer_bytes=moved_group_bytes(moving_nodes),
                )
            )
        return tasks

    def assign_launch_indices(
        self, graph: SnodeGraph, cost: CostView, tasks: list[TransferTask], call_state: FsdpOverlapCallState
    ) -> dict:
        # A moving node (the shard prep above all) is rebuilt ahead of its own
        # launch, out of every window it sits in now: it hides no gather.
        moving_nodes = {m for t in tasks for m in t.moving_nodes}
        original_cost_view = cost
        overlap_cost_view = CostView(lambda s: 0.0 if s in moving_nodes else original_cost_view(s))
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
        schedule_result = schedule_transfers_alap(
            tasks,
            placement_prefix_ns,
            graph.original_index_by_node,
            self.inflight_budget_bytes,
            blocked_windows_ns=blocked_windows_ns,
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
        graph: SnodeGraph,
        cost: CostView,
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
        # A gather that stays put hides nothing, and it gets there two ways: no consumer worth hiding it behind, or
        # no legal room to hoist it into. Told apart here, because otherwise the only symptom is "repositioned 0".
        no_room = sum(1 for t in tasks if t.earliest_launch_index >= graph.original_index_by_node[t.anchor])
        magi_logger.info(
            "FSDP overlap reorder: %d of them had a consumer worth hiding, %d of those had nowhere legal to go; "
            "priced against %.0fms of compute and %.0fms of gather",
            len(tasks),
            no_room,
            cost.compute_prefix_ns(graph.order)[-1] / 1e6,
            sum(cost(task.anchor) for task in tasks) / 1e6,
        )
        if self.link_sharing.collectives_take_turns and call_state.link_collective_count:
            magi_logger.info(
                "FSDP overlap reorder: gathers placed around %d other collective(s) on the %s link; "
                "those occupy %.1fms of compute",
                call_state.link_collective_count,
                self.link_sharing.value,
                call_state.link_collective_busy_ns / 1e6,
            )

    # -- moving-node detection --------------------------------------------
    def _collect_moving_nodes(self, launch, graph: SnodeGraph, cost: CostView) -> list[BaseSchedulerNode]:
        """The snodes that must move together with the launch.

        Coalesced: packed collective + its MultiOutput members (they depend on the
        packed buffer and must stay immediately after it, before any wait).
        no-bucket: just the launch (the wait stays put).
        Always plus the upstream shard prep (see ``SnodeGraph.movable_prep_nodes``).
        """
        moving_nodes = [launch]
        node = leaf_comm_node(launch)
        if node is not None and (node.op_overload is COALESCED_ALL_GATHER_OP or is_ce_ag_coalesced_ir(node)):
            moving_nodes.extend(graph.unpacks_of(launch))
        if is_ce_ag_ir(node):
            produced = set(launch.get_buffer_names())
            readers = {u for name in produced for u in graph.users_by_buffer.get(name, ())}
            for s in sorted(readers, key=graph.original_index_by_node.__getitem__):
                if s in moving_nodes or contains_wait(s) or not cost.is_transparent(s):
                    continue
                if all(name in produced for name in (d.name for d in s.unmet_dependencies if not _is_fake_dep(d))):
                    moving_nodes.append(s)
        moving_nodes.extend(graph.movable_prep_nodes(moving_nodes))
        return moving_nodes

    # -- consumer discovery ----------------------------------------------
    @staticmethod
    def _has_nontransparent_consumer(moving_nodes, graph: SnodeGraph, cost: CostView) -> bool:
        """Whether the gather's result reaches a use that ``CostView.is_transparent``
        does not treat as a forwarder (waits, unpacks, ~zero-cost views).
        Skip waits among the moving nodes, including upstream H2D waits;
        otherwise the gather itself would be mistaken for its consumer.

        Gathers carry no byte budget, so only whether a use exists matters, not where."""
        members = set(moving_nodes)

        def classify_wait(u):
            if contains_wait(u) and u not in members:
                return "wait", False
            return None, u in members or cost.is_transparent(u)

        def classify_consumer(u):
            return (None, True) if cost.is_transparent(u) else ("use", False)

        waits = [u for _, u in graph.collect_classified_users(moving_nodes, classify_wait)]
        return any(graph.collect_classified_users([w], classify_consumer) for w in waits)
