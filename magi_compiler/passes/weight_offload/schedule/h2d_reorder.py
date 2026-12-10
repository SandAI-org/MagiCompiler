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

"""Hoist H2D loads after FSDP overlap placement, leaving waits and gathers in place.

Compute costs come from ``SnodeCostTable``; transfer costs use bytes and configured
bandwidth. Residency selection searches the lowest feasible bus density across
compute prefixes ending at load deadlines, within the residency budget.

A unified device-weight budget starts with minimal pipelining room and assigns
the remainder to residency. More in-flight room is tried only when that budget
limits overlap. Separate resident/in-flight budgets remain supported.
Weights without a host copy (deferred and settled on the device) are always
resident and are charged to residency first.

``schedule_transfers_alap`` places transfers by deadline. Serialized bus time and buffer
lifetime through the last consumer are separate constraints. Resident loads keep
their existing position and are charged to residency, not in-flight storage.

With ``share_link_with_collectives`` (no NVLink) the NCCL gathers and all-to-alls run
on the load stream, so loads are placed on the compute time those collectives leave
free (``free_time_axis``).  A load longer than every gap within reach runs into the
next collective; that overrun is its exposure (see ``scheduler``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch._inductor.scheduler import BaseSchedulerNode

from magi_compiler.utils import magi_logger

from ...snode_utils import is_h2d_load
from ...transfer_overlap import (
    DEFAULT_WINDOW_MARGIN_NS,
    CostView,
    OverlapCallState,
    OverlapPass,
    ScheduleResult,
    SnodeGraph,
    TransferTask,
    free_time_axis,
    inflight_peak_bytes,
    link_busy_spans_ns,
    schedule_transfers_alap,
    unhoisted_index,
    weight_storage_peak_bytes,
)
from .h2d_snode import host_slot_of_load, load_bytes

_MAX_BUDGET_SPLIT_ROUNDS = 5
"""Times ``plan_load_schedule`` may grow the in-flight budget out of the residency one."""

_DENSITY_SEARCH_STEPS = 8
"""Bisection steps for the target bus density; 8 lands within 0.4% of it."""

_MAX_DENSITY_BRACKET_HALVINGS = 32
"""Geometric halvings before bisection so compute-rich graphs can reach densities below 1/256."""


@dataclass(frozen=True, eq=False)
class H2dLoadTask(TransferTask):
    """One load's placement problem: how much transfer to hide, and where it may go.

    ``anchor`` is the load, ``deadline_index`` its earliest wait (the hard upper bound).
    """

    host_slot: int = field(kw_only=True)  # host-pool slot this load pulls
    # Ranks sharing this weight's host copy when offloaded (>1: host-shared, 1: rank-private).
    host_sharing_group_size: int = field(default=1, kw_only=True)


@dataclass(frozen=True)
class LoadSchedule:
    """One residency / in-flight budget split and the placement it produced."""

    # Loads bought out of the offload plan: they copy device-to-device in place, off the bus.
    resident_anchors: frozenset
    inflight_budget_bytes: int
    schedule_result: ScheduleResult


@dataclass
class H2dLoadCallState(OverlapCallState):
    """The chosen schedule and what committing it cost, for the later hooks."""

    load_schedule: LoadSchedule | None = None  # set by assign_launch_indices
    # Set by assign_launch_indices: the time axis loads were placed on, over the order the pass received.
    placement_prefix_ns: list[float] = field(default_factory=list)
    link_collective_count: int = 0  # set by assign_launch_indices when loads share the link with collectives
    link_collective_busy_ns: float = 0.0
    promoted_bytes: int = 0  # set by on_commit: device bytes the resident weights took back


class H2dLoadReorder(OverlapPass):
    """Callable reorder pass.  Run me after ``FsdpOverlapReorder``."""

    log_prefix = "h2d load reorder"
    call_state_type = H2dLoadCallState

    def __init__(
        self,
        bandwidth_bytes_per_ns: float,
        window_margin_ns: float = DEFAULT_WINDOW_MARGIN_NS,
        window_scale: float = 1.0,
        max_resident_bytes: int = 0,
        max_inflight_bytes: int = 0,
        weight_budget_bytes: int = 0,
        bus_utilization: float = 1.0,
        runtime_ns_fn=None,
        share_link_with_collectives: bool = False,
    ) -> None:
        super().__init__(runtime_ns_fn)
        self.bandwidth_bytes_per_ns = max(1e-6, bandwidth_bytes_per_ns)
        self.window_margin_ns = window_margin_ns
        self.window_scale = window_scale
        self.max_resident_bytes = max_resident_bytes
        self.max_inflight_bytes = max_inflight_bytes
        self.weight_budget_bytes = weight_budget_bytes
        self.bus_utilization = min(1.0, max(1e-3, bus_utilization))
        self.share_link_with_collectives = share_link_with_collectives

    # -- OverlapPass hooks ------------------------------------------------
    def has_transfer_candidates(self, order: list[BaseSchedulerNode]) -> bool:
        if any(is_h2d_load(s) for s in order):
            return True
        magi_logger.debug("h2d load reorder: no weight load among %d snodes", len(order))
        return False

    def build_transfer_tasks(
        self, graph: SnodeGraph, cost: CostView, call_state: H2dLoadCallState
    ) -> list[H2dLoadTask] | None:
        from ..runtime.host_weights import get_global_host_weight_store

        original_index_by_node = graph.original_index_by_node
        store = get_global_host_weight_store()
        tasks: list[H2dLoadTask] = []
        for load in (s for s in graph.order if is_h2d_load(s)):
            moving_nodes, waits = self._load_nodes_and_waits(load=load, graph=graph)
            if not waits:
                magi_logger.debug("h2d load reorder: %s has no wait; leaving it in place", load.get_name())
                continue
            transfer_bytes = load_bytes(moving_nodes)
            host_slot = host_slot_of_load(load)
            tasks.append(
                H2dLoadTask(
                    anchor=load,
                    moving_nodes=tuple(moving_nodes),
                    host_slot=host_slot,
                    host_sharing_group_size=store.host_sharing_group_size(host_slot),
                    deadline_index=min(original_index_by_node[w] for w in waits),
                    last_user_index=graph.last_user_index(moving_nodes, waits),
                    required_overlap_ns=self.required_overlap_ns(transfer_bytes),
                    earliest_launch_index=graph.earliest_legal_index(moving_nodes),
                    transfer_bytes=transfer_bytes,
                )
            )
        return tasks or None

    def assign_launch_indices(
        self, graph: SnodeGraph, cost: CostView, tasks: list[H2dLoadTask], call_state: H2dLoadCallState
    ) -> dict:
        placement_prefix_ns = cost.compute_prefix_ns(graph.order)
        blocked_windows_ns: list[tuple[float, float]] = []
        if self.share_link_with_collectives:
            busy_spans = link_busy_spans_ns(graph, cost, placement_prefix_ns)
            placement_prefix_ns, blocked_windows_ns = free_time_axis(placement_prefix_ns, busy_spans)
            call_state.link_collective_count = len(busy_spans)
            call_state.link_collective_busy_ns = sum(end_ns - start_ns for start_ns, end_ns in busy_spans)
        call_state.placement_prefix_ns = placement_prefix_ns
        call_state.load_schedule = self.plan_load_schedule(
            tasks, placement_prefix_ns, graph.original_index_by_node, blocked_windows_ns
        )
        return call_state.load_schedule.schedule_result.launch_index_by_anchor

    def on_commit(self, graph: SnodeGraph, tasks: list[H2dLoadTask], call_state: H2dLoadCallState) -> None:
        resident_anchors = call_state.load_schedule.resident_anchors
        call_state.promoted_bytes = self._make_selected_weights_resident(tasks=tasks, resident_anchors=resident_anchors)

    def log_reorder_summary(
        self,
        graph: SnodeGraph,
        cost: CostView,
        tasks: list[H2dLoadTask],
        launch_index_by_anchor: dict,
        committed: bool,
        call_state: H2dLoadCallState,
    ) -> None:
        if not committed:
            return
        load_schedule = call_state.load_schedule
        original_index_by_node = graph.original_index_by_node
        schedule_result = load_schedule.schedule_result
        launch_index_by_anchor = schedule_result.launch_index_by_anchor
        inflight_budget_bytes = load_schedule.inflight_budget_bytes
        resident_anchors = load_schedule.resident_anchors

        peak_inflight_bytes = inflight_peak_bytes(tasks, launch_index_by_anchor)
        hoisted_load_count = sum(
            1 for load, launch_index in launch_index_by_anchor.items() if launch_index != original_index_by_node[load]
        )
        bus_transfer_bytes = sum(p.transfer_bytes for p in tasks if p.anchor not in resident_anchors)
        # graph.order is already reordered; deadlines index the order the axis was built on.
        overlap_capacity_bytes = self._overlap_capacity_bytes(tasks=tasks, compute_prefix_ns=call_state.placement_prefix_ns)
        uncovered_bytes = bus_transfer_bytes - overlap_capacity_bytes
        if uncovered_bytes > 0 and schedule_result.total_unhidden_ns > 0:
            magi_logger.warning(
                "h2d load reorder: estimated transfer coverage deficit=%.1f MiB (%.1fms); consider more residency",
                uncovered_bytes / 2**20,
                uncovered_bytes / self.bandwidth_bytes_per_ns / 1e6,
            )
        peak_weight_storage_bytes = weight_storage_peak_bytes(
            tasks, launch_index_by_anchor, original_index_by_node, resident_anchors
        )
        magi_logger.info(
            "h2d load reorder: promoted %.1f MiB; resident loads=%d; bus=%.1f MiB at %.1f GB/s; "
            "Hoisted %d/%d load(s); in-flight peak %.1f MiB of the %.0f MiB budget; "
            "device-weight peak=%.1f MiB; exposed=%.1fms (budget-bound=%.1fms)",
            call_state.promoted_bytes / 2**20,
            len(resident_anchors),
            bus_transfer_bytes / 2**20,
            self.bandwidth_bytes_per_ns,
            hoisted_load_count,
            len(tasks),
            peak_inflight_bytes / 2**20,
            inflight_budget_bytes / 2**20,
            peak_weight_storage_bytes / 2**20,
            schedule_result.total_unhidden_ns / 1e6,
            schedule_result.inflight_budget_limited_unhidden_ns / 1e6,
        )
        if any(p.host_sharing_group_size > 1 for p in tasks):
            private_resident = [p for p in tasks if p.anchor in resident_anchors and p.host_sharing_group_size == 1]
            shared_resident = [p for p in tasks if p.anchor in resident_anchors and p.host_sharing_group_size > 1]
            magi_logger.info(
                "h2d load reorder: resident breakdown: %.1f MiB rank-private (%d load(s)), "
                "%.1f MiB host-shared (%d load(s))",
                sum(p.transfer_bytes for p in private_resident) / 2**20,
                len(private_resident),
                sum(p.transfer_bytes for p in shared_resident) / 2**20,
                len(shared_resident),
            )
        if self.share_link_with_collectives:
            straddling_anchors = schedule_result.window_straddling_anchors
            magi_logger.info(
                "h2d load reorder: loads placed around %d collective(s) on the load stream; "
                "collectives occupy %.1fms of compute, %.1fms left free for loads; "
                "%d load(s) run into a collective, exposing %.1fms",
                call_state.link_collective_count,
                call_state.link_collective_busy_ns / 1e6,
                call_state.placement_prefix_ns[-1] / 1e6,
                len(straddling_anchors),
                sum(schedule_result.unhidden_ns_by_anchor[anchor] for anchor in straddling_anchors) / 1e6,
            )
        assert peak_inflight_bytes <= inflight_budget_bytes, (
            f"h2d load reorder: in-flight peak {peak_inflight_bytes} B exceeds "
            f"the {inflight_budget_bytes} B budget it was placed under"
        )

    # -- planning on a time axis: also what the eager backend's fx_hoist places with ----
    def required_overlap_ns(self, transfer_bytes: int) -> float:
        """Compute time that hides a load of ``transfer_bytes``."""
        return transfer_bytes / self.bandwidth_bytes_per_ns * self.window_scale + self.window_margin_ns

    def plan_load_schedule(
        self, tasks: list[H2dLoadTask], compute_prefix_ns, original_index_by_node: dict, blocked_windows_ns=()
    ) -> LoadSchedule:
        """Of the residency / in-flight budget splits tried, the one leaving the least transfer unhidden."""
        best_schedule: LoadSchedule | None = None
        # TODO: take device_only_bytes out of weight_budget_bytes before iter_budget_splits divides it, and leave
        # device-only tasks out of its unhoisted in-flight floor. A split whose resident share is below
        # device_only_bytes clamps the residency search to zero yet still hands the scheduler its full in-flight
        # share, so on a later compile device-only plus in-flight can exceed the budget (12 MiB budget, 4 MiB
        # device-only, two 6 MiB loads whose buffers never overlap: 4 + 12 = 16 MiB instead of 4 + 6).
        for resident_budget_bytes, inflight_budget_bytes in self.iter_budget_splits(tasks):
            resident_anchors = self.choose_resident_anchors(tasks, compute_prefix_ns, resident_budget_bytes)
            schedule_result = schedule_transfers_alap(
                tasks,
                compute_prefix_ns,
                original_index_by_node,
                inflight_budget_bytes,
                off_bus_anchors=resident_anchors,
                blocked_windows_ns=blocked_windows_ns,
            )
            total_unhidden_ns = schedule_result.total_unhidden_ns
            if best_schedule is None or total_unhidden_ns < best_schedule.schedule_result.total_unhidden_ns - 1e-9:
                best_schedule = LoadSchedule(resident_anchors, inflight_budget_bytes, schedule_result)
            # Only an in-flight shortage is worth buying more in-flight room for;
            # if the bus itself is full, taking bytes off residency makes it worse.
            if total_unhidden_ns <= 0 or not schedule_result.inflight_budget_limited_anchors:
                break
        assert best_schedule is not None  # iter_budget_splits always yields at least once
        return best_schedule

    def choose_resident_anchors(self, tasks, compute_prefix_ns, resident_budget_bytes: int) -> frozenset:
        """Every load without a host copy, plus what ``search_resident_weights`` buys with the rest of the budget."""
        device_only_tasks = self._tasks_without_host_copy(tasks)
        device_only_anchors = frozenset(task.anchor for task in device_only_tasks)
        device_only_bytes = sum(task.transfer_bytes for task in device_only_tasks)
        return device_only_anchors | self.search_resident_weights(
            tasks=[task for task in tasks if task.anchor not in device_only_anchors],
            compute_prefix_ns=compute_prefix_ns,
            resident_budget_bytes=max(0, resident_budget_bytes - device_only_bytes),
        )

    # -- task inputs ------------------------------------------------------
    @staticmethod
    def _load_nodes_and_waits(load, graph: SnodeGraph) -> tuple[list, list]:
        """The load plus the ``MultiOutput`` unpack its result reaches readers through, and the waits guarding it."""
        return [load, *graph.unpacks_of(load)], graph.waits_of(load)

    @staticmethod
    def _tasks_without_host_copy(tasks) -> list[H2dLoadTask]:
        """Loads of deferred weights that settled on the device: resident whatever this graph's budget."""
        from ..runtime.host_weights import get_global_host_weight_store

        store = get_global_host_weight_store()
        return [task for task in tasks if store.is_device_only(task.host_slot)]

    # -- scheduling --------------------------------------------------------
    def _effective_inflight_budget_bytes(self, tasks) -> int:
        """Never go below the unhoisted live-buffer peak.
        Without an explicit limit, allow that peak plus one largest load."""
        minimum_inflight_bytes = inflight_peak_bytes(tasks, {p.anchor: unhoisted_index(p) for p in tasks})
        if self.max_inflight_bytes <= 0:
            return minimum_inflight_bytes + max((p.transfer_bytes for p in tasks), default=0)
        if self.max_inflight_bytes < minimum_inflight_bytes:
            magi_logger.warning(
                "h2d load reorder: in-flight budget raised from %.1f to %.1f MiB (unhoisted peak)",
                self.max_inflight_bytes / 2**20,
                minimum_inflight_bytes / 2**20,
            )
            return minimum_inflight_bytes
        return self.max_inflight_bytes

    def _overlap_capacity_bytes(self, tasks, compute_prefix_ns) -> float:
        """Compute after the last load deadline cannot hide any weight transfer."""
        last_wait_index = max(p.deadline_index for p in tasks)
        return (
            self.bus_utilization
            * compute_prefix_ns[min(last_wait_index, len(compute_prefix_ns) - 1)]
            * self.bandwidth_bytes_per_ns
        )

    def iter_budget_splits(self, tasks):
        """Try residency-first splits, starting at the unhoisted floor or twice the largest load.
        Further splits trade one load's worth of residency for in-flight room."""
        minimum_inflight_bytes = inflight_peak_bytes(tasks, {p.anchor: unhoisted_index(p) for p in tasks})
        largest_load_bytes = max((p.transfer_bytes for p in tasks), default=0)
        if self.weight_budget_bytes <= 0:
            yield self.max_resident_bytes, self._effective_inflight_budget_bytes(tasks)
            return
        weight_budget_bytes = self.weight_budget_bytes
        if minimum_inflight_bytes >= weight_budget_bytes:
            magi_logger.warning(
                "h2d load reorder: device-weight budget %.0f MiB <= unhoisted peak %.1f MiB; residency disabled",
                weight_budget_bytes / 2**20,
                minimum_inflight_bytes / 2**20,
            )
            yield 0, minimum_inflight_bytes
            return
        inflight_budget_bytes = min(weight_budget_bytes, max(minimum_inflight_bytes, 2 * largest_load_bytes))
        for _ in range(_MAX_BUDGET_SPLIT_ROUNDS):
            yield weight_budget_bytes - inflight_budget_bytes, inflight_budget_bytes
            if inflight_budget_bytes >= weight_budget_bytes or largest_load_bytes <= 0:
                return
            inflight_budget_bytes = min(weight_budget_bytes, inflight_budget_bytes + largest_load_bytes)

    def _select_resident_for_density(
        self, tasks, compute_prefix_ns, resident_budget_bytes, trial_density
    ) -> tuple[frozenset, bool]:
        """Bound transferred bytes at each deadline by the target bus density and available compute time.
        Promote the smallest weight covering each deficit; the flag is false
        when the residency budget cannot pay for a deficit."""
        effective_bandwidth_bytes_per_ns = trial_density * self.bandwidth_bytes_per_ns
        resident_anchors: set = set()
        bus_tasks: list = []
        pending_transfer_bytes = resident_bytes = 0
        is_density_feasible = True
        for task in sorted(tasks, key=lambda t: (t.deadline_index, t.host_sharing_group_size, -t.transfer_bytes)):
            pending_transfer_bytes += task.transfer_bytes
            bus_tasks.append(task)
            allowed_transfer_bytes = (
                effective_bandwidth_bytes_per_ns * compute_prefix_ns[min(task.deadline_index, len(compute_prefix_ns) - 1)]
            )
            while pending_transfer_bytes > allowed_transfer_bytes:
                selected_weight = self._pick_weight_for_deficit(
                    candidates=bus_tasks,
                    deficit_bytes=pending_transfer_bytes - allowed_transfer_bytes,
                    remaining_resident_bytes=resident_budget_bytes - resident_bytes,
                )
                if selected_weight is None:
                    is_density_feasible = False
                    break
                bus_tasks.remove(selected_weight)
                resident_anchors.add(selected_weight.anchor)
                pending_transfer_bytes -= selected_weight.transfer_bytes
                resident_bytes += selected_weight.transfer_bytes
        return frozenset(resident_anchors), is_density_feasible

    @staticmethod
    def _pick_weight_for_deficit(candidates, deficit_bytes: float, remaining_resident_bytes: int):
        """Prefer weights with the smallest host-sharing group (highest Host RAM saved per HBM byte),
        then pick the smallest affordable weight covering the deficit or the largest partial relief."""
        affordable_weights = [p for p in candidates if 0 < p.transfer_bytes <= remaining_resident_bytes]
        if not affordable_weights:
            return None
        min_sharing_group = min(p.host_sharing_group_size for p in affordable_weights)
        preferred_weights = [p for p in affordable_weights if p.host_sharing_group_size == min_sharing_group]
        covering_weights = [p for p in preferred_weights if p.transfer_bytes >= deficit_bytes]
        return (
            min(covering_weights, key=lambda p: p.transfer_bytes)
            if covering_weights
            else max(preferred_weights, key=lambda p: p.transfer_bytes)
        )

    def search_resident_weights(self, tasks, compute_prefix_ns, resident_budget_bytes) -> frozenset:
        """Search for the lowest feasible bus density within the residency budget.
        If none fits, use ``bus_utilization`` and spend the available budget there."""
        if resident_budget_bytes <= 0:
            return frozenset()
        zero_anchors, zero_feasible = self._select_resident_for_density(
            tasks=tasks, compute_prefix_ns=compute_prefix_ns, resident_budget_bytes=resident_budget_bytes, trial_density=0.0
        )
        if zero_feasible:
            return zero_anchors
        best_resident_anchors, upper_feasible = self._select_resident_for_density(
            tasks=tasks,
            compute_prefix_ns=compute_prefix_ns,
            resident_budget_bytes=resident_budget_bytes,
            trial_density=self.bus_utilization,
        )
        if not upper_feasible:
            return best_resident_anchors

        # Halve geometrically first so long compute-heavy graphs (feasible density << 1/256)
        # still bracket the transition instead of stopping with unspent residency budget.
        min_density, max_density = 0.0, self.bus_utilization
        for _ in range(_MAX_DENSITY_BRACKET_HALVINGS):
            trial_density = max_density / 2
            resident_anchors, is_density_feasible = self._select_resident_for_density(
                tasks=tasks,
                compute_prefix_ns=compute_prefix_ns,
                resident_budget_bytes=resident_budget_bytes,
                trial_density=trial_density,
            )
            if is_density_feasible:
                best_resident_anchors = resident_anchors
                max_density = trial_density
            else:
                min_density = trial_density
                break

        for _ in range(_DENSITY_SEARCH_STEPS):
            trial_density = (min_density + max_density) / 2
            resident_anchors, is_density_feasible = self._select_resident_for_density(
                tasks=tasks,
                compute_prefix_ns=compute_prefix_ns,
                resident_budget_bytes=resident_budget_bytes,
                trial_density=trial_density,
            )
            if is_density_feasible:
                best_resident_anchors = resident_anchors
                max_density = trial_density
            else:
                min_density = trial_density
        return best_resident_anchors

    # -- committing --------------------------------------------------------
    @staticmethod
    def _make_selected_weights_resident(tasks, resident_anchors) -> int:
        from ..runtime.host_weights import get_global_host_weight_store

        resident_slots = [p.host_slot for p in tasks if p.anchor in resident_anchors]
        return get_global_host_weight_store().make_weights_resident(resident_slots)
