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

"""Hoist H2D loads ahead of their readers and choose which weights stay resident.

Runs after FSDP overlap placement; waits and gathers stay where they are. A load
takes its bytes over the H2D bandwidth plus a margin; compute costs come from the
cost table the pass is given.

One device-weight budget is split between residency and loads in flight. The
in-flight share starts at the least pipelining needs and grows only while it is
what leaves transfers exposed (``_iter_budget_splits``). Separate resident and
in-flight budgets remain supported. Weights without a host copy (deferred and
settled on the device) are always resident and are charged to residency first.
Residency takes the weights that let the link run at the lowest density it can
sustain at every load deadline (``_search_resident_weights``).

``schedule_transfers_alap`` then places every other load by deadline, as late as
it allows; link time and buffer lifetime through the last reader are separate
limits. Resident loads keep their position and copy device-to-device.

With ``share_link_with_collectives`` (no NVLink) the NCCL gathers and all-to-alls run
on the load stream, so loads are placed on the compute time those collectives leave
free (``free_time_axis``).  A load longer than every gap within reach runs into the
next collective; that overrun is its exposure (see ``scheduler``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch.fx as fx
from torch._inductor.scheduler import BaseSchedulerNode

from magi_compiler.utils import magi_logger

from ... import eager_utils
from ...snode_utils import is_h2d_load
from ...transfer_overlap import (
    DEFAULT_WINDOW_MARGIN_NS,
    OverlapCallState,
    OverlapPass,
    ScheduleResult,
    SnodeCostView,
    TransferGraph,
    TransferTask,
    free_time_axis,
    inflight_peak_bytes,
    link_busy_spans_ns,
    schedule_transfers_alap,
    unhoisted_index,
    weight_storage_peak_bytes,
)
from .h2d_eager import EagerH2dLoadGraph
from .h2d_snode import SnodeH2dLoadGraph

_MAX_BUDGET_SPLIT_ROUNDS = 5
"""Times ``_best_load_schedule`` may grow the in-flight budget out of the residency one."""

_DENSITY_SEARCH_STEPS = 8
"""Bisection steps for the target link density; 8 lands within 0.4% of it."""

_MAX_DENSITY_BRACKET_HALVINGS = 32
"""Geometric halvings before bisection so compute-rich graphs can reach densities below 1/256."""


class H2dLoadGraph(TransferGraph, Protocol):
    """A ``TransferGraph`` and the loads in it: ``SnodeH2dLoadGraph`` under Inductor, ``EagerH2dLoadGraph`` under eager."""

    def h2d_loads(self) -> list:
        """Every ``magi::h2d_load`` in program order."""

    def moving_nodes_of(self, load) -> list:
        """The load and the nodes that move with it."""

    def transfer_bytes_of(self, moving_nodes) -> int:
        """Bytes the load pulls across PCIe."""

    def host_slot_of(self, load) -> int:
        """The host-pool slot the load pulls."""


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

    # Loads bought out of the offload plan: they copy device-to-device in place, off the link.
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
    newly_resident_bytes: int = 0  # set by on_commit: device bytes the resident weights took back


def _unhoisted_inflight_peak_bytes(tasks) -> int:
    """In-flight peak with every load right above its wait: the least room any placement needs."""
    return inflight_peak_bytes(tasks, {task.anchor: unhoisted_index(task) for task in tasks})


def _is_h2d_load_node(node: BaseSchedulerNode | fx.Node) -> bool:
    return eager_utils.is_h2d_load(node) if isinstance(node, fx.Node) else is_h2d_load(node)


def _link_transfer_bytes(tasks, resident_anchors) -> int:
    return sum(task.transfer_bytes for task in tasks if task.anchor not in resident_anchors)


def _iter_inflight_budgets(start_bytes: int, limit_bytes: int, step_bytes: int):
    """Step in-flight room upward by ``step_bytes`` until ``limit_bytes`` or the round cap."""
    inflight_budget_bytes = start_bytes
    for _ in range(_MAX_BUDGET_SPLIT_ROUNDS):
        yield inflight_budget_bytes
        if inflight_budget_bytes >= limit_bytes or step_bytes <= 0:
            return
        inflight_budget_bytes = min(limit_bytes, inflight_budget_bytes + step_bytes)


class H2dLoadReorder(OverlapPass):
    """Callable reorder pass.  Run me after ``FsdpOverlapReorder``.

    Inductor calls it with a piece's snodes, ``EagerAdaptor`` with the FX piece.
    """

    log_prefix = "h2d load reorder"
    call_state_type = H2dLoadCallState
    snode_graph_type = SnodeH2dLoadGraph
    eager_graph_type = EagerH2dLoadGraph

    def __init__(
        self,
        bandwidth_bytes_per_ns: float,
        window_margin_ns: float = DEFAULT_WINDOW_MARGIN_NS,
        max_resident_bytes: int = 0,
        max_inflight_bytes: int = 0,
        weight_budget_bytes: int = 0,
        link_utilization: float = 1.0,
        runtime_ns_fn=None,
        share_link_with_collectives: bool = False,
    ) -> None:
        super().__init__(runtime_ns_fn)
        self.bandwidth_bytes_per_ns = max(1e-6, bandwidth_bytes_per_ns)
        self.window_margin_ns = window_margin_ns
        self.max_resident_bytes = max_resident_bytes
        self.max_inflight_bytes = max_inflight_bytes
        self.weight_budget_bytes = weight_budget_bytes
        self.link_utilization = min(1.0, max(1e-3, link_utilization))
        self.share_link_with_collectives = share_link_with_collectives

    # -- OverlapPass hooks ------------------------------------------------
    def has_transfer_candidates(self, order: list) -> bool:
        if any(_is_h2d_load_node(node) for node in order):
            return True
        magi_logger.debug("h2d load reorder: no weight load among %d nodes", len(order))
        return False

    def build_transfer_tasks(
        self, graph: H2dLoadGraph, cost: SnodeCostView, call_state: H2dLoadCallState
    ) -> list[H2dLoadTask] | None:
        tasks: list[H2dLoadTask] = []
        for load in graph.h2d_loads():
            task = self._load_task(graph, load)
            if task is not None:
                tasks.append(task)
        return tasks or None

    def assign_launch_indices(
        self, graph: H2dLoadGraph, cost: SnodeCostView, tasks: list[H2dLoadTask], call_state: H2dLoadCallState
    ) -> dict:
        placement_prefix_ns, blocked_windows_ns = self._placement_time_axis(graph, cost, call_state)
        call_state.placement_prefix_ns = placement_prefix_ns
        call_state.load_schedule = self._best_load_schedule(
            tasks, placement_prefix_ns, graph.original_index_by_node, blocked_windows_ns
        )
        return call_state.load_schedule.schedule_result.launch_index_by_anchor

    def on_commit(self, graph: H2dLoadGraph, tasks: list[H2dLoadTask], call_state: H2dLoadCallState) -> None:
        resident_anchors = call_state.load_schedule.resident_anchors
        call_state.newly_resident_bytes = self._make_selected_weights_resident(tasks=tasks, resident_anchors=resident_anchors)

    def log_reorder_summary(
        self,
        graph: H2dLoadGraph,
        cost: SnodeCostView,
        tasks: list[H2dLoadTask],
        launch_index_by_anchor: dict,
        committed: bool,
        call_state: H2dLoadCallState,
    ) -> None:
        if not committed:
            return
        load_schedule = call_state.load_schedule
        link_transfer_bytes = _link_transfer_bytes(tasks, load_schedule.resident_anchors)
        peak_inflight_bytes = inflight_peak_bytes(tasks, launch_index_by_anchor)
        self._warn_if_compute_cannot_hide_link(tasks, link_transfer_bytes, load_schedule, call_state.placement_prefix_ns)
        self._log_placement(graph, tasks, load_schedule, link_transfer_bytes, peak_inflight_bytes, call_state)
        self._log_resident_breakdown(tasks, load_schedule.resident_anchors)
        if self.share_link_with_collectives:
            self._log_link_sharing(load_schedule.schedule_result, call_state)
        assert peak_inflight_bytes <= load_schedule.inflight_budget_bytes, (
            f"h2d load reorder: in-flight peak {peak_inflight_bytes} B exceeds "
            f"the {load_schedule.inflight_budget_bytes} B budget it was placed under"
        )

    # -- tasks and time axis -------------------------------------------------
    def _load_task(self, graph: H2dLoadGraph, load) -> H2dLoadTask | None:
        from ..runtime.host_weights import get_global_host_weight_store

        moving_nodes, waits = graph.moving_nodes_of(load), graph.waits_of(load)
        if not waits:
            magi_logger.debug("h2d load reorder: %s has no wait; leaving it in place", load)
            return None
        transfer_bytes = graph.transfer_bytes_of(moving_nodes)
        host_slot = graph.host_slot_of(load)
        return H2dLoadTask(
            anchor=load,
            moving_nodes=tuple(moving_nodes),
            host_slot=host_slot,
            host_sharing_group_size=get_global_host_weight_store().host_sharing_group_size(host_slot),
            deadline_index=min(graph.original_index_by_node[w] for w in waits),
            last_user_index=graph.last_user_index(moving_nodes, waits),
            required_overlap_ns=transfer_bytes / self.bandwidth_bytes_per_ns + self.window_margin_ns,
            earliest_launch_index=graph.earliest_legal_index(moving_nodes),
            transfer_bytes=transfer_bytes,
        )

    def _placement_time_axis(
        self, graph: H2dLoadGraph, cost: SnodeCostView, call_state: H2dLoadCallState
    ) -> tuple[list[float], list[tuple[float, float]]]:
        """The compute time loads can hide behind, and the windows the link is taken by collectives."""
        compute_prefix_ns = cost.compute_prefix_ns(graph.order)
        if not self.share_link_with_collectives:
            return compute_prefix_ns, []
        busy_spans = link_busy_spans_ns(graph, cost, compute_prefix_ns)
        call_state.link_collective_count = len(busy_spans)
        call_state.link_collective_busy_ns = sum(end_ns - start_ns for start_ns, end_ns in busy_spans)
        return free_time_axis(compute_prefix_ns, busy_spans)

    # -- budget split and residency ----------------------------------------
    def _best_load_schedule(self, tasks, placement_prefix_ns, original_index_by_node, blocked_windows_ns) -> LoadSchedule:
        """Schedule each budget split in turn and keep the least exposed one."""
        device_only_tasks = self._tasks_without_host_copy(tasks)
        device_only_anchors = frozenset(task.anchor for task in device_only_tasks)
        device_only_bytes = sum(task.transfer_bytes for task in device_only_tasks)
        promotable_tasks = [task for task in tasks if task.anchor not in device_only_anchors]
        best_schedule: LoadSchedule | None = None
        # TODO: take device_only_bytes out of weight_budget_bytes before _iter_budget_splits divides it, and leave
        # device-only tasks out of its unhoisted in-flight floor. A split whose resident share is below
        # device_only_bytes clamps the residency search to zero yet still hands the scheduler its full in-flight
        # share, so on a later compile device-only plus in-flight can exceed the budget (12 MiB budget, 4 MiB
        # device-only, two 6 MiB loads whose buffers never overlap: 4 + 12 = 16 MiB instead of 4 + 6).
        for resident_budget_bytes, inflight_budget_bytes in self._iter_budget_splits(tasks):
            resident_anchors = device_only_anchors | self._search_resident_weights(
                tasks=promotable_tasks,
                compute_prefix_ns=placement_prefix_ns,
                resident_budget_bytes=max(0, resident_budget_bytes - device_only_bytes),
            )
            schedule_result = schedule_transfers_alap(
                tasks,
                placement_prefix_ns,
                original_index_by_node,
                inflight_budget_bytes,
                resident_anchors=resident_anchors,
                blocked_windows_ns=blocked_windows_ns,
            )
            exposed_ns = schedule_result.total_exposed_ns
            if best_schedule is None or exposed_ns < best_schedule.schedule_result.total_exposed_ns - 1e-9:
                best_schedule = LoadSchedule(resident_anchors, inflight_budget_bytes, schedule_result)
            # Only an in-flight shortage is worth buying more in-flight room for;
            # if the link itself is full, taking bytes off residency makes it worse.
            if exposed_ns <= 0 or not schedule_result.inflight_budget_limited_anchors:
                break
        assert best_schedule is not None  # _iter_budget_splits always yields at least once
        return best_schedule

    def _iter_budget_splits(self, tasks):
        """Try residency-first splits, starting at the unhoisted floor or twice the largest load.
        Further splits grow in-flight room by one largest load per round (trading residency when
        ``weight_budget_bytes`` is set, or up to twice the unhoisted peak plus one load by default)."""
        minimum_inflight_bytes = _unhoisted_inflight_peak_bytes(tasks)
        largest_load_bytes = max((task.transfer_bytes for task in tasks), default=0)
        if self.weight_budget_bytes <= 0:
            initial_inflight_bytes = self._effective_inflight_budget_bytes(tasks)
            limit_bytes = (
                initial_inflight_bytes if self.max_inflight_bytes > 0 else 2 * minimum_inflight_bytes + largest_load_bytes
            )
            for inflight_budget_bytes in _iter_inflight_budgets(initial_inflight_bytes, limit_bytes, largest_load_bytes):
                yield self.max_resident_bytes, inflight_budget_bytes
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
        initial_inflight_bytes = min(weight_budget_bytes, max(minimum_inflight_bytes, 2 * largest_load_bytes))
        for inflight_budget_bytes in _iter_inflight_budgets(initial_inflight_bytes, weight_budget_bytes, largest_load_bytes):
            yield weight_budget_bytes - inflight_budget_bytes, inflight_budget_bytes

    def _effective_inflight_budget_bytes(self, tasks) -> int:
        """Never go below the unhoisted live-buffer peak.
        Without an explicit limit, allow that peak plus one largest load."""
        minimum_inflight_bytes = _unhoisted_inflight_peak_bytes(tasks)
        if self.max_inflight_bytes <= 0:
            return minimum_inflight_bytes + max((task.transfer_bytes for task in tasks), default=0)
        if self.max_inflight_bytes < minimum_inflight_bytes:
            magi_logger.warning(
                "h2d load reorder: in-flight budget raised from %.1f to %.1f MiB (unhoisted peak)",
                self.max_inflight_bytes / 2**20,
                minimum_inflight_bytes / 2**20,
            )
            return minimum_inflight_bytes
        return self.max_inflight_bytes

    @staticmethod
    def _tasks_without_host_copy(tasks) -> list[H2dLoadTask]:
        """Loads of deferred weights that settled on the device: resident whatever this graph's budget."""
        from ..runtime.host_weights import get_global_host_weight_store

        store = get_global_host_weight_store()
        return [task for task in tasks if store.is_device_only(task.host_slot)]

    def _search_resident_weights(self, tasks, compute_prefix_ns, resident_budget_bytes) -> frozenset:
        """The resident weights at the lowest link density the residency budget can sustain.
        If even ``link_utilization`` is out of reach, spend the budget at that density."""
        if resident_budget_bytes <= 0:
            return frozenset()

        def select_at(density: float) -> tuple[frozenset, bool]:
            return self._select_resident_for_density(
                tasks=tasks,
                compute_prefix_ns=compute_prefix_ns,
                resident_budget_bytes=resident_budget_bytes,
                trial_density=density,
            )

        resident_anchors, is_feasible = select_at(0.0)
        if is_feasible:
            return resident_anchors
        best_resident_anchors, is_feasible = select_at(self.link_utilization)
        if not is_feasible:
            return best_resident_anchors

        # Halve geometrically first so long compute-heavy graphs (feasible density << 1/256)
        # still bracket the transition instead of stopping with unspent residency budget.
        min_density, max_density = 0.0, self.link_utilization
        for _ in range(_MAX_DENSITY_BRACKET_HALVINGS):
            resident_anchors, is_feasible = select_at(max_density / 2)
            if not is_feasible:
                min_density = max_density / 2
                break
            best_resident_anchors, max_density = resident_anchors, max_density / 2

        for _ in range(_DENSITY_SEARCH_STEPS):
            trial_density = (min_density + max_density) / 2
            resident_anchors, is_feasible = select_at(trial_density)
            if is_feasible:
                best_resident_anchors, max_density = resident_anchors, trial_density
            else:
                min_density = trial_density
        return best_resident_anchors

    def _select_resident_for_density(
        self, tasks, compute_prefix_ns, resident_budget_bytes, trial_density
    ) -> tuple[frozenset, bool]:
        """Bound transferred bytes at each deadline by the target link density and available compute time.
        Make the smallest weight covering each deficit resident; the flag is false
        when the residency budget cannot pay for a deficit."""
        effective_bandwidth_bytes_per_ns = trial_density * self.bandwidth_bytes_per_ns
        resident_anchors: set = set()
        link_tasks: list = []
        pending_transfer_bytes = resident_bytes = 0
        is_density_feasible = True
        for task in sorted(tasks, key=lambda t: (t.deadline_index, t.host_sharing_group_size, -t.transfer_bytes)):
            pending_transfer_bytes += task.transfer_bytes
            link_tasks.append(task)
            deadline_ns = compute_prefix_ns[min(task.deadline_index, len(compute_prefix_ns) - 1)]
            allowed_transfer_bytes = effective_bandwidth_bytes_per_ns * deadline_ns
            while pending_transfer_bytes > allowed_transfer_bytes:
                selected_weight = self._pick_weight_for_deficit(
                    candidates=link_tasks,
                    deficit_bytes=pending_transfer_bytes - allowed_transfer_bytes,
                    remaining_resident_bytes=resident_budget_bytes - resident_bytes,
                )
                if selected_weight is None:
                    is_density_feasible = False
                    break
                link_tasks.remove(selected_weight)
                resident_anchors.add(selected_weight.anchor)
                pending_transfer_bytes -= selected_weight.transfer_bytes
                resident_bytes += selected_weight.transfer_bytes
        return frozenset(resident_anchors), is_density_feasible

    @staticmethod
    def _pick_weight_for_deficit(candidates, deficit_bytes: float, remaining_resident_bytes: int):
        """Prefer weights with the smallest host-sharing group (highest Host RAM saved per HBM byte),
        then pick the smallest affordable weight covering the deficit or the largest partial relief."""
        affordable_weights = [task for task in candidates if 0 < task.transfer_bytes <= remaining_resident_bytes]
        if not affordable_weights:
            return None
        min_sharing_group = min(task.host_sharing_group_size for task in affordable_weights)
        preferred_weights = [task for task in affordable_weights if task.host_sharing_group_size == min_sharing_group]
        covering_weights = [task for task in preferred_weights if task.transfer_bytes >= deficit_bytes]
        if covering_weights:
            return min(covering_weights, key=lambda task: task.transfer_bytes)
        return max(preferred_weights, key=lambda task: task.transfer_bytes)

    # -- logging -----------------------------------------------------------
    def _warn_if_compute_cannot_hide_link(self, tasks, link_transfer_bytes, load_schedule, placement_prefix_ns) -> None:
        # graph.order is already reordered; deadlines index the order the axis was built on.
        uncovered_bytes = link_transfer_bytes - self._overlap_capacity_bytes(tasks, placement_prefix_ns)
        if uncovered_bytes > 0 and load_schedule.schedule_result.total_exposed_ns > 0:
            magi_logger.warning(
                "h2d load reorder: estimated transfer coverage deficit=%.1f MiB (%.1fms); consider more residency",
                uncovered_bytes / 2**20,
                uncovered_bytes / self.bandwidth_bytes_per_ns / 1e6,
            )

    def _overlap_capacity_bytes(self, tasks, compute_prefix_ns) -> float:
        """Compute after the last load deadline cannot hide any weight transfer."""
        last_wait_index = min(max(task.deadline_index for task in tasks), len(compute_prefix_ns) - 1)
        return self.link_utilization * compute_prefix_ns[last_wait_index] * self.bandwidth_bytes_per_ns

    def _log_placement(self, graph, tasks, load_schedule, link_transfer_bytes, peak_inflight_bytes, call_state) -> None:
        original_index_by_node = graph.original_index_by_node
        schedule_result = load_schedule.schedule_result
        launch_index_by_anchor = schedule_result.launch_index_by_anchor
        resident_anchors = load_schedule.resident_anchors
        hoisted_load_count = sum(
            1 for load, launch_index in launch_index_by_anchor.items() if launch_index != original_index_by_node[load]
        )
        peak_weight_storage_bytes = weight_storage_peak_bytes(
            tasks, launch_index_by_anchor, original_index_by_node, resident_anchors
        )
        magi_logger.info(
            "h2d load reorder: promoted %.1f MiB; resident loads=%d; bus=%.1f MiB at %.1f GB/s; "
            "Hoisted %d/%d load(s); in-flight peak %.1f MiB of the %.0f MiB budget; "
            "device-weight peak=%.1f MiB; exposed=%.1fms (budget-bound=%.1fms)",
            call_state.newly_resident_bytes / 2**20,
            len(resident_anchors),
            link_transfer_bytes / 2**20,
            self.bandwidth_bytes_per_ns,
            hoisted_load_count,
            len(tasks),
            peak_inflight_bytes / 2**20,
            load_schedule.inflight_budget_bytes / 2**20,
            peak_weight_storage_bytes / 2**20,
            schedule_result.total_exposed_ns / 1e6,
            schedule_result.inflight_budget_limited_exposed_ns / 1e6,
        )

    @staticmethod
    def _log_resident_breakdown(tasks, resident_anchors) -> None:
        if all(task.host_sharing_group_size <= 1 for task in tasks):
            return
        resident_tasks = [task for task in tasks if task.anchor in resident_anchors]
        private_resident = [task for task in resident_tasks if task.host_sharing_group_size == 1]
        shared_resident = [task for task in resident_tasks if task.host_sharing_group_size > 1]
        magi_logger.info(
            "h2d load reorder: resident breakdown: %.1f MiB rank-private (%d load(s)), " "%.1f MiB host-shared (%d load(s))",
            sum(task.transfer_bytes for task in private_resident) / 2**20,
            len(private_resident),
            sum(task.transfer_bytes for task in shared_resident) / 2**20,
            len(shared_resident),
        )

    @staticmethod
    def _log_link_sharing(schedule_result: ScheduleResult, call_state: H2dLoadCallState) -> None:
        straddling_anchors = schedule_result.window_straddling_anchors
        magi_logger.info(
            "h2d load reorder: loads placed around %d collective(s) on the load stream; "
            "collectives occupy %.1fms of compute, %.1fms left free for loads; "
            "%d load(s) run into a collective, exposing %.1fms",
            call_state.link_collective_count,
            call_state.link_collective_busy_ns / 1e6,
            call_state.placement_prefix_ns[-1] / 1e6,
            len(straddling_anchors),
            sum(schedule_result.exposed_ns_by_anchor[anchor] for anchor in straddling_anchors) / 1e6,
        )

    # -- committing --------------------------------------------------------
    @staticmethod
    def _make_selected_weights_resident(tasks, resident_anchors) -> int:
        from ..runtime.host_weights import get_global_host_weight_store

        resident_slots = [task.host_slot for task in tasks if task.anchor in resident_anchors]
        return get_global_host_weight_store().make_weights_resident(resident_slots)
