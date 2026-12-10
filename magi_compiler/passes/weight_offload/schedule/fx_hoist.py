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

"""Place H2D loads in FX order, for the eager backend that never runs ``H2dLoadReorder``.

``insert_h2d_loads`` leaves each load right above its first reader, and a load's
copy waits for all compute issued before it, so run as traced every load
serializes with compute.  The loads become ``H2dLoadTask``s as in
``H2dLoadReorder``, which then plans them; only the time axis and writing the
order back are FX's own.

At compile time there are no per-node costs, so node count stands in for compute
time: ``H2dLoadReorder`` picks the resident weights from its first budget split,
and each other load is launched as early as FIFO order on the one load stream and
the in-flight budget allow; its wait stays in place.  With collectives on the
load stream (``LinkSharing.PCIE``), a load that could only launch once the next
collective's input is ready, and is due after that collective, is launched right
behind it instead: queued ahead of it with no compute left to hide behind, the
load would hold the collective back for its whole transfer.

Given the load bandwidth, the graph that runs is timed node by node on its
second call (the first also copies deferred weights in), and ``H2dLoadReorder``
places its bus loads again on the measured time axis, with the collectives'
measured spans on the load stream cut out of it.  The nodes that run may be
copies of the ones hoisted here (graph splitting copies them), so what the
second placement needs travels in node meta.
"""

from __future__ import annotations

import dataclasses
from bisect import bisect_left

import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef

from magi_compiler.utils import magi_logger

from ...transfer_overlap import (
    InflightMemoryBudget,
    LinkCollective,
    busy_spans_ns,
    free_time_axis,
    inflight_peak_bytes,
    order_by_launch_index,
    unhoisted_index,
)
from ..runtime.h2d_op import H2D_LOAD, get_h2d_stream
from ..runtime.host_weights import get_global_host_weight_store
from .collective_routing import fx_link_collective_op
from .h2d_reorder import H2dLoadReorder, H2dLoadTask

_WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default
# On each bus load: the ``_MeasuredPlacement`` it is placed again with.
_MEASURED_PLACEMENT_META_KEY = "magi_fx_hoist_measured_placement"
# On each collective sharing the load stream.
_LOAD_STREAM_COLLECTIVE_META_KEY = "magi_fx_hoist_load_stream_collective"
_TIMED_CALL_NUMBER = 2
"""The call that is timed: the first also copies deferred weights in."""


@dataclasses.dataclass(frozen=True)
class _MeasuredPlacement:
    bandwidth_bytes_per_ns: float
    inflight_budget_bytes: int


@dataclasses.dataclass(frozen=True)
class _MeasuredCosts:
    compute_ns_by_node: dict  # each op's time on the compute stream
    link_ns_by_collective: dict  # each load-stream collective's time on the load stream


def hoist_h2d_loads_in_fx(
    graph: fx.GraphModule,
    weight_budget_bytes: int,
    share_link_with_collectives: bool = False,
    bandwidth_bytes_per_ns: float = 0.0,
) -> None:
    """Make some weights resident and move every other load as early as its budget allows.

    ``weight_budget_bytes`` caps the device weights alive at once, resident or in
    flight.  0 keeps none resident and allows the unhoisted peak plus one largest
    load in flight, as ``H2dLoadReorder`` does.  A positive
    ``bandwidth_bytes_per_ns`` has ``time_and_place_h2d_loads_again`` place the
    bus loads again on measured costs.
    """
    nodes = list(graph.graph.nodes)
    index_by_node = {node: index for index, node in enumerate(nodes)}
    tasks = _load_tasks(nodes, index_by_node)
    if not tasks:
        return

    resident_anchors, inflight_budget_bytes = _plan_residency(tasks, weight_budget_bytes, len(nodes))
    resident_bytes = get_global_host_weight_store().make_weights_resident(
        [task.host_slot for task in tasks if task.anchor in resident_anchors]
    )
    bus_tasks = [task for task in tasks if task.anchor not in resident_anchors]
    link_collectives = (
        [node for node in nodes if fx_link_collective_op(node) is not None] if share_link_with_collectives else []
    )
    launch_index_by_anchor, behind_collective_count = _place_by_node_count(
        bus_tasks, inflight_budget_bytes, index_by_node, link_collectives
    )
    _reorder(graph, nodes, index_by_node, launch_index_by_anchor)

    hoisted_nodes = sum(index_by_node[task.anchor] - launch_index_by_anchor[task.anchor] for task in bus_tasks)
    magi_logger.info(
        "h2d fx hoist: %d/%d load(s) resident, promoted %.1f MiB; hoisted %d/%d bus load(s), %.1f nodes ahead on average, "
        "%d behind a collective on the load stream; in-flight peak %.1f MiB of the %.1f MiB budget",
        len(resident_anchors),
        len(tasks),
        resident_bytes / 2**20,
        sum(launch_index_by_anchor[task.anchor] < index_by_node[task.anchor] for task in bus_tasks),
        len(bus_tasks),
        hoisted_nodes / max(len(bus_tasks), 1),
        behind_collective_count,
        inflight_peak_bytes(bus_tasks, launch_index_by_anchor) / 2**20,
        inflight_budget_bytes / 2**20,
    )

    if bandwidth_bytes_per_ns > 0:
        placement = _MeasuredPlacement(bandwidth_bytes_per_ns, inflight_budget_bytes)
        _mark_for_measured_placement(bus_tasks, link_collectives, placement)


def time_and_place_h2d_loads_again(graph: fx.GraphModule) -> fx.GraphModule:
    """Have ``graph`` place its bus loads again on the costs its second call measures; returns ``graph``."""
    placement = _measured_placement_of(graph)
    if placement is None:
        return graph
    calls = 0

    def forward(*args):
        nonlocal calls
        calls += 1
        if calls < _TIMED_CALL_NUMBER or torch.cuda.is_current_stream_capturing():
            return type(graph).forward(graph, *args)
        del graph.forward
        timed_run = _TimedRun(graph)
        outputs = timed_run.run(*args)
        _place_by_measured_time(graph, placement, timed_run.measured_costs())
        return outputs

    graph.forward = forward
    return graph


def _plan_residency(tasks: list[H2dLoadTask], weight_budget_bytes: int, node_count: int) -> tuple[frozenset, int]:
    """The resident loads and the in-flight budget, as ``H2dLoadReorder`` picks them from its first budget split.

    One node takes one ns, and the bus moves all load bytes by the last deadline.
    """
    bus_bytes_per_node = sum(task.transfer_bytes for task in tasks) / max(task.deadline_index for task in tasks)
    reorder = H2dLoadReorder(bandwidth_bytes_per_ns=bus_bytes_per_node, weight_budget_bytes=weight_budget_bytes)
    resident_budget_bytes, inflight_budget_bytes = next(reorder.iter_budget_splits(tasks))
    return reorder.choose_resident_anchors(tasks, range(node_count), resident_budget_bytes), inflight_budget_bytes


def _place_by_node_count(
    bus_tasks: list[H2dLoadTask], inflight_budget_bytes: int, index_by_node: dict, link_collectives: list[fx.Node]
) -> tuple[dict, int]:
    """Each load as early as FIFO order and the in-flight budget allow, or behind the next collective; and how many
    went behind one."""
    link_collective_indices = [index_by_node[node] for node in link_collectives]
    input_ready_indices = [max(index_by_node[arg] for arg in node.all_input_nodes) for node in link_collectives]
    budget = InflightMemoryBudget(inflight_budget_bytes)
    launch_index_by_anchor = {}
    launch_floor = 0
    behind_collective_count = 0
    for task in bus_tasks:
        earliest_index = max(
            task.earliest_launch_index, launch_floor, budget.earliest_start_index(task.last_user_index, task.transfer_bytes)
        )
        launch_index = _behind_next_collective(
            earliest_index, task.deadline_index, link_collective_indices, input_ready_indices
        )
        behind_collective_count += launch_index != earliest_index
        launch_index = min(launch_index, unhoisted_index(task))
        budget.reserve_live_range(launch_index, task.last_user_index, task.transfer_bytes)
        launch_index_by_anchor[task.anchor] = launch_floor = launch_index
    return launch_index_by_anchor, behind_collective_count


def _behind_next_collective(
    launch_index: int, deadline_index: int, link_collective_indices: list[int], input_ready_indices: list[int]
) -> int:
    """Just behind the first collective at or after ``launch_index``, if its input is ready by then and the load is
    due after it."""
    position = bisect_left(link_collective_indices, launch_index)
    if position == len(link_collective_indices):
        return launch_index
    if input_ready_indices[position] < launch_index and link_collective_indices[position] < deadline_index:
        return link_collective_indices[position] + 1
    return launch_index


def _mark_for_measured_placement(
    bus_tasks: list[H2dLoadTask], link_collectives: list[fx.Node], placement: _MeasuredPlacement
) -> None:
    for task in bus_tasks:
        task.anchor.meta[_MEASURED_PLACEMENT_META_KEY] = placement
    for node in link_collectives:
        node.meta[_LOAD_STREAM_COLLECTIVE_META_KEY] = True


def _measured_placement_of(graph: fx.GraphModule) -> _MeasuredPlacement | None:
    for node in graph.graph.nodes:
        if _MEASURED_PLACEMENT_META_KEY in node.meta:
            return node.meta[_MEASURED_PLACEMENT_META_KEY]
    return None


def _place_by_measured_time(graph: fx.GraphModule, placement: _MeasuredPlacement, costs: _MeasuredCosts) -> None:
    """``H2dLoadReorder``'s placement of the marked bus loads, on the measured time axis."""
    nodes = list(graph.graph.nodes)
    index_by_node = {node: index for index, node in enumerate(nodes)}
    reorder = H2dLoadReorder(placement.bandwidth_bytes_per_ns, max_inflight_bytes=placement.inflight_budget_bytes)
    bus_tasks = [
        dataclasses.replace(task, required_overlap_ns=reorder.required_overlap_ns(task.transfer_bytes))
        for task in _load_tasks(nodes, index_by_node)
        if _MEASURED_PLACEMENT_META_KEY in task.anchor.meta
    ]
    compute_prefix_ns = _measured_compute_prefix_ns(nodes, costs)
    busy_spans = busy_spans_ns(_load_stream_collectives(nodes, index_by_node, costs), compute_prefix_ns)
    placement_prefix_ns, blocked_windows_ns = free_time_axis(compute_prefix_ns, busy_spans)
    load_schedule = reorder.plan_load_schedule(bus_tasks, placement_prefix_ns, index_by_node, blocked_windows_ns)
    _reorder(graph, nodes, index_by_node, load_schedule.schedule_result.launch_index_by_anchor)
    magi_logger.info(
        "h2d fx hoist: placed %d bus load(s) again on a measured %.1f ms of compute and %.1f ms of collectives on the "
        "load stream; %.1f ms unhidden",
        len(bus_tasks),
        compute_prefix_ns[-1] / 1e6,
        sum(end_ns - start_ns for start_ns, end_ns in busy_spans) / 1e6,
        load_schedule.schedule_result.total_unhidden_ns / 1e6,
    )


def _measured_compute_prefix_ns(nodes: list[fx.Node], costs: _MeasuredCosts) -> list[float]:
    """Element ``i``: measured compute before node ``i``.  Waits, loads and load-stream collectives hide nothing."""
    compute_prefix_ns = [0.0]
    for node in nodes:
        hides_transfers = node.target not in (_WAIT_TENSOR, H2D_LOAD) and node not in costs.link_ns_by_collective
        compute_ns = costs.compute_ns_by_node.get(node, 0.0) if hides_transfers else 0.0
        compute_prefix_ns.append(compute_prefix_ns[-1] + compute_ns)
    return compute_prefix_ns


def _load_stream_collectives(nodes: list[fx.Node], index_by_node: dict, costs: _MeasuredCosts) -> list[LinkCollective]:
    collectives = []
    for node in nodes:
        if node not in costs.link_ns_by_collective:
            continue
        wait_indices = [index_by_node[user] for user in node.users if user.target is _WAIT_TENSOR]
        first_wait_index = min(wait_indices) if wait_indices else None
        collectives.append(LinkCollective(index_by_node[node], costs.link_ns_by_collective[node], first_wait_index))
    return collectives


def _reorder(graph: fx.GraphModule, nodes: list[fx.Node], index_by_node: dict, launch_index_by_anchor: dict) -> None:
    new_order = order_by_launch_index(nodes, index_by_node, launch_index_by_anchor)
    for previous, node in zip(new_order, new_order[1:]):
        previous.append(node)
    graph.graph.lint()
    graph.recompile()


class _TimedRun(fx.Interpreter):
    """Runs a graph node by node, recording an event on the compute stream after every op and around every
    collective on the load stream."""

    def __init__(self, graph: fx.GraphModule) -> None:
        super().__init__(graph)
        self._start_event = _timing_event()
        self._done_event_by_node: dict[fx.Node, torch.cuda.Event] = {}
        self._link_events_by_collective: dict[fx.Node, tuple[torch.cuda.Event, torch.cuda.Event]] = {}

    def run(self, *args):
        self._start_event.record()
        return super().run(*args)

    def run_node(self, node: fx.Node):
        if node.meta.get(_LOAD_STREAM_COLLECTIVE_META_KEY):
            result = self._run_on_load_stream(node)
        else:
            result = super().run_node(node)
        if node.op not in ("call_function", "call_method", "call_module"):
            return result
        done_event = _timing_event()
        done_event.record()
        self._done_event_by_node[node] = done_event
        # The interpreter frees a value after its last user only; generated code frees an unused one at once.
        return result if node.users else None

    def _run_on_load_stream(self, node: fx.Node):
        load_stream = get_h2d_stream()
        # The collective starts once compute has produced its input and the loads queued ahead of it are done.
        load_stream.wait_stream(torch.cuda.current_stream())
        start_event, end_event = _timing_event(), _timing_event()
        start_event.record(load_stream)
        result = super().run_node(node)
        end_event.record(load_stream)
        self._link_events_by_collective[node] = (start_event, end_event)
        return result

    def measured_costs(self) -> _MeasuredCosts:
        torch.cuda.synchronize()
        compute_ns_by_node = {}
        previous_event = self._start_event
        for node, done_event in self._done_event_by_node.items():
            compute_ns_by_node[node] = previous_event.elapsed_time(done_event) * 1e6
            previous_event = done_event
        link_ns_by_collective = {
            node: start_event.elapsed_time(end_event) * 1e6
            for node, (start_event, end_event) in self._link_events_by_collective.items()
        }
        return _MeasuredCosts(compute_ns_by_node, link_ns_by_collective)


def _timing_event() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


def _load_tasks(nodes: list[fx.Node], index_by_node: dict) -> list[H2dLoadTask]:
    first_op_index = next(i for i, node in enumerate(nodes) if node.op != "placeholder")
    loads = [node for node in nodes if node.op == "call_function" and node.target is H2D_LOAD]
    tasks = [_load_task(load, index_by_node, first_op_index) for load in loads]
    return [task for task in tasks if task is not None]


def _load_task(load: fx.Node, index_by_node: dict, first_op_index: int) -> H2dLoadTask | None:
    """The load's placement problem; None leaves it in place."""
    loaded = _example_tensor(load)
    if loaded is None or not load.users:
        return None
    host_slot = load.args[1]
    return H2dLoadTask(
        anchor=load,
        moving_nodes=(load,),
        earliest_launch_index=max([first_op_index, *(index_by_node[arg] + 1 for arg in load.all_input_nodes)]),
        deadline_index=min(index_by_node[user] for user in load.users),
        required_overlap_ns=0.0,
        transfer_bytes=loaded.numel() * loaded.element_size(),
        last_user_index=_last_reader_index(load, StorageWeakRef(loaded.untyped_storage()), index_by_node),
        host_slot=host_slot,
        host_sharing_group_size=get_global_host_weight_store().host_sharing_group_size(host_slot),
    )


def _last_reader_index(load: fx.Node, storage: StorageWeakRef, index_by_node: dict) -> int:
    """The last node reading the loaded weight: through its wait and every view sharing its storage."""
    last_index = index_by_node[load]
    pending, visited = [load], {load}
    while pending:
        for user in pending.pop().users:
            if user in visited:
                continue
            visited.add(user)
            last_index = max(last_index, index_by_node[user])
            user_tensor = _example_tensor(user)
            if user_tensor is not None and StorageWeakRef(user_tensor.untyped_storage()) == storage:
                pending.append(user)
    return last_index


def _example_tensor(node: fx.Node) -> torch.Tensor | None:
    value = node.meta.get("example_value", node.meta.get("val"))
    return value if isinstance(value, torch.Tensor) else None
