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

"""Hoist H2D loads in FX order, for the eager backend that never runs ``H2dLoadReorder``.

``insert_h2d_loads`` leaves each load right above its first reader, and a load's
copy waits for all compute issued before it, so run as traced every load
serializes with compute.  Without per-node costs, each load is launched as
early as FIFO order on the one load stream and the in-flight budget allow; its
wait stays in place.
"""

from __future__ import annotations

import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef

from magi_compiler.utils import magi_logger

from ...transfer_overlap import InflightMemoryBudget, TransferTask, inflight_peak_bytes, unhoisted_index
from ..runtime.h2d_op import H2D_LOAD


def hoist_h2d_loads_in_fx(graph: fx.GraphModule, weight_budget_bytes: int) -> None:
    """Move every load as early as its budget allows.

    ``weight_budget_bytes`` caps the loaded weights alive at once; eager keeps no
    weight resident, so all of it is in-flight room.  0 allows the unhoisted peak
    plus one largest load, as ``H2dLoadReorder`` does.
    """
    nodes = list(graph.graph.nodes)
    index_by_node = {node: index for index, node in enumerate(nodes)}
    first_op_index = next(i for i, node in enumerate(nodes) if node.op != "placeholder")
    tasks = [
        task
        for node in nodes
        if node.op == "call_function" and node.target is H2D_LOAD
        if (task := _load_task(node, index_by_node, first_op_index)) is not None
    ]
    if not tasks:
        return

    unhoisted_peak_bytes = inflight_peak_bytes(tasks, {task.anchor: unhoisted_index(task) for task in tasks})
    if weight_budget_bytes > 0:
        inflight_budget_bytes = max(weight_budget_bytes, unhoisted_peak_bytes)
    else:
        inflight_budget_bytes = unhoisted_peak_bytes + max(task.transfer_bytes for task in tasks)

    budget = InflightMemoryBudget(inflight_budget_bytes)
    launch_index_by_anchor = {}
    launch_floor = 0
    for task in tasks:
        launch_index = max(
            task.earliest_launch_index, launch_floor, budget.earliest_start_index(task.last_user_index, task.transfer_bytes)
        )
        launch_index = min(launch_index, unhoisted_index(task))
        budget.reserve_live_range(launch_index, task.last_user_index, task.transfer_bytes)
        launch_index_by_anchor[task.anchor] = launch_floor = launch_index

    def sort_key(node: fx.Node) -> tuple:
        # A load sorts just before the node at its launch index; loads sharing one keep program order.
        launch_index = launch_index_by_anchor.get(node)
        return (index_by_node[node], 0.0) if launch_index is None else (launch_index - 0.5, index_by_node[node])

    new_order = sorted(nodes, key=sort_key)
    for previous, node in zip(new_order, new_order[1:]):
        previous.append(node)
    graph.graph.lint()
    graph.recompile()

    hoisted_nodes = sum(index_by_node[task.anchor] - launch_index_by_anchor[task.anchor] for task in tasks)
    magi_logger.info(
        "h2d fx hoist: hoisted %d/%d load(s), %.1f nodes ahead on average; in-flight peak %.1f MiB of the %.1f MiB budget",
        sum(launch_index_by_anchor[task.anchor] < index_by_node[task.anchor] for task in tasks),
        len(tasks),
        hoisted_nodes / len(tasks),
        inflight_peak_bytes(tasks, launch_index_by_anchor) / 2**20,
        inflight_budget_bytes / 2**20,
    )


def _example_tensor(node: fx.Node) -> torch.Tensor | None:
    value = node.meta.get("example_value", node.meta.get("val"))
    return value if isinstance(value, torch.Tensor) else None


def _load_task(load: fx.Node, index_by_node: dict, first_op_index: int) -> TransferTask | None:
    """The load's placement problem; None leaves it in place."""
    loaded = _example_tensor(load)
    if loaded is None or not load.users:
        return None
    return TransferTask(
        anchor=load,
        moving_nodes=(load,),
        earliest_launch_index=max([first_op_index, *(index_by_node[arg] + 1 for arg in load.all_input_nodes)]),
        deadline_index=min(index_by_node[user] for user in load.users),
        required_overlap_ns=0.0,
        transfer_bytes=loaded.numel() * loaded.element_size(),
        last_user_index=_last_reader_index(load, StorageWeakRef(loaded.untyped_storage()), index_by_node),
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
