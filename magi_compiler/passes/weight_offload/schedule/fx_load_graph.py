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

"""The eager backend's FX graph, asked what ``H2dLoadReorder`` asks of Inductor's scheduler nodes.

``insert_h2d_loads`` leaves each load right above its first reader, and a load's
copy waits for all compute issued before it, so run as traced every load
serializes with compute.  Inductor places the loads in its scheduler; the eager
backend runs the FX graph as traced, so ``FxH2dLoadReorder`` runs ``H2dLoadReorder``
on each FX piece instead: ``FxLoadGraph`` answers what ``SnodeLoadGraph`` answers,
and ``FxCostView`` prices the nodes from ``FxProfilingRuntimeEstimator`` as
``CostView`` prices snodes from ``SnodeCostTable``.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.fx as fx
from torch.multiprocessing.reductions import StorageWeakRef

from magi_compiler.profiling.fx_runtime_estimator import FxProfilingRuntimeEstimator, issues_fx_collective

from ...transfer_overlap import rebuild_node_order
from ..runtime.h2d_op import H2D_LOAD
from .collective_routing import fx_link_collective_op
from .h2d_reorder import H2dLoadReorder

_WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default


class FxLoadGraph:
    """``H2dLoadGraph`` over an FX graph; committing an order relinks its nodes and recompiles it."""

    def __init__(self, graph_module: fx.GraphModule) -> None:
        self.graph_module = graph_module
        self.order = list(graph_module.graph.nodes)
        self.original_index_by_node = {node: index for index, node in enumerate(self.order)}
        self._first_op_index = next(
            (index for index, node in enumerate(self.order) if node.op != "placeholder"), len(self.order)
        )

    # -- TransferGraph ------------------------------------------------------
    def waits_of(self, node: fx.Node) -> list[fx.Node]:
        waits = [user for user in node.users if user.target is _WAIT_TENSOR]
        return sorted(waits, key=self.original_index_by_node.__getitem__)

    def is_link_collective(self, node: fx.Node) -> bool:
        return fx_link_collective_op(node) is not None

    def earliest_legal_index(self, moving_nodes: list[fx.Node]) -> int:
        members = set(moving_nodes)
        after_producers = [
            self.original_index_by_node[producer] + 1
            for node in moving_nodes
            for producer in node.all_input_nodes
            if producer not in members
        ]
        return max([self._first_op_index, *after_producers])

    def last_user_index(self, moving_nodes: list[fx.Node], waits: list[fx.Node]) -> int:
        """The last node reading the loaded weight: through its wait and every view sharing its storage."""
        load = moving_nodes[0]
        storage = StorageWeakRef(_traced_tensor(load).untyped_storage())
        last_index = self.original_index_by_node[load]
        pending, visited = [load], {load}
        while pending:
            for user in pending.pop().users:
                if user in visited:
                    continue
                visited.add(user)
                last_index = max(last_index, self.original_index_by_node[user])
                user_tensor = _traced_tensor(user)
                if user_tensor is not None and StorageWeakRef(user_tensor.untyped_storage()) == storage:
                    pending.append(user)
        return last_index

    def rebuild_node_order(self, tasks, launch_index_by_anchor: Mapping) -> list[fx.Node]:
        return rebuild_node_order(self.order, self.original_index_by_node, tasks, launch_index_by_anchor)

    def is_topological_order(self, new_order: list[fx.Node]) -> bool:
        index_by_node = {node: index for index, node in enumerate(new_order)}
        return all(index_by_node[arg] < index_by_node[node] for node in new_order for arg in node.all_input_nodes)

    def commit_order(self, new_order: list[fx.Node]) -> None:
        for previous, node in zip(new_order, new_order[1:]):
            previous.append(node)
        self.order[:] = new_order
        self.graph_module.graph.lint()
        self.graph_module.recompile()

    # -- H2D loads ------------------------------------------------------------
    def h2d_loads(self) -> list[fx.Node]:
        return [
            node
            for node in self.order
            if node.op == "call_function" and node.target is H2D_LOAD and _traced_tensor(node) is not None
        ]

    def moving_nodes_of(self, load: fx.Node) -> list[fx.Node]:
        return [load]

    def transfer_bytes_of(self, moving_nodes: list[fx.Node]) -> int:
        loaded = _traced_tensor(moving_nodes[0])
        return loaded.numel() * loaded.element_size()

    def host_slot_of(self, load: fx.Node) -> int:
        return load.args[1]


class FxCostView:
    """``CostView`` over FX nodes: ns per node from a compile-time profile; only compute hides a transfer."""

    def __init__(self, runtime_ns_by_node: Mapping[fx.Node, float]) -> None:
        self.runtime_ns_by_node = runtime_ns_by_node

    def __call__(self, node: fx.Node) -> float:
        return max(0.0, self.runtime_ns_by_node.get(node, 0.0))

    def compute_prefix_ns(self, order: list[fx.Node]) -> list[float]:
        """Element ``i``: ns of compute that runs before node ``i``; waits, loads and collectives hide nothing."""
        compute_prefix_ns = [0.0]
        for node in order:
            is_compute = node.target not in (_WAIT_TENSOR, H2D_LOAD) and not issues_fx_collective(node)
            compute_prefix_ns.append(compute_prefix_ns[-1] + (self(node) if is_compute else 0.0))
        return compute_prefix_ns


class FxH2dLoadReorder:
    """``SnodeCostProfile`` then ``H2dLoadReorder`` on an FX piece, as Inductor runs them on the piece's snodes.

    One instance serves every piece of a graph, so an op the pieces share is profiled once.
    """

    def __init__(self, reorder: H2dLoadReorder, *, sync_across_ranks: bool) -> None:
        self._reorder = reorder
        self._sync_across_ranks = sync_across_ranks
        self._estimator = FxProfilingRuntimeEstimator(
            sync_across_ranks=sync_across_ranks, link_bandwidth_bytes_per_ns=reorder.bandwidth_bytes_per_ns
        )

    def __call__(self, graph: fx.GraphModule) -> None:
        load_graph = FxLoadGraph(graph)
        has_loads = bool(load_graph.h2d_loads())
        # In lockstep a rank profiles every piece, loads or not: the other ranks wait for it at each collective.
        if not (has_loads or self._sync_across_ranks):
            return
        runtime_ns_by_node = self._estimator.runtime_ns_by_node(load_graph.order)
        if has_loads:
            self._reorder.run(load_graph, FxCostView(runtime_ns_by_node))


def _traced_tensor(node: fx.Node) -> torch.Tensor | None:
    value = node.meta.get("example_value", node.meta.get("val"))
    return value if isinstance(value, torch.Tensor) else None
