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

"""Price an eager FX piece once before ``H2dLoadReorder``, as ``snode_cost`` prices Inductor's snodes.

``FxCostProfile`` fills a shared ``FxCostTable`` keyed by FX nodes.  Waits and
loads take no time here; ``H2dLoadReorder`` prices loads from bytes and bandwidth.
"""

from __future__ import annotations

from typing import Mapping

import torch.fx as fx

from magi_compiler.profiling import FxProfilingRuntimeEstimator

from .transfer_overlap import rank_sync
from .weight_offload.runtime.h2d_op import H2D_LOAD


class FxCostTable:
    """Callable FX-node-to-nanoseconds table; a node without an entry costs 0."""

    def __init__(self) -> None:
        self._runtime_ns_by_node: dict[fx.Node, float] = {}

    def reset(self) -> None:
        self._runtime_ns_by_node = {}

    def record_runtime_ns(self, runtime_ns_by_node: Mapping[fx.Node, float]) -> None:
        self._runtime_ns_by_node.update(runtime_ns_by_node)

    def __call__(self, node: fx.Node) -> float:
        return self._runtime_ns_by_node.get(node, 0.0)


class FxCostProfile:
    """Pass that measures an FX piece and never reorders.  Install it first."""

    def __init__(self, table: FxCostTable, estimator: FxProfilingRuntimeEstimator) -> None:
        self.table = table
        self.estimator = estimator

    def __call__(self, graph: fx.GraphModule) -> fx.GraphModule:
        self.table.reset()
        if self._needs_cost_profile(graph):
            self.table.record_runtime_ns(self.estimator.runtime_ns_by_node(list(graph.graph.nodes)))
        return graph

    def _needs_cost_profile(self, graph: fx.GraphModule) -> bool:
        """Whether the load reorder will read the table for this piece.

        When the estimator syncs, the answer is reduced across ranks, as in
        ``SnodeCostProfile``: a rank without loads here still joins the
        lockstep measurement if any peer has them.
        """
        needs_local_profile = any(node.op == "call_function" and node.target is H2D_LOAD for node in graph.graph.nodes)
        if self.estimator.sync_across_ranks:
            return rank_sync.any_rank_has_flag(needs_local_profile)
        return needs_local_profile
