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

"""Price an eager FX piece once before the overlap reorder passes, as ``snode_cost`` prices Inductor's snodes.

``EagerCostProfile`` fills a shared ``EagerCostTable`` keyed by FX nodes.  Waits and
loads take no time here; ``H2dLoadReorder`` prices loads from bytes and bandwidth.
"""

from __future__ import annotations

from typing import Mapping

import torch.fx as fx

from magi_compiler.profiling import EagerProfilingRuntimeEstimator
from magi_compiler.utils import magi_logger

from .eager_utils import eager_weight_gathers, is_eager_h2d_load
from .transfer_overlap import rank_sync


class EagerCostTable:
    """Callable FX-node-to-nanoseconds table; a node without an entry costs 0."""

    def __init__(self) -> None:
        self._runtime_ns_by_node: dict[fx.Node, float] = {}
        # False: pricing failed on this rank.  The FSDP reorder reduces it across
        # ranks before trusting any placement built on these numbers.
        self.is_profiling_valid = True

    def reset(self) -> None:
        self._runtime_ns_by_node = {}
        self.is_profiling_valid = True

    def record_runtime_ns(self, runtime_ns_by_node: Mapping[fx.Node, float]) -> None:
        self._runtime_ns_by_node.update(runtime_ns_by_node)

    def __call__(self, node: fx.Node) -> float:
        return self._runtime_ns_by_node.get(node, 0.0)


class EagerCostProfile:
    """Pass that measures an FX piece and never reorders.  Install it first."""

    def __init__(self, table: EagerCostTable, estimator: EagerProfilingRuntimeEstimator) -> None:
        self.table = table
        self.estimator = estimator

    def __call__(self, graph: fx.GraphModule) -> fx.GraphModule:
        self.table.reset()
        nodes = list(graph.graph.nodes)
        if not self._needs_cost_profile(nodes):
            return graph
        try:
            self.table.record_runtime_ns(self.estimator.runtime_ns_by_node(nodes))
        except Exception as exc:  # noqa: BLE001
            # Unpriced nodes cost 0; the FSDP reorder aborts on every rank rather than trust that.
            self.table.is_profiling_valid = False
            magi_logger.warning("eager cost profile: pricing failed: %r", exc, rank="all")
        return graph

    def _needs_cost_profile(self, nodes: list[fx.Node]) -> bool:
        """Whether a reorder pass will read the table for this piece: it has a weight gather or a load.

        When the estimator syncs, the answer is reduced across ranks, as in
        ``SnodeCostProfile``: a rank with neither still joins the lockstep
        measurement if any peer has one.
        """
        needs_local_profile = bool(eager_weight_gathers(nodes)) or any(is_eager_h2d_load(node) for node in nodes)
        if self.estimator.sync_across_ranks:
            return rank_sync.any_rank_has_flag(needs_local_profile)
        return needs_local_profile
