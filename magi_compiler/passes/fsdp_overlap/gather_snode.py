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

"""Weight-gather scheduler nodes: the ``SnodeGatherGraph`` view ``FsdpOverlapReorder`` runs on under Inductor."""

from __future__ import annotations

from torch._inductor.comms import _is_fake_dep
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.utils import contains_wait

from magi_compiler.profiling.runtime_estimator import snode_issues_collective

from ..snode_utils import COALESCED_ALL_GATHER_OP, is_ce_ag_coalesced_ir, is_ce_ag_ir, leaf_comm_node, weight_gathers
from ..transfer_overlap import SnodeCostView, SnodeGraph, rank_sync


class SnodeGatherGraph(SnodeGraph):
    """``SnodeGraph`` plus what ``FsdpOverlapReorder`` asks about the weight gathers in it."""

    def weight_gathers(self) -> list[BaseSchedulerNode]:
        return weight_gathers(self.order)

    def collective_skeleton(self) -> tuple[list[int], list[tuple]]:
        return rank_sync.collective_skeleton(self.order)

    def issues_collective(self, snode: BaseSchedulerNode) -> bool:
        return snode_issues_collective(snode)

    def is_wait(self, snode: BaseSchedulerNode) -> bool:
        return contains_wait(snode)

    def moving_nodes_of(self, launch: BaseSchedulerNode, cost: SnodeCostView) -> list[BaseSchedulerNode]:
        """The snodes that must move together with the launch.

        Coalesced: packed collective + its MultiOutput members (they depend on the
        packed buffer and must stay immediately after it, before any wait).
        no-bucket: just the launch (the wait stays put).
        Always plus the upstream shard prep (see ``SnodeGraph.movable_prep_nodes``).
        """
        moving_nodes = [launch]
        node = leaf_comm_node(launch)
        if node is not None and (node.op_overload is COALESCED_ALL_GATHER_OP or is_ce_ag_coalesced_ir(node)):
            moving_nodes.extend(self.unpacks_of(launch))
        if is_ce_ag_ir(node):
            produced = set(launch.get_buffer_names())
            readers = {u for name in produced for u in self.users_by_buffer.get(name, ())}
            for s in self._sort_by_graph_order(readers):
                if s in moving_nodes or contains_wait(s) or not cost.is_transparent(s):
                    continue
                if all(name in produced for name in (d.name for d in s.unmet_dependencies if not _is_fake_dep(d))):
                    moving_nodes.append(s)
        moving_nodes.extend(self.movable_prep_nodes(moving_nodes))
        return moving_nodes
