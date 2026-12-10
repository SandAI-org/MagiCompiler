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

"""Weight gathers in an eager FX piece: the ``EagerGatherGraph`` view ``FsdpOverlapReorder`` runs on, as ``gather_snode`` under Inductor."""

from __future__ import annotations

import torch.fx as fx

from ..eager_utils import WAIT_TENSOR, eager_weight_gathers, issues_eager_collective, traced_tensor
from ..transfer_overlap import EagerCostView, EagerGraph


class EagerGatherGraph(EagerGraph):
    """``EagerGraph`` plus what ``FsdpOverlapReorder`` asks about the weight gathers in it."""

    def weight_gathers(self) -> list[fx.Node]:
        return eager_weight_gathers(self.order)

    def collective_skeleton(self) -> tuple[list[int], list[tuple]]:
        """``rank_sync.collective_skeleton`` for FX: index and signature of every node that talks to peer GPUs."""
        collective_indices = [index for index, node in enumerate(self.order) if issues_eager_collective(node)]
        weight_gather_nodes = set(self.weight_gathers())
        collective_signatures = [
            _collective_signature(self.order[index], self.order[index] in weight_gather_nodes) for index in collective_indices
        ]
        return collective_indices, collective_signatures

    def issues_collective(self, node: fx.Node) -> bool:
        return issues_eager_collective(node)

    def is_wait(self, node: fx.Node) -> bool:
        return node.target is WAIT_TENSOR

    def moving_nodes_of(self, launch: fx.Node, cost: EagerCostView) -> list[fx.Node]:
        """The launch, a coalesced one's ``getitem`` unpacks, and the upstream shard prep.

        An eager gather hands its result straight to its wait, so no reader moves with it.
        """
        moving_nodes = [launch, *self.unpacks_of(launch)]
        moving_nodes.extend(self.movable_prep_nodes(moving_nodes))
        return moving_nodes


def _collective_signature(node: fx.Node, is_weight: bool) -> tuple:
    """``rank_sync``'s rank-comparable signature for FX: weight tag, op, shape (a symbolic dim is '?'), dtype."""
    value = traced_tensor(node)
    if value is None:  # a coalesced gather's result is a list
        return (is_weight, str(node.target), (), None)
    dims = tuple(d if isinstance(d, int) else "?" for d in value.shape)
    return (is_weight, str(node.target), dims, str(value.dtype))
