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

"""Coalesce weight all-gathers in an eager FX graph, as ``ir_coalesce`` does in Inductor's IR.

    NCCL: ag_i = all_gather(in_i)    -> packed = all_gather_coalesced([in_0, ...]);    ag_i = packed[i]
    CE:   ag_i = ce_all_gather(in_i) -> packed = ce_all_gather_coalesced([in_0, ...]); ag_i = packed[i]

Every reader of a member, its wait above all, reads the ``getitem`` that replaces it.
"""

from __future__ import annotations

import operator

import torch.fx as fx

from .. import eager_utils
from ..eager_utils import traced_tensor
from ..snode_utils import ALL_GATHER_OP, COALESCED_ALL_GATHER_OP, ce_ag_ops
from ..transfer_overlap import EagerGraph
from .coalesce_order import GatherInfo, find_coalesce_placement, insert_coalesced_block


def parse_single_gather(node: fx.Node) -> GatherInfo | None:
    """``GatherInfo`` for a single-weight NCCL or copy-engine gather, else None."""
    op = eager_utils.called_op(node)
    if op is ALL_GATHER_OP:
        transport = "nccl"
    elif op is not None and op is ce_ag_ops()[0]:
        transport = "ce"
    else:
        return None
    if len(node.args) != 3 or node.kwargs:
        return None
    shard, world_size, group_name = node.args
    shard_value = traced_tensor(shard) if isinstance(shard, fx.Node) else None
    if shard_value is None:
        return None
    return GatherInfo(
        str(group_name), int(world_size), shard_value.dtype, shard_value.numel() * shard_value.element_size(), transport
    )


def coalesce_all_gathers(order: list[fx.Node], members: list[fx.Node]) -> tuple[list[fx.Node], fx.Node, list[fx.Node]]:
    """Merge ``members`` (>= 2 single-weight gathers of one transport, group and dtype) into one.

    Returns ``(new_order, coalesced_node, output_nodes)`` as ``ir_coalesce.coalesce_all_gathers``
    does: the graph gains the packed launch and one ``getitem`` per member and loses the
    members now, and ``new_order`` is the order to commit.  Raises ``ValueError`` when the
    merge is not legal.
    """
    if len(members) < 2:
        raise ValueError("a bucket needs at least two gathers")
    fx_graph = members[0].graph
    graph = EagerGraph(fx_graph.owning_module, order)
    members = sorted(members, key=graph.original_index_by_node.__getitem__)
    gather_infos = [parse_single_gather(m) for m in members]
    if any(info is None for info in gather_infos):
        raise ValueError("every member must be a single-weight all-gather")
    if len({(info.transport, info.group_name, info.world_size, info.dtype) for info in gather_infos}) != 1:
        raise ValueError("members span more than one (transport, group, world size, dtype)")
    placement = find_coalesce_placement(graph, members)
    if placement is None:
        raise ValueError("no index follows every member's input and precedes every member's wait")

    coalesced_op = COALESCED_ALL_GATHER_OP if gather_infos[0].transport == "nccl" else ce_ag_ops()[1]
    _, world_size, group_name = members[0].args
    with fx_graph.inserting_before(members[0]):
        coalesced_node = fx_graph.call_function(coalesced_op, ([m.args[0] for m in members], world_size, group_name))
        output_nodes = [fx_graph.call_function(operator.getitem, (coalesced_node, index)) for index in range(len(members))]
    coalesced_node.meta["example_value"] = [traced_tensor(m) for m in members]
    # The weight tag, and a host-offload mark the members share.
    coalesced_node.meta["custom"] = dict(members[0].meta.get("custom") or {})
    for member, output_node in zip(members, output_nodes):
        output_node.meta["example_value"] = member.meta["example_value"]
        member.replace_all_uses_with(output_node)
        fx_graph.erase_node(member)
    new_order = insert_coalesced_block(order, members, placement, [coalesced_node, *output_nodes])
    return new_order, coalesced_node, output_nodes
