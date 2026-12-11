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

"""Where a bucket of weight gathers goes once merged, on either backend's graph.

``ir_coalesce`` merges Inductor's scheduler nodes and ``fx_coalesce`` an eager FX
graph's nodes; both place the merged launch and the shard prep it hoists here,
reading the graph through ``SnodeGraph`` or ``EagerGraph``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..transfer_overlap import EagerGraph, SnodeGraph


@dataclass(frozen=True)
class GatherInfo:
    """What bucketing needs to know about one single-output weight gather."""

    group_name: str
    world_size: int
    dtype: torch.dtype
    shard_bytes: int  # bytes this rank contributes
    transport: str = "nccl"  # "nccl" | "ce": which op merges it


def collect_merge_nodes(graph: SnodeGraph | EagerGraph, members: list) -> tuple[list, set]:
    """``(prep_nodes, merge_nodes)``: the members' shard prep, and every node that moves with their packed launch."""
    prep_nodes = graph.movable_prep_nodes(members)
    merge_nodes = set(members) | set(prep_nodes) | {u for m in members for u in graph.unpacks_of(m)}
    return prep_nodes, merge_nodes


@dataclass
class CoalescePlacement:
    """Where a bucket's launch goes, and which shard prep has to move up to it."""

    launch_index: int  # index in the ORIGINAL order the launch is inserted in front of
    hoisted_prep_nodes: list  # prep nodes at or after ``launch_index``, program order


def find_coalesce_placement(graph: SnodeGraph | EagerGraph, members: list) -> CoalescePlacement | None:
    """Where the packed launch of ``members`` can go, or None if nowhere.

    The launch has to follow every member's input and precede every member's
    wait.  In the order the backend hands over, each gather sits just above its
    own consumer, so a later member's shard prep (cast, pad, host load) usually
    runs after the first member's wait.  That prep reads nothing but graph
    inputs, so it is hoisted with the launch -- the same travellers the reorder
    pass moves with a gather.  Prep that already runs above the launch stays
    put: moving a producer down could put it under one of its other readers.
    """
    prep_nodes, merge_nodes = collect_merge_nodes(graph, members)
    original_index_by_node = graph.original_index_by_node
    launch_index = min(original_index_by_node[m] for m in members)
    launch_index = max(launch_index, graph.earliest_legal_index(merge_nodes))
    waits = [w for m in members for w in graph.waits_of(m)]
    if len(waits) < len(members) or launch_index > min(original_index_by_node[w] for w in waits):
        return None
    hoisted_prep_nodes = [p for p in prep_nodes if original_index_by_node[p] >= launch_index]
    return CoalescePlacement(launch_index=launch_index, hoisted_prep_nodes=hoisted_prep_nodes)


def insert_coalesced_block(order: list, removed, placement: CoalescePlacement, block) -> list:
    """``order`` without ``removed``, with the hoisted prep and then ``block`` at the placement."""
    removed, hoisted = set(removed), set(placement.hoisted_prep_nodes)
    original_index_by_node = {s: i for i, s in enumerate(order)}
    remaining_nodes = [s for s in order if s not in removed and s not in hoisted]
    insert_position = sum(1 for s in remaining_nodes if original_index_by_node[s] < placement.launch_index)
    return remaining_nodes[:insert_position] + placement.hoisted_prep_nodes + list(block) + remaining_nodes[insert_position:]


def simulate_coalesced_order(graph: SnodeGraph | EagerGraph, members: list) -> list | None:
    """The order a merge of ``members`` would leave in ``graph.order``, with the members
    standing in for the packed launch and its unpacks; None if the merge is not legal.

    Dependency-wise the stand-in is exact -- the launch reads what the members
    read, the unpacks produce what they produced -- so a planner can check a
    whole sequence of merges before touching the graph.
    """
    members = sorted(members, key=graph.original_index_by_node.__getitem__)
    placement = find_coalesce_placement(graph, members)
    if placement is None:
        return None
    unpacks = [u for m in members for u in graph.unpacks_of(m)]
    return insert_coalesced_block(graph.order, [*members, *unpacks], placement, [*members, *unpacks])
