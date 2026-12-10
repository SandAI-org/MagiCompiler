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

"""Verify the eager backend routes the FX graph's collectives onto the link stream."""

import torch
import torch.fx as fx

from magi_compiler.passes import eager_utils
from magi_compiler.passes.transfer_overlap import LinkSharing, link_busy_spans_ns
from magi_compiler.passes.transfer_overlap.graph import EagerGraph
from magi_compiler.passes.weight_offload import RouteCollectivesToLinkStream

_FUNCOL = torch.ops._c10d_functional


def _all_to_all_graph() -> fx.GraphModule:
    """Two all-to-alls, as Dynamo traces them (the overload packet) and as AOT does (``.default``), each waited on."""
    graph = fx.Graph()
    hidden = graph.placeholder("x")
    for target in (_FUNCOL.all_to_all_single, _FUNCOL.all_to_all_single.default):
        hidden = graph.call_function(_FUNCOL.wait_tensor, (graph.call_function(target, (hidden, [1, 1], [1, 1], "ep")),))
    graph.output(hidden)
    return fx.GraphModule(torch.nn.Module(), graph)


def test_all_to_alls_queue_on_the_pcie_link_stream_and_waits_stay():
    graph_module = _all_to_all_graph()
    RouteCollectivesToLinkStream(LinkSharing.PCIE)(graph_module)
    targets = [node.target for node in graph_module.graph.nodes if node.op == "call_function"]
    link_all_to_all = torch.ops.magi.link_all_to_all_single.pcie
    assert targets == [link_all_to_all, _FUNCOL.wait_tensor, link_all_to_all, _FUNCOL.wait_tensor]
    assert "torch.ops.magi.link_all_to_all_single.pcie" in graph_module.code


def test_an_all_to_all_holds_the_link_only_until_its_wait_however_it_was_traced():
    """Dynamo records the wait as the overload packet and AOT as ``.default``; either way the span ends there."""
    graph_module = _all_to_all_graph()
    graph = EagerGraph(graph_module)
    all_to_alls = [node for node in graph.order if graph.is_link_collective(node)]
    waits = [node for node in graph.order if node.target is _FUNCOL.wait_tensor]

    assert [graph.waits_of(node) for node in all_to_alls] == [[wait] for wait in waits]
    assert not any(eager_utils.is_compute(wait) for wait in waits)
    no_compute_ns = [0.0] * len(graph.order)
    assert link_busy_spans_ns(graph, lambda node: 1e6, no_compute_ns) == [(0.0, 0.0), (0.0, 0.0)]
