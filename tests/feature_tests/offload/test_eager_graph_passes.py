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

"""Verify the eager backend runs its graph passes on real tensors, outside the fake mode it compiles pieces under."""

import torch
import torch.fx as fx
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from magi_compiler.magi_backend.piecewise_compiler import EAGER_GRAPH_PASSES_KEY, EagerAdaptor


def test_graph_passes_run_outside_the_fake_mode():
    made = []
    graph_module = fx.symbolic_trace(torch.nn.Identity())
    with FakeTensorMode():
        EagerAdaptor().compile(graph_module, [], {EAGER_GRAPH_PASSES_KEY: [lambda graph: made.append(torch.ones(1))]})
    assert made and not isinstance(made[0], FakeTensor)


def test_a_cached_piece_checking_an_unbacked_size_loads(tmp_path):
    """FX's own unpickling traces a piece's code again, and a size check fails on the proxies of that trace."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.call_function(torch._check_is_size, (graph.call_method("item", (x,)),))
    graph.output(x)
    piece = fx.GraphModule(torch.nn.Module(), graph)

    adaptor = EagerAdaptor()
    adaptor.initialize_cache(tmp_path)
    _, handle = adaptor.compile(piece, [], {}, key="piece")
    loaded = adaptor.load(piece, [], None, handle)

    x = torch.tensor(3)
    assert loaded is not piece and loaded(x) is x
