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

"""Tests for retargeting custom ops on the full graph through pass_config.custom_op_replacements."""

import tempfile

import pytest
import torch
import torch.nn as nn

from magi_compiler import magi_compile, magi_register_custom_op
from magi_compiler.config import CompileMode, get_compile_config
from magi_compiler.passes.full_graph.replace_custom_ops import ReplaceCustomOpsPass

_REPLACEMENTS = {"test_op_replace::double": "test_op_replace::triple"}


@magi_register_custom_op("test_op_replace::double", infer_output_meta_fn=["x"])
def _double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@magi_register_custom_op("test_op_replace::triple", infer_output_meta_fn=["x"])
def _triple(x: torch.Tensor) -> torch.Tensor:
    return x * 3


@pytest.mark.parametrize(
    "source, target",
    [
        (torch.ops.test_op_replace.double, torch.ops.test_op_replace.triple),
        (torch.ops.test_op_replace.double.default, torch.ops.test_op_replace.triple.default),
    ],
    ids=["packet", "overload"],
)
def test_retargets_source_op_calls(source, target):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    call = graph.call_function(source, (x,))
    untouched = graph.call_function(torch.ops.aten.relu.default, (call,))
    graph.output((untouched,))

    replace = ReplaceCustomOpsPass(_REPLACEMENTS)
    assert replace.is_applicable(graph)
    replace(graph)

    assert call.target is target
    assert untouched.target is torch.ops.aten.relu.default
    assert not replace.is_applicable(graph)


class _DoubleBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _double(x) + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_model_runs_the_target_op(monkeypatch):
    torch._dynamo.reset()
    config = get_compile_config()
    monkeypatch.setattr(config, "compile_mode", CompileMode.MAGI_COMPILE)
    monkeypatch.setattr(config, "backend", "inductor")
    monkeypatch.setattr(config, "cache_root_dir", tempfile.mkdtemp())
    monkeypatch.setattr(config.pass_config, "custom_op_replacements", _REPLACEMENTS)

    model = magi_compile(_DoubleBlock().cuda().eval(), dynamic_arg_dims={"x": 0})
    x = torch.randn(8, 16, device="cuda")
    with torch.no_grad():
        output = model(x)

    torch.testing.assert_close(output, x * 3 + 1)
