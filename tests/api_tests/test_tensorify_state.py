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

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch._dynamo.output_graph import OutputGraph
from torch._dynamo.symbolic_convert import TensorifyState

from magi_compiler._api import _compilation_context
from magi_compiler.config import magi_cache_dump_path
from magi_compiler.magi_backend.float_specializations import FloatSpecializations, remove_frozen_float_inputs


def test_remove_frozen_float_inputs_drops_only_the_floats_the_trace_fixed():
    """LayerNorm's eps reaches a C++ argument, which fixes it while Dynamo traces; ``scale`` only scales a tensor,
    which tensorify_python_scalars keeps dynamic, so it stays an input."""

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(8)
            self.scale = 0.5

        def forward(self, x):
            return self.norm(x) * self.scale

    inputs = []

    def backend(gm, example_inputs):
        inputs.extend(node.name for node in gm.graph.find_nodes(op="placeholder"))
        return gm

    torch._dynamo.reset()
    with (
        patch.object(torch._dynamo.config, "assume_static_by_default", False),
        patch.object(OutputGraph, "remove_tensorify_specialized_graphargs", remove_frozen_float_inputs),
    ):
        try:
            torch.compile(Model(), backend=backend, fullgraph=True)(torch.randn(4, 8))
        finally:
            TensorifyState.clear()
    assert "l_self_scale" in inputs
    assert "l_self_modules_norm_eps" not in inputs


def test_compilation_context_neither_reads_nor_leaves_float_specializations(tmp_path):
    """A float specialization another compile left set must not reach this one, and this one's must not outlive it:
    Dynamo names every frame's floats from "zf0", so a stale entry specializes the next frame's on its first attempt."""
    state = SimpleNamespace(
        compile_config=SimpleNamespace(cache_root_dir=str(tmp_path), enable_magi_depyf=False),
        model_tag="tensorify_state",
        float_specializations=FloatSpecializations(magi_cache_dump_path(str(tmp_path), "tensorify_state")),
        traced_files=set(),
        original_code_for_hook=test_compilation_context_neither_reads_nor_leaves_float_specializations.__code__,
    )
    TensorifyState.specialize("zf0")
    try:
        with _compilation_context(state):
            assert TensorifyState.empty()
            TensorifyState.specialize("zf1")
        assert TensorifyState.empty()
    finally:
        TensorifyState.clear()


def test_compilation_context_seeds_the_floats_its_cache_recorded(tmp_path):
    """A compile starts from the floats the last one under its model's cache directory restarted for."""
    state = SimpleNamespace(
        compile_config=SimpleNamespace(cache_root_dir=str(tmp_path), enable_magi_depyf=False),
        model_tag="tensorify_seed",
        float_specializations=FloatSpecializations(magi_cache_dump_path(str(tmp_path), "tensorify_seed")),
        traced_files=set(),
        original_code_for_hook=test_compilation_context_seeds_the_floats_its_cache_recorded.__code__,
    )
    model_cache_dir = magi_cache_dump_path(str(tmp_path), state.model_tag)
    model_cache_dir.mkdir(parents=True)
    (model_cache_dir / FloatSpecializations.FILE_NAME).write_text('{"hash": "h", "names": ["zf3"]}')
    with _compilation_context(state):
        assert TensorifyState.force_specializations == {"zf3"}
    assert TensorifyState.empty()


def test_compilation_context_preserves_unrelated_env_vars_set_inside(tmp_path, monkeypatch):
    """Unrelated env vars set during compilation (e.g. by lazy imports) must survive context exit,
    while the cache env vars managed by _compilation_context are still restored."""
    sentinel_key = "_MAGI_TEST_LAZY_IMPORT_ENV"
    monkeypatch.delenv(sentinel_key, raising=False)
    monkeypatch.delenv("TRITON_CACHE_AUTOTUNING", raising=False)
    state = SimpleNamespace(
        compile_config=SimpleNamespace(cache_root_dir=str(tmp_path), enable_magi_depyf=False),
        model_tag="env_isolation",
        float_specializations=FloatSpecializations(magi_cache_dump_path(str(tmp_path), "env_isolation")),
        traced_files=set(),
        original_code_for_hook=test_compilation_context_preserves_unrelated_env_vars_set_inside.__code__,
    )
    try:
        with _compilation_context(state):
            os.environ[sentinel_key] = "/tmp/lazy_import_sentinel"
            assert os.environ["TRITON_CACHE_AUTOTUNING"] == "1"
        assert os.environ.get(sentinel_key) == "/tmp/lazy_import_sentinel"
        assert "TRITON_CACHE_AUTOTUNING" not in os.environ
    finally:
        os.environ.pop(sentinel_key, None)
