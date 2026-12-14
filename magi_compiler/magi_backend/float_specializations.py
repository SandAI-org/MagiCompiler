# Copyright (c) 2025 SandAI. All Rights Reserved.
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

import json
from pathlib import Path

import torch
from torch._dynamo.exc import TensorifyScalarRestartAnalysis
from torch._dynamo.output_graph import OutputGraph
from torch._dynamo.symbolic_convert import TensorifyState

_remove_tensorify_specialized_graphargs = OutputGraph.remove_tensorify_specialized_graphargs


def remove_frozen_float_inputs(output_graph: OutputGraph) -> None:
    """Specialize the float inputs whose value the trace already fixed, then let Dynamo drop the specialized inputs.

    A custom op or a C++ argument (``layer_norm``'s ``eps``) guards a float input to its value while Dynamo traces.
    ``tensorify_python_scalars`` would specialize such a float only after AOT tracing, then restart the trace to drop
    it as an input. Specializing it here gives the graph that restart would give, from the first trace.
    """
    for node in output_graph.graph.find_nodes(op="placeholder"):
        value = getattr(node.meta.get("example_value"), "item_memo", None)
        if isinstance(value, torch.SymFloat) and value.node.expr.is_number:
            TensorifyState.specialize(value.node._expr.name)
    _remove_tensorify_specialized_graphargs(output_graph)


class FloatSpecializations:
    """The float inputs ("zf0", ...) a model's last compile specialized after a TensorifyScalarRestartAnalysis.

    The next compile's first trace starts from them, so a cached graph traces once instead of restarting. The record
    keeps the cache hash it was written under: that hash comes from the traced graph, which the seed itself shapes, so
    a seed can only be checked once its trace is done.
    """

    FILE_NAME = "float_specializations.json"

    def __init__(self, model_cache_dir: Path):
        self.path = model_cache_dir / self.FILE_NAME
        self._seed_hash: str | None = None

    def seed(self) -> None:
        """Before the first trace: specialize the floats the last compile recorded."""
        record = json.loads(self.path.read_text()) if self.path.exists() else {"names": []}
        for name in record["names"]:
            TensorifyState.specialize(name)
        self._seed_hash = record["hash"] if record["names"] else None

    def check(self, hash_key: str) -> None:
        """Once the seeded trace has its cache hash: floats recorded under another hash (other code or configs) may
        be ones this graph keeps dynamic, so the trace restarts without them."""
        seed_hash, self._seed_hash = self._seed_hash, None
        if seed_hash is not None and seed_hash != hash_key:
            TensorifyState.clear()
            raise TensorifyScalarRestartAnalysis()

    def record(self, hash_key: str) -> None:
        """After a compile: write the floats it specialized, under its cache hash."""
        record = {"hash": hash_key, "names": sorted(TensorifyState.force_specializations)}
        self.path.write_text(json.dumps(record))
