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

import functools

import torch
from torch._library.utils import lookup_op

from ...magi_depyf.timeline import emit_pass_lifecycle
from ..pass_base import MagiInductorPass


class ReplaceCustomOpsPass(MagiInductorPass):
    """
    Retargets every call of a source custom op to its target op, which takes the same arguments.
    """

    def __init__(self, replacements: dict[str, str]):
        self.replacements = dict(replacements)

    @functools.cached_property
    def _targets(self) -> dict:
        # Resolved on first use: ops register on import, which may follow the backend's construction.
        targets = {}
        for source_name, target_name in self.replacements.items():
            source, target = lookup_op(source_name), lookup_op(target_name)
            targets[source] = target
            targets[source.overloadpacket] = target.overloadpacket
        return targets

    def is_applicable(self, graph: torch.fx.Graph, shape: int | None = None) -> bool:
        return any(node.op == "call_function" and node.target in self._targets for node in graph.nodes)

    @emit_pass_lifecycle
    def __call__(self, graph: torch.fx.Graph):
        for node in graph.nodes:
            if node.op == "call_function" and node.target in self._targets:
                node.target = self._targets[node.target]
