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

"""H2D loads in an eager FX piece: the ``EagerH2dLoadGraph`` view ``H2dLoadReorder`` runs on, as ``h2d_snode`` under Inductor."""

from __future__ import annotations

import torch.fx as fx

from ... import eager_utils
from ...eager_utils import traced_tensor
from ...transfer_overlap import EagerGraph


class EagerH2dLoadGraph(EagerGraph):
    """``EagerGraph`` plus what ``H2dLoadReorder`` asks about the loads in it."""

    def h2d_loads(self) -> list[fx.Node]:
        return [node for node in self.order if eager_utils.is_h2d_load(node) and traced_tensor(node) is not None]

    def moving_nodes_of(self, load: fx.Node) -> list[fx.Node]:
        return [load]

    def transfer_bytes_of(self, moving_nodes: list[fx.Node]) -> int:
        loaded = traced_tensor(moving_nodes[0])
        return loaded.numel() * loaded.element_size()

    def host_slot_of(self, load: fx.Node) -> int:
        return load.args[1]
