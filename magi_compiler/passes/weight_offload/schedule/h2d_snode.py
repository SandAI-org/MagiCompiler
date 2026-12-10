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

"""H2D load scheduler nodes: the ``SnodeH2dLoadGraph`` view ``H2dLoadReorder`` runs on, plus their host slot and size."""

from __future__ import annotations

from torch._inductor.scheduler import BaseSchedulerNode

from ...snode_utils import ir_node_bytes, is_h2d_load, is_multi_output
from ...transfer_overlap import SnodeGraph


class SnodeH2dLoadGraph(SnodeGraph):
    """``SnodeGraph`` plus what ``H2dLoadReorder`` asks about the loads in it."""

    def h2d_loads(self) -> list[BaseSchedulerNode]:
        return [snode for snode in self.order if is_h2d_load(snode)]

    def moving_nodes_of(self, load: BaseSchedulerNode) -> list[BaseSchedulerNode]:
        """The load plus the ``MultiOutput`` unpack its result reaches readers through."""
        return [load, *self.unpacks_of(load)]

    def transfer_bytes_of(self, moving_nodes: list[BaseSchedulerNode]) -> int:
        return load_bytes(moving_nodes)

    def host_slot_of(self, load: BaseSchedulerNode) -> int:
        return host_slot_of_load(load)


def host_slot_of_load(load: BaseSchedulerNode) -> int:
    """The host-pool slot a load pulls.

    Inductor flattens a custom op's non-tensor arguments into ``constant_args``,
    and ``h2d_load(Tensor shard, int slot)`` has exactly one: the slot.
    """
    (slot,) = load.node.constant_args
    return int(slot)


def load_bytes(group: list[BaseSchedulerNode]) -> int:
    """Bytes a load pulls across PCIe.

    Measured on the ``MultiOutput`` unpack rather than on the load itself: a
    custom op lowers to a ``FallbackKernel`` whose own layout describes no
    tensor.
    """
    unpacks = [s for s in group if is_multi_output(s)]
    return sum(ir_node_bytes(s.node) for s in (unpacks or group[:1]))
