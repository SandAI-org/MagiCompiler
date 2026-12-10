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

"""Route link collectives onto their link stream, after every pass has placed them.

Under Inductor the IR stays a ``_CollectiveKernel``: bucketing, the reorder passes,
cost profiling and Inductor's wait/buffer semantics see an ordinary functional
collective.  Only the Python kernel name the wrapper emits changes, to the
``magi::link_*`` op with the same schema (see ``runtime.link_collective_op``).
The eager backend runs its FX piece as is, so there the node itself is retargeted.
"""

from __future__ import annotations

from collections import Counter

import torch.fx as fx
from torch._inductor.scheduler import BaseSchedulerNode

from magi_compiler.utils import magi_logger

from ...eager_utils import eager_link_collective_op
from ...snode_utils import link_collective_node
from ...transfer_overlap import LinkSharing
from ..runtime.link_collective_op import link_kernel_name, link_op


class RouteCollectivesToLinkStream:
    """Reorder pass that never reorders.  Install it last: positions are final by then.

    Inductor calls it with a piece's snodes, ``EagerAdaptor`` with the FX piece.
    """

    def __init__(self, link_sharing: LinkSharing) -> None:
        self.link_sharing = link_sharing

    def __call__(self, nodes: list[BaseSchedulerNode] | fx.GraphModule):
        if isinstance(nodes, fx.GraphModule):
            routed_kernel_names = self._retarget_eager_nodes(nodes)
        else:
            routed_kernel_names = self._rename_inductor_kernels(nodes)
        if routed_kernel_names:
            routed_count_by_kernel = Counter(name.removeprefix("torch.ops.magi.") for name in routed_kernel_names)
            magi_logger.info(
                "collective routing: link sharing %s: %s",
                self.link_sharing.value,
                ", ".join(f"{count} {kernel_name}" for kernel_name, count in sorted(routed_count_by_kernel.items())),
            )
        return nodes

    def _rename_inductor_kernels(self, snodes: list[BaseSchedulerNode]) -> list[str]:
        kernel_names = []
        for snode in snodes:
            collective_node = link_collective_node(snode)
            if collective_node is not None:
                collective_node.python_kernel_name = link_kernel_name(collective_node.op_overload, self.link_sharing)
                kernel_names.append(collective_node.python_kernel_name)
        return kernel_names

    def _retarget_eager_nodes(self, graph_module: fx.GraphModule) -> list[str]:
        kernel_names = []
        for node in graph_module.graph.nodes:
            collective_op = eager_link_collective_op(node)
            if collective_op is not None:
                node.target = link_op(collective_op, self.link_sharing)
                kernel_names.append(link_kernel_name(collective_op, self.link_sharing))
        if kernel_names:
            graph_module.recompile()
        return kernel_names
