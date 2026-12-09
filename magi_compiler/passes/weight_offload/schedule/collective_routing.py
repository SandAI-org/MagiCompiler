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

"""Route link collectives onto their link stream at codegen, after every pass has placed them.

The IR stays a ``_CollectiveKernel``: bucketing, the reorder passes, cost profiling
and Inductor's wait/buffer semantics see an ordinary functional collective.  Only the
Python kernel name the wrapper emits changes, to the ``magi::link_*`` op with the
same schema (see ``runtime.link_collective_op``).
"""

from __future__ import annotations

from collections import Counter

import torch
import torch.fx as fx
from torch._inductor.scheduler import BaseSchedulerNode

from magi_compiler.utils import magi_logger

from ...snode_utils import LINK_COLLECTIVE_OPS, link_collective_node
from ...transfer_overlap import LinkSharing
from ..runtime.link_collective_op import link_kernel_name, link_op


class RouteCollectivesToLinkStream:
    """Reorder pass that never reorders.  Install it last: positions are final by then."""

    def __init__(self, link_sharing: LinkSharing) -> None:
        self.link_sharing = link_sharing

    def __call__(self, snodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        routed_count_by_kernel: Counter = Counter()
        for snode in snodes:
            collective_node = link_collective_node(snode)
            if collective_node is None:
                continue
            kernel_name = link_kernel_name(collective_node.op_overload, self.link_sharing)
            collective_node.python_kernel_name = kernel_name
            routed_count_by_kernel[kernel_name.removeprefix("torch.ops.magi.")] += 1
        _log_routed(self.link_sharing, routed_count_by_kernel)
        return snodes


def route_collectives_to_link_stream_in_fx(graph: fx.GraphModule, link_sharing: LinkSharing) -> None:
    """``RouteCollectivesToLinkStream`` for the eager backend, which runs the FX graph itself: retarget the nodes."""
    routed_count_by_kernel: Counter = Counter()
    for node in graph.graph.nodes:
        collective_op = fx_link_collective_op(node)
        if collective_op is None:
            continue
        node.target = link_op(collective_op, link_sharing)
        routed_count_by_kernel[link_kernel_name(collective_op, link_sharing).removeprefix("torch.ops.magi.")] += 1
    if routed_count_by_kernel:
        graph.recompile()
    _log_routed(link_sharing, routed_count_by_kernel)


def fx_link_collective_op(node: fx.Node) -> torch._ops.OpOverload | None:
    """The collective in ``LINK_COLLECTIVE_OPS`` this FX node calls, as Dynamo (overload packet) or AOT traced it."""
    if node.op != "call_function":
        return None
    target = node.target.default if isinstance(node.target, torch._ops.OpOverloadPacket) else node.target
    return target if target in LINK_COLLECTIVE_OPS else None


def _log_routed(link_sharing: LinkSharing, routed_count_by_kernel: Counter) -> None:
    if routed_count_by_kernel:
        magi_logger.info(
            "collective routing: link sharing %s: %s",
            link_sharing.value,
            ", ".join(f"{count} {kernel_name}" for kernel_name, count in sorted(routed_count_by_kernel.items())),
        )
