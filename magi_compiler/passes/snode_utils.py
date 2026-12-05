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

"""Shared scheduler-node classification, collective discovery and IR size helpers."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

import sympy
import torch
from torch._inductor import ir
from torch._inductor.scheduler import BaseSchedulerNode, FusedSchedulerNode, GroupedSchedulerNode
from torch._inductor.utils import contains_collective, contains_wait, is_collective

from magi_compiler.config import get_compile_config
from torch._inductor.virtualized import V


@lru_cache(maxsize=1)
def ce_ag_ops() -> tuple:
    """``(single, coalesced)`` copy-engine gather ops, or ``(None, None)`` without
    symmetric memory.  Imported lazily so this stays importable without a CUDA build."""
    try:
        from magi_compiler.symm_mem.all_gather import CE_ALL_GATHER, CE_ALL_GATHER_COALESCED

        return CE_ALL_GATHER, CE_ALL_GATHER_COALESCED
    except ImportError:
        return None, None


def iter_ir_nodes(snode: BaseSchedulerNode) -> Iterator[ir.Operation]:
    # Keep one-level traversal even for ForeachKernelSchedulerNode, whose get_nodes() flattens further.
    children = snode.snodes if isinstance(snode, (GroupedSchedulerNode, FusedSchedulerNode)) else (snode,)
    for child in children:
        if child.node is not None:
            yield child.node


def is_ce_ag_ir(node: ir.Operation | None) -> bool:
    """``magi::ce_all_gather`` lowers to an ordinary FallbackKernel, so Inductor's
    ``is_collective`` does not recognize it."""
    return isinstance(node, ir.ExternKernel) and node.op_overload is not None and node.op_overload in ce_ag_ops()


def is_ce_ag_coalesced_ir(node: ir.Operation | None) -> bool:
    return isinstance(node, ir.ExternKernel) and node.op_overload is not None and node.op_overload is ce_ag_ops()[1]


def is_comm_ir(node: ir.Operation | None) -> bool:
    """A c10d collective or a copy-engine gather: an IR node that talks to peer GPUs."""
    return node is not None and (is_collective(node) or is_ce_ag_ir(node))


def leaf_comm_node(snode: BaseSchedulerNode) -> ir.ExternKernel | None:
    """The underlying comm IR node for a (possibly grouped) snode, or None."""
    return next((node for node in iter_ir_nodes(snode) if is_comm_ir(node)), None)


def issues_comm(snode: BaseSchedulerNode) -> bool:
    """True if this snode exchanges bytes with peer GPUs; a host-to-device load is not comm."""
    return contains_collective(snode) or leaf_comm_node(snode) is not None


ALL_GATHER_OP = torch.ops._c10d_functional.all_gather_into_tensor.default
COALESCED_ALL_GATHER_OP = torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default
ALL_TO_ALL_OP = torch.ops._c10d_functional.all_to_all_single.default
LINK_COLLECTIVE_OPS = (ALL_GATHER_OP, COALESCED_ALL_GATHER_OP, ALL_TO_ALL_OP)
"""The NCCL collectives that can queue on a shared link stream (``RouteCollectivesToLinkStream``)."""


def is_all_gather_launch(snode: BaseSchedulerNode) -> bool:
    """An all-gather launch of the shape FSDP gathers weights with -- NCCL or copy
    engine, single or coalesced -- whether or not lowering tagged it as a weight."""
    node = leaf_comm_node(snode)
    op = node.op_overload if node is not None else None
    return op is not None and (op in (ALL_GATHER_OP, COALESCED_ALL_GATHER_OP) or op in ce_ag_ops())


def link_collective_node(snode: BaseSchedulerNode) -> ir.ExternKernel | None:
    """The functional NCCL collective in ``LINK_COLLECTIVE_OPS`` this snode launches; None otherwise (copy engine included)."""
    node = leaf_comm_node(snode)
    if node is None or node.op_overload not in LINK_COLLECTIVE_OPS:
        return None
    return node


def _tagged_as_weight(snode: BaseSchedulerNode) -> bool:
    # Deferred: fsdp_overlap imports this module.
    from .fsdp_overlap.node_meta import is_weight_ag

    node = leaf_comm_node(snode)
    return any(is_weight_ag(o) for o in node.origins or ())


def weight_gathers(order: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
    """The FSDP weight-gather launches, in program order.

    The ones lowering tagged as weight gathers, so activation gathers in the same
    graph are left alone; every all-gather launch when nothing carries the tag.
    """
    gathers = [s for s in order if is_all_gather_launch(s)]
    return [s for s in gathers if _tagged_as_weight(s)] or gathers


def ir_node_bytes(node: ir.IRNode) -> int:
    """Bytes of a single-tensor IR node; a symbolic dimension counts at its size hint."""
    numel = 1
    for d in node.get_size():
        numel *= int(d) if isinstance(d, (int, sympy.Integer)) else int(V.graph.sizevars.size_hint(d, fallback=0))
    return numel * node.get_dtype().itemsize


def is_h2d_load(snode: BaseSchedulerNode) -> bool:
    """Recognize the fallback op; rank-private H2D loads stay outside the collective skeleton."""
    # Deferred: weight_offload's package initialization imports these shared helpers.
    from .weight_offload.runtime.h2d_op import H2D_LOAD

    return any(isinstance(node, ir.ExternKernel) and node.op_overload is H2D_LOAD for node in iter_ir_nodes(snode))


def is_compute(snode: BaseSchedulerNode) -> bool:
    """True if this snode's runtime is compute a transfer can hide behind.

    A weight load is excluded along with comm: counting a PCIe
    transfer as compute would spend the same microseconds hiding two transfers.
    """
    return not issues_comm(snode) and not is_h2d_load(snode) and not contains_wait(snode)


def is_multi_output(snode: BaseSchedulerNode) -> bool:
    """A custom op's result reaches its readers through one of these, not directly."""
    return isinstance(snode.node, ir.MultiOutput)


def moved_group_bytes(group: list[BaseSchedulerNode]) -> int:
    """Bytes a moved group of nodes leaves on the card.

    Measured on the ``MultiOutput`` unpacks rather than on the op itself: a
    custom op lowers to a ``FallbackKernel`` whose own layout describes no
    tensor.
    """
    unpacks = [s for s in group if is_multi_output(s)]
    return sum(ir_node_bytes(s.node) for s in (unpacks or group[:1]))


def issues_opaque_collective(snode: BaseSchedulerNode) -> bool:
    """A custom op registered ``issues_collective``: it exchanges bytes with peers inside its own body, which the
    scheduler cannot see, so nothing but the registration says a collective must not still be in flight across it."""
    names = get_compile_config().custom_collective_ops
    return bool(names) and any(
        isinstance(node, ir.ExternKernel) and node.op_overload is not None and node.op_overload.name() in names
        for node in iter_ir_nodes(snode)
    )


def one_collective_in_flight(snodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
    """Reorder pass that drains a collective's waits before the next collective starts, so no two are ever in
    flight while compute still hides the one that is.

    Pinning each wait to its own collective would buy the same safety and cancel every overlap the FSDP reorder
    placed; here a wait only ever moves earlier, so it never crosses a reader of the buffer it waits on.

    A custom op that issues its collective inside its own body (``issues_collective``) drains the ones in flight the
    same way, and leaves nothing of its own behind: it is done talking to its peers by the time it returns.
    """
    waits = [snode for snode in snodes if contains_wait(snode)]
    unpacks = [snode for snode in snodes if is_multi_output(snode)]

    def to_drain(collective: BaseSchedulerNode, done: set[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        """The collective's waits, behind whatever unpacks its result reaches them through."""
        reached, drain = set(collective.get_buffer_names()), []
        for snode in unpacks:
            if snode not in done and any(dep.name in reached for dep in snode.read_writes.reads):
                drain.append(snode)
                reached |= snode.get_buffer_names()
        return drain + [w for w in waits if w not in done and any(d.name in reached for d in w.read_writes.reads)]

    order, done, pending = [], set(), []
    for snode in snodes:
        if snode in done:
            continue
        launches = contains_collective(snode)
        if launches or issues_opaque_collective(snode):
            order += pending
            done.update(pending)
            pending = []
        order.append(snode)
        done.add(snode)
        if launches:
            pending = to_drain(snode, done)
    return order

