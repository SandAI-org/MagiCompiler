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

"""What the overlap passes ask of an eager FX node, as ``snode_utils`` answers it for Inductor's snodes."""

from __future__ import annotations

import torch
import torch.fx as fx

from magi_compiler.profiling.eager_runtime_estimator import issues_fx_collective, issues_nccl

from .snode_utils import ALL_GATHER_OP, COALESCED_ALL_GATHER_OP, LINK_COLLECTIVE_OPS, ce_ag_ops

WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default


def called_op(node: fx.Node):
    """The op an FX ``call_function`` node calls, as AOT traced it; Dynamo's overload packets resolve to ``default``."""
    if node.op != "call_function":
        return None
    if isinstance(node.target, torch._ops.OpOverloadPacket):
        return getattr(node.target, "default", None)
    return node.target


def traced_tensor(node: fx.Node) -> torch.Tensor | None:
    value = node.meta.get("example_value", node.meta.get("val"))
    return value if isinstance(value, torch.Tensor) else None


def is_wait(node: fx.Node) -> bool:
    """Whether this node waits on a functional collective, as Dynamo (overload packet) or AOT traced it."""
    return _called_op(node) is WAIT_TENSOR


def is_h2d_load(node: fx.Node) -> bool:
    # Deferred like snode_utils.is_h2d_load: weight_offload imports the overlap core, which imports this.
    from .weight_offload.runtime.h2d_op import H2D_LOAD

    return node.op == "call_function" and node.target is H2D_LOAD


def link_collective_op(node: fx.Node) -> torch._ops.OpOverload | None:
    """The collective in ``LINK_COLLECTIVE_OPS`` this FX node calls, as Dynamo (overload packet) or AOT traced it."""
    op = called_op(node)
    return op if op is not None and op in LINK_COLLECTIVE_OPS else None


def issues_comm(node: fx.Node) -> bool:
    """``snode_utils.issues_comm`` for FX: True if this node talks to peer GPUs, through NCCL or a copy-engine gather."""
    op = called_op(node)
    return issues_nccl(node) or (op is not None and op in ce_ag_ops())


def weight_gathers(order: list[fx.Node]) -> list[fx.Node]:
    """``snode_utils.weight_gathers`` for FX: the gathers lowering tagged as weights, or every all-gather launch without a tag."""
    # Deferred like snode_utils._tagged_as_weight: fsdp_overlap imports the overlap core, which imports this.
    from .fsdp_overlap.node_meta import is_weight_ag

    gathers = [node for node in order if _is_all_gather_launch(node)]
    return [node for node in gathers if is_weight_ag(node)] or gathers


def _is_all_gather_launch(node: fx.Node) -> bool:
    op = called_op(node)
    return op is not None and (op in (ALL_GATHER_OP, COALESCED_ALL_GATHER_OP) or op in ce_ag_ops())


def is_compute(node: fx.Node) -> bool:
    """True if this node's runtime is compute a transfer can hide behind; ``snode_utils.is_compute`` for FX."""
    return not is_wait(node) and not is_h2d_load(node) and not issues_fx_collective(node)
