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

from __future__ import annotations

import inspect
import math
import operator

import torch
import torch.distributed as dist
import torch.fx as fx
from torch.distributed.tensor import DTensor, Shard

from magi_compiler.utils import magi_logger

from ..snode_utils import ALL_GATHER_OP
from .node_meta import mark_weight_ag

# The functional collectives we lower a SimpleFSDP weight gather into.
_WAIT_TENSOR_OP = torch.ops._c10d_functional.wait_tensor.default
_PAD = torch.ops.aten.constant_pad_nd.default
_SLICE = torch.ops.aten.slice.Tensor
_TO_COPY = torch.ops.aten._to_copy.default
_TAG_ACTIVATION_CHECKPOINT = torch.ops.higher_order.tag_activation_checkpoint


def _is_prim(node: fx.Node, name: str) -> bool:
    return node.op == "call_function" and getattr(node.target, "__name__", None) == name


def _is_redistribute(node: fx.Node) -> bool:
    """A SimpleFSDP ``param.redistribute(...)``, in either shape Dynamo emits for it.

    Through torch 2.9 the non-proxyable arguments were captured in an on-the-fly
    function named ``prim_redistribute``; from 2.12 Dynamo traces the method call
    itself and the placements and dtypes ride along in ``kwargs``.  Matching only
    the older shape leaves the newer graph silently un-lowered: no marked gather,
    so the copy-engine rewrite and the bucketing find nothing to work with.
    """
    return _is_prim(node, "prim_redistribute") or (node.op == "call_method" and node.target == "redistribute")


def _is_to_local(node: fx.Node) -> bool:
    return _is_prim(node, "prim_to_local") or (node.op == "call_method" and node.target == "to_local")


def _forward_dtype(node: fx.Node):
    """The dtype SimpleFSDP casts the shard to before gathering it, or None."""
    if node.op == "call_method":
        return node.kwargs.get("forward_dtype")
    try:
        return inspect.getclosurevars(node.target).nonlocals.get("kwargs_as_value", {}).get("forward_dtype")
    except Exception:  # noqa: BLE001 - a prim without the expected closure is simply unannotated
        return None


def _input_is_weight(node: fx.Node) -> bool:
    """The redistribute input is a SimpleFSDP weight/bias param placeholder."""
    src = node.args[0] if node.args else None
    if not isinstance(src, fx.Node) or src.op not in ("placeholder", "get_attr"):
        return False
    name = f"{src.name} {src.target}".lower()
    return any(t in name for t in ("parameter", "parameters", "weight", "bias"))


def _dtensor_meta(node: fx.Node) -> DTensor | None:
    """Return the DTensor example_value carried on a node, or None."""
    ev = node.meta.get("example_value")
    return ev if isinstance(ev, DTensor) else None


def inline_checkpointed_redistributes(graph: fx.GraphModule) -> int:
    """Inline every ``tag_activation_checkpoint`` whose body only redistributes a weight; return how many.

    SimpleFSDP wraps each weight's redistribute in an activation checkpoint, so the
    backward gathers the weight again instead of keeping it.  Under Inductor, AOT
    autograd inlines the body before the scheduler sees it; the eager backend runs the
    Dynamo graph as traced, so lowering finds the redistribute only once it is inlined
    here.  The eager backward then keeps the gathered weight rather than regathering it.
    """
    inlined = 0
    for node in list(graph.graph.nodes):
        if node.op != "call_function" or node.target is not _TAG_ACTIVATION_CHECKPOINT:
            continue
        body_attr, *operands = node.args
        body = getattr(graph, body_attr.target)
        # Dynamo unpacks a checkpoint's results with getitem.
        if not _only_redistributes(body) or any(user.target is not operator.getitem for user in node.users):
            continue
        outputs = _inline_body(graph.graph, node, body, operands)
        for user in list(node.users):
            user.replace_all_uses_with(outputs[user.args[1]])
            graph.graph.erase_node(user)
        graph.graph.erase_node(node)
        if not body_attr.users:
            graph.graph.erase_node(body_attr)
            delattr(graph, body_attr.target)
        inlined += 1
    if inlined:
        graph.graph.lint()
        graph.recompile()
    magi_logger.info("FSDP checkpoint inlining: %d weight redistribute(s) moved out of activation checkpoints", inlined)
    return inlined


def _only_redistributes(body: fx.GraphModule) -> bool:
    calls = [node for node in body.graph.nodes if node.op not in ("placeholder", "output")]
    return bool(calls) and all(_is_redistribute(node) or _is_to_local(node) for node in calls)


def _inline_body(graph: fx.Graph, call: fx.Node, body: fx.GraphModule, operands: list) -> tuple:
    """Copy ``body``'s nodes in front of ``call``, its placeholders bound to ``operands``; return its outputs."""
    value_by_body_node = dict(zip(body.graph.find_nodes(op="placeholder"), operands))
    with graph.inserting_before(call):
        for node in body.graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "output":
                return tuple(fx.map_arg(node.args[0], value_by_body_node.__getitem__))
            value_by_body_node[node] = graph.node_copy(node, value_by_body_node.__getitem__)
    raise AssertionError("an FX graph ends with its output node")


def lower_prim_redistribute_to_collectives(graph: fx.GraphModule) -> int:
    """Rewrite SimpleFSDP weight redistribute + to_local pairs into explicit
    functional collectives, so the launch and the wait become two distinct FX
    nodes that a later graph-split pass can place in *different* submods
    (enabling cross-boundary overlap with the MoE op).

    For one ``Shard(0)`` weight (full dim0 ``F``, world ``W``, local shard the
    input placeholder's ``_local_tensor``), this emits the exact sequence Inductor
    itself produces for a ``redistribute(Replicate()).to_local()``:

        [ _to_copy(local, fwd_dtype) ]?          # only if forward_dtype set
        [ constant_pad_nd(local, dim0 -> chunk) ]?   # only if local < chunk (uneven)
        all_gather_into_tensor(local, W, group_name)  # -> (W*chunk, ...)
        wait_tensor(ag)
        [ slice(wait, 0, 0, F) ]?                # only if W*chunk != F (uneven)

    where ``chunk = ceil(F / W)``.  ``all_gather_into_tensor`` and ``wait_tensor``
    are kept as separate nodes.  Only ``Shard(0)`` is handled; anything else is
    left as the original prim path and logged.

    A weight whose mesh is a single rank inside a multi-rank job (expert
    parallelism as wide as the job leaves each expert mesh one rank) is its own
    full weight, so it becomes just the ``to_local`` and the cast: a gather there
    would be a device-to-device copy of the whole weight, and its local-copy cost
    would be mistaken for collective cost by anything pricing gathers.  A
    single-process run keeps the gather, so its graph has the same shape a
    multi-rank run of the same model produces.

    Returns the number of redistribute pairs lowered to a gather.
    """
    multi_rank = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    lowered = 0
    local_only = 0
    skipped = 0

    for node in list(graph.graph.nodes):
        if not _is_redistribute(node):
            continue
        if not _input_is_weight(node):
            continue

        # to_local consumer (the node whose output the rest of the graph uses).
        to_local = next((u for u in node.users if _is_to_local(u)), None)
        if to_local is None:
            skipped += 1
            continue

        src = node.args[0]
        out_dt = _dtensor_meta(node)
        in_dt = _dtensor_meta(src)
        if out_dt is None or in_dt is None:
            skipped += 1
            continue

        spec = in_dt._spec
        placement = spec.placements[0] if len(spec.placements) == 1 else None
        if not isinstance(placement, Shard) or placement.dim != 0:
            # Only single-mesh Shard(0) is supported; leave others on the prim path.
            skipped += 1
            continue

        mesh = spec.mesh
        try:
            group_name = mesh._dim_group_names[0]
            group_size = int(mesh.size(0))
        except Exception as exc:  # pragma: no cover - defensive
            magi_logger.warning("FSDP lowering skip %s: cannot resolve group/world (%s)", node.name, exc)
            skipped += 1
            continue

        full = out_dt._local_tensor  # FakeTensor with the global (replicated) shape
        local = in_dt._local_tensor  # FakeTensor with this rank's shard shape
        F = int(full.shape[0])
        L = int(local.shape[0])
        chunk = math.ceil(F / group_size)

        # forward_dtype: cast the local shard before the gather (matches torchtitan).
        fwd_dtype = _forward_dtype(node)

        with graph.graph.inserting_before(node):
            # The weight placeholder is still a Shard(0) DTensor; the functional
            # collective needs a PLAIN local tensor (DTensor has no sharding
            # strategy for all_gather_into_tensor).  Extract the local shard first
            # -- the same `param.to_local()` step the eager _materialize_param uses.
            cur = graph.graph.call_method("to_local", (src,))
            cur.meta["example_value"] = local
            cur_dtype = local.dtype

            if fwd_dtype is not None and fwd_dtype != cur_dtype:
                cur = graph.graph.call_function(_TO_COPY, (cur,), {"dtype": fwd_dtype})
                cur.meta["example_value"] = local.to(fwd_dtype)
                cur_dtype = fwd_dtype

        if group_size == 1 and multi_rank:
            to_local.replace_all_uses_with(cur)
            graph.graph.erase_node(to_local)
            graph.graph.erase_node(node)
            local_only += 1
            continue

        with graph.graph.inserting_before(node):
            # Pad the local shard up to `chunk` rows when this rank owns fewer
            # (uneven Shard(0): trailing ranks get remainder/empty).
            #
            # meta example_values MUST be created via FakeTensor ops (``local.new_empty``),
            # NOT ``torch.empty(..., device=cuda)``: a FakeTensor's ``.device`` is a real
            # ``cuda:N`` so torch.empty allocates a REAL full-size buffer per weight
            # (~the whole unsharded model across all weights) and OOMs.
            if L < chunk:
                pad = [0, 0] * (local.dim() - 1) + [0, chunk - L]
                padded = graph.graph.call_function(_PAD, (cur, pad, 0.0))
                padded.meta["example_value"] = local.new_empty((chunk, *local.shape[1:]), dtype=cur_dtype)
                cur = padded

            ag = graph.graph.call_function(ALL_GATHER_OP, (cur, group_size, group_name))
            ag.meta["example_value"] = local.new_empty((group_size * chunk, *local.shape[1:]), dtype=cur_dtype)
            mark_weight_ag(ag, uneven=group_size * chunk != F)

            wait = graph.graph.call_function(_WAIT_TENSOR_OP, (ag,))
            wait.meta["example_value"] = local.new_empty((group_size * chunk, *local.shape[1:]), dtype=cur_dtype)

            result = wait
            if group_size * chunk != F:
                sliced = graph.graph.call_function(_SLICE, (wait, 0, 0, F))
                sliced.meta["example_value"] = local.new_empty((F, *local.shape[1:]), dtype=cur_dtype)
                result = sliced

        # Re-point every user of prim_to_local at the explicit-collective result,
        # then drop the two prim nodes.
        to_local.replace_all_uses_with(result)
        graph.graph.erase_node(to_local)
        graph.graph.erase_node(node)
        lowered += 1

    if lowered or local_only:
        graph.graph.lint()
        graph.recompile()
    magi_logger.info(
        "FSDP redistribute lowering: lowered %d weight redistribute -> explicit collectives, %d on a one-rank mesh "
        "-> local shard with no gather (skipped %d)",
        lowered,
        local_only,
        skipped,
    )
    return lowered
