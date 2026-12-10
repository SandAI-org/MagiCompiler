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

"""Compile-time runtime estimates for the nodes of an FX graph that no Inductor scheduler lowers.

``SnodeProfilingRuntimeEstimator`` prices Inductor's scheduler nodes; this prices FX
nodes the way it prices an extern.  Each distinct op (its target and input
shapes/dtypes, dynamic dims at their size hints) is replayed on random inputs
and timed once, and isomorphic ops across layers share that measurement.  The
eager backend runs each op as its own kernel, so the replay times what runs.

With ``sync_across_ranks`` every rank measures the ops all ranks share through
``measure_shared_keys_in_lockstep``, as ``SnodeProfilingRuntimeEstimator.warm_and_sync``
does: in one order, under barriers, keeping the slowest rank's time.  An op that
issues NCCL -- a graph collective, or a custom op registered with an internal
collective -- runs fixed iteration counts there, and is never replayed on one rank
alone: it would hang.  Such an op is priced instead, a link collective as its
bytes over ``link_bandwidth_bytes_per_ns`` and any other as 0, which is what
Inductor's analytical estimate gives a custom op.

``magi::h2d_load`` is never replayed: it would move real bytes over PCIe, and
``H2dLoadReorder`` prices a load from its bytes and bandwidth.
"""

from __future__ import annotations

import functools

import torch
import torch.distributed as dist
import torch.fx as fx
from torch._inductor.runtime.benchmarking import benchmarker

from magi_compiler.utils import magi_logger
from magi_compiler.utils.dist_utils import get_cpu_gloo_group

from .materialize_inputs import op_has_internal_collective
from .runtime_estimator import (
    _fx_target_name,
    _iter_tensor_metas,
    _op_name,
    _static,
    _time_fixed,
    eager_replay_fn,
    fx_replay_inputs,
    measure_shared_keys_in_lockstep,
)

_WAIT_TENSOR = torch.ops._c10d_functional.wait_tensor.default


def issues_fx_collective(node: fx.Node) -> bool:
    """Whether ``node`` launches a functional NCCL collective, as Dynamo (overload packet) or AOT traced it."""
    return node.op == "call_function" and _qualified_op_name(node.target).startswith("_c10d_functional::")


class EagerProfilingRuntimeEstimator:
    """``runtime_ns_by_node(nodes)``: nanoseconds per op node, measured at compile time (see module docstring)."""

    def __init__(self, *, sync_across_ranks: bool, link_bandwidth_bytes_per_ns: float) -> None:
        self.sync_across_ranks = sync_across_ranks
        self._link_bandwidth_bytes_per_ns = max(1e-6, link_bandwidth_bytes_per_ns)
        self._unmeasured_ops: list[str] = []
        self._ns_by_key: dict = {}  # by ``_op_key``: a repeated layer's ops are timed once

    def runtime_ns_by_node(self, nodes: list[fx.Node]) -> dict[fx.Node, float]:
        key_by_node = {node: _op_key(node) for node in nodes if _is_priced(node)}
        new_node_by_key = {}
        for node, key in key_by_node.items():
            if key not in self._ns_by_key:
                new_node_by_key.setdefault(key, node)

        self._unmeasured_ops = []
        in_lockstep = self.sync_across_ranks and dist.is_initialized() and dist.get_world_size() > 1
        if in_lockstep:
            self._ns_by_key.update(self._measure_in_lockstep(new_node_by_key))
        else:
            self._ns_by_key.update({key: self._measure_alone(node) for key, node in new_node_by_key.items()})
        magi_logger.info(
            "fx profiling: %d op node(s), %d new distinct op(s), %d issuing NCCL (%s); %d unmeasured: %s",
            len(key_by_node),
            len(new_node_by_key),
            sum(1 for node in new_node_by_key.values() if issues_nccl(node)),
            "shared ops measured in rank lockstep" if in_lockstep else "measured alone",
            len(self._unmeasured_ops),
            ", ".join(self._unmeasured_ops[:8]),
        )
        return {node: self._ns_by_key[key] for node, key in key_by_node.items()}

    def _measure_in_lockstep(self, node_by_key: dict) -> dict:
        """The keys every rank holds, measured together; a rank-local one is measured alone."""
        key_by_repr = {repr(key): key for key in node_by_key}
        slowest_ns_by_repr, _ = measure_shared_keys_in_lockstep(
            {key_repr: functools.partial(self._measure, node_by_key[key]) for key_repr, key in key_by_repr.items()},
            get_cpu_gloo_group(),
            dist.get_world_size(),
        )
        return {
            key: slowest_ns_by_repr[key_repr] if key_repr in slowest_ns_by_repr else self._measure_alone(node_by_key[key])
            for key_repr, key in key_by_repr.items()
        }

    def _measure_alone(self, node: fx.Node) -> float:
        """Replaying an op that issues NCCL on this rank alone would hang its peers, so it is
        priced instead, unless ``sync_across_ranks`` holds on a single rank."""
        if issues_nccl(node) and (not self.sync_across_ranks or _has_peers()):
            return self._price_without_replay(node)
        return self._measure(node)[0]

    def _measure(self, node: fx.Node) -> tuple[float, bool]:
        """``(ns, measured)``; never raises.  An op issuing NCCL runs fixed iterations, so every rank issues the same calls."""
        try:
            replay = _replay_fn(node)
            if issues_fx_collective(node):
                return _time_fixed(lambda: _wait_all(replay())), True
            if issues_nccl(node):
                return _time_fixed(replay), True
            replay()  # warmup / correctness
            return benchmarker.benchmark_gpu(replay) * 1e6, True  # ms -> ns
        except Exception as exc:  # noqa: BLE001
            log = magi_logger.warning if issues_nccl(node) else magi_logger.debug
            log("fx profiling: %s fell back to an estimate: %r", node.format_node(), exc, rank="all")
            self._unmeasured_ops.append(_fx_target_name(node, None))
            return self._price_without_replay(node), False

    def _price_without_replay(self, node: fx.Node) -> float:
        if not issues_fx_collective(node):
            return 0.0
        input_bytes = sum(_tensor_bytes(meta) for meta in _iter_tensor_metas((*node.args, *node.kwargs.values())))
        output_bytes = sum(_tensor_bytes(meta) for meta in _iter_tensor_metas(node))
        return max(input_bytes, output_bytes) / self._link_bandwidth_bytes_per_ns


def _is_priced(node: fx.Node) -> bool:
    """An op on tensors, other than a wait (its collective carries the time) or an H2D load (priced from bytes)."""
    from magi_compiler.passes.eager_utils import is_wait
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    if node.op not in ("call_function", "call_method") or is_wait(node) or node.target is H2D_LOAD:
        return False
    return any(True for _ in _iter_tensor_metas((*node.args, *node.kwargs.values())))


def issues_nccl(node: fx.Node) -> bool:
    """Whether ``node`` issues NCCL: a functional collective, a custom op with an internal one, or a raw ``torch.distributed`` call."""
    if node.op != "call_function":
        return False
    if issues_fx_collective(node) or op_has_internal_collective(_qualified_op_name(node.target)):
        return True
    # A torch.distributed call Dynamo left as a Python function: never replay it on one rank.
    return getattr(node.target, "__module__", "").startswith("torch.distributed")


def _has_peers() -> bool:
    return dist.is_initialized() and dist.get_world_size() > 1


def _replay_fn(node: fx.Node):
    target, args, kwargs = fx_replay_inputs(node)
    if node.op == "call_method":
        target = _method_caller(target)
    return eager_replay_fn(target, args, kwargs)


def _method_caller(method_name: str):
    def call(receiver, *args, **kwargs):
        return getattr(receiver, method_name)(*args, **kwargs)

    return call


def _op_key(node: fx.Node) -> tuple:
    """Identical for isomorphic ops: the target and its input shapes/dtypes."""
    input_metas = _iter_tensor_metas((*node.args, *node.kwargs.values()))
    return (_fx_target_name(node, None), tuple((_static(meta.shape), str(meta.dtype)) for meta in input_metas))


def _qualified_op_name(target) -> str:
    """'ns::op' for an op overload or overload packet; '' for any other target."""
    if isinstance(target, torch._ops.OpOverloadPacket):
        return target._qualified_op_name
    return _op_name(target)


def _tensor_bytes(meta: torch.Tensor) -> int:
    numel = 1
    for size in _static(meta.shape):
        numel *= size[1] if isinstance(size, tuple) else size
    return numel * meta.dtype.itemsize


def _wait_all(result) -> None:
    for tensor in result if isinstance(result, (list, tuple)) else (result,):
        _WAIT_TENSOR(tensor)
