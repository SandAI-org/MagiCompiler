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

"""Profiling-based ``estimate_op_runtime`` replacement, driven by ``SnodeCostProfile``.

Inductor's analytical roofline is unreliable for exactly the nodes the FSDP
overlap reorder must size: fused pointwise (~60x under), matmul (~1500x over on
this box), custom ops (silently 0).  So we MEASURE:
fused Triton snodes via ``scheduler.benchmark_fused_nodes``, extern snodes
(matmul / custom op) by replaying the aten op on inputs rebuilt from fx meta.

NCCL collectives, including those inside externs (CP attention / MoE), use
analytical costs during local profiling. Synchronized profiling can re-measure
them in rank-lockstep through ``warm_and_sync``.

``magi::h2d_load`` is never priced here at all: replaying it would move real
bytes over PCIe at compile time, and ``H2dLoadReorder`` prices a load from its
bytes and the configured bandwidth instead.

``warm_and_sync`` lockstep-measures the INTERSECTION of structural keys present
on every rank (with a stashed snode): full key-set identity is not required, so
graphs that diverge in rank-local compute still get real costs for shared
kernels (weight AG and isomorphic custom ops).  Rank-local pure-compute keeps
its warmup measurement; rank-local collective-bearing keys fall back to
analytical.

The op->time table (``self._table``) is keyed by STRUCTURAL identity
(op + input shapes/dtypes, ``_structural_key``) -- not the per-node name -- so
isomorphic ops across layers share one measurement: O(#distinct kernels), not
O(#nodes).  A hooked extern is keyed by its replay inputs (``_replay_key``), so a
hook that canonicalizes rank-local shapes yields one key on every rank.
``summary()`` dumps the table (DEBUG).

Extern measurement is ShapeEnv-isolated so it is safe on the dynamic base
compile; ``benchmark_fused_nodes`` would specialize the dynamic dim, so fused
Triton stays analytical while free symbols exist.
"""

import dataclasses
import functools
import hashlib
from collections.abc import Callable, Mapping
from typing import Any, Optional

import sympy
import torch
from torch._inductor import ir
from torch._inductor.runtime.benchmarking import benchmarker
from torch._inductor.scheduler import BaseSchedulerNode, ExternKernelSchedulerNode, FusedSchedulerNode
from torch._inductor.utils import contains_collective, contains_wait
from torch._inductor.virtualized import V

from magi_compiler.utils import magi_logger
from magi_compiler.utils.dist_utils import get_cpu_gloo_group
from magi_compiler.utils.envs import IS_PT_212

from .materialize_inputs import apply_materialize_inputs, get_materialize_inputs_hook, op_has_internal_collective

# Dedicated GLOO (CPU) group for the cost sync, built once -- keeps it off the
# NCCL process groups the forward uses (cannot desync weight-gather / CP comms).


def snode_issues_collective(snode: BaseSchedulerNode) -> bool:
    """
    True if replaying / running this snode issues NCCL (collective AG, or a
    ``magi_register_custom_op`` extern).
    """
    if contains_collective(snode):
        return True
    if not isinstance(snode, ExternKernelSchedulerNode):
        return False
    return _extern_has_internal_collective(snode)


@dataclasses.dataclass
class ProfileEntry:
    """One row of the op -> time table."""

    ns: float  # measured (or analytical-fallback) runtime, nanoseconds
    kind: str  # "compute" | "extern" | "collective"
    label: str  # human-readable op identity (target + shapes), for logs
    measured: bool  # True if really benchmarked, False if analytical fallback
    reuse_count: int = 0  # how many later snodes reused this entry


def _fx_node_of(node: ir.Operation | None) -> Optional[torch.fx.Node]:
    """The fx node an IR node was lowered from.

    ``origin_node`` is left unset by several ExternKernel subclasses -- notably
    ``UserDefinedTritonKernel``, whose lowering builds it with positional args
    only.  ``ExternKernel.__init__`` always records the node being lowered as
    ``fx_node``, so fall back to that; without it every user-defined Triton
    kernel is unreplayable and silently costs 0.
    """
    if node is None:
        return None
    origin = node.get_origin_node()
    if origin is not None:
        return origin
    fx_node = node.fx_node if isinstance(node, ir.ExternKernel) else None
    return fx_node if isinstance(fx_node, torch.fx.Node) else None


def _traced_value(node: torch.fx.Node):
    """What tracing recorded ``node`` produces: AOT's ``val``, or Dynamo's ``example_value`` on a graph never lowered."""
    return node.meta.get("val", node.meta.get("example_value"))


def _iter_tensor_metas(value):
    """Every FakeTensor meta reachable from an fx arg, recursing into containers.

    The user-defined Triton HOP passes its tensors inside a nested ``kwargs``
    dict, so a flat scan over ``args``/``kwargs`` sees no shapes at all.
    """
    if isinstance(value, torch.fx.Node):
        ev = _traced_value(value)
        if isinstance(ev, torch.Tensor):
            yield ev
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensor_metas(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensor_metas(item)


def _fx_target_name(fx_node: Optional[torch.fx.Node], node) -> str:
    """Op identity string.  All user-defined Triton kernels share one HOP target,
    so qualify it with the kernel's own name -- otherwise hundreds of distinct
    kernels collapse onto a single cache entry."""
    if fx_node is None:
        return type(node).__name__ if node is not None else "?"
    target = str(fx_node.target)
    kernel_name = _triton_kernel_name(fx_node)
    return f"{target}:{kernel_name}" if kernel_name else target


def _triton_kernel_name(fx_node: torch.fx.Node) -> Optional[str]:
    """Name of the user-defined Triton kernel this node launches, if any."""
    kernel_idx = (fx_node.kwargs or {}).get("kernel_idx")
    if not isinstance(kernel_idx, int):
        return None
    try:
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        kernel = kernel_side_table.get_kernel(kernel_idx)
    except Exception:  # noqa: BLE001
        return str(kernel_idx)
    fn = getattr(kernel, "fn", kernel)
    return getattr(fn, "__name__", None) or str(kernel_idx)


def _snode_label(snode: BaseSchedulerNode, max_shapes: int = 3) -> str:
    """Human-readable identity for the profile table: op target + first few input
    shapes (for logs only; the cache key is ``_structural_key``)."""
    node = snode.node
    origin = _fx_node_of(node)
    target = _fx_target_name(origin, node)
    target = target.split("(")[0].split(" ")[-1][-40:]
    shapes = []
    if origin is not None:
        for ev in _iter_tensor_metas((*origin.args, *origin.kwargs.values())):
            shapes.append("x".join(str(x) for x in _static(ev.shape)))
            if len(shapes) >= max_shapes:
                break
    return f"{target}[{','.join(shapes)}]" if shapes else target


def _is_multi_output_unpack(snode: BaseSchedulerNode) -> bool:
    """Zero-cost MultiOutput getitem.  Must never hit the structural-key table:
    it shares its origin fx node with the parent extern, so the key collides and
    would return the parent's full runtime."""
    # Imported per call: ``magi_compiler.passes`` imports this module lazily, and
    # a module-level import here would close that cycle.
    from magi_compiler.passes.snode_utils import is_multi_output

    return is_multi_output(snode)


def _structural_key(snode: BaseSchedulerNode) -> tuple | None:
    """A cache key that is identical for isomorphic kernels (same op set + same
    input shapes/dtypes) so repeated layers share one measurement.  Returns None
    when we can't build a stable key (then we don't cache)."""
    parts: list[Any] = []
    for n in snode.get_nodes():
        node = n.node
        if node is None:
            return None
        origin = _fx_node_of(node)
        target = _fx_target_name(origin, node)
        shapes: list[Any] = []
        if origin is not None:
            for ev in _iter_tensor_metas((*origin.args, *origin.kwargs.values())):
                shapes.append((tuple(_static(ev.shape)), str(ev.dtype)))
        parts.append((target, tuple(shapes)))
    return tuple(parts)


def _is_symbolic(s) -> bool:
    # IR layouts hold sympy expressions, e.g. a graph all-to-all over the dynamic sequence dim.
    return isinstance(s, torch.SymInt) or hasattr(s, "node") or (isinstance(s, sympy.Expr) and not s.is_number)


def _static(shape) -> tuple:
    """Cache-key shape.  MUST NOT call ``int()`` on a SymInt -- that adds an
    ``Eq(sym, value)`` guard and specializes the dynamic dim, breaking dynamic
    shape compilation.

    Symbolic dims are keyed by their size hint (guard-free, see
    ``_concrete_size``), tagged "~".  Not by ``str(s)``: dynamo names shape
    symbols differently per rank, so symbol-name keys broke
    ``warm_and_sync``'s cross-rank check and silently fell back to the
    inaccurate analytical estimate.  Hints are rank-identical and stable
    within a compile, so isomorphic kernels share one measurement."""
    out = []
    for s in shape:
        if _is_symbolic(s):
            out.append(("~", _concrete_size(s)))
        else:
            out.append(int(s))
    return tuple(out)


def _concrete_size(s, fallback: int = 1) -> int:
    """A concrete size for building real benchmark inputs, WITHOUT specializing:
    use Inductor's size_hint (reads the hint, adds no guard), or the SymInt's own
    hint outside an Inductor lowering."""
    if not _is_symbolic(s):
        return int(s)
    try:
        sizevars = V.graph.sizevars
        hint = sizevars.optimization_hint if IS_PT_212 else sizevars.size_hint
        return int(hint(s, fallback=fallback))
    except Exception:  # noqa: BLE001
        pass
    if isinstance(s, torch.SymInt):
        if IS_PT_212:
            from torch.fx.experimental.symbolic_shapes import optimization_hint as hint_int
        else:
            from torch.fx.experimental.symbolic_shapes import hint_int

        return hint_int(s, fallback=fallback)
    return fallback


# dtypes with no ``randn`` / ``normal_`` kernel (e.g. float8).  Replay tensors are
# built as fp32 noise then cast -- values only need to be finite for kernel launch;
# the cost model cares about launch time, not numeric fidelity.
_FLOAT8_DTYPES: frozenset = frozenset(
    dt
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu")
    if (dt := getattr(torch, name, None)) is not None
)


def _replay_tensor(shape: tuple, device, dtype) -> torch.Tensor:
    """Concrete replay tensor matching ``shape/device/dtype``.  float8 has no
    ``randn`` kernel -- cast from a float32 draw instead."""
    if dtype in _FLOAT8_DTYPES or "float8" in str(dtype):
        return torch.randn(shape, device=device, dtype=torch.float32).to(dtype)
    if dtype.is_floating_point:
        return torch.randn(shape, device=device, dtype=dtype)
    return torch.zeros(shape, device=device, dtype=dtype)


def _realize_arg(v):
    """fx arg -> concrete replay input: Node(tensor) -> right-shaped tensor from
    size-hints; SymInt -> concrete int; containers -> recursively realized PLAIN
    list/tuple/dict.  Plain matters: the custom-op C++ parser rejects an fx
    immutable_list where ``SymInt[]`` expects List[int] (op would cost 0)."""
    if isinstance(v, torch.fx.Node):
        ev = _traced_value(v)
        if isinstance(ev, torch.Tensor):
            shape = tuple(_concrete_size(s) for s in ev.shape)
            return _replay_tensor(shape, ev.device, ev.dtype)
        if _is_symbolic(ev) or isinstance(ev, int):
            return _concrete_size(ev)  # a Node carrying a scalar -> concrete hint
        return v
    if _is_symbolic(v):
        return _concrete_size(v)
    if isinstance(v, (list, tuple)):
        realized = [_realize_arg(x) for x in v]
        return type(v)(realized) if type(v) in (list, tuple) else list(realized)
    if isinstance(v, dict):
        return {k: _realize_arg(x) for k, x in v.items()}
    return v


def _extern_replay_inputs(snode: ExternKernelSchedulerNode) -> tuple[Any, tuple, dict] | None:
    """``(target, args, kwargs)`` this extern replays with, or None."""
    fx_node = _fx_node_of(snode.node)
    if fx_node is None:
        return None
    return fx_replay_inputs(fx_node)


def fx_replay_inputs(fx_node: torch.fx.Node) -> tuple[Any, tuple, dict]:
    """``(target, args, kwargs)`` an fx node's op replays with.

    Replay inputs: generic ``_realize_arg``, then an optional same-signature
    hook (``materialize_inputs``) that rebuilds value-consistent metadata.
    """
    target = fx_node.target
    args = tuple(_realize_arg(a) for a in fx_node.args)
    kwargs = {k: _realize_arg(v) for k, v in fx_node.kwargs.items()}
    args, kwargs = apply_materialize_inputs(get_materialize_inputs_hook(_op_name(target)), args, kwargs)
    return target, args, kwargs


def _value_signature(value) -> Any:
    """Floating tensors are noise (shape/dtype only); integer tensors are metadata
    that can steer a collective, so their bytes count too."""
    if isinstance(value, torch.Tensor):
        meta = (tuple(value.shape), str(value.dtype))
        return meta if value.is_floating_point() else meta + (hashlib.sha1(value.cpu().numpy().tobytes()).hexdigest(),)
    if isinstance(value, (list, tuple)):
        return tuple(_value_signature(v) for v in value)
    return value


def _replay_key(snode: BaseSchedulerNode) -> tuple | None:
    """Key from the inputs a hooked extern replays with, or None (no hook / unbuildable)."""
    origin = _fx_node_of(snode.node) if isinstance(snode, ExternKernelSchedulerNode) else None
    if origin is None or get_materialize_inputs_hook(_op_name(origin.target)) is None:
        return None
    try:
        with _shapeenv_sandbox(), _suppress_guards():
            target, args, kwargs = _extern_replay_inputs(snode)
            return ("replay", _op_name(target), _value_signature((args, sorted(kwargs.items()))))
    # A failing hook is usually a hook bug, and its structural key may differ across ranks.
    except Exception:  # noqa: BLE001
        magi_logger.warning(
            "replay key unavailable for %s; falling back to its structural key, which ranks may not share",
            snode.get_name(),
            exc_info=True,
        )
        return None


def _extern_replay_fn(snode: ExternKernelSchedulerNode):
    """A callable that runs this extern's aten op on rebuilt inputs, or None."""
    inputs = _extern_replay_inputs(snode)
    if inputs is None:
        return None
    return eager_replay_fn(*inputs)


def eager_replay_fn(target, args: tuple, kwargs: dict):
    """A callable that runs ``target`` on ``args``/``kwargs``.

    Replayed eagerly, decoupled from the enclosing compile:
    * dynamo.disable + force_eager: an op whose impl contains torch.compile'd
      regions would otherwise compile them mid-compile (dynamo.disable alone
      does not stop that), and the exit of that compile clears the enclosing
      one's pt2 compile events, failing it; we want the eager kernel time.
    * no_grad: match the inference forward -- some ops branch on
      torch.is_grad_enabled() into incompatible paths.
    """

    @torch._dynamo.disable
    def _call():
        with torch.compiler.set_stance("force_eager"):
            return target(*args, **kwargs)

    def fn():
        with torch.no_grad():
            return _call()

    return fn


def _argument_bytes(snode: BaseSchedulerNode) -> int:
    """Bytes in this kernel's tensor arguments, from the fx node's metas."""
    origin = _fx_node_of(snode.node)
    if origin is None:
        return 0
    nbytes = 0
    for example_value in _iter_tensor_metas((*origin.args, *origin.kwargs.values())):
        numel = 1
        for s in _static(example_value.shape):
            numel *= s[1] if isinstance(s, tuple) else s
        nbytes += numel * example_value.dtype.itemsize
    return nbytes


_DRAM_FLOOR_SLACK = 0.5
"""Heuristic warning threshold, allowing headroom for partial reads and L2 hits.
Observed replay failures were about 100x low; this is not a strict timing bound.
"""


def _warn_below_memory_time_floor(snode: BaseSchedulerNode, ns: float) -> None:
    """Warn on suspicious replay timing without changing the estimate.
    Value-dependent work may need materialize_inputs to avoid benchmarking an early exit.
    """
    from torch._inductor.utils import get_gpu_dram_gbps

    nbytes = _argument_bytes(snode)
    dram_bandwidth_gbps = max(1.0, float(get_gpu_dram_gbps()))
    floor_ns = nbytes / dram_bandwidth_gbps  # bytes / (GB/s) == ns
    if floor_ns <= 0.0 or ns >= floor_ns * _DRAM_FLOOR_SLACK:
        return
    magi_logger.warning(
        "profiling: %s suspicious replay %.1fus; arguments=%.0f MiB, DRAM estimate=%.1fus at %.0f GB/s. "
        "Check value-dependent inputs and materialize_inputs.",
        _snode_label(snode),
        ns / 1e3,
        nbytes / 2**20,
        floor_ns / 1e3,
        dram_bandwidth_gbps,
    )


def _measure_extern(snode: ExternKernelSchedulerNode, fixed_iters: bool = False) -> float:
    """Time an extern (matmul / custom-op) snode by replaying its aten op.

    ``fixed_iters=True``: constant iteration count with CUDA events instead of the
    duration-adaptive benchmarker.  Required for ops with an INTERNAL collective
    (CP all_to_all inside attention/MoE): adaptive iteration counts differ per rank
    -> NCCL count mismatch -> deadlock."""
    fn = _extern_replay_fn(snode)
    if fn is None:
        # Never report 0: an unreplayable op is unknown, not free, and a silent 0
        # makes the overlap pass treat a real kernel as a gap it can hoist across.
        raise RuntimeError(f"{snode.get_name()}: no replayable fx node, cannot measure")
    if fixed_iters:
        return _time_fixed(fn)
    fn()  # warmup / correctness
    return benchmarker.benchmark_gpu(fn) * 1e6  # ms -> ns


def _time_fixed(fn, warmup: int = 3, iters: int = 10) -> float:
    """CUDA-event timing over a FIXED iteration count, in nanoseconds.

    Fixed, not adaptive: anything that issues a collective must issue the same
    number of them on every rank, or the NCCL counts diverge and the ranks
    deadlock inside what is supposed to be a measurement.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) / iters) * 1e6  # ms/iter -> ns


def _op_name(target) -> str:
    """Overload-qualified op name (e.g. 'mylib::attn_cp'), or '' for
    a non-op target.  Used to look ops up in the benchmark-input registry."""
    name = getattr(target, "name", None)
    if callable(name):
        try:
            return name()  # OpOverload.name() -> 'ns::op'
        except Exception:  # noqa: BLE001
            return ""
    return ""


def _extern_has_internal_collective(snode: BaseSchedulerNode) -> bool:
    """Ops registered via ``register_materialize_inputs`` are treated as
    issuing an internal collective and must be measured with fixed iterations
    under a barrier."""
    node = snode.node
    origin = node.get_origin_node() if node is not None else None
    target = origin.target if origin is not None else None
    return op_has_internal_collective(_op_name(target)) if target is not None else False


# ---- collective (weight all-gather) benchmarking --------------------------
_WAIT_TENSOR_OP = torch.ops._c10d_functional.wait_tensor.default


def _leaf_collective(snode: BaseSchedulerNode) -> ir.ExternKernel | None:
    """The underlying _CollectiveKernel IR node (unwraps GroupedSchedulerNode)."""
    from torch._inductor.utils import is_collective

    from magi_compiler.passes.snode_utils import iter_ir_nodes

    return next((node for node in iter_ir_nodes(snode) if is_collective(node)), None)


def _collective_spec(node: ir.ExternKernel):
    """(op_overload, group_name, group_size, [(shape, dtype, device), ...], split_sizes) for a
    collective IR node, or None if it isn't a benchmarkable all-gather or all-to-all.

    ``split_sizes`` is ``(output_split_sizes, input_split_sizes)`` for an all-to-all, ``()`` otherwise."""
    # TODO: support more graph collectives than AG / AG_COALESCED / all_to_all_single.
    from magi_compiler.passes.snode_utils import ALL_TO_ALL_OP, LINK_COLLECTIVE_OPS

    op = node.op_overload
    if op not in LINK_COLLECTIVE_OPS:
        return None
    group_name = node.constant_args[-1]  # (..., group_size | split sizes, group_name)
    from torch.distributed.distributed_c10d import _get_group_size_by_name

    group_size = _get_group_size_by_name(group_name)
    specs = []
    for inp in node.inputs:
        shape = tuple(_concrete_size(s) for s in inp.layout.size)
        specs.append((shape, inp.layout.dtype, inp.layout.device))
    split_sizes: tuple = ()
    if op is ALL_TO_ALL_OP:
        # Lowering flattens both split-size lists into constant_args, one entry per rank each.
        flat_split_sizes = [_concrete_size(s) for s in node.constant_args[:-1]]
        assert len(flat_split_sizes) == 2 * group_size, f"unexpected all_to_all_single args {node.constant_args}"
        split_sizes = (tuple(flat_split_sizes[:group_size]), tuple(flat_split_sizes[group_size:]))
    return op, group_name, group_size, specs, split_sizes


def _leaf_ce_ag(snode: BaseSchedulerNode) -> ir.ExternKernel | None:
    """The copy-engine gather IR node inside ``snode``, or None.

    It is an ordinary FallbackKernel, not a ``_CollectiveKernel``, so none of
    Inductor's collective predicates see it.
    """
    # Imported per call, like ``_is_h2d_load``: a module-level import would close
    # the ``magi_compiler.passes`` import cycle.
    from magi_compiler.passes.snode_utils import is_ce_ag_ir, iter_ir_nodes

    return next((node for node in iter_ir_nodes(snode) if is_ce_ag_ir(node)), None)


def _ce_ag_spec(node: ir.ExternKernel):
    """(shapes, dtype, group_size, group_name). Use ``constant_args``; ``get_origin_node()`` is unset and would cost 0."""
    args = node.constant_args
    if not args or len(args) < 2:
        return None
    group_size, group_name = args[-2:]
    ins = list(node.inputs)
    if not ins:
        return None
    shapes = tuple(tuple(_concrete_size(s) for s in inp.layout.size) for inp in ins)
    return shapes, ins[0].layout.dtype, int(group_size), str(group_name)


def _ce_ag_launch_wait(snode: BaseSchedulerNode):
    """``(launch, wait)`` replaying a copy-engine gather, or None.

    Split in two rather than one fused closure so the cost model can time
    ``wait(launch())`` as a unit.
    """
    from magi_compiler.symm_mem import find_shard_by_layout

    node = _leaf_ce_ag(snode)
    spec = _ce_ag_spec(node) if node is not None else None
    if spec is None:
        return None
    shapes, dtype, group_size, group_name = spec
    shards = [find_shard_by_layout(shape, dtype) for shape in shapes]
    if any(s is None for s in shards):
        magi_logger.warning(
            "No registered symmetric shard with layout %s/%s; the copy-engine gather keeps its "
            "analytical cost and its overlap window may be mis-sized",
            shapes,
            dtype,
        )
        return None
    from magi_compiler.passes.snode_utils import is_ce_ag_coalesced_ir
    from magi_compiler.symm_mem.all_gather import CE_ALL_GATHER, CE_ALL_GATHER_COALESCED

    if is_ce_ag_coalesced_ir(node):
        op = CE_ALL_GATHER_COALESCED
        return (lambda: op(shards, group_size, group_name)), lambda outs: [_WAIT_TENSOR_OP(o) for o in outs]
    return (lambda: CE_ALL_GATHER(shards[0], group_size, group_name)), _WAIT_TENSOR_OP


def _measure_ce_ag(snode: BaseSchedulerNode) -> float:
    """Time ``wait(launch())``. Launch-only is ~3us CPU issue; copies run on a side stream."""
    pair = _ce_ag_launch_wait(snode)
    if pair is None:
        return 0.0
    launch, wait = pair
    return _time_fixed(lambda: wait(launch()))


def _ce_ag_label(snode: BaseSchedulerNode) -> str:
    node = _leaf_ce_ag(snode)
    spec = _ce_ag_spec(node) if node is not None else None
    if spec is None:
        return _snode_label(snode)
    shapes, _dtype, group_size, _gn = spec
    shape0 = "x".join(str(x) for x in shapes[0])
    if len(shapes) > 1:
        return f"ce_all_gather_coalesced(ws={group_size},n={len(shapes)},{shape0})"
    return f"ce_all_gather(ws={group_size},{shape0})"


def _collective_label(snode: BaseSchedulerNode) -> str:
    """Readable identity of a collective: op name, world size, #inputs + first shape."""
    node = _leaf_collective(snode)
    spec = _collective_spec(node) if node is not None else None
    if spec is None:
        return _snode_label(snode)
    op, _group, group_size, specs, _split_sizes = spec
    shape0 = "x".join(str(x) for x in specs[0][0]) if specs else "?"
    op_name = str(op).removeprefix("_c10d_functional.").removesuffix(".default")
    return f"{op_name}(ws={group_size},n={len(specs)},{shape0})"


def _nccl_launch_wait(snode: BaseSchedulerNode):
    """``(launch, wait)`` replaying a functional all-gather or all-to-all, or None.

    The replay dispatches like the graph's own call, so it times whichever kernel backs the op."""
    node = _leaf_collective(snode)
    spec = _collective_spec(node) if node is not None else None
    if spec is None:
        return None
    from magi_compiler.passes.snode_utils import ALL_TO_ALL_OP, COALESCED_ALL_GATHER_OP

    op, group_name, group_size, specs, split_sizes = spec
    ins = [torch.empty(shape, dtype=dt, device=dev) for shape, dt, dev in specs]
    if op is COALESCED_ALL_GATHER_OP:
        return (lambda: op(ins, group_size, group_name), lambda outs: [_WAIT_TENSOR_OP(o) for o in outs])
    if op is ALL_TO_ALL_OP:
        output_split_sizes, input_split_sizes = split_sizes
        return (lambda: op(ins[0], list(output_split_sizes), list(input_split_sizes), group_name)), _WAIT_TENSOR_OP
    return (lambda: op(ins[0], group_size, group_name)), _WAIT_TENSOR_OP


def _measure_collective_op(snode: BaseSchedulerNode) -> float:
    """Replay the functional collective (+wait) on real tensors and time it."""
    pair = _nccl_launch_wait(snode)
    if pair is None:
        return 0.0
    launch, wait = pair
    return _time_fixed(lambda: wait(launch()))


def measure_shared_keys_in_lockstep(
    measure_by_key_repr: Mapping[str, Callable[[], tuple[float, bool]]], group, world_size: int
) -> tuple[dict[str, float], set[str]]:
    """Measure the keys every rank holds, one at a time between barriers, in a rank-identical order.

    ``measure_by_key_repr`` maps a rank-comparable key to a callable returning
    ``(ns, measured)``, ``measured`` False when it fell back to an estimate.
    Returns each shared key's slowest rank's ns, and the keys some rank really
    measured.  Every rank calls this together, so a collective among the keys
    issues the same NCCL calls everywhere.
    """
    import torch.distributed as dist

    key_reprs_by_rank: list = [None] * world_size
    dist.all_gather_object(key_reprs_by_rank, sorted(measure_by_key_repr), group=group)
    shared_reprs = sorted(set(key_reprs_by_rank[0]).intersection(*key_reprs_by_rank[1:]))

    local_ns_by_repr: dict[str, float] = {}
    measured_reprs: list[str] = []
    for key_repr in shared_reprs:
        dist.barrier(group=group)
        local_ns_by_repr[key_repr], measured = measure_by_key_repr[key_repr]()
        if measured:
            measured_reprs.append(key_repr)
        dist.barrier(group=group)

    results_by_rank: list = [None] * world_size
    dist.all_gather_object(results_by_rank, (local_ns_by_repr, measured_reprs), group=group)
    slowest_ns_by_repr = {
        key_repr: max(ns_by_repr[key_repr] for ns_by_repr, _ in results_by_rank) for key_repr in shared_reprs
    }
    measured_somewhere = {key_repr for _, reprs in results_by_rank for key_repr in reprs}
    return slowest_ns_by_repr, measured_somewhere


class SnodeProfilingRuntimeEstimator:
    """Callable ``snode -> ns`` (see module docstring).  Never raises -- any
    measurement failure falls back to the analytical estimate."""

    def __init__(self, sync_across_ranks: bool = False) -> None:
        # op -> time table, keyed by structural identity (see module docstring).
        self._table: dict[tuple, ProfileEntry] = {}
        self.n_measured = 0
        self.n_cache_hits = 0
        # True (profile_sync): SnodeCostProfile calls warm_and_sync() to reconcile
        # costs across ranks.
        self._sync_across_ranks = sync_across_ranks
        # Transient {key -> representative snode} for warm_and_sync re-measurement.
        # Kept OFF ProfileEntry: snodes hold unpicklable FakeTensors and the entry
        # is pickled into the fx-graph cache key.
        self._key_snode: dict = {}
        self._profile_key_by_structural_key: dict = {}  # structural -> table key; replay inputs are full-size

    def __deepcopy__(self, memo):
        # Config serialization deepcopies the pass list; return a clean instance.
        new = SnodeProfilingRuntimeEstimator(sync_across_ranks=self._sync_across_ranks)
        memo[id(self)] = new
        return new

    @property
    def sync_across_ranks(self) -> bool:
        return self._sync_across_ranks

    # Backward-compat alias: some callers/tests read `.table`.
    @property
    def table(self) -> "dict[tuple, ProfileEntry]":
        return self._table

    def warm_and_sync(self) -> int:
        """Rank-lockstep re-measurement of table entries shared across ranks.

        Steps:
          1-2. ``measure_shared_keys_in_lockstep``: lockstep-measure the INTERSECTION
             (keys present on every rank, in a rank-identical sorted order) and
             max-reduce the measured ns maps;
          3. for keys unique to this rank: keep the local measurement if the op has
             no (internal) collective; otherwise fall back to analytical (solo NCCL
             replay would hang).

        Full key-set identity is NOT required: per-rank tables may diverge on
        rank-local compute, but shared kernels remain isomorphic and are still
        lockstep-measured.  Returns #entries whose cost changed.

        With a single rank there is nobody to desync, so the deferred entries are
        simply measured in place -- otherwise they would keep their analytical
        seed for good."""
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
            return self._measure_deferred_locally()
        world_size = dist.get_world_size()
        group = get_cpu_gloo_group()

        key_reprs = sorted(repr(k) for k in self._table)
        all_key_reprs: list = [None] * world_size
        dist.all_gather_object(all_key_reprs, key_reprs, group=group)

        # Only keys every rank holds a stashed snode for: measuring a collective when
        # one rank has no snode (keeps prior ns without issuing NCCL) desyncs the rest.
        merged, measured_reprs = measure_shared_keys_in_lockstep(
            {repr(k): functools.partial(self._measure_one, snode) for k, snode in self._key_snode.items()}, group, world_size
        )

        if any(kr != all_key_reprs[0] for kr in all_key_reprs[1:]):
            ref = set(all_key_reprs[0] or [])
            mine = set(key_reprs)
            magi_logger.warning(
                "warm_and_sync: cross-rank profiling key sets DIFFER (counts per rank: %s; "
                "this rank vs rank0 -- missing %d, extra %d). Lockstep-measuring the "
                "intersection (%d shared keys with snodes on every rank); rank-local "
                "keys stay local-measured (or analytical if they issue a collective).",
                [len(kr or []) for kr in all_key_reprs],
                len(ref - mine),
                len(mine - ref),
                len(merged),
            )

        n = 0
        for k, e in self._table.items():
            if repr(k) in measured_reprs:
                e.measured = True
                m = merged.get(repr(k))
                if m is not None and m != e.ns:
                    e.ns = m
                    n += 1
                continue
            # Rank-local key (not in the all-rank intersection): cannot lockstep
            # measure.  Keep the warmup measurement for pure compute; degrade
            # collective / internal-collective ops to analytical (solo replay hangs).
            snode = self._key_snode.get(k)
            if snode is not None and _needs_lockstep_measure(snode):
                ns = analytical_runtime_ns(snode)
                if ns != e.ns:
                    n += 1
                e.ns = ns
                e.measured = False
        self._key_snode.clear()  # drop snode refs (unpicklable) once sync is done
        return n

    def _measure_deferred_locally(self) -> int:
        changed_entry_count = 0
        for profile_key, snode in self._key_snode.items():
            entry = self._table.get(profile_key)
            if entry is None:
                continue
            ns, was_measured = self._measure_one(snode)
            if not was_measured:
                continue
            entry.measured = True
            if ns != entry.ns:
                entry.ns = ns
                changed_entry_count += 1
        self._key_snode.clear()
        return changed_entry_count

    def _measure_one(self, snode: BaseSchedulerNode) -> tuple[float, bool]:
        """Lockstep-safe single measurement (fixed iters for anything containing a
        collective).  Never raises; returns ``(ns, measured)`` so the caller can
        tell a real timing from the analytical fallback."""
        try:
            if _leaf_ce_ag(snode) is not None:
                return _measure_ce_ag(snode), True
            if contains_collective(snode):
                return _measure_collective_op(snode), True
            if isinstance(snode, ExternKernelSchedulerNode):
                fixed = _extern_has_internal_collective(snode)
                with _shapeenv_sandbox(), _suppress_guards():
                    ns = _measure_extern(snode, fixed_iters=fixed)
                _warn_below_memory_time_floor(snode=snode, ns=ns)
                self.n_measured += 1
                return ns, True
            return self._measure(snode), True
        except BaseException as exc:  # noqa: BLE001
            # Every rank: a fallback on some ranks only skips collectives the others still issue.
            magi_logger.warning(
                "warm/sync measure fell back to analytical for %s: %r", snode.get_name(), exc, rank="all", exc_info=True
            )
            return analytical_runtime_ns(snode), False

    def summary(self) -> str:
        """One line per distinct op + a machine-parseable ``ESTLINE`` tag
        (kind|label|per_call_us|calls|total_us|measured) for diffing against an
        nsys trace.

        The per-kind totals are what an nsys trace is actually comparable to, so
        they are spelled out rather than left to be re-summed by hand.  They
        cover every cost query this process made: one estimator serves every
        graph it compiles, so a model compiled twice reports twice the work of
        one forward.
        """
        lines = []
        total_ns_by_kind: dict[str, float] = {}
        calls_by_kind: dict[str, int] = {}
        for e in self._table.values():
            total_ns_by_kind[e.kind] = total_ns_by_kind.get(e.kind, 0.0) + e.ns * (e.reuse_count + 1)
            calls_by_kind[e.kind] = calls_by_kind.get(e.kind, 0) + e.reuse_count + 1
        for e in sorted(self._table.values(), key=lambda e: -e.ns * (e.reuse_count + 1)):
            calls = e.reuse_count + 1  # first encounter + reuses
            per_us = e.ns / 1e3
            total_us = per_us * calls
            meas = "measured" if e.measured else "analytical"
            lines.append(f"  [{e.kind:10}] {e.label:<48} {per_us:9.2f}us/call x{calls:<4} " f"= {total_us:11.2f}us  ({meas})")
            # grep-friendly: ESTLINE|kind|label|per_call_us|calls|total_us|measured
            lines.append(f"  ESTLINE|{e.kind}|{e.label}|{per_us:.3f}|{calls}|{total_us:.3f}|{meas}")
        totals_summary = ", ".join(
            f"{kind}={ns / 1e6:.1f}ms over {calls_by_kind[kind]} call(s)" for kind, ns in sorted(total_ns_by_kind.items())
        )
        return (
            f"profile table: {len(self._table)} distinct ops, "
            f"{self.n_measured} measured, {self.n_cache_hits} reuses; "
            f"cumulative estimate {totals_summary}\n" + "\n".join(lines)
        )

    def estimate_without_reuse_count(self, snode: BaseSchedulerNode) -> float:
        """``self(snode)`` without counting it as a reuse: for re-reading a cost
        that ``warm_and_sync`` may have changed, so ``summary()`` still reports
        one call per snode."""
        return self._estimate_runtime_ns(snode=snode, count_reuse=False)

    def _cached_runtime_ns(self, entry: ProfileEntry, *, count_reuse: bool) -> float:
        if count_reuse:
            entry.reuse_count += 1
            self.n_cache_hits += 1
        return entry.ns

    def _estimate_collective_runtime_ns(
        self,
        snode: BaseSchedulerNode,
        *,
        key: tuple,
        kind: str,
        label_fn: Callable[[BaseSchedulerNode], str],
        count_reuse: bool,
        measure_local_runtime_ns: Callable[[BaseSchedulerNode], float] | None = None,
    ) -> float:
        entry = self._table.get(key)
        if entry is not None:
            return self._cached_runtime_ns(entry=entry, count_reuse=count_reuse)
        entry = ProfileEntry(ns=analytical_runtime_ns(snode), kind=kind, label=label_fn(snode), measured=False)
        self._table[key] = entry
        if self._sync_across_ranks:
            self._key_snode[key] = snode  # warm_and_sync replaces the analytical seed in rank-lockstep.
        elif measure_local_runtime_ns is not None:
            entry.ns = measure_local_runtime_ns(snode)
            entry.measured = True
            self.n_measured += 1
        return entry.ns

    def __call__(self, snode: BaseSchedulerNode) -> float:
        return self._estimate_runtime_ns(snode=snode, count_reuse=True)

    def _estimate_runtime_ns(self, snode: BaseSchedulerNode, *, count_reuse: bool) -> float:
        # A wait_tensor kernel itself takes ~0 time (the collective's cost is
        # attributed to the launch); keep it analytical (returns 0).
        if contains_wait(snode) and not contains_collective(snode):
            return analytical_runtime_ns(snode)

        # A load is never replayed: in sync mode that would issue H2D copies in lockstep.
        from magi_compiler.passes.snode_utils import is_h2d_load

        if _is_multi_output_unpack(snode) or is_h2d_load(snode):
            return 0.0

        ce_gather = _leaf_ce_ag(snode)
        if ce_gather is not None:
            spec = _ce_ag_spec(ce_gather)
            if spec is None:
                return analytical_runtime_ns(snode)
            shapes, dtype, group_size, _gn = spec
            ckey = ("ce_ag", group_size, shapes, str(dtype))
            return self._estimate_collective_runtime_ns(
                snode=snode,
                key=ckey,
                kind="ce_ag",
                label_fn=_ce_ag_label,
                count_reuse=count_reuse,
                measure_local_runtime_ns=_measure_ce_ag,
            )

        if contains_collective(snode):
            cnode = _leaf_collective(snode)
            spec = _collective_spec(cnode) if cnode is not None else None
            if spec is None:
                return analytical_runtime_ns(snode)
            op, _group_name, group_size, specs, _split_sizes = spec
            shape_key = tuple((tuple(shape), str(dt)) for shape, dt, _dev in specs)
            # No all-to-all split sizes: they are rank-local, so one key could name different exchanges
            # on different ranks, and warm_and_sync would replay those mismatched exchanges together.
            ckey = ("collective", str(op), group_size, shape_key)
            # NCCL stays analytical outside profile_sync; only CE supports local measurement here.
            return self._estimate_collective_runtime_ns(
                snode=snode, key=ckey, kind="collective", label_fn=_collective_label, count_reuse=count_reuse
            )

        is_extern = isinstance(snode, ExternKernelSchedulerNode)

        # Extern replay is ShapeEnv-isolated -> safe with free symbols; fused
        # Triton (benchmark_fused_nodes) would specialize the dynamic dim, so it
        # stays analytical while the graph is dynamic.
        # TODO: measure fused Triton on dynamic graphs the way externs are
        # replayed -- run the generated kernel on size-hint tensors inside a
        # sandbox that cannot leak Eq(sym, hint) into the live ShapeEnv.
        # benchmark_fused_nodes is unsafe here; eager-replay of the original
        # aten.sin/add/... would time the unfused launches, not the fused kernel.
        if not is_extern and _graph_has_free_symbols():
            return analytical_runtime_ns(snode)

        # op -> time table: profile a distinct key once, reuse afterwards.
        key = self._table_key(snode)
        if key is not None:
            entry = self._table.get(key)
            if entry is not None:
                return self._cached_runtime_ns(entry=entry, count_reuse=count_reuse)

        # Internal collectives must never be replayed by the rank-local adaptive benchmarker.
        # Sync mode can re-measure them in lockstep; local mode keeps the analytical cost.
        if is_extern and _extern_has_internal_collective(snode):
            ns = analytical_runtime_ns(snode)
            if key is not None:
                self._table[key] = ProfileEntry(ns=ns, kind="extern", label=_snode_label(snode), measured=False)
                if self._sync_across_ranks:
                    self._key_snode[key] = snode
            return ns

        # First encounter -> measure; any failure falls back to analytical
        # (measuring must never break compilation).
        measured = True
        try:
            ns = self._measure_extern_safe(snode) if is_extern else self._measure(snode)
            if is_extern:
                _warn_below_memory_time_floor(snode=snode, ns=ns)
        except BaseException as exc:  # noqa: BLE001
            magi_logger.debug("Profiling estimator fell back to analytical for %s: %s", snode.get_name(), exc)
            ns = analytical_runtime_ns(snode)
            measured = False

        if key is not None:
            kind = "extern" if is_extern else "compute"
            label = _snode_label(snode)
            self._table[key] = ProfileEntry(ns=ns, kind=kind, label=label, measured=measured)
            if self._sync_across_ranks:  # stash a representative snode for warm_and_sync
                self._key_snode[key] = snode
            magi_logger.debug(
                "profile[%s] %s -> %.2fus%s", kind, label, ns / 1e3, "" if measured else " (analytical fallback)"
            )
        return ns

    def _table_key(self, snode: BaseSchedulerNode) -> tuple | None:
        structural_key = _structural_key(snode)
        if structural_key is not None and structural_key not in self._profile_key_by_structural_key:
            self._profile_key_by_structural_key[structural_key] = _replay_key(snode) or structural_key
        return self._profile_key_by_structural_key.get(structural_key)

    def _measure_extern_safe(self, snode: BaseSchedulerNode) -> float:
        with _shapeenv_sandbox(), _suppress_guards():
            ns = _measure_extern(snode)
        self.n_measured += 1
        return ns

    def _measure(self, snode: BaseSchedulerNode) -> float:
        # Benchmarking at hinted concrete shapes must not leak Eq(sym, hint)
        # guards/replacements into the live ShapeEnv (would specialize the dynamic
        # dim): suppress guards + snapshot/restore the mutable state.
        with _shapeenv_sandbox(), _suppress_guards():
            return self._measure_inner(snode)

    def _measure_inner(self, snode: BaseSchedulerNode) -> float:
        try:
            if isinstance(snode, ExternKernelSchedulerNode):
                self.n_measured += 1
                return _measure_extern(snode)
            scheduler = V.graph.scheduler
            nodes = list(snode.get_nodes()) if isinstance(snode, FusedSchedulerNode) else [snode]
            ms, _ = scheduler.benchmark_fused_nodes(nodes)
            self.n_measured += 1
            return ms * 1e6
        except Exception as exc:  # noqa: BLE001
            magi_logger.debug("Profiling estimator fell back to analytical for %s: %s", snode.get_name(), exc)
            return analytical_runtime_ns(snode)


def _needs_lockstep_measure(snode: BaseSchedulerNode) -> bool:
    """True if replaying this snode alone would issue a collective (hang without
    peer ranks).  Shared keys are measured under barriers; rank-local ones must
    fall back to analytical instead."""
    if contains_collective(snode):
        return True
    return isinstance(snode, ExternKernelSchedulerNode) and _extern_has_internal_collective(snode)


def analytical_runtime_ns(snode: BaseSchedulerNode) -> float:
    """Inductor's static estimate, or 0 for a node it cannot estimate."""
    try:
        return snode.get_estimated_runtime()
    except Exception:  # noqa: BLE001
        return 0.0


def _graph_has_free_symbols() -> bool:
    """True if the compile still has dynamic (symbolic) shapes -- any symbol with
    a non-singleton range that is not yet a constant replacement."""
    try:
        shape_env = V.graph.sizevars.shape_env
    except Exception:  # noqa: BLE001
        return False
    if shape_env is None:
        return False
    try:
        replacements = getattr(shape_env, "replacements", {})
        for sym, vr in shape_env.var_to_range.items():
            if sym in replacements:
                continue  # already specialized to a constant
            lower, upper = vr.lower, vr.upper
            # int_oo / unbounded upper -> definitely dynamic.  Guard the compare.
            try:
                same = bool(lower == upper)
            except Exception:  # noqa: BLE001
                same = False
            if not same:
                return True
    except Exception:  # noqa: BLE001
        # Cannot prove static -> assume dynamic (safe: fall back to analytical).
        return True
    return False


def _suppress_guards():
    """Suppress ShapeEnv guard creation during benchmarking (no-op without a
    live ShapeEnv)."""
    from contextlib import nullcontext

    try:
        shape_env = V.graph.sizevars.shape_env
        if shape_env is not None:
            return shape_env.suppress_guards()
    except Exception:  # noqa: BLE001
        pass
    return nullcontext()


# ShapeEnv mutable fields a benchmark could pollute with an `s -> hint`
# specialization; snapshotted/restored by _shapeenv_sandbox.
_SHAPEENV_STATE_FIELDS = (
    "guards",
    "axioms",
    "replacements",
    "replacements_slocs",
    "var_to_range",
    "deferred_runtime_asserts",
    "num_deferred_runtime_asserts",
    "specializations",
)


class _shapeenv_sandbox:
    """Snapshot the live ShapeEnv's specialization state on enter, restore on
    exit, so a benchmark at hinted concrete shapes cannot leak an
    ``Eq(sym, hint)`` replacement/guard into the real compile."""

    def __init__(self) -> None:
        self._env = None
        self._saved: dict = {}

    def __enter__(self):
        try:
            self._env = V.graph.sizevars.shape_env
        except Exception:  # noqa: BLE001
            self._env = None
        if self._env is None:
            return self
        import copy

        for f in _SHAPEENV_STATE_FIELDS:
            if hasattr(self._env, f):
                val = getattr(self._env, f)
                try:
                    self._saved[f] = copy.copy(val) if isinstance(val, (dict, list, set)) else val
                except Exception:  # noqa: BLE001
                    pass
        return self

    def __exit__(self, *exc):
        if self._env is None:
            return False
        for f, val in self._saved.items():
            try:
                setattr(self._env, f, val)
            except Exception:  # noqa: BLE001
                pass
        return False
