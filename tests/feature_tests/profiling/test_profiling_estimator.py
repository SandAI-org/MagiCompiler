# Copyright (c) 2025 SandAI. All Rights Reserved.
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

"""Unit tests for the profiling runtime estimator
(``magi_compiler.profiling.runtime_estimator``): the arg-realizer, the cache-key
shape helper, the estimator's memoization/deepcopy, the extern replay measure,
and the copy-engine gather branch.
"""

import copy
import os

import pytest
import torch
import torch.fx as fx
from torch._inductor import ir
from torch._inductor.scheduler import (
    ExternKernelSchedulerNode,
    ForeachKernelSchedulerNode,
    FusedSchedulerNode,
    GroupedSchedulerNode,
)
from torch.fx.immutable_collections import immutable_list

from magi_compiler.profiling import ProfilingRuntimeEstimator
from magi_compiler.profiling import runtime_estimator as re_mod
from magi_compiler.profiling.runtime_estimator import (
    ProfileEntry,
    _ce_ag_label,
    _ce_ag_launch_wait,
    _ce_ag_spec,
    _leaf_ce_ag,
    _measure_ce_ag,
    _measure_extern,
    _realize_arg,
    _static,
    _warn_below_memory_time_floor,
)
from magi_compiler.utils.envs import TORCH_VERSION

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


# ---------------------------------------------------------------------------
# _realize_arg  -- fx args -> concrete replay inputs
# ---------------------------------------------------------------------------
def _node_with_val(val):
    """A bare fx.Node carrying ``val`` as meta['val'] (no graph needed for realize)."""
    g = fx.Graph()
    n = g.placeholder("p")
    n.meta["val"] = val
    return n


@requires_cuda
def test_realize_tensor_node_builds_matching_tensor():
    dev = torch.cuda.current_device()
    node = _node_with_val(torch.empty(4, 8, device=dev, dtype=torch.bfloat16))
    out = _realize_arg(node)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (4, 8)
    assert out.dtype == torch.bfloat16
    assert out.device.type == "cuda"


@requires_cuda
def test_realize_float8_tensor_does_not_raise():
    """float8 has no ``randn`` kernel; replay must cast from float32 noise so fp8
    custom-op / SmoothQuant GEMM measurement does not silently fall back to 0."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn not available")
    dev = torch.cuda.current_device()
    node = _node_with_val(torch.empty(4, 8, device=dev, dtype=torch.float8_e4m3fn))
    out = _realize_arg(node)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (4, 8)
    assert out.dtype == torch.float8_e4m3fn
    assert out.device.type == "cuda"
    assert torch.isfinite(out.float()).all()


def test_realize_scalar_int_node():
    node = _node_with_val(16)  # a Node carrying a plain int scalar
    assert _realize_arg(node) == 16


def test_realize_immutable_list_of_int_nodes_to_plain_list():
    """The grouped-linear m_splits case: immutable_list of Node(int) -> plain list[int]
    (the strict List[int] C++ check rejects immutable_list / symbolic elements)."""
    elems = immutable_list([_node_with_val(16), _node_with_val(16), _node_with_val(16)])
    out = _realize_arg(elems)
    assert type(out) is list  # NOT immutable_list
    assert out == [16, 16, 16]
    assert all(type(x) is int for x in out)


def test_realize_plain_containers_preserved():
    assert _realize_arg([1, 2, 3]) == [1, 2, 3]
    assert type(_realize_arg((1, 2))) is tuple
    assert _realize_arg({"a": 1}) == {"a": 1}
    # non-node scalars pass through
    assert _realize_arg(3.5) == 3.5


# ---------------------------------------------------------------------------
# _static  -- cache-key shape (symbolic dims stringified, never int()'d)
# ---------------------------------------------------------------------------
def test_static_concrete_dims_are_ints():
    assert _static((4, 8, 16)) == (4, 8, 16)


class _FakeSym:
    """Mimics a torch.SymInt: ``_is_symbolic()`` keys on having a ``.node``."""

    node = object()

    def __init__(self, name="s7", hint=None):
        self._name = name
        self.hint = hint

    def __str__(self):
        return self._name


def test_static_symbolic_dim_keyed_by_hint():
    """The PRODUCTION path (live V.graph): symbolic dims key by their
    rank-identical size hint, NOT the symbol name -- dynamo numbers symbols
    per rank (s82 vs s74 for the same dim), and symbol-name keys broke
    warm_and_sync's cross-rank key-set match on any dynamic graph ->
    analytical-cost fallback -> exposed all-gathers.

    Two symbols sharing a hint sharing one table entry is exact, not
    approximate: ``_measure_extern`` realizes replay inputs at these same
    hints (``_realize_arg`` -> ``_concrete_size``), so the measured ns is a
    pure function of (op, dtype, hint shape) -- re-measuring under a separate
    key would produce the same value."""
    from torch._inductor.virtualized import V

    class _FakeSizevars:
        def size_hint(self, sym, fallback=0):
            return sym.hint

    class _FakeGraph:
        sizevars = _FakeSizevars()

    with V.set_graph_handler(_FakeGraph()):
        seq, tok = _FakeSym("s27", hint=4096), _FakeSym("s82", hint=2048)
        seq_other_rank = _FakeSym("s74", hint=4096)  # same dim, renamed by rank 1

        # hint reaches the key (not the fallback), tagged "~" for dynamic
        assert _static((seq, 3072)) == (("~", 4096), 3072)
        # different hints -> different keys: no false sharing across dims
        assert _static((seq, 3072)) != _static((tok, 3072))
        # same hint, different symbol NAME -> same key (the fix's purpose)
        assert _static((seq, 3072)) == _static((seq_other_rank, 3072))
        # a dynamic dim never collides with a static dim of the same value
        assert _static((seq,)) != _static((4096,))


def test_static_symbolic_dim_fallback_without_graph():
    """DEGRADED path only (no live V.graph, e.g. bare unit tests):
    ``_concrete_size`` falls back to 1 for every symbolic dim.  In production
    ``_structural_key`` always runs inside Inductor scheduling where V.graph
    is set, so this collapse never happens there -- and if it somehow did, the
    measurement itself realizes inputs through the same fallback, so keys and
    values degrade together."""
    out = _static((_FakeSym("s7"), 8))
    # the key SHAPE is what matters: ("~", <hint>) marks the dim dynamic,
    # static dims stay plain ints (never int()'d from a SymInt -> no guard)
    assert out == (("~", 1), 8)
    assert _static((_FakeSym("s99"), 8)) == out


# ---------------------------------------------------------------------------
# ProfilingRuntimeEstimator -- memoization + deepcopy
# ---------------------------------------------------------------------------
def test_table_property_and_initial_state():
    est = ProfilingRuntimeEstimator()
    assert est.table == {}
    assert est.n_measured == 0
    assert est.n_cache_hits == 0
    assert est._sync_across_ranks is False


def test_deepcopy_returns_clean_instance():
    """Inductor deep-copies the pass list into the fx-graph cache key; the estimator's
    __deepcopy__ must return a fresh instance WITHOUT the (FakeTensor-holding) table."""
    est = ProfilingRuntimeEstimator()
    est._sync_across_ranks = True
    est._table[("k",)] = ProfileEntry(ns=123.0, kind="extern", label="x", measured=True)
    est._key_snode[("k",)] = object()

    clone = copy.deepcopy(est)
    assert isinstance(clone, ProfilingRuntimeEstimator)
    assert clone._table == {}  # transient state dropped
    assert clone._key_snode == {}
    assert clone._sync_across_ranks is True  # flag preserved


def test_profile_entry_fields():
    e = ProfileEntry(ns=5.0, kind="collective", label="all_gather(...)", measured=False)
    assert e.ns == 5.0 and e.kind == "collective" and e.measured is False
    assert e.reuse_count == 0


# ---------------------------------------------------------------------------
# _measure_extern  -- eager replay timing of an extern op
# ---------------------------------------------------------------------------
class _FakeIR:
    def __init__(self, fx_node):
        self._fx = fx_node

    def get_origin_node(self):
        return self._fx


class _FakeSnode:
    def __init__(self, fx_node):
        self.node = _FakeIR(fx_node)

    def get_name(self):
        return "op_test"


@requires_cuda
def test_measure_extern_matmul_positive():
    """_measure_extern replays a plain aten.mm on real tensors and returns >0 ns."""
    dev = torch.cuda.current_device()
    g = fx.Graph()
    a = g.placeholder("a")
    b = g.placeholder("b")
    a.meta["val"] = torch.empty(512, 512, device=dev, dtype=torch.bfloat16)
    b.meta["val"] = torch.empty(512, 512, device=dev, dtype=torch.bfloat16)
    mm = g.call_function(torch.ops.aten.mm.default, (a, b))
    mm.meta["val"] = torch.empty(512, 512, device=dev, dtype=torch.bfloat16)

    ns = _measure_extern(_FakeSnode(mm), fixed_iters=False)
    assert ns > 0.0


# ---------------------------------------------------------------------------
# internal-collective extern: __call__ must NOT measure it in sync mode
# ---------------------------------------------------------------------------
def _make_fake_extern_snode():
    """A stub recognized as ExternKernelSchedulerNode by __call__ (init skipped)."""
    from torch._inductor.scheduler import ExternKernelSchedulerNode as _EKSN

    class _FakeExtern(_EKSN):
        def __init__(self, fx_node):
            self.node = _FakeIR(fx_node)

        def get_name(self):
            return "op_fake"

        def get_nodes(self):
            return [self]

        def get_estimated_runtime(self):
            return 123.0

    g = fx.Graph()
    a = g.placeholder("a")
    a.meta["val"] = torch.empty(4, 4)
    mm = g.call_function(torch.ops.aten.mm.default, (a, a))
    mm.meta["val"] = torch.empty(4, 4)
    return _FakeExtern(mm)


@pytest.mark.parametrize("sync", [True, False])
def test_internal_collective_extern_not_measured_in_local_warmup(monkeypatch, sync):
    """Local warm-up must not replay a collective; only synchronized profiling may re-measure it."""
    from magi_compiler.profiling import register_materialize_inputs
    from magi_compiler.profiling.materialize_inputs import _INTERNAL_COLLECTIVE_OPS, _MATERIALIZE_INPUT_HOOKS

    measured = {"called": False}

    def _boom(*args, **kwargs):
        measured["called"] = True
        raise AssertionError("must not replay an internal collective during local warm-up")

    register_materialize_inputs("aten::mm")
    monkeypatch.setattr(re_mod, "_measure_extern", _boom)
    try:
        est = ProfilingRuntimeEstimator()
        est._sync_across_ranks = sync
        snode = _make_fake_extern_snode()
        assert est(snode) == 123.0
        assert est(snode) == 123.0
        [entry] = est.table.values()
        assert entry.measured is False and entry.kind == "extern"
        assert measured["called"] is False
        assert len(est._key_snode) == int(sync)
    finally:
        _MATERIALIZE_INPUT_HOOKS.pop("aten::mm", None)
        _INTERNAL_COLLECTIVE_OPS.discard("aten::mm")


# ---------------------------------------------------------------------------
# the DRAM floor warning must never cost the caller its measurement
# ---------------------------------------------------------------------------
def test_replay_floor_warning_skipped_where_dram_bandwidth_is_unreadable(monkeypatch):
    """MUSA's triton has no CUDA device API, so the bandwidth query raises: the measurement
    this warning only annotates must survive it."""

    def _no_device(*args, **kwargs):
        raise AttributeError("module 'torch._C' has no attribute '_cuda_getDevice'")

    monkeypatch.setattr("torch._inductor.utils.get_gpu_dram_gbps", _no_device)
    warned = []
    monkeypatch.setattr(re_mod.magi_logger, "warning", lambda *a, **k: warned.append(a))

    _warn_below_memory_time_floor(snode=_make_fake_extern_snode(), ns=0.0)

    assert warned == []


def test_replay_floor_warning_still_fires_where_dram_bandwidth_is_readable(monkeypatch):
    """A replay far below what its own arguments take to read is still reported."""
    monkeypatch.setattr("torch._inductor.utils.get_gpu_dram_gbps", lambda *a, **k: 1000.0)
    warned = []
    monkeypatch.setattr(re_mod.magi_logger, "warning", lambda *a, **k: warned.append(a))

    _warn_below_memory_time_floor(snode=_make_fake_extern_snode(), ns=0.0)

    assert len(warned) == 1


# ---------------------------------------------------------------------------
# window scale: need = comm * scale + margin
# ---------------------------------------------------------------------------
def test_reorder_window_params_survive_deepcopy():
    """Both terms of the window budget must survive the deepcopy Inductor does
    when it folds this pass into the fx-graph cache key.  ``__deepcopy__``
    copies the fields by hand, so a dropped line silently reverts one of them
    to its default instead of raising."""
    import copy

    from magi_compiler.passes.fsdp_overlap import FsdpOverlapReorder

    pass_obj = FsdpOverlapReorder(comm_overlap_window_scale=2.0, comm_overlap_window_margin_ns=1234.0)
    clone = copy.deepcopy(pass_obj)
    for obj in (pass_obj, clone):
        assert obj.comm_overlap_window_scale == pytest.approx(2.0)
        assert obj.comm_overlap_window_margin_ns == pytest.approx(1234.0)


import torch._inductor.config as inductor_config  # noqa: E402

# ===========================================================================
# ACCURACY: estimator vs INDEPENDENT CUDA-event ground truth, for the op
# categories the FSDP-overlap reorder actually meets -- torch-native matmul,
# a fused elementwise chain (FusedSchedulerNode), and a user @triton.jit op.
#
# The estimator's fused-Triton path calls V.graph.scheduler.benchmark_fused_nodes,
# valid only INSIDE Inductor codegen with a live V.graph, so we run the estimator
# from a capture callable installed on the SAME hook the real pass uses
# (reorder_for_compute_comm_overlap_passes) -- it receives the real scheduler nodes.
# The hook calls dist.get_rank(), so a (1-rank) process group is required.
# ===========================================================================
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from torch._inductor.scheduler import ExternKernelSchedulerNode  # noqa: E402
from torch._inductor.utils import contains_collective, contains_wait  # noqa: E402


@pytest.fixture(scope="module")
def pg_1rank():
    """Single-rank process group -- the Inductor reorder hook calls dist.get_rank()."""
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29671")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    created = False
    if not dist.is_initialized():
        dist.init_process_group("gloo")
        created = True
    torch.cuda.set_device(0)
    yield
    if created:
        dist.destroy_process_group()


def _cuda_time_ns(fn, warmup=10, iters=50):
    """Median per-call GPU time (ns) via CUDA events -- independent ground truth
    (NOT the estimator's own benchmark helpers)."""
    import statistics

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1e6)
    return statistics.median(samples)


class _Capture:
    """Runs a fresh estimator on every snode of one compiled graph; records the
    (kind, est_ns) rows so a test can pick the op it cares about."""

    def __init__(self):
        self.est = ProfilingRuntimeEstimator()
        self.rows = []  # (kind, est_ns)

    def __call__(self, snodes):
        for s in snodes:
            if contains_wait(s) and not contains_collective(s):
                continue
            kind = (
                "collective" if contains_collective(s) else "extern" if isinstance(s, ExternKernelSchedulerNode) else "fused"
            )
            self.rows.append((kind, float(self.est(s))))
        return snodes

    def best(self, kind):
        vals = [ns for k, ns in self.rows if k == kind and ns > 0]
        return max(vals) if vals else None


def _compile_and_capture(fn, *args):
    cap = _Capture()
    prev = (
        inductor_config.reorder_for_compute_comm_overlap,
        inductor_config.reorder_for_compute_comm_overlap_passes,
        inductor_config.force_disable_caches,
    )
    inductor_config.reorder_for_compute_comm_overlap = True
    inductor_config.reorder_for_compute_comm_overlap_passes = [cap]
    inductor_config.force_disable_caches = True  # else a cached graph skips the scheduler
    try:
        torch._dynamo.reset()
        torch.compile(fn, dynamic=False)(*args)
        torch.cuda.synchronize()
    finally:
        (
            inductor_config.reorder_for_compute_comm_overlap,
            inductor_config.reorder_for_compute_comm_overlap_passes,
            inductor_config.force_disable_caches,
        ) = prev
    return cap


# user @triton.jit kernel wrapped as a torch custom op (an extern snode).
@triton.jit
def _add_mul_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * y + x, mask=mask)


@torch.library.custom_op("profiling_test::tri_add_mul", mutates_args=())
def _tri_add_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    _add_mul_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    return out


@_tri_add_mul.register_fake
def _(x, y):
    return torch.empty_like(x)


def _assert_within(est, truth, lo=0.5, hi=2.0):
    assert est is not None and est > 0, "op was not measured (est is None/0)"
    assert truth > 0
    ratio = est / truth
    assert lo <= ratio <= hi, f"estimate {est/1e3:.1f}us vs truth {truth/1e3:.1f}us = {ratio:.2f}x (want {lo}-{hi}x)"


@requires_cuda
def test_accuracy_matmul(pg_1rank):
    """Extern matmul: estimator (aten replay) within 0.5-2x of CUDA-event truth."""
    dev = torch.cuda.current_device()
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    cap = _compile_and_capture(lambda a, b: a @ b, a, b)
    _assert_within(cap.best("extern"), _cuda_time_ns(lambda: torch.mm(a, b)))


@requires_cuda
def test_accuracy_elementwise_fusion(pg_1rank):
    """Fused elementwise chain -> ONE FusedSchedulerNode; estimator
    (benchmark_fused_nodes) within 0.5-2x of the compiled kernel's CUDA-event time."""
    dev = torch.cuda.current_device()
    x = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)

    def deep_pointwise(x):
        y = x
        for _ in range(32):
            y = torch.sin(y) * 1.001 + torch.cos(y)
        return y

    cap = _compile_and_capture(deep_pointwise, x)
    est = cap.best("fused")
    # ground truth: the whole compiled graph is ~one fused kernel.
    torch._dynamo.reset()
    cfn = torch.compile(deep_pointwise, dynamic=False)
    cfn(x)
    _assert_within(est, _cuda_time_ns(lambda: cfn(x)))


@requires_cuda
def test_accuracy_custom_triton(pg_1rank):
    """User @triton.jit op (extern): estimator replay within 0.5-2x of truth."""
    dev = torch.cuda.current_device()
    x = torch.randn(8192, 8192, device=dev, dtype=torch.float32)
    y = torch.randn(8192, 8192, device=dev, dtype=torch.float32)
    cap = _compile_and_capture(lambda x, y: _tri_add_mul(x, y) + 1.0, x, y)
    _assert_within(cap.best("extern"), _cuda_time_ns(lambda: _tri_add_mul(x, y)))


# ===========================================================================
# MULTI-CARD: profile_sync collective measurement accuracy.  Driven via a
# torchrun subprocess helper (the collective measurement needs >=2 real ranks).
# The helper measures a real all-gather with _measure_collective_op and compares
# to an independent CUDA-event timing, asserting the estimate is within tolerance,
# and checks warm_and_sync reconciles rank-lockstep without deadlock.
# ===========================================================================
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

_COLL_HELPER = Path(__file__).parent / "profiling_helper" / "estimator_collective_helper.py"


@requires_cuda
@pytest.mark.skipif(shutil.which("torchrun") is None, reason="requires torchrun")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
@pytest.mark.skipif(
    TORCH_VERSION >= (2, 12),
    reason="PT 2.12 Inductor generates different scheduler node counts across ranks, "
    "causing cross-rank key-set mismatch and analytical fallback",
)
def test_collective_profile_accuracy_multi_rank():
    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = "warning"
    p = subprocess.run(
        ["torchrun", "--nproc_per_node=2", "--master_port=29681", str(_COLL_HELPER)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    out = p.stdout + p.stderr
    assert p.returncode == 0, f"helper failed:\n{out[-3000:]}"
    assert "COLL_ACCURATE ok=True" in p.stdout, out[-3000:]
    assert "COLL_WARMSYNC" in p.stdout and "ok=True" in p.stdout, out[-3000:]
    # key-set intersection: shared keys still measured; no hang on mismatch
    assert "COLL_MISMATCH ok=True" in p.stdout, out[-3000:]
    assert "COLL_PASS" in p.stdout, out[-3000:]


_RANK_LOCAL_HELPER = Path(__file__).parent / "profiling_helper" / "estimator_rank_local_helper.py"


@requires_cuda
@pytest.mark.skipif(shutil.which("torchrun") is None, reason="requires torchrun")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_hooked_internal_collective_keyed_by_replay_inputs():
    """An uneven split gives each rank different fx shapes for the same internal-collective
    op; it must still be lockstep-measured when its hook replays rank-identical inputs,
    and fall back to analytical without hanging when it does not."""
    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = "warning"
    env["PYTHONPATH"] = f"{Path(__file__).parents[3]}:{env.get('PYTHONPATH', '')}"
    p = subprocess.run(
        ["torchrun", "--nproc_per_node=2", "--master_port=29682", str(_RANK_LOCAL_HELPER)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    out = p.stdout + p.stderr
    assert p.returncode == 0, f"helper failed:\n{out[-3000:]}"
    assert "RANK_LOCAL_MATCHED ok=True" in p.stdout, out[-3000:]
    assert "RANK_LOCAL_UNMATCHED ok=True" in p.stdout, out[-3000:]


_ALL_TO_ALL_PAIRING_HELPER = Path(__file__).parent / "profiling_helper" / "estimator_all_to_all_pairing_helper.py"


@requires_cuda
@pytest.mark.skipif(shutil.which("torchrun") is None, reason="requires torchrun")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_all_to_alls_with_crossed_split_sizes_replay_one_exchange_on_every_rank():
    """Two valid all-to-alls whose split sizes cross between the ranks must not be keyed apart
    by those rank-local split sizes: warm_and_sync would then replay a different exchange on
    each rank under one key, and NCCL would hang on the mismatched sizes."""
    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = "warning"
    p = subprocess.run(
        ["torchrun", "--nproc_per_node=2", "--master_port=29683", str(_ALL_TO_ALL_PAIRING_HELPER)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    out = p.stdout + p.stderr
    assert p.returncode == 0, f"helper failed:\n{out[-3000:]}"
    assert "A2A_PAIRED ok=True" in p.stdout, out[-3000:]
    assert "A2A_WARMSYNC ok=True" in p.stdout, out[-3000:]


# ===========================================================================
# COPY-ENGINE GATHER (``fsdp_config.transport="copy_engine"``).
#
# The reorder pass sizes each gather's overlap window from what the estimator
# returns here, and this is the one branch with no self-check: a gather priced
# at 0ns is not a wrong number that surfaces as a wrong answer, it is a gather
# with no window -- so nothing is hoisted, the transport still works, and the
# only symptom is that the speedup is missing.  Both ways that has happened are
# pinned below: reading the spec off ``get_origin_node()`` (Inductor leaves it
# unset on these nodes) and timing the launch without its wait (the copies run
# on a side stream, so the launch alone times a ~3us CPU issue).
#
# The IR these helpers read is three attributes deep, so the structural tests
# use stand-ins rather than a full compile.  The replay tests need a real
# symmetric window and run on one rank, where a peer read reads our own shard.
# ===========================================================================
_CE_ROWS = 128


def _ce_ops():
    from magi_compiler.symm_mem.all_gather import CE_ALL_GATHER, CE_ALL_GATHER_COALESCED

    return CE_ALL_GATHER, CE_ALL_GATHER_COALESCED


class _FakeLayout:
    def __init__(self, size, dtype):
        self.size = size
        self.dtype = dtype


class _FakeBuf:
    def __init__(self, shape, dtype):
        self.layout = _FakeLayout(tuple(shape), dtype)


def _make_ce_gather_ir(op, shapes, dtype=torch.bfloat16, group_size=1, group_name="grp"):
    node = object.__new__(ir.FallbackKernel)
    node.op_overload = op
    node.inputs = [_FakeBuf(s, dtype) for s in shapes]
    node.constant_args = (group_size, group_name)
    node.origin_node = None
    node.fx_node = None
    return node


def _make_matmul_ir():
    node = object.__new__(ir.FallbackKernel)
    node.op_overload = torch.ops.aten.mm.default
    node.inputs = []
    node.constant_args = ()
    return node


def _make_test_snode(node=None, snodes=(), group_type=FusedSchedulerNode):
    snode = object.__new__(group_type if snodes else ExternKernelSchedulerNode)
    snode.node = node
    if snodes:
        snode.snodes = list(snodes)
    return snode


def _ce_snode(shape=(_CE_ROWS, 64), group_size=1):
    ag, _ = _ce_ops()
    return _make_test_snode(node=_make_ce_gather_ir(ag, [shape], group_size=group_size))


# --- spec / recognition / label: structural, no window needed ---------------
def test_ce_ag_spec_is_read_off_constant_args_not_the_origin_node():
    """``get_origin_node()`` is unset on these nodes; reading the group from it
    yields None, which degraded the gather to a zero cost and a zero window."""
    ag, _ = _ce_ops()
    node = _make_ce_gather_ir(ag, [(_CE_ROWS, 64)], group_size=8, group_name="fsdp")
    assert node.get_origin_node() is None  # the trap this test exists for

    shapes, dtype, group_size, group_name = _ce_ag_spec(node)
    assert shapes == ((_CE_ROWS, 64),)
    assert dtype is torch.bfloat16
    assert group_size == 8
    assert group_name == "fsdp"


def test_ce_ag_spec_of_a_coalesced_gather_has_one_shape_per_member():
    """The bucket's cost is the whole batch, so every member's shape must be in
    the spec -- and in the cache key built from it."""
    _, coalesced = _ce_ops()
    shapes, _dtype, group_size, _gn = _ce_ag_spec(_make_ce_gather_ir(coalesced, [(8, 4), (16, 4), (32, 4)], group_size=4))
    assert shapes == ((8, 4), (16, 4), (32, 4))
    assert group_size == 4


@pytest.mark.parametrize("constant_args", [(), (1,)], ids=["empty", "group_name_only"])
def test_ce_ag_spec_is_none_when_the_group_args_are_missing(constant_args):
    ag, _ = _ce_ops()
    node = _make_ce_gather_ir(ag, [(8, 4)])
    node.constant_args = constant_args
    assert _ce_ag_spec(node) is None


def test_ce_ag_spec_is_none_when_the_node_has_no_inputs():
    ag, _ = _ce_ops()
    assert _ce_ag_spec(_make_ce_gather_ir(ag, [])) is None


@pytest.mark.parametrize("group_type", [GroupedSchedulerNode, FusedSchedulerNode, ForeachKernelSchedulerNode])
def test_leaf_ce_ag_finds_the_gather_in_a_plain_and_in_a_fused_snode(group_type):
    """Inductor may hand the pass either the gather's own snode or a fused snode
    that contains it; the cost model has to price both."""
    ag, _ = _ce_ops()
    node = _make_ce_gather_ir(ag, [(8, 4)])

    assert _leaf_ce_ag(_make_test_snode(node=node)) is node
    fused = _make_test_snode(
        snodes=[_make_test_snode(node=_make_matmul_ir()), _make_test_snode(node=node)], group_type=group_type
    )
    assert _leaf_ce_ag(fused) is node


def test_leaf_ce_ag_is_none_for_an_ordinary_kernel():
    """A copy-engine gather is a plain FallbackKernel, so the probe cannot key on
    'is a fallback' -- an mm must not be mistaken for one."""
    assert _leaf_ce_ag(_make_test_snode(node=_make_matmul_ir())) is None
    assert _leaf_ce_ag(_make_test_snode()) is None


def test_collective_search_preserves_transport_and_child_order():
    """A mixed group must retain distinct native-only and CE-only pricing targets."""
    from magi_compiler.passes.snode_utils import leaf_comm_node

    ag, _ = _ce_ops()
    ce = _make_ce_gather_ir(ag, [(8, 4)])
    native = object.__new__(ir._CollectiveKernel)
    native.op_overload = torch.ops._c10d_functional.all_gather_into_tensor.default
    group = _make_test_snode(snodes=[_make_test_snode(node=ce), _make_test_snode(node=native)])

    assert leaf_comm_node(group) is ce
    assert _leaf_ce_ag(group) is ce
    assert re_mod._leaf_collective(group) is native


def test_collective_search_keeps_one_level_for_nested_foreach():
    """Foreach.get_nodes() flattens further than the comm search contract."""
    from magi_compiler.passes.snode_utils import leaf_comm_node

    inner = _make_test_snode(snodes=[_ce_snode()])
    outer = _make_test_snode(snodes=[inner], group_type=ForeachKernelSchedulerNode)
    assert _leaf_ce_ag(inner) is not None
    assert _leaf_ce_ag(outer) is None
    assert leaf_comm_node(outer) is None


def test_coalesced_gather_is_distinguished_from_a_single_one():
    from magi_compiler.passes.snode_utils import is_ce_ag_coalesced_ir

    ag, coalesced = _ce_ops()
    assert is_ce_ag_coalesced_ir(_make_ce_gather_ir(coalesced, [(8, 4)]))
    assert not is_ce_ag_coalesced_ir(_make_ce_gather_ir(ag, [(8, 4)]))


def test_ce_ag_label_reports_transport_world_size_and_member_count():
    """``summary()`` is diffed against nsys traces by hand, so a copy-engine
    gather must not be labelled like the NCCL one it replaced."""
    ag, coalesced = _ce_ops()
    single = _ce_ag_label(_make_test_snode(node=_make_ce_gather_ir(ag, [(8, 4)], group_size=2)))
    batch = _ce_ag_label(_make_test_snode(node=_make_ce_gather_ir(coalesced, [(8, 4), (16, 4)], group_size=2)))

    assert single == "ce_all_gather(ws=2,8x4)"
    assert batch == "ce_all_gather_coalesced(ws=2,n=2,8x4)"


# --- replay: needs a real symmetric window ----------------------------------
@pytest.fixture
def symm_registry():
    """CE tests register real shards; leaking one across tests would let a stale
    layout answer ``find_shard_by_layout`` after its window is gone."""
    import magi_compiler.symm_mem.all_gather  # noqa: F401 - importing defines the ops
    from magi_compiler.symm_mem import reset_registry

    reset_registry()
    yield
    reset_registry()


def _ce_group_name() -> str:
    import torch.distributed as dist

    return dist.group.WORLD.group_name


def _register_shards(shapes, dtype=torch.bfloat16):
    """Register ``shapes`` as real symmetric-memory shards, filled distinctly."""
    import torch.distributed as dist

    from magi_compiler.symm_mem import alloc_shard

    shards = []
    for i, shape in enumerate(shapes):
        s = alloc_shard(shape, dtype, torch.device("cuda", 0), _ce_group_name())
        s.fill_(i + 1)
        shards.append(s)
    # A peer read is only legal once every rank has filled its shard.
    torch.cuda.synchronize()
    dist.barrier()
    return shards


def _ce_replay_snode(shapes, coalesced=False):
    ag, ag_coalesced = _ce_ops()
    op = ag_coalesced if coalesced else ag
    return _make_test_snode(node=_make_ce_gather_ir(op, shapes, group_size=1, group_name=_ce_group_name()))


@requires_cuda
def test_ce_ag_replay_gathers_the_registered_shard(pg_1rank, symm_registry):
    """The replay must run the real op on a real SymmBuffer shard: a gather of an
    ordinary ``empty`` has no peers and would be rejected, leaving the cost model
    on the analytical estimate it was installed to replace."""
    (shard,) = _register_shards([(_CE_ROWS, 64)])

    launch, wait = _ce_ag_launch_wait(_ce_replay_snode([(_CE_ROWS, 64)]))
    out = wait(launch())
    # No synchronize: if the timed closure did not include the wait, this is a
    # race -- which is exactly the cost-model bug being pinned.
    assert torch.equal(out, shard.expand_as(out))


@requires_cuda
def test_ce_ag_coalesced_replay_covers_every_member(pg_1rank, symm_registry):
    shapes = [(_CE_ROWS, 64), (_CE_ROWS, 32)]
    shards = _register_shards(shapes)

    launch, wait = _ce_ag_launch_wait(_ce_replay_snode(shapes, coalesced=True))
    outs = wait(launch())
    assert len(outs) == len(shards)
    for out, shard in zip(outs, shards):
        assert torch.equal(out, shard.expand_as(out))


@requires_cuda
def test_measure_ce_ag_prices_the_gather_above_zero(pg_1rank, symm_registry):
    """The whole point of the CE branch: a real number, not Inductor's 0us for a
    fallback kernel."""
    _register_shards([(1024, 1024)])
    assert _measure_ce_ag(_ce_replay_snode([(1024, 1024)])) > 0.0


@requires_cuda
def test_measure_ce_ag_degrades_quietly_when_no_shard_has_that_layout(pg_1rank, symm_registry):
    """Cast/pad gathers keep NCCL, so a CE-shaped node with no matching shard is
    reachable.  It must fall back, not raise inside the scheduler callback."""
    _register_shards([(_CE_ROWS, 64)])
    snode = _ce_replay_snode([(7, 5)])

    assert _ce_ag_launch_wait(snode) is None
    assert _measure_ce_ag(snode) == 0.0


# --- __call__: the ("ce_ag", ...) cache -----------------------------------
@pytest.fixture
def ce_measure_calls(monkeypatch):
    """Drive ``__call__`` straight into the copy-engine branch and count measures."""
    calls = []

    def fake_measure(snode):
        calls.append(snode)
        return 222.0

    monkeypatch.setattr(re_mod, "contains_wait", lambda s: False)
    monkeypatch.setattr(re_mod, "_is_multi_output_unpack", lambda s: False)
    monkeypatch.setattr(re_mod, "analytical_runtime_ns", lambda s: 111.0)
    monkeypatch.setattr(re_mod, "_measure_ce_ag", fake_measure)
    return calls


def test_isomorphic_ce_ag_gathers_are_measured_once(ce_measure_calls):
    """Every layer gathers the same shape.  Measuring each one would make compile
    time linear in depth for no new information."""
    est = ProfilingRuntimeEstimator()

    first = est(_ce_snode())
    second = est(_ce_snode())

    assert first == second == 222.0
    assert len(ce_measure_calls) == 1, "the second gather re-measured instead of hitting the cache"
    assert est.n_cache_hits == 1
    assert len(est.table) == 1


def test_ce_ag_cache_key_separates_shape_and_world_size(ce_measure_calls):
    """Sharing an entry across shapes would price a small gather like a large one
    and size its window from the wrong transfer."""
    est = ProfilingRuntimeEstimator()
    est(_ce_snode(shape=(_CE_ROWS, 64)))
    est(_ce_snode(shape=(_CE_ROWS, 32)))
    est(_ce_snode(shape=(_CE_ROWS, 64), group_size=8))

    assert len(ce_measure_calls) == 3
    assert len(est.table) == 3
    assert est.n_cache_hits == 0


def test_ce_ag_entry_is_tagged_as_a_copy_engine_gather(ce_measure_calls):
    est = ProfilingRuntimeEstimator()
    est(_ce_snode())

    (entry,) = est.table.values()
    assert entry.kind == "ce_ag"
    assert entry.measured
    assert entry.ns == 222.0
    assert "ce_all_gather" in entry.label


def test_ce_ag_sync_mode_defers_the_measurement_to_warm_and_sync(ce_measure_calls):
    """In profile_sync mode every rank must measure the same keys in the same
    order.  Measuring here instead would let a rank whose graph reaches the
    gather first run copies the others have not issued."""
    est = ProfilingRuntimeEstimator()
    est._sync_across_ranks = True

    ns = est(_ce_snode())

    assert ns == 111.0, "sync mode must seed with the analytical estimate"
    assert ce_measure_calls == [], "sync mode measured inside __call__"
    (entry,) = est.table.values()
    assert not entry.measured
    assert list(est._key_snode) == list(est.table), "snode not stashed for warm_and_sync"


@pytest.mark.parametrize("transport", ["ce", "nccl"])
@pytest.mark.parametrize("sync_across_ranks", [False, True])
def test_collective_requery_preserves_measurement_policy_and_reuse_counts(monkeypatch, transport, sync_across_ranks):
    """A cost refresh must neither count reuse nor measure an NCCL or deferred collective locally."""
    snode = object()
    launch = object()
    local_measurements = []
    monkeypatch.setattr(re_mod, "contains_wait", lambda node: False)
    monkeypatch.setattr(re_mod, "_is_multi_output_unpack", lambda node: False)
    from magi_compiler.passes import snode_utils

    monkeypatch.setattr(snode_utils, "is_h2d_load", lambda node: False)
    monkeypatch.setattr(re_mod, "contains_collective", lambda node: transport == "nccl")
    monkeypatch.setattr(re_mod, "_leaf_ce_ag", lambda node: launch if transport == "ce" else None)
    monkeypatch.setattr(re_mod, "_leaf_collective", lambda node: launch)
    monkeypatch.setattr(re_mod, "_ce_ag_spec", lambda node: (((8, 4),), torch.bfloat16, 2, "group"))
    monkeypatch.setattr(
        re_mod, "_collective_spec", lambda node: ("all_gather", "group", 2, [((8, 4), torch.bfloat16, "cuda")], ())
    )
    monkeypatch.setattr(re_mod, "analytical_runtime_ns", lambda node: 111.0)

    def measure_local(node):
        local_measurements.append(node)
        return 222.0

    monkeypatch.setattr(re_mod, "_measure_ce_ag", measure_local)
    estimator = ProfilingRuntimeEstimator()
    estimator._sync_across_ranks = sync_across_ranks
    expected_ns = 222.0 if transport == "ce" and not sync_across_ranks else 111.0
    assert estimator(snode) == expected_ns
    (entry,) = estimator.table.values()
    assert entry.measured == (transport == "ce" and not sync_across_ranks)
    assert list(estimator._key_snode.values()) == ([snode] if sync_across_ranks else [])

    entry.ns = 333.0  # A completed warm_and_sync can replace the seed before the refresh.
    assert estimator.estimate_without_reuse_count(snode) == 333.0
    assert (entry.reuse_count, estimator.n_cache_hits) == (0, 0)
    assert estimator(snode) == 333.0
    assert (entry.reuse_count, estimator.n_cache_hits) == (1, 1)
    assert local_measurements == ([snode] if transport == "ce" and not sync_across_ranks else [])
