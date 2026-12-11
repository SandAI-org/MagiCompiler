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

"""Verify H2D placement on synthetic schedules using bytes/ns transfer costs.

Dependency, serialized-transfer, and in-flight-memory constraints bound each placement.
"""

import dataclasses

import pytest
import torch
from torch._inductor import ir

from magi_compiler.passes.transfer_overlap import SnodeCostView, memory, scheduler
from magi_compiler.passes.weight_offload.schedule.h2d_reorder import H2dLoadCallState, H2dLoadReorder, H2dLoadTask
from magi_compiler.passes.weight_offload.schedule.h2d_snode import SnodeH2dLoadGraph

BYTES_PER_MIB = 1 << 20
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="promotion moves real bytes")


@pytest.fixture
def reset_host_weight_store():
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    get_global_host_weight_store().reset()
    try:
        yield
    finally:
        get_global_host_weight_store().reset()


def _park_weight_in_host_store(tensor: torch.Tensor, name: str = "") -> int:
    """Put ``tensor`` in the host pool the production way: reserve, fill, empty, adopt."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    host_buffer = get_global_host_weight_store().reserve_host_buffer(tuple(tensor.shape), tensor.dtype, parameter_name=name)
    host_buffer.copy_(tensor.detach())
    tensor.untyped_storage().resize_(0)
    return get_global_host_weight_store().bind_host_buffer(host_buffer, tensor, parameter_name=name)


class _Dep:
    def __init__(self, name):
        self.name = name


def _make_ir(op_overload, numel, dtype=torch.bfloat16, slot=None):
    node = object.__new__(ir.FallbackKernel)
    node.op_overload = op_overload
    node.layout = ir.FixedLayout(device=torch.device("cpu"), dtype=dtype, size=[numel])
    # Inductor flattens a custom op's non-tensor args here; for the load op
    # that is exactly the host-pool slot.
    node.constant_args = () if slot is None else (slot,)
    return node


class FakeSnode:
    """A stand-in with just the surface the pass touches."""

    snodes = None

    def __init__(self, name, kind, *, deps=(), runtime_ns=0.0, numel=0, slot=None):
        from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

        self.name = name
        self.kind = kind
        self.runtime_ns = runtime_ns
        self.unmet_dependencies = [_Dep(d) for d in deps]
        if kind == "unpack":
            # Scheduling only needs the layout; construction normally registers with V.graph.
            self.node = object.__new__(ir.MultiOutput)
            self.node.layout = ir.FixedLayout(device=torch.device("cpu"), dtype=torch.bfloat16, size=[numel])
        else:
            self.node = _make_ir(H2D_LOAD if kind == "load" else "fake.op", numel, slot=slot)

    def get_name(self):
        return self.name

    def get_buffer_names(self):
        return [self.name]

    def __repr__(self):
        return f"<{self.kind} {self.name}>"


@pytest.fixture(autouse=True)
def stub_wait_predicate(monkeypatch):
    """Inductor decides ``contains_wait`` by isinstance against ``ir._WaitKernel``,
    which a synthetic node cannot be."""
    import magi_compiler.passes.transfer_overlap.graph as transfer_overlap_graph
    from magi_compiler.passes import snode_utils

    is_wait = lambda s: getattr(s, "kind", None) == "wait"  # noqa: E731
    monkeypatch.setattr(transfer_overlap_graph, "contains_wait", is_wait)
    monkeypatch.setattr(snode_utils, "contains_wait", is_wait)


def _compute_node(name, runtime_ns, deps=()):
    return FakeSnode(name, "compute", runtime_ns=runtime_ns, deps=deps)


def _load_node(name, mib, deps=(), slot=0):
    return FakeSnode(name, "load", deps=deps, numel=mib * BYTES_PER_MIB // 2, slot=slot)  # bf16: 2 bytes/elem


def _wait_node(name, load_name):
    return FakeSnode(name, "wait", deps=[load_name])


def _unpack_node(name, load_name, mib):
    """The unpack carries the output's layout -- that is where the pass reads the
    transfer size from, since a load lowers to a FallbackKernel whose own size
    describes no tensor."""
    return FakeSnode(name, "unpack", deps=[load_name], numel=mib * BYTES_PER_MIB // 2)


def _reordered_node_names(
    order,
    *,
    bandwidth_bytes_per_ns=10.0,
    window_margin_ns=0.0,
    max_resident_bytes=0,
    max_inflight_bytes=0,
    weight_budget_bytes=0,
    link_utilization=0.9,
):
    """Run the pass; bandwidth is bytes/ns, i.e. GB/s.

    Residency defaults to nothing, and the in-flight budget to the pass's own
    default of one load on top of what the unhoisted order already needs.  Tests
    that want a sharper bound pass the bytes: with buckets this small, the
    difference between "one load of slack" and "none" is the whole behaviour.
    """
    reorder_pass = H2dLoadReorder(
        bandwidth_bytes_per_ns=bandwidth_bytes_per_ns,
        window_margin_ns=window_margin_ns,
        max_resident_bytes=max_resident_bytes,
        max_inflight_bytes=max_inflight_bytes,
        weight_budget_bytes=weight_budget_bytes,
        link_utilization=link_utilization,
        runtime_ns_fn=lambda s: s.runtime_ns,
    )
    return [s.name for s in reorder_pass(order)]


def test_cost_query_failure_leaves_schedule_unchanged():
    """An estimator bug must stop scheduling instead of turning compute into zero-cost work."""
    order = [_compute_node("c", 2e6), _load_node("ld", 10), _wait_node("w", "ld"), _compute_node("user", 1e6, deps=["w"])]
    before = list(order)

    def failed_cost(snode):
        raise RuntimeError("cost query failed")

    reorder = H2dLoadReorder(bandwidth_bytes_per_ns=10.0, runtime_ns_fn=failed_cost)
    with pytest.raises(RuntimeError, match="cost query failed"):
        reorder(order)
    assert order == before


@pytest.mark.parametrize(
    "compute_ns,expected",
    [
        pytest.param([2e6, 2e6], ["c0", "ld", "c1", "w", "user"], id="nearest-kernel-covers-transfer"),
        pytest.param([2e5] * 3, ["ld", "c0", "c1", "c2", "w", "user"], id="all-compute-still-insufficient"),
    ],
)
def test_load_hoists_only_as_far_as_the_transfer_needs(compute_ns, expected):
    """10 MiB at 10 GB/s needs about 1.05 ms of preceding compute."""
    order = [_compute_node(f"c{i}", cost) for i, cost in enumerate(compute_ns)]
    order += [_load_node("ld", 10), _wait_node("w", "ld"), _compute_node("user", 1e6, deps=["w"])]
    assert _reordered_node_names(order) == expected


def test_two_loads_do_not_spend_the_same_compute():
    """Each transfer fits a 1 ms window alone, but their serial sum does not."""
    order = [
        _compute_node("c0", 1e6),
        _load_node("ld0", 6),
        _wait_node("w0", "ld0"),
        _load_node("ld1", 6),
        _wait_node("w1", "ld1"),
        _compute_node("user", 1e6, deps=["w0", "w1"]),
    ]
    graph = SnodeH2dLoadGraph(order)
    reorder = H2dLoadReorder(bandwidth_bytes_per_ns=10.0, window_margin_ns=0.0, max_inflight_bytes=12 * BYTES_PER_MIB)
    cost = SnodeCostView(lambda s: s.runtime_ns)
    call_state = H2dLoadCallState()
    tasks = reorder.build_transfer_tasks(graph=graph, cost=cost, call_state=call_state)
    reorder.assign_launch_indices(graph=graph, cost=cost, tasks=tasks, call_state=call_state)
    schedule_result = call_state.load_schedule.schedule_result
    exposed_ns_by_anchor = schedule_result.exposed_ns_by_anchor

    assert len(tasks) == 2
    assert [task.required_overlap_ns for task in tasks] == pytest.approx([629145.6, 629145.6])
    assert exposed_ns_by_anchor[tasks[0].anchor] == 0
    assert exposed_ns_by_anchor[tasks[1].anchor] == pytest.approx(258291.2), "the shared bus cannot hide 1.258 ms in 1 ms"
    assert not schedule_result.inflight_budget_limited_anchors, "both buffers fit; the shortage is on the bus"

    out = _reordered_node_names(order, max_inflight_bytes=12 * BYTES_PER_MIB)
    assert out == ["ld0", "ld1", "c0", "w0", "w1", "user"]


def test_load_never_crosses_its_own_producer():
    """The real data dep is the floor; a load cannot outrun the shard it reads."""
    order = [
        _compute_node("c0", 5e6),
        _compute_node("shard_prep", 1e3),
        _load_node("ld", 10, deps=["shard_prep"]),
        _wait_node("w", "ld"),
        _compute_node("user", 1e6, deps=["w"]),
    ]
    out = _reordered_node_names(order)
    assert out.index("shard_prep") < out.index("ld")


def _two_conflicting_loads(slots=(0, 0)):
    """The topology one load of in-flight budget cannot hoist both of: both loads
    are still read at ``user``, so the earlier one's bytes are live where the
    later one lands."""
    return [
        _compute_node("c0", 5e6),
        _compute_node("c1", 5e6),
        _compute_node("c2", 5e6),
        _load_node("ld0", 8, slot=slots[0]),
        _wait_node("w0", "ld0"),
        _load_node("ld1", 8, slot=slots[1]),
        _wait_node("w1", "ld1"),
        _compute_node("user", 1e6, deps=["w0", "w1"]),
    ]


def _two_loads_one_window():
    """Two loads whose only worthwhile compute is the same three kernels.

    Unhoisted, their live ranges are disjoint -- each dies at its own consumer --
    so the memory floor here is one load and hoisting the second one is a real
    purchase against the in-flight budget rather than something phase 1 already
    paid for.
    """
    return [
        _compute_node("c0", 5e6),
        _compute_node("c1", 5e6),
        _compute_node("c2", 5e6),
        _load_node("ld0", 8),
        _wait_node("w0", "ld0"),
        _compute_node("u0", 1e3, deps=["w0"]),
        _load_node("ld1", 8),
        _wait_node("w1", "ld1"),
        _compute_node("u1", 1e3, deps=["w1"]),
    ]


def _serialized_loads(slots, *, mib=10):
    """One compute window and several loads that all want it.

    Each load's bytes die at its own consumer, so live ranges never collide and
    the in-flight budget is not what binds -- the bus is.  With only the first
    kernel worth hiding behind, the loads have to take turns, which makes this the
    topology where what the schedule is short of is transfer rather than memory.
    """
    order = [_compute_node("c0", 1e6)]
    for i, slot in enumerate(slots):
        order += [
            _load_node(f"ld{i}", mib, slot=slot),
            _wait_node(f"w{i}", f"ld{i}"),
            _compute_node(f"u{i}", 1e3, deps=[f"w{i}"]),
        ]
    return order


@pytest.mark.parametrize(
    "configured_mib,expected_mib",
    [
        pytest.param(0, 24, id="default-adds-one-load"),
        pytest.param(8, 16, id="below-unhoisted-floor"),
        pytest.param(20, 20, id="explicit-budget"),
    ],
)
def test_inflight_budget_preserves_the_unhoisted_floor(configured_mib, expected_mib):
    """Two 8 MiB weights share their last user, so even unhoisted they need 16 MiB.

    The default adds one largest load; an explicit budget is floored at 16 MiB.
    All three budgets let both transfers use the nearest sufficient kernel.
    """
    order = _two_conflicting_loads()
    reorder = H2dLoadReorder(bandwidth_bytes_per_ns=10.0, max_inflight_bytes=configured_mib * BYTES_PER_MIB)
    tasks = reorder.build_transfer_tasks(
        graph=SnodeH2dLoadGraph(order), cost=SnodeCostView(lambda s: s.runtime_ns), call_state=H2dLoadCallState()
    )
    assert reorder._effective_inflight_budget_bytes(tasks) == expected_mib * BYTES_PER_MIB

    out = _reordered_node_names(order, max_inflight_bytes=configured_mib * BYTES_PER_MIB)
    assert out.index("ld0") < out.index("w0") and out.index("ld1") < out.index("w1")
    assert out.index("ld1") < out.index("w0"), "the original order already needs both buffers together"
    assert out.index("c1") < out.index("ld0") < out.index("ld1") < out.index("c2")


def test_default_inflight_budget_splits_grow_only_when_unconstrained():
    """Without weight_budget_bytes or an explicit max_inflight_bytes, splits grow in-flight room
    by one largest load per round up to 2 * unhoisted_peak + largest_load (bounded by round cap)."""
    from magi_compiler.passes.weight_offload.schedule.h2d_reorder import _MAX_BUDGET_SPLIT_ROUNDS, _iter_inflight_budgets

    order = _two_conflicting_loads()  # unhoisted peak = 16 MiB, largest load = 8 MiB
    default_reorder = H2dLoadReorder(bandwidth_bytes_per_ns=10.0)
    tasks = default_reorder.build_transfer_tasks(
        graph=SnodeH2dLoadGraph(order), cost=SnodeCostView(lambda s: s.runtime_ns), call_state=H2dLoadCallState()
    )
    assert list(default_reorder._iter_budget_splits(tasks)) == [
        (0, 24 * BYTES_PER_MIB),
        (0, 32 * BYTES_PER_MIB),
        (0, 40 * BYTES_PER_MIB),
    ]

    explicit_reorder = H2dLoadReorder(bandwidth_bytes_per_ns=10.0, max_inflight_bytes=20 * BYTES_PER_MIB)
    assert list(explicit_reorder._iter_budget_splits(tasks)) == [(0, 20 * BYTES_PER_MIB)]

    assert list(_iter_inflight_budgets(10, 100, 1)) == list(range(10, 10 + _MAX_BUDGET_SPLIT_ROUNDS))
    assert list(_iter_inflight_budgets(10, 100, 0)) == [10]


def test_default_inflight_budget_expands_when_more_pipelining_reduces_exposure():
    """Three sequential 8 MiB loads behind one 3 ms kernel have an 8 MiB unhoisted peak.
    An explicit 16 MiB cap (2 loads) leaves the third load exposed; the adaptive default
    expands to 24 MiB so all three hoist into the compute window."""
    order = [
        _compute_node("c0", 3e6),
        _load_node("ld0", 8),
        _wait_node("w0", "ld0"),
        _compute_node("u0", 1e3, deps=["w0"]),
        _load_node("ld1", 8),
        _wait_node("w1", "ld1"),
        _compute_node("u1", 1e3, deps=["w1", "u0"]),
        _load_node("ld2", 8),
        _wait_node("w2", "ld2"),
        _compute_node("u2", 1e3, deps=["w2", "u1"]),
    ]

    explicit_out = _reordered_node_names(order, max_inflight_bytes=16 * BYTES_PER_MIB)
    assert explicit_out.index("ld0") < explicit_out.index("c0")
    assert explicit_out.index("ld1") < explicit_out.index("c0")
    assert explicit_out.index("c0") < explicit_out.index("ld2"), "explicit 16 MiB cap holds ld2 behind c0"

    default_out = _reordered_node_names(order, max_inflight_bytes=0)
    assert default_out.index("ld0") < default_out.index("c0")
    assert default_out.index("ld1") < default_out.index("c0")
    assert default_out.index("ld2") < default_out.index("c0"), "adaptive default expands to 24 MiB to hide ld2"


@pytest.mark.parametrize(
    "budget_mib,can_overlap",
    [
        pytest.param(8, False, id="one-buffer"),
        pytest.param(15, False, id="just-too-small"),
        pytest.param(16, True, id="two-buffers"),
    ],
)
def test_inflight_bytes_determine_whether_loads_share_a_window(budget_mib, can_overlap):
    """Two 8 MiB buffers can share a compute window only when both fit."""
    out = _reordered_node_names(_two_loads_one_window(), max_inflight_bytes=budget_mib * BYTES_PER_MIB)
    assert out.index("ld0") < out.index("w0") and out.index("ld1") < out.index("w1")
    if can_overlap:
        assert out.index("ld1") < out.index("w0")
        assert out.index("c1") < out.index("ld0") < out.index("ld1") < out.index("c2")
    else:
        assert out.index("ld1") + 1 == out.index("w1"), "the second load must remain against its wait"


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
@pytest.mark.parametrize(
    "resident_mib,expected_resident", [pytest.param(0, False, id="disabled"), pytest.param(64, True, id="enabled")]
)
def test_residency_budget_applies_even_to_fully_hideable_loads(resident_mib, expected_resident):
    """Zero budget keeps offload enabled; ample budget removes even hidden PCIe traffic."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    shards = [torch.randn(8 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    slots = [_park_weight_in_host_store(s) for s in shards]
    _reordered_node_names(_two_conflicting_loads(slots), max_resident_bytes=resident_mib * BYTES_PER_MIB)
    assert [get_global_host_weight_store().is_resident(slot) for slot in slots] == [expected_resident] * 2
    assert get_global_host_weight_store().resident_bytes() == (16 * BYTES_PER_MIB if expected_resident else 0)


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_the_residency_budget_buys_out_the_transfer_nothing_can_hide():
    """When two loads exceed one compute window, residency must remove exposed H2D work.
    Without residency, the earlier load claims c0 and the later load launches after w0."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    def run(resident):
        # Use fresh tensors because _park_weight_in_host_store releases their device storage.
        get_global_host_weight_store().reset()
        shards = [torch.randn(10 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        slots = [_park_weight_in_host_store(s) for s in shards]
        out = _reordered_node_names(
            _serialized_loads(slots), max_resident_bytes=resident, max_inflight_bytes=20 * BYTES_PER_MIB
        )
        return out, [get_global_host_weight_store().is_resident(s) for s in slots]

    out, resident = run(0)
    assert not any(resident), "an empty budget buys nothing"
    assert out.index("ld0") < out.index("c0"), "the earlier deadline claims the only window"
    assert out.index("w0") < out.index("ld1") < out.index("u0"), "the later load launches after w0 to overlap u0"

    out, resident = run(10 * BYTES_PER_MIB)
    assert resident == [True, False], "the budget takes one of the two off the bus"


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_the_residency_budget_is_a_ceiling_not_a_target():
    """Three 10 MiB weights compete for a 10 MiB budget: restore exactly one."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    shards = [torch.randn(10 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    slots = [_park_weight_in_host_store(s) for s in shards]
    _reordered_node_names(
        _serialized_loads(slots), max_resident_bytes=10 * BYTES_PER_MIB, max_inflight_bytes=40 * BYTES_PER_MIB
    )
    assert get_global_host_weight_store().resident_bytes() == 10 * BYTES_PER_MIB


def _layered_graph(slots, *, layer_count=6, large_load_mib=8, small_load_mib=4, compute_ns=1e6):
    """Repeated blocks with one compute kernel and two loads each.
    At the defaults, 12 MiB at 10 GB/s exceeds 1 ms of compute and requires residency."""
    order = []
    for i in range(layer_count):
        order.append(_compute_node(f"c{i}", compute_ns))
        for tag, mib, slot in (("big", large_load_mib, slots[2 * i]), ("small", small_load_mib, slots[2 * i + 1])):
            order.append(_load_node(f"l{i}_{tag}", mib, slot=slot))
            order.append(_wait_node(f"w{i}_{tag}", f"l{i}_{tag}"))
            order.append(_compute_node(f"u{i}_{tag}", 0.0, deps=[f"w{i}_{tag}"]))
    return order


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_residency_closes_each_windows_own_deficit():
    """A 4 MiB promotion must cover a 3.4 MiB window deficit.
    Promoting 8 MiB instead would exhaust the budget needed by later windows."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slots, sizes = [], [8, 4] * 6
    for mib in sizes:
        slots.append(_park_weight_in_host_store(torch.randn(mib * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)))
    _reordered_node_names(_layered_graph(slots), weight_budget_bytes=(24 + 16) * BYTES_PER_MIB)

    resident = {i for i, s in enumerate(slots) if get_global_host_weight_store().is_resident(s)}
    assert resident == {1, 3, 5, 7, 9, 11}, "every block gives back its own smaller weight"
    assert get_global_host_weight_store().resident_bytes() == 24 * BYTES_PER_MIB


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_residency_is_spread_across_the_graph_not_stacked_at_the_front():
    """Distribute residency across overloaded windows rather than exhausting it at the front."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slots = []
    for mib in [8, 4] * 6:
        slots.append(_park_weight_in_host_store(torch.randn(mib * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)))
    _reordered_node_names(_layered_graph(slots), weight_budget_bytes=64 * BYTES_PER_MIB)

    blocks_touched = {i // 2 for i, s in enumerate(slots) if get_global_host_weight_store().is_resident(s)}
    assert len(blocks_touched) >= 5, f"residency only reached blocks {sorted(blocks_touched)}"


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_device_weight_budget_reserves_inflight_room_before_residency():
    """One budget, split by the pass: residency never eats the in-flight floor."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slots = []
    for mib in [8, 4] * 6:
        slots.append(_park_weight_in_host_store(torch.randn(mib * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)))
    _reordered_node_names(_layered_graph(slots), weight_budget_bytes=30 * BYTES_PER_MIB)

    # 2 x the largest bucket is reserved for in-flight before residency is
    # handed anything, so a 30 MiB budget can buy at most 14 MiB back.
    assert 0 < get_global_host_weight_store().resident_bytes() <= 14 * BYTES_PER_MIB


def test_last_user_is_the_consumer_not_the_wait():
    """The wait is only the floor; last_user is whoever still reads the bytes."""
    order = [_compute_node("c0", 5e6), _load_node("ld", 4), _wait_node("w", "ld"), _compute_node("matmul", 1e6, deps=["w"])]
    graph = SnodeH2dLoadGraph(order)
    tasks = H2dLoadReorder(
        bandwidth_bytes_per_ns=10.0, window_margin_ns=0.0, runtime_ns_fn=lambda s: s.runtime_ns
    ).build_transfer_tasks(graph=graph, cost=SnodeCostView(lambda s: s.runtime_ns), call_state=H2dLoadCallState())
    assert len(tasks) == 1
    assert tasks[0].deadline_index == graph.original_index_by_node[order[2]]
    assert tasks[0].last_user_index == graph.original_index_by_node[order[3]]


def test_load_without_a_wait_is_left_alone():
    """Moving a transfer away from a synchronization we cannot see is how you get a
    race that only shows up once the hoist is long enough."""
    order = [_compute_node("c0", 5e6), _load_node("orphan", 10), _compute_node("user", 1e6)]
    assert _reordered_node_names(order) == ["c0", "orphan", "user"]


def test_bandwidth_sets_the_window_size():
    """A faster bus needs a smaller transfer window, so the same load stops
    at a nearer kernel.  This is the check that a GB/s-vs-bytes/ns slip fails."""

    def build():
        return [
            _compute_node("c0", 1e5),
            _compute_node("c1", 1e5),
            _compute_node("c2", 1e5),
            _load_node("ld", 4),
            _wait_node("w", "ld"),
            _compute_node("user", 1e6, deps=["w"]),
        ]

    slow = _reordered_node_names(build(), bandwidth_bytes_per_ns=1.0)  # 4 MiB / 1 GB/s ~ 4.2ms: nothing covers it
    fast = _reordered_node_names(build(), bandwidth_bytes_per_ns=100.0)  # ~42us: one 0.1ms kernel is plenty
    assert slow.index("ld") < fast.index("ld")
    assert fast == ["c0", "c1", "ld", "c2", "w", "user"]


def test_graph_without_loads_is_returned_untouched():
    order = [_compute_node("c0", 1e6), _compute_node("c1", 1e6)]
    assert _reordered_node_names(order) == ["c0", "c1"]


def test_wait_is_found_through_the_multioutput_unpack():
    """This is the shape a real compile produces.

    A custom op's result reaches its consumers through a ``MultiOutput`` unpack,
    so the wait is two hops from the load.  Looking only at direct readers finds
    the unpack, decides it is not a wait, and drops the load from the plan --
    which is not an error, just an overlap that never happens.
    """
    order = [
        _compute_node("c0", 2e6),
        _compute_node("c1", 2e6),
        _load_node("ld", 10),
        _unpack_node("mo", "ld", 10),
        _wait_node("w", "mo"),
        _compute_node("user", 1e6, deps=["w"]),
    ]
    out = _reordered_node_names(order)
    assert out.index("ld") < out.index("c1"), "the load must be hoisted, not skipped"
    # The unpack reads only the load's buffer, so it travels with it and stays adjacent.
    assert out.index("mo") == out.index("ld") + 1


def test_live_ranges_never_overlap_however_tight_the_chain():
    """A one-buffer budget keeps all four closed live ranges disjoint.

    No residency is requested, so synthetic loads need no host slots or CUDA.
    Computes do not read the waits here; each live range ends at its wait.
    """
    order = [_compute_node("c0", 9e6)]
    for i in range(4):
        order += [_load_node(f"ld{i}", 4), _wait_node(f"w{i}", f"ld{i}"), _compute_node(f"m{i}", 3e6)]
    out = _reordered_node_names(order, max_inflight_bytes=4 * BYTES_PER_MIB)

    live = sorted((out.index(f"ld{i}"), out.index(f"w{i}")) for i in range(4))
    assert all(start < end for start, end in live)
    for (s0, e0), (s1, e1) in zip(live, live[1:]):
        assert e0 < s1, f"two buffers live at once: [{s0},{e0}] and [{s1},{e1}]"


def test_the_budget_charges_for_the_last_user_not_the_last_wait():
    """Charge a load through its last reader, even after its wait.
    The second load may share that interval only when both buffers fit the budget."""

    def build():
        return [
            _compute_node("c0", 5e6),
            _compute_node("c1", 5e6),
            _load_node("ld0", 8),
            _wait_node("w0", "ld0"),
            _compute_node("mid", 5e6),
            _compute_node("late0", 1e3, deps=["w0"]),
            _load_node("ld1", 8),
            _wait_node("w1", "ld1"),
            _compute_node("u1", 1e3, deps=["w1"]),
        ]

    tight = _reordered_node_names(build(), max_inflight_bytes=8 * BYTES_PER_MIB)
    assert tight.index("ld1") + 1 == tight.index("w1"), "late0 still reads ld0 where ld1 wants to start"

    wide = _reordered_node_names(build(), max_inflight_bytes=16 * BYTES_PER_MIB)
    assert wide.index("ld1") < wide.index("mid"), "given room for both, ld1 hides behind mid"


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_a_lone_unhideable_load_is_bought_out_only_when_asked():
    """A load with no preceding compute becomes resident only when given a residency budget."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    def run(resident):
        get_global_host_weight_store().reset()
        shard = torch.randn(2 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)
        slot = _park_weight_in_host_store(shard)
        order = [_load_node("ld", 2, slot=slot), _wait_node("w", "ld"), _compute_node("user", 1e6, deps=["w"])]
        _reordered_node_names(order, max_resident_bytes=resident)
        return get_global_host_weight_store().is_resident(slot), shard

    resident, shard = run(0)
    assert not resident and shard.untyped_storage().nbytes() == 0, "it should still be offloaded"
    resident, _ = run(2 * BYTES_PER_MIB)
    assert resident, "given the budget, the transfer stops happening"


def _settle_weight_on_device(cpu_original: torch.Tensor) -> int:
    """Defer a weight, promote it, and complete it on the device, leaving it with no host copy."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.runtime.host_weights import zero_placeholder_host_buffers

    store = get_global_host_weight_store()
    device_standin = torch.empty_like(cpu_original, device="cuda")
    device_standin.untyped_storage().resize_(0)
    (placeholder,) = zero_placeholder_host_buffers([(cpu_original.shape, cpu_original.dtype)])
    slot = store.bind_deferred_weight(
        placeholder=placeholder, device_standin=device_standin, parameter_name="settled", pending_source=cpu_original
    )
    store.make_weights_resident([slot])
    store.complete_pending_slot_on_device(slot)
    return slot


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_a_weight_without_host_copy_spends_the_residency_budget_first():
    """A later compile must keep a device-only weight resident and charge it to the budget,
    so the budget it alone fills cannot also buy out an earlier, unhideable load."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    host_shard = torch.randn(4 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)
    host_slot = _park_weight_in_host_store(host_shard)
    device_only_slot = _settle_weight_on_device(torch.randn(4 * BYTES_PER_MIB // 2, dtype=torch.bfloat16))
    order = [
        _load_node("ld_host", 4, slot=host_slot),
        _wait_node("w_host", "ld_host"),
        _compute_node("user_host", 1e6, deps=["w_host"]),
        _load_node("ld_device", 4, slot=device_only_slot),
        _wait_node("w_device", "ld_device"),
        _compute_node("user_device", 1e6, deps=["w_device"]),
    ]

    _reordered_node_names(order, max_resident_bytes=4 * BYTES_PER_MIB)

    store = get_global_host_weight_store()
    assert store.is_resident(device_only_slot) and store.is_device_only(device_only_slot)
    assert not store.is_resident(host_slot) and host_shard.untyped_storage().nbytes() == 0


def _equal_boundary_order():
    """``ld0.last_user_index`` lands exactly on where ld1 wants to start."""
    return [
        _compute_node("c0", 5e6),
        _load_node("ld0", 4),
        _wait_node("w0", "ld0"),
        _compute_node("user0", 1e6, deps=["w0"]),
        _load_node("ld1", 4),
        _wait_node("w1", "ld1"),
        _compute_node("user1", 1e6, deps=["w1"]),
    ]


@pytest.mark.parametrize(
    "budget_mib,expected",
    [
        pytest.param(4, ["ld0", "c0", "w0", "user0", "ld1", "w1", "user1"], id="one-buffer"),
        pytest.param(8, ["ld0", "c0", "w0", "ld1", "user0", "w1", "user1"], id="two-buffers"),
    ],
)
def test_equal_boundary_overlap_requires_room_for_both_buffers(budget_mib, expected):
    """A load inserted before the previous buffer's last user makes both live.

    The shared boundary is legal when the budget pays for both 4 MiB buffers.
    """
    assert _reordered_node_names(_equal_boundary_order(), max_inflight_bytes=budget_mib * BYTES_PER_MIB) == expected


def test_adjacent_closed_ranges_both_stay_offloaded():
    """[at, last_user] and [last_user+1, ...] touch but do not overlap."""
    order = [
        _compute_node("c0", 5e6),
        _load_node("ld0", 4),
        _wait_node("w0", "ld0"),
        _compute_node("user0", 1e6, deps=["w0"]),
        _compute_node("mid", 1e6),
        _load_node("ld1", 4),
        _wait_node("w1", "ld1"),
        _compute_node("user1", 1e6, deps=["w1"]),
    ]
    out = _reordered_node_names(order)
    assert out.index("ld0") < out.index("c0"), "ld0 is still hoisted"
    assert out.index("ld1") < out.index("mid"), "ld1 is still hoisted"
    assert out.index("user0") < out.index("ld1"), "closed ranges may touch, not overlap"


def _make_load_task(name, *, deadline_index, last_user_index, transfer_bytes, required_overlap_ns=0.0):
    """A ``H2dLoadTask`` carrying only the fields the memory and pricing helpers read."""
    return H2dLoadTask(
        anchor=FakeSnode(name, "load"),
        moving_nodes=(),
        host_slot=0,
        deadline_index=deadline_index,
        last_user_index=last_user_index,
        required_overlap_ns=required_overlap_ns,
        earliest_launch_index=0,
        transfer_bytes=transfer_bytes,
    )


def test_latest_finish_chains_the_deadlines_backwards():
    """A transfer may not end after its own wait, nor after the next one starts."""
    compute_prefix_ns = [0.0, 100.0, 300.0, 600.0, 1000.0]
    early = _make_load_task(
        "early", deadline_index=2, last_user_index=4, transfer_bytes=BYTES_PER_MIB, required_overlap_ns=100.0
    )
    late = _make_load_task(
        "late", deadline_index=4, last_user_index=5, transfer_bytes=BYTES_PER_MIB, required_overlap_ns=250.0
    )

    limits = scheduler.latest_finish_times_ns([early, late], compute_prefix_ns)
    assert limits[late.anchor] == 1000.0, "the last one is held only by its own wait"
    assert limits[early.anchor] == 300.0, "its own wait is tighter than 1000 - 250"

    # Grow the later transfer until it is what binds the earlier one.
    late = dataclasses.replace(late, required_overlap_ns=800.0)
    limits = scheduler.latest_finish_times_ns([early, late], compute_prefix_ns)
    assert limits[early.anchor] == 200.0, "it now has to be done before `late` starts"


def test_issue_index_is_just_in_time():
    """The DMA starts at ``t_bus`` whatever index we pick, so pick the latest."""
    compute_prefix_ns = [0.0, 100.0, 300.0, 600.0, 1000.0]

    assert scheduler.latest_legal_launch_index(compute_prefix_ns, 300.0, 0, 4, -1) == 2
    assert scheduler.latest_legal_launch_index(compute_prefix_ns, 599.0, 0, 4, -1) == 2, "600 is later than the slot"
    assert scheduler.latest_legal_launch_index(compute_prefix_ns, 0.0, 0, 4, -1) == 0

    assert scheduler.latest_legal_launch_index(compute_prefix_ns, 1000.0, 0, 3, -1) == 2, "never past its own wait"
    assert scheduler.latest_legal_launch_index(compute_prefix_ns, 0.0, 2, 4, -1) == 2, "never before its producers"
    assert scheduler.latest_legal_launch_index(compute_prefix_ns, 0.0, 0, 4, 3) == 3, "never before the load ahead of it"


def test_peak_counts_a_promoted_weight_twice_where_its_copy_runs():
    """Promotion is not a memory saving: the load still allocates an output.

    ``h2d_load`` copies even a resident slot into a fresh buffer, so a promoted
    weight costs its bytes for the whole graph AND again where its load runs.
    """
    kept = _make_load_task("kept", deadline_index=4, last_user_index=3, transfer_bytes=4 * BYTES_PER_MIB)
    resident = _make_load_task("resident", deadline_index=11, last_user_index=11, transfer_bytes=8 * BYTES_PER_MIB)
    original_index_by_node = {kept.anchor: 0, resident.anchor: 10}
    launch_index_by_anchor = {kept.anchor: 0}
    resident_anchors = {resident.anchor}

    peak_bytes = memory.weight_storage_peak_bytes(
        [kept, resident], launch_index_by_anchor, original_index_by_node, resident_anchors
    )
    assert peak_bytes == 8 * BYTES_PER_MIB + 8 * BYTES_PER_MIB

    resident = dataclasses.replace(resident, last_user_index=3)  # its buffer now overlaps the kept load's
    original_index_by_node[resident.anchor] = 1
    peak_bytes = memory.weight_storage_peak_bytes(
        [kept, resident], launch_index_by_anchor, original_index_by_node, resident_anchors
    )
    assert peak_bytes == 8 * BYTES_PER_MIB + 12 * BYTES_PER_MIB


def test_inflight_occupancy_finds_the_earliest_fitting_start():
    """Find the earliest launch whose closed live range fits the remaining byte budget."""
    inflight_memory = memory.InflightMemoryBudget(budget_bytes=10)
    inflight_memory.reserve_live_range(4, 8, 6)  # 6 bytes live over the closed range [4, 8]

    assert inflight_memory.earliest_start_index(12, 4) == 0, "4 fits alongside 6 in a 10-byte budget"
    assert inflight_memory.earliest_start_index(12, 5) == 9, "5 does not, so it has to start past the range"
    assert inflight_memory.earliest_start_index(3, 5) == 0, "a range ending before the occupied one never meets it"
    assert inflight_memory.earliest_start_index(4, 5) == 5, "closed ranges touching at one index is an overlap"

    # The sweep books every load unhoisted and releases one only to place it, so
    # a release has to undo a reservation exactly -- a leaked delta silently
    # shrinks the budget for every load after it.
    inflight_memory.release_live_range(4, 8, 6)
    assert inflight_memory.earliest_start_index(12, 10) == 0


def test_inflight_peak_counts_closed_interval_touch():
    """Same-index start/end is overlap under a closed interval; peak is the sum."""

    class _Fake:
        def __init__(self, last_user_index, transfer_bytes):
            self.anchor = object()
            self.last_user_index = last_user_index
            self.transfer_bytes = transfer_bytes

    earlier = _Fake(last_user_index=4, transfer_bytes=100)
    later = _Fake(last_user_index=7, transfer_bytes=50)
    peak = memory.inflight_peak_bytes([earlier, later], {earlier.anchor: 0, later.anchor: 4})
    assert peak == 150

    later_after = _Fake(last_user_index=7, transfer_bytes=50)
    peak_adjacent = memory.inflight_peak_bytes([earlier, later_after], {earlier.anchor: 0, later_after.anchor: 5})
    assert peak_adjacent == 100


def test_a_load_window_is_sized_from_its_unpack():
    """The load itself carries no size (a FallbackKernel); reading it there would
    size every window as zero and leave every load where phase 1 parked it."""

    def build(mib):
        order = [_compute_node(f"c{i}", 3e5) for i in range(6)]
        order.append(_load_node("ld", 0))
        order.append(_unpack_node("mo", "ld", mib))
        order.append(_wait_node("w", "mo"))
        order.append(_compute_node("user", 1e6, deps=["w"]))
        return order

    small = _reordered_node_names(build(1), bandwidth_bytes_per_ns=10.0)
    big = _reordered_node_names(build(4), bandwidth_bytes_per_ns=10.0)
    assert big.index("ld") < small.index("ld") < small.index("c5"), "a bigger load needs a longer window"
    assert big.index("mo") == big.index("ld") + 1


def test_a_late_small_load_is_not_dragged_to_the_front_of_the_graph():
    """A late small transfer must stay near its deadline after earlier large loads.

    Moving it to the front would hold its buffer across unrelated compute."""
    order = [_compute_node("c0", 6e5)]
    for i in range(3):
        order += [_load_node(f"big{i}", 4), _wait_node(f"wb{i}", f"big{i}"), _compute_node(f"ub{i}", 6e5, deps=[f"wb{i}"])]
    order += [_load_node("small", 1), _wait_node("ws", "small"), _compute_node("us", 1e3, deps=["ws"])]

    out = _reordered_node_names(order, max_inflight_bytes=64 * BYTES_PER_MIB)

    assert out.index("small") > out.index("wb2"), "it belongs to the block its deadline is in"
    assert out.index("small") < out.index("ub2"), "one boundary earlier, so the DMA still starts in time"
    # The big ones pipeline one block ahead of their own waits, which is the
    # whole prefetch depth this graph has room for.
    assert [n for n in out if n.startswith(("big", "small"))] == ["big0", "big1", "big2", "small"]


def test_large_transfer_keeps_the_window_under_inflight_pressure():
    """The early large transfer uses the long kernel; the late small one stays local.

    Hoisting the small load across the large one needlessly extends its lifetime."""
    # 20 MiB at 10 GB/s ~ 2.1ms; 2 MiB ~ 0.21ms.  One 5ms kernel hides either.
    order = [
        _compute_node("moe", 5e6),
        _load_node("big", 20),
        _wait_node("wb", "big"),
        _compute_node("after_big", 1e3, deps=["wb"]),
        _compute_node("gap", 1e6),
        _load_node("small", 2),
        _wait_node("ws", "small"),
        _compute_node("after_small", 1e3, deps=["ws"]),
    ]
    # 22 MiB budget: both can be live together, so memory is not the alibi.
    out = _reordered_node_names(order, max_inflight_bytes=22 * BYTES_PER_MIB)
    assert out.index("big") < out.index("moe"), "the large transfer claims the fat kernel"
    assert out.index("small") > out.index("after_big"), "the small one is not dragged across it"
    assert out.index("small") < out.index("ws")


def test_pick_weight_for_deficit_prefers_rank_private_over_host_shared():
    """Host-shared weights save 1/G Host RAM per HBM byte, so rank-private weights must win residency first."""
    shared_small = H2dLoadTask(
        anchor=FakeSnode("shared", "load"),
        moving_nodes=(),
        host_slot=0,
        host_sharing_group_size=8,
        deadline_index=1,
        last_user_index=2,
        required_overlap_ns=0.0,
        earliest_launch_index=0,
        transfer_bytes=2 * BYTES_PER_MIB,
    )
    private_large = H2dLoadTask(
        anchor=FakeSnode("private", "load"),
        moving_nodes=(),
        host_slot=1,
        host_sharing_group_size=1,
        deadline_index=1,
        last_user_index=2,
        required_overlap_ns=0.0,
        earliest_launch_index=0,
        transfer_bytes=4 * BYTES_PER_MIB,
    )

    # Small deficit where shared_small would win on size alone; private_large must be picked instead.
    picked = H2dLoadReorder._pick_weight_for_deficit(
        candidates=[shared_small, private_large], deficit_bytes=1 * BYTES_PER_MIB, remaining_resident_bytes=4 * BYTES_PER_MIB
    )
    assert picked is private_large

    # When the remaining budget cannot fit the private weight, fall back to the affordable shared weight.
    fallback = H2dLoadReorder._pick_weight_for_deficit(
        candidates=[shared_small, private_large], deficit_bytes=1 * BYTES_PER_MIB, remaining_resident_bytes=3 * BYTES_PER_MIB
    )
    assert fallback is shared_small


@requires_cuda
@pytest.mark.usefixtures("reset_host_weight_store")
def test_h2d_reorder_promotes_rank_private_slot_before_host_shared_slot():
    """With a 4 MiB residency budget, H2dLoadReorder must promote the 4 MiB rank-private weight over the 2 MiB shared one."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    store = get_global_host_weight_store()
    shared_shard = torch.randn(2 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)
    private_shard = torch.randn(4 * BYTES_PER_MIB // 2, device="cuda", dtype=torch.bfloat16)
    shared_slot = _park_weight_in_host_store(shared_shard, name="dense.weight")
    private_slot = _park_weight_in_host_store(private_shard, name="expert.weight")
    store.set_host_sharing_group_size(shared_slot, 8)
    store.set_host_sharing_group_size(private_slot, 1)

    order = [
        _compute_node("c0", 4e5),
        _load_node("ld_shared", 2, slot=shared_slot),
        _wait_node("w_shared", "ld_shared"),
        _compute_node("u_shared", 1e5, deps=["w_shared"]),
        _load_node("ld_private", 4, slot=private_slot),
        _wait_node("w_private", "ld_private"),
        _compute_node("u_private", 1e5, deps=["w_private"]),
    ]
    _reordered_node_names(order, bandwidth_bytes_per_ns=10.0, max_resident_bytes=4 * BYTES_PER_MIB)

    assert store.is_resident(private_slot)
    assert not store.is_resident(shared_slot)


def test_search_resident_weights_brackets_below_one_256th_on_compute_rich_graphs():
    """Long compute-rich graphs can have feasible densities << 1/256; search must still spend the budget."""
    order = []
    for i in range(10):
        # 500 ms compute per layer at 10 GB/s -> 5 GB overlap/layer >> 8 MiB weight (density ~0.0016 << 1/256).
        order.append(_compute_node(f"c{i}", 5e8))
        order.append(_load_node(f"l{i}", 8, slot=i))
        order.append(_wait_node(f"w{i}", f"l{i}"))
        order.append(_compute_node(f"u{i}", 0.0, deps=[f"w{i}"]))
    graph = SnodeH2dLoadGraph(order)
    cost = SnodeCostView(lambda s: s.runtime_ns)
    reorder = H2dLoadReorder(bandwidth_bytes_per_ns=10.0, window_margin_ns=0.0, runtime_ns_fn=lambda s: s.runtime_ns)
    tasks = reorder.build_transfer_tasks(graph=graph, cost=cost, call_state=H2dLoadCallState())
    compute_prefix_ns = cost.compute_prefix_ns(graph.order)

    resident_anchors = reorder._search_resident_weights(
        tasks=tasks, compute_prefix_ns=compute_prefix_ns, resident_budget_bytes=40 * BYTES_PER_MIB
    )
    resident_bytes = sum(t.transfer_bytes for t in tasks if t.anchor in resident_anchors)
    assert resident_bytes == 40 * BYTES_PER_MIB


def test_cold_start_stall_does_not_cascade_into_later_layers():
    """An exposed cold-start load stalls compute at its own wait and settles its debt there;
    later layers whose compute hides their loads must still hoist and overlap immediately."""
    # 20 MiB at 10 GB/s = 2.097 ms per load; 0.1 ms cold-start compute -> ~2.0 ms exposed on L0.
    # Each following layer has 2.5 ms compute (> 2.097 ms), so L1..L4 must overlap completely.
    order = [_compute_node("c0", 1e5)]
    prev_dep = "c0"
    for i in range(5):
        order += [
            _load_node(f"l{i}", 20, slot=i),
            _wait_node(f"w{i}", f"l{i}"),
            _compute_node(f"u{i}", 2.5e6, deps=[prev_dep, f"w{i}"]),
        ]
        prev_dep = f"u{i}"

    out = _reordered_node_names(order, bandwidth_bytes_per_ns=10.0, max_inflight_bytes=64 * BYTES_PER_MIB)

    # Every layer after L0 must hoist ahead of the previous layer's compute instead of staying serialized.
    for i in range(1, 5):
        assert out.index(f"l{i}") < out.index(f"u{i - 1}"), f"l{i} failed to hoist ahead of u{i - 1}: {out}"


def test_sustained_bus_deficit_keeps_hoisting_each_layer_instead_of_serializing():
    """When every layer's load slightly exceeds its compute, each layer should still hoist ahead
    of the preceding compute and expose only the incremental deficit rather than collapsing to serial."""
    # 20 MiB at 10 GB/s = 2.097 ms per load vs 1.8 ms compute per layer (~0.3 ms deficit/layer).
    order = [_compute_node("c0", 1.8e6)]
    prev_dep = "c0"
    for i in range(6):
        order += [
            _load_node(f"l{i}", 20, slot=i),
            _wait_node(f"w{i}", f"l{i}"),
            _compute_node(f"u{i}", 1.8e6, deps=[prev_dep, f"w{i}"]),
        ]
        prev_dep = f"u{i}"

    out = _reordered_node_names(order, bandwidth_bytes_per_ns=10.0, max_inflight_bytes=64 * BYTES_PER_MIB)

    for i in range(1, 6):
        assert out.index(f"l{i}") < out.index(f"u{i - 1}"), f"l{i} collapsed to unhoisted: {out}"


def test_scheduler_rebases_bus_after_exposed_deadline_stall():
    """Verify exact unhidden_ns accounting: a cold-start stall at L0 is exposed once and
    settled at L0's deadline, leaving L1..L2 fully hidden with zero cascading exposure."""
    from magi_compiler.passes.transfer_overlap.task import TransferTask

    # prefix_ns: L0 deadline at idx 1 (2 ms), L1 at idx 2 (26 ms), L2 at idx 3 (50 ms)
    prefix_ns = [0.0, 2e6, 26e6, 50e6, 74e6]
    anchors = [FakeSnode(f"ld{i}", "load") for i in range(3)]
    tasks = [
        TransferTask(
            anchor=anchors[0],
            moving_nodes=(),
            earliest_launch_index=0,
            deadline_index=1,
            required_overlap_ns=36e6,
            last_user_index=2,
        ),
        TransferTask(
            anchor=anchors[1],
            moving_nodes=(),
            earliest_launch_index=0,
            deadline_index=2,
            required_overlap_ns=23e6,
            last_user_index=3,
        ),
        TransferTask(
            anchor=anchors[2],
            moving_nodes=(),
            earliest_launch_index=0,
            deadline_index=3,
            required_overlap_ns=23e6,
            last_user_index=4,
        ),
    ]
    orig_idx = {a: i for i, a in enumerate(anchors)}
    result = scheduler.schedule_transfers_alap(tasks, prefix_ns, orig_idx, float("inf"))

    assert result.unhidden_ns_by_anchor[anchors[0]] == pytest.approx(34e6)
    assert result.unhidden_ns_by_anchor[anchors[1]] == pytest.approx(0.0)
    assert result.unhidden_ns_by_anchor[anchors[2]] == pytest.approx(0.0)
    assert result.launch_index_by_anchor[anchors[1]] == 1
    assert result.launch_index_by_anchor[anchors[2]] == 2
