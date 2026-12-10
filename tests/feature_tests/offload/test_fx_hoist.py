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

"""Verify FX-order H2D load placement for the eager backend on synthetic layer chains."""

import pytest
import torch
import torch.fx as fx

from magi_compiler.passes.weight_offload import hoist_h2d_loads_in_fx, time_and_place_h2d_loads_again
from magi_compiler.passes.weight_offload.runtime import host_weights
from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD
from magi_compiler.passes.weight_offload.schedule import fx_hoist

_WAIT = torch.ops._c10d_functional.wait_tensor.default
_ALL_TO_ALL = torch.ops._c10d_functional.all_to_all_single.default
_MM = torch.ops.aten.mm.default
_T = torch.ops.aten.t.default
_WEIGHT_BYTES = 4 * 4 * 4


class _FakeHostWeightStore:
    """Every slot has a rank-private host copy; records the slots made resident."""

    def __init__(self) -> None:
        self.resident_slots: list[int] = []

    def is_device_only(self, slot: int) -> bool:
        return False

    def host_sharing_group_size(self, slot: int) -> int:
        return 1

    def make_weights_resident(self, slots) -> int:
        self.resident_slots.extend(slots)
        return len(slots) * _WEIGHT_BYTES


@pytest.fixture(autouse=True)
def store(monkeypatch) -> _FakeHostWeightStore:
    fake_store = _FakeHostWeightStore()
    monkeypatch.setattr(fx_hoist, "get_global_host_weight_store", lambda: fake_store)
    monkeypatch.setattr(host_weights, "get_global_host_weight_store", lambda: fake_store)
    return fake_store


def _meta():
    return torch.empty(4, 4, device="meta")


def _call(graph: fx.Graph, target, args, example_value) -> fx.Node:
    node = graph.call_function(target, args)
    node.meta["example_value"] = example_value
    return node


def _layer_chain(
    num_layers: int, *, reread_first_weight_view: bool = False, all_to_all_after_layer: int | None = None
) -> fx.GraphModule:
    """``x @ w0 @ w1 ...`` with each load right above its reader, as ``insert_h2d_loads`` leaves it."""
    graph = fx.Graph()
    hidden = graph.placeholder("x")
    weights = [graph.placeholder(f"w{slot}") for slot in range(num_layers)]
    first_weight_view = None
    for slot, weight in enumerate(weights):
        loaded = _meta()
        wait = _call(graph, _WAIT, (_call(graph, H2D_LOAD, (weight, slot), loaded),), loaded)
        if slot == 0 and reread_first_weight_view:
            wait = first_weight_view = _call(graph, _T, (wait,), loaded.t())
        hidden = _call(graph, _MM, (hidden, wait), _meta())
        if slot == all_to_all_after_layer:
            hidden = _call(graph, _WAIT, (_call(graph, _ALL_TO_ALL, (hidden, [1, 1], [1, 1], "ep"), _meta()),), _meta())
    if first_weight_view is not None:
        hidden = _call(graph, _MM, (hidden, first_weight_view), _meta())
    graph.output(hidden)
    return fx.GraphModule(torch.nn.Module(), graph)


def _op_order(graph_module: fx.GraphModule) -> list[str]:
    def label(node: fx.Node) -> str:
        if node.target is H2D_LOAD:
            return f"load{node.args[1]}"
        if node.target is _ALL_TO_ALL:
            return "a2a"
        if node.target is _WAIT:
            source = node.args[0]
            return "wait_a2a" if source.target is _ALL_TO_ALL else f"wait{source.args[1]}"
        return "t" if node.target is _T else "mm"

    return [label(node) for node in graph_module.graph.nodes if node.op == "call_function"]


def test_a_budget_for_every_weight_makes_them_all_resident_in_place(store):
    graph_module = _layer_chain(3)
    expected_order = _op_order(graph_module)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=2**20)
    assert store.resident_slots == [0, 1, 2]
    assert _op_order(graph_module) == expected_order


def test_residency_takes_the_front_weight_and_the_rest_hoist_above_it(store):
    graph_module = _layer_chain(3)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=3 * _WEIGHT_BYTES)
    # Two loads' worth of in-flight room; the third goes where bus bytes pile up soonest, the first deadline.
    assert store.resident_slots == [0]
    assert _op_order(graph_module) == ["load1", "load2", "load0", "wait0", "mm", "wait1", "mm", "wait2", "mm"]


def test_default_budget_keeps_one_load_ahead():
    graph_module = _layer_chain(3)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=0)
    assert _op_order(graph_module) == ["load0", "load1", "wait0", "mm", "load2", "wait1", "mm", "wait2", "mm"]


def test_budget_at_the_unhoisted_peak_leaves_loads_in_place():
    graph_module = _layer_chain(3)
    expected_order = _op_order(graph_module)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=_WEIGHT_BYTES)
    assert _op_order(graph_module) == expected_order


def test_a_view_read_later_keeps_its_weight_in_flight():
    graph_module = _layer_chain(3, reread_first_weight_view=True)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=2 * _WEIGHT_BYTES)
    # w0 stays alive through its view until the last mm, so w2 must wait for w1's buffer.
    assert _op_order(graph_module) == ["load0", "load1", "wait0", "t", "mm", "wait1", "mm", "load2", "wait2", "mm", "mm"]


def test_a_load_that_waits_for_the_collective_input_launches_behind_the_collective():
    graph_module = _layer_chain(2, all_to_all_after_layer=0)
    # One weight in flight: w1 can only launch once mm has read w0, which is when the all-to-all's input is ready.
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=_WEIGHT_BYTES, share_link_with_collectives=True)
    assert _op_order(graph_module) == ["load0", "wait0", "mm", "a2a", "load1", "wait_a2a", "wait1", "mm"]


def test_a_load_with_compute_left_before_the_collective_launches_ahead_of_it():
    graph_module = _layer_chain(2, all_to_all_after_layer=0)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=0, share_link_with_collectives=True)
    assert _op_order(graph_module) == ["load0", "load1", "wait0", "mm", "a2a", "wait_a2a", "wait1", "mm"]


def test_without_link_sharing_a_load_launches_ahead_of_the_collective():
    graph_module = _layer_chain(2, all_to_all_after_layer=0)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=_WEIGHT_BYTES)
    assert _op_order(graph_module) == ["load0", "wait0", "mm", "load1", "a2a", "wait_a2a", "wait1", "mm"]


def _place_on_measured_costs(graph_module: fx.GraphModule, mm_ns: list[float], all_to_all_ns: float = 0.0) -> None:
    nodes = list(graph_module.graph.nodes)
    costs = fx_hoist._MeasuredCosts(
        compute_ns_by_node=dict(zip((node for node in nodes if node.target is _MM), mm_ns)),
        link_ns_by_collective={node: all_to_all_ns for node in nodes if node.target is _ALL_TO_ALL},
    )
    fx_hoist._place_by_measured_time(graph_module, fx_hoist._measured_placement_of(graph_module), costs)


def test_measured_costs_launch_a_load_just_in_time_behind_a_long_kernel():
    graph_module = _layer_chain(3)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=0, bandwidth_bytes_per_ns=_WEIGHT_BYTES / 100)
    assert _op_order(graph_module) == ["load0", "load1", "wait0", "mm", "load2", "wait1", "mm", "wait2", "mm"]
    _place_on_measured_costs(graph_module, mm_ns=[1e3, 1e6, 1e3])
    # w1's load cannot hide behind the short first mm anyway; w2's hides behind the long second one.
    assert _op_order(graph_module) == ["load0", "wait0", "mm", "load1", "wait1", "load2", "mm", "wait2", "mm"]


def test_measured_costs_queue_a_load_that_starts_after_the_collective_behind_it():
    graph_module = _layer_chain(3, all_to_all_after_layer=0)
    hoist_h2d_loads_in_fx(
        graph_module, weight_budget_bytes=0, share_link_with_collectives=True, bandwidth_bytes_per_ns=_WEIGHT_BYTES / 1.5e6
    )
    assert _op_order(graph_module)[:6] == ["load0", "load1", "wait0", "mm", "a2a", "load2"]
    _place_on_measured_costs(graph_module, mm_ns=[1e6, 1e6, 1e6], all_to_all_ns=1e6)
    # w0's load holds the load stream past the all-to-all's launch, so w1's would hold the all-to-all back.
    assert _op_order(graph_module) == [
        "load0",
        "wait0",
        "mm",
        "a2a",
        "load1",
        "wait_a2a",
        "wait1",
        "load2",
        "mm",
        "wait2",
        "mm",
    ]


def test_without_a_bandwidth_the_graph_runs_as_hoisted():
    graph_module = _layer_chain(2)
    hoist_h2d_loads_in_fx(graph_module, weight_budget_bytes=0)
    assert time_and_place_h2d_loads_again(graph_module) is graph_module
    assert "forward" not in vars(graph_module)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="times on the CUDA streams")
def test_the_timed_call_frees_unused_values():
    class Chain(torch.nn.Module):
        def forward(self, x):
            for _ in range(4):
                torch.mul(x, 3)
                x = x * 2
            return x

    graph_module = fx.symbolic_trace(Chain())
    x = torch.empty(2**20, device="cuda")

    def peak_bytes(run) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_bytes = torch.cuda.memory_allocated()
        run()
        return torch.cuda.max_memory_allocated() - start_bytes

    assert peak_bytes(lambda: fx_hoist._TimedRun(graph_module).run(x)) == peak_bytes(lambda: graph_module(x))
