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

"""FsdpOverlapReorder integration test.

The reorder pass is an Inductor scheduler callback that needs a process group + a
real ``torch.compile``, so we drive it via a ``torchrun`` subprocess helper
(fsdp_overlap_helper/reorder_helper.py) and assert on its stdout markers -- same
subprocess pattern as test_autograd_function_cache_flag.py.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

_REORDER_HELPER_PATH = Path(__file__).parent / "fsdp_overlap_helper" / "reorder_helper.py"
_RANK_CONSENSUS_HELPER_PATH = Path(__file__).parent / "fsdp_overlap_helper" / "reorder_rank_helper.py"

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_torchrun = pytest.mark.skipif(shutil.which("torchrun") is None, reason="requires torchrun")


def _run_reorder_helper(nproc: int, *extra: str, port: str = "29631") -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = env.get("MAGI_LOGGING_LEVEL", "info")
    return subprocess.run(
        ["torchrun", f"--nproc_per_node={nproc}", f"--master_port={port}", str(_REORDER_HELPER_PATH), *extra],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


@requires_torchrun
def test_reorder_negotiates_on_a_rank_without_weight_gathers():
    """Two gloo ranks, only one with a weight gather: both join the negotiation and abort, neither hangs."""
    root = str(Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    env["PYTHONPATH"] = root if not env.get("PYTHONPATH") else root + os.pathsep + env["PYTHONPATH"]
    env["MAGI_LOGGING_LEVEL"] = env.get("MAGI_LOGGING_LEVEL", "info")
    process_result = subprocess.run(
        ["torchrun", "--nproc_per_node=2", "--master_port=29637", str(_RANK_CONSENSUS_HELPER_PATH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-3000:]}"
    assert "REORDER_RANK_PASS" in process_result.stdout, combined_log[-3000:]


@requires_cuda
@requires_torchrun
def test_reorder_single_rank():
    """world=1: the reorder pass runs inside a real compile, sees a weight gather,
    reorders without error, and the compiled output matches eager."""
    process_result = _run_reorder_helper(1)
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-3000:]}"
    assert "REORDER_CALLED gathers=1" in process_result.stdout, combined_log[-3000:]
    assert "REORDER_OK ran=True" in process_result.stdout, combined_log[-3000:]
    assert "REORDER_PASS" in process_result.stdout, combined_log[-3000:]


@requires_cuda
@requires_torchrun
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_reorder_multi_rank():
    """world=2: same, with a real 2-rank all-gather group."""
    process_result = _run_reorder_helper(2)
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-3000:]}"
    assert "REORDER_SKELETON ok=True" in process_result.stdout, combined_log[-3000:]
    assert "REORDER_PASS" in process_result.stdout, combined_log[-3000:]


@requires_torchrun
def test_reorder_mode_ladder():
    """Matching skeletons use slots; mismatched skeletons pin, and failed pricing or counts abort."""
    process_result = _run_reorder_helper(2, "--modes-only", port="29633")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-3000:]}"
    assert "REORDER_MODES ok=True" in process_result.stdout, combined_log[-3000:]


@requires_cuda
@requires_torchrun
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_reorder_graph_mismatch_slot_mode():
    """Different rank-local compute must still emit matching collective order and match eager."""
    process_result = _run_reorder_helper(2, "--mismatch", port="29632")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-3000:]}"
    assert "REORDER_SLOT" in process_result.stdout, combined_log[-3000:]
    assert "REORDER_SKELETON ok=True" in process_result.stdout, combined_log[-3000:]
    assert "REORDER_PASS" in process_result.stdout, combined_log[-3000:]


@requires_cuda
@requires_torchrun
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_reorder_copy_engine_recognition():
    """world=2, gathers served by the copy engine out of a symmetric buffer.

    The gather is an opaque fallback kernel, so if the pass fails to see through
    it nothing is planned and ``gathers`` comes out 0.  Destinations are fresh
    ``empty``s -- Inductor owns liveness -- so the only extra invariant is that
    the three launches are recognized and the compiled answer matches NCCL.
    """
    process_result = _run_reorder_helper(2, "--copy-engine", port="29634")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-3000:]}"
    assert "REORDER_CALLED gathers=3" in process_result.stdout, combined_log[-3000:]  # all three were recognized
    assert "REORDER_FINITE ok=True" in process_result.stdout, combined_log[-3000:]  # ... and match the NCCL answer
    assert "REORDER_PASS" in process_result.stdout, combined_log[-3000:]


# ---------------------------------------------------------------------------
# depth-1 prefetch: the gather before this one is the floor
# ---------------------------------------------------------------------------
class _FakeTensor:
    """An IR node of a known size, which is all ir_node_bytes reads."""

    def __init__(self, numel, itemsize=2):
        self.numel, self.itemsize = numel, itemsize

    def get_size(self):
        return (self.numel,)

    def get_dtype(self):
        return self

    def get_name(self):
        return "tensor"


class _FakeGather:
    """Just enough surface for build_transfer_tasks to treat this as a weight gather."""

    def __init__(self, name, numel=64):
        self.name = name
        self.node = _FakeTensor(numel)

    def get_name(self):
        return self.name


class _FakeGraph:
    """Every gather is legal from the top of the graph, which is what makes the floor visible."""

    def __init__(self, launches):
        self.order = launches
        self.original_index_by_node = {launch: 10 * (i + 1) for i, launch in enumerate(launches)}

    def earliest_legal_index(self, moving_nodes):
        return 0


def _prepare_reorder(monkeypatch, launches):
    from magi_compiler.passes.fsdp_overlap import reorder as reorder_mod
    from magi_compiler.passes.transfer_overlap.rank_sync import PlacementConsensus

    monkeypatch.setattr(reorder_mod, "weight_gathers", lambda order: launches)
    monkeypatch.setattr(reorder_mod.rank_sync, "collective_skeleton", lambda order: ([], []))
    monkeypatch.setattr(
        reorder_mod.rank_sync,
        "negotiate_placement_mode",
        lambda **kwargs: PlacementConsensus(placement_mode="slot", sync_group=None, world_size=1),
    )
    monkeypatch.setattr(reorder_mod.FsdpOverlapReorder, "_collect_moving_nodes", lambda self, launch, g, c: [launch])
    monkeypatch.setattr(reorder_mod.FsdpOverlapReorder, "_has_nontransparent_consumer", lambda self, m, g, c: True)


def _build_tasks(monkeypatch, launches, **kwargs):
    from magi_compiler.passes.fsdp_overlap import reorder as reorder_mod
    from magi_compiler.passes.transfer_overlap import CostView

    _prepare_reorder(monkeypatch, launches)
    pass_ = reorder_mod.FsdpOverlapReorder(**kwargs)
    graph = _FakeGraph(launches)
    state = reorder_mod.FsdpOverlapCallState()
    tasks = pass_.build_transfer_tasks(graph, CostView(lambda snode: 1000.0), state)
    return [task.earliest_launch_index for task in tasks]


def test_a_gather_is_not_hoisted_past_the_gather_before_it(monkeypatch):
    """Without a floor every gather hoists to index 0 and all of them stay resident at once."""
    launches = [_FakeGather(f"ag{i}") for i in range(3)]

    assert _build_tasks(monkeypatch, launches) == [0, 10, 20]


def test_the_first_gather_still_hoists_as_far_as_it_is_legal(monkeypatch):
    """The floor is the gather before this one, so the first gather has none."""
    launches = [_FakeGather("ag0")]

    assert _build_tasks(monkeypatch, launches) == [0]


def test_depth_zero_lets_every_gather_hoist_as_far_as_it_is_legal(monkeypatch):
    """Graph weight offload leaves the card room for all of them, and then the floor only costs overlap."""
    launches = [_FakeGather(f"ag{i}") for i in range(3)]

    assert _build_tasks(monkeypatch, launches, gather_prefetch_depth=0) == [0, 0, 0]


def test_depth_two_floors_a_gather_on_the_one_two_places_back(monkeypatch):
    """Depth is how many gathers a launch may pass, so the first two have no floor to meet."""
    launches = [_FakeGather(f"ag{i}") for i in range(4)]

    assert _build_tasks(monkeypatch, launches, gather_prefetch_depth=2) == [0, 0, 10, 20]


def test_the_inflight_budget_is_unbounded_only_when_it_is_zero():
    """0 MiB means no budget; any other value is the ceiling the placement works under."""
    from magi_compiler.passes.fsdp_overlap import reorder as reorder_mod

    assert reorder_mod.FsdpOverlapReorder(max_inflight_gather_mib=0).inflight_budget_bytes == float("inf")
    assert reorder_mod.FsdpOverlapReorder(max_inflight_gather_mib=4096).inflight_budget_bytes == 4096 * (1 << 20)


def test_a_gather_task_carries_the_bytes_it_leaves_resident(monkeypatch):
    """A task priced at zero bytes makes the in-flight budget vacuous, whatever it is set to."""
    from magi_compiler.passes.fsdp_overlap import reorder as reorder_mod
    from magi_compiler.passes.transfer_overlap import CostView

    launches = [_FakeGather(f"ag{i}", numel=64) for i in range(3)]
    _prepare_reorder(monkeypatch, launches)

    tasks = reorder_mod.FsdpOverlapReorder().build_transfer_tasks(
        _FakeGraph(launches), CostView(lambda snode: 1000.0), reorder_mod.FsdpOverlapCallState()
    )

    assert [task.transfer_bytes for task in tasks] == [128, 128, 128]


def test_a_gather_without_unpacks_is_priced_on_its_head_alone():
    """Shard preparation moves with the gather but is not what the gather leaves resident."""
    from magi_compiler.passes.snode_utils import moved_group_bytes

    gather, shard_prep = _FakeGather("ag0", numel=64), _FakeGather("prep", numel=4096)

    assert moved_group_bytes([gather, shard_prep]) == 128
