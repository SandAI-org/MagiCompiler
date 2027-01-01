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

"""Compile-time host offload of FSDP shards and ordinary model parameters.

Three layers, tested separately because they fail in different ways:

* ``host_weights`` -- the bytes actually leave the device, and come back identical.
* ``magi::h2d_load`` -- the copy runs on its own stream and is published as a
  ``Work``, so ``wait_tensor`` is what makes it visible.  An op that silently
  synchronized instead would pass every correctness check and overlap nothing.
* the FX pass -- the load lands ABOVE the dtype cast and BELOW nothing, and the
  gather ends up reading the loaded copy rather than the freed shard.

FSDP cases use a per-test 1-rank process group and device mesh. Plain-parameter
cases also cover ranks whose offload pass inserts no load. Runtime and integration cases need CUDA.
"""

import os
import pickle

import pytest
import torch
import torch.fx as fx

from magi_compiler.passes.weight_offload import PlainParamSource, bind_host_slots_to_graph, insert_h2d_loads
from magi_compiler.utils.device import is_cuda_alike_device, is_gpu_available

requires_cuda = pytest.mark.skipif(not is_gpu_available(), reason="requires an accelerator")

_ALL_GATHER_OP = torch.ops._c10d_functional.all_gather_into_tensor.default
_WAIT_TENSOR_OP = torch.ops._c10d_functional.wait_tensor.default
_TO_COPY = torch.ops.aten._to_copy.default


@pytest.fixture
def dist_1rank():
    """A per-test process group, so later plain-parameter cases stay standalone."""
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29663")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    created = False
    if not dist.is_initialized():
        backend = "nccl" if is_gpu_available() else "gloo"
        dist.init_process_group(backend)
        created = True
    try:
        torch.cuda.set_device(0)
        from torch.distributed.device_mesh import init_device_mesh

        yield init_device_mesh("cuda", (1,))
    finally:
        if created:
            dist.destroy_process_group()


@pytest.fixture(autouse=True)
def reset_host_weight_store():
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    get_global_host_weight_store().reset()
    yield
    get_global_host_weight_store().reset()


def _park_weight_in_host_store(tensor: torch.Tensor, name: str = "") -> int:
    """Put ``tensor`` in the host pool the production way: reserve, fill, empty, adopt."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    host_buffer = get_global_host_weight_store().reserve_host_buffer(tuple(tensor.shape), tensor.dtype, parameter_name=name)
    host_buffer.copy_(tensor.detach())
    tensor.untyped_storage().resize_(0)
    return get_global_host_weight_store().bind_host_buffer(host_buffer, tensor, parameter_name=name)


# ------------------------------------------------ cross-rank agreement


def _free_port() -> str:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _scheduler_passes_worker(rank: int, world_size: int, port: str, out_dir: str) -> None:
    """Build one rank's scheduler passes, with a load on rank 0 only, and record their names."""
    import json

    import torch.distributed as dist

    from magi_compiler.config import FSDPConfig, OffloadConfig
    from magi_compiler.magi_backend.weight_transfer_pipeline import build_transfer_overlap_passes

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        passes = build_transfer_overlap_passes(
            fsdp_config=FSDPConfig(),
            offload_config=OffloadConfig(graph_weight_offload=True, offload_h2d_bandwidth_gbps=20.0),
            transfer_link_sharing="off",
            loads_inserted=rank == 0,
            default_passes=None,
        )
        names = [p if isinstance(p, str) else type(p).__name__ for p in passes or ()]
        with open(os.path.join(out_dir, f"{rank}.json"), "w") as f:
            json.dump(names, f)
    finally:
        dist.destroy_process_group()


def test_plain_param_scheduler_runs_on_every_rank_once_any_rank_loads(tmp_path):
    """One rank's loads turn on the overlap reorder everywhere; only ranks with loads place them."""
    import json

    import torch.multiprocessing as mp

    mp.spawn(_scheduler_passes_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)

    with_loads, without_loads = (json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(2))
    assert with_loads == ["SnodeCostProfile", "H2dLoadReorder"]
    assert without_loads == ["SnodeCostProfile"]


def _bandwidth_probe_worker(rank: int, world_size: int, port: str, out_dir: str) -> None:
    """Build one rank's scheduler passes for two graphs with the bandwidth probed, a load on rank 0 only, two ranks
    per host; record when this rank probed and the bandwidth it priced at."""
    import json
    import time

    import torch.distributed as dist

    from magi_compiler.config import FSDPConfig, OffloadConfig
    from magi_compiler.magi_backend.weight_transfer_pipeline import build_transfer_overlap_passes
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.runtime import bandwidth

    probes = []

    def measure_alone():
        start = time.monotonic()
        time.sleep(0.2)
        probes.append((start, time.monotonic()))
        return float(rank + 1)

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    bandwidth.get_cpu_gloo_group()
    bandwidth._measure_alone = measure_alone
    bandwidth.socket.gethostname = lambda: f"host{rank // 2}"
    try:
        for _ in range(2):
            build_transfer_overlap_passes(
                fsdp_config=FSDPConfig(),
                offload_config=OffloadConfig(graph_weight_offload=True),
                transfer_link_sharing="off",
                loads_inserted=rank == 0,
                default_passes=None,
            )
        with open(os.path.join(out_dir, f"{rank}.json"), "w") as f:
            json.dump({"probes": probes, "bandwidth": get_global_host_weight_store().h2d_bandwidth_bytes_per_ns()}, f)
    finally:
        dist.destroy_process_group()


def test_the_ranks_of_a_host_probe_the_bandwidth_in_turn_once_and_agree_on_its_median(tmp_path):
    """The probe is collective, so a rank without loads of its own probes too, else the ranks with loads hang."""
    import json

    import torch.multiprocessing as mp

    mp.spawn(_bandwidth_probe_worker, args=(4, _free_port(), str(tmp_path)), nprocs=4, join=True)

    by_rank = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(4)]
    assert [result["bandwidth"] for result in by_rank] == [2.5] * 4
    assert [len(result["probes"]) for result in by_rank] == [1] * 4
    for first_rank in (0, 2):
        (start, end), (other_start, other_end) = (by_rank[rank]["probes"][0] for rank in (first_rank, first_rank + 1))
        assert end <= other_start or other_end <= start, "two ranks of a host probed at once"


def test_profile_sync_estimator_locks_ranks_for_offload_and_fsdp():
    """Offload and FSDP both place against lockstep costs; analytical mode still skips the estimator."""
    from magi_compiler.config import FSDPConfig, OffloadConfig
    from magi_compiler.magi_backend.weight_transfer_pipeline import build_transfer_overlap_passes

    def sync_across_ranks(*, enable_overlap: bool, graph_weight_offload: bool, cost_mode: str = "profile_sync"):
        passes = build_transfer_overlap_passes(
            fsdp_config=FSDPConfig(enable_overlap=enable_overlap, cost_mode=cost_mode),
            offload_config=OffloadConfig(graph_weight_offload=graph_weight_offload, offload_h2d_bandwidth_gbps=20.0),
            transfer_link_sharing="off",
            loads_inserted=graph_weight_offload,
            default_passes=None,
        )
        estimator = passes[0].estimator
        return None if estimator is None else estimator.sync_across_ranks

    assert sync_across_ranks(enable_overlap=False, graph_weight_offload=True) is True
    assert sync_across_ranks(enable_overlap=True, graph_weight_offload=False) is True
    assert sync_across_ranks(enable_overlap=True, graph_weight_offload=True) is True
    assert sync_across_ranks(enable_overlap=False, graph_weight_offload=True, cost_mode="analytical") is None


@pytest.mark.parametrize(
    "enable_overlap, cost_mode, disable_graph_split, expected",
    [
        (False, "profile_sync", True, True),
        (False, "analytical", True, False),
        (True, "profile_sync", True, True),
        (True, "analytical", True, True),
        (True, "profile_sync", False, True),
    ],
)
def test_offload_cache_syncs_whenever_inductor_issues_world_collectives(
    enable_overlap, cost_mode, disable_graph_split, expected
):
    """A rank that replays its artifact skips Inductor, so the cache verdict must sync with every Inductor collective."""
    from magi_compiler.config import CudaGraphMode, FSDPConfig, OffloadConfig
    from magi_compiler.magi_backend.weight_transfer_pipeline import WeightTransferPipeline, build_transfer_overlap_passes

    fsdp_config = FSDPConfig(enable_overlap=enable_overlap, cost_mode=cost_mode)
    offload_config = OffloadConfig(graph_weight_offload=True, offload_h2d_bandwidth_gbps=20.0)
    pipeline = WeightTransferPipeline(
        fsdp_config=fsdp_config,
        offload_config=offload_config,
        transfer_link_sharing="off",
        cudagraph_mode=CudaGraphMode.NONE,
        disable_graph_split=disable_graph_split,
    )
    assert pipeline.compiles_in_rank_lockstep is expected
    [cost_profile, *_] = build_transfer_overlap_passes(
        fsdp_config=pipeline._fsdp_config,
        offload_config=offload_config,
        transfer_link_sharing="off",
        loads_inserted=True,
        default_passes=None,
    )
    if cost_profile.estimator is not None:
        assert cost_profile.estimator.sync_across_ranks is pipeline.compiles_in_rank_lockstep


class _RankLocalOffloadNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

    def forward(self, inputs):
        return self.linear(inputs)


def _offload_on_rank0_worker(
    rank: int, world_size: int, port: str, cache_dir: str, cost_mode: str, compile_finished_by_rank
) -> None:
    import faulthandler
    from datetime import timedelta

    import torch.distributed as dist

    from magi_compiler import magi_compile
    from magi_compiler.config import CudaGraphMode
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    # Dump a stuck rank's stack before its peer's host-side wait expires.
    faulthandler.dump_traceback_later(270)
    try:

        def configure_offload(config):
            config.cache_root_dir = cache_dir
            config.offload_config.graph_weight_offload = True
            # The 128 KiB weight clears rank 0's floor only, so only rank 0's graph gets an H2D load.
            config.offload_config.offload_min_shard_mib = 0 if rank == 0 else 1
            config.offload_config.offload_h2d_bandwidth_gbps = 20.0
            config.cudagraph_mode = CudaGraphMode.NONE
            config.disable_graph_split = True
            config.fsdp_config.cost_mode = cost_mode
            return config

        torch.manual_seed(2026)
        model = _RankLocalOffloadNet()
        reference_weight = model.linear.weight.detach().clone().cuda()
        inputs = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        model = magi_compile(model, dynamic_arg_dims={"inputs": 0}, config_patch=configure_offload)
        model.cuda()
        assert get_global_host_weight_store().weight_count() == (1 if rank == 0 else 0)
        with torch.no_grad():
            expected = torch.nn.functional.linear(inputs, reference_weight)
            torch.testing.assert_close(model(inputs), expected)
            torch.testing.assert_close(model(inputs), expected)
        compile_finished_by_rank[rank].set()
        # Host-side wait: an NCCL barrier would pair with a stuck peer's pending WORLD collective.
        for peer_rank, peer_compile_finished in enumerate(compile_finished_by_rank):
            if not peer_compile_finished.wait(timeout=300):
                raise TimeoutError(f"rank {peer_rank} offload compilation did not finish within 300 seconds ({cost_mode})")
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("cost_mode", ["profile_sync", "analytical"])
def test_plain_param_offload_on_some_ranks_compiles_on_every_rank(tmp_path, cost_mode):
    """Every rank compiles, but only rank 0 offloads; its compile must not wait on a WORLD collective the rest skip."""
    import socket

    import torch.multiprocessing as mp

    world_size = 2
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = str(listener.getsockname()[1])
    spawn_context = mp.get_context("spawn")
    compile_finished_by_rank = [spawn_context.Event() for _ in range(world_size)]
    mp.spawn(
        _offload_on_rank0_worker,
        args=(world_size, port, str(tmp_path), cost_mode, compile_finished_by_rank),
        nprocs=world_size,
        join=True,
    )


@requires_cuda
@pytest.mark.parametrize("ndim", [1, 2])
def test_alignment_resolves_mesh_groups_without_swallowing_errors(dist_1rank, monkeypatch, ndim):
    """Even an empty plan must resolve its DTensor groups; lookup failure must not bypass voting."""
    from collections import Counter

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate

    from magi_compiler.passes.weight_offload.graph import bind

    mesh = init_device_mesh(device_type="cpu", mesh_shape=(1,) * ndim)
    weight = torch.nn.Parameter(DTensor.from_local(torch.ones(4), device_mesh=mesh, placements=[Replicate()] * ndim))
    examples = {"weight": weight, "plain": torch.nn.Parameter(torch.ones(4)), "activation": torch.ones(4)}
    group = mesh.get_group(mesh_dim=0)
    assert bind._collect_candidate_sync_groups(candidates=[], example_value_by_placeholder_name=examples) == {id(group): group}
    assert (
        bind._intersect_rank_candidates(candidates=[], example_value_by_placeholder_name=examples, skip_counts=Counter()) == []
    )

    failure = RuntimeError("mesh group lookup failed")

    def fail_group(mesh_dim=None):
        raise failure

    monkeypatch.setattr(mesh, "get_group", fail_group)
    with pytest.raises(RuntimeError, match="mesh group lookup failed") as caught:
        bind._intersect_rank_candidates(candidates=[], example_value_by_placeholder_name=examples, skip_counts=Counter())
    assert caught.value is failure


def _make_offload_candidate(parameter_name, weight_node_name, process_group, shape=(4, 4)):
    from magi_compiler.passes.weight_offload.graph.weight_source import OffloadCandidate

    weight_node = type("Node", (), {"name": weight_node_name})()
    device_standin = torch.empty(shape, dtype=torch.float32)
    return OffloadCandidate(
        weight_node=weight_node,
        device_standin=device_standin,
        parameter_name=parameter_name,
        weight_bytes=device_standin.numel() * device_standin.element_size(),
        host_slot=0,
        process_group=process_group,
    )


def _stub_rank_exchange(monkeypatch, *, group_size, replies):
    """``replies[group]`` is the list-of-ranks payload ``all_gather_object`` should write."""
    from magi_compiler.passes.weight_offload.graph import bind

    monkeypatch.setattr(bind.dist, "is_available", lambda: True)
    monkeypatch.setattr(bind.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(bind.dist, "get_world_size", lambda group=None: group_size)

    seen = []

    def fake_all_gather_object(out, obj, group=None):
        seen.append(group)
        payload = replies[group]
        assert len(payload) == len(out)
        for i, item in enumerate(payload):
            out[i] = item

    monkeypatch.setattr(bind.dist, "all_gather_object", fake_all_gather_object)
    return seen


def test_align_keeps_only_candidates_every_rank_in_the_group_planned(monkeypatch):
    """A weight only some ranks want is dropped; the rest of the plan stays."""
    from collections import Counter

    from magi_compiler.passes.weight_offload.graph import bind

    group = object()
    shared = _make_offload_candidate("w_shared", "tl_shared", group)
    mine_only = _make_offload_candidate("w_mine", "tl_mine", group)
    plan = [shared, mine_only]
    mine_keys = [bind._candidate_key(c) for c in plan]
    peer_keys = [mine_keys[0]]
    _stub_rank_exchange(monkeypatch, group_size=2, replies={group: [mine_keys, peer_keys]})

    skipped = Counter()
    kept = bind._intersect_rank_candidates(plan, {}, skipped)
    assert [c.parameter_name for c in kept] == ["w_shared"]
    assert skipped["not planned by every rank in the shard group"] == 1


def test_align_votes_per_group_not_on_world(monkeypatch):
    """Expert-mesh disagreement must not take a dense-mesh weight with it."""
    from collections import Counter

    from magi_compiler.passes.weight_offload.graph import bind

    dense, expert = object(), object()
    dense_w = _make_offload_candidate("dense.w", "tl_dense", dense)
    expert_w = _make_offload_candidate("expert.w", "tl_expert", expert)
    plan = [dense_w, expert_w]
    dense_key = bind._candidate_key(dense_w)
    expert_key = bind._candidate_key(expert_w)
    seen = _stub_rank_exchange(
        monkeypatch, group_size=2, replies={dense: [[dense_key], [dense_key]], expert: [[expert_key], []]}
    )

    skipped = Counter()
    kept = bind._intersect_rank_candidates(plan, {}, skipped)
    assert [c.parameter_name for c in kept] == ["dense.w"]
    assert skipped["not planned by every rank in the shard group"] == 1
    assert set(seen) == {dense, expert}, "each mesh must vote on its own group, never WORLD"


def test_align_still_enters_a_group_found_only_on_graph_inputs(monkeypatch):
    """A rank that collected nothing on a mesh must still join that mesh's vote."""
    from collections import Counter

    from magi_compiler.passes.weight_offload.graph import bind

    group = object()
    fake_param = type("P", (), {"_spec": type("S", (), {"mesh": object()})()})()
    monkeypatch.setattr(bind, "parameter_mesh_group", lambda obj: group if obj is fake_param else None)

    seen = _stub_rank_exchange(monkeypatch, group_size=2, replies={group: [[], [("peer", "h", (4, 4), "torch.float32")]]})
    skipped = Counter()
    kept = bind._intersect_rank_candidates([], {"w": fake_param}, skipped)
    assert kept == []
    assert seen == [group]


def test_align_propagates_a_failed_group_collective(monkeypatch):
    """A failed collective propagates: a rank that dropped the group and moved on would desync its peers."""
    from collections import Counter

    from magi_compiler.passes.weight_offload.graph import bind

    dense, expert = object(), object()
    dense_w = _make_offload_candidate("dense.w", "tl_dense", dense)
    expert_w = _make_offload_candidate("expert.w", "tl_expert", expert)
    plan = [dense_w, expert_w]
    dense_key = bind._candidate_key(dense_w)

    monkeypatch.setattr(bind.dist, "is_available", lambda: True)
    monkeypatch.setattr(bind.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(bind.dist, "get_world_size", lambda group=None: 2)

    def fake_all_gather_object(out, obj, group=None):
        if group is expert:
            raise RuntimeError("expert group is down")
        out[0] = [dense_key]
        out[1] = [dense_key]

    monkeypatch.setattr(bind.dist, "all_gather_object", fake_all_gather_object)

    with pytest.raises(RuntimeError, match="expert group is down"):
        bind._intersect_rank_candidates(plan, {}, Counter())


# ---------------------------------------------------------------- host pool


def test_pinned_reservation_failure_is_not_downgraded(monkeypatch):
    """A failed pinned reservation must raise instead of returning pageable storage."""
    from magi_compiler.passes.weight_offload.runtime.host_memory_pool import HostMemPool
    from magi_compiler.passes.weight_offload.runtime.host_weights import HostWeightStore

    original_empty = torch.empty
    failure = RuntimeError("pinned allocation failed")

    def fail_pinned(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise failure
        return original_empty(*args, pin_memory=False, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pinned)
    store = HostWeightStore(pool=HostMemPool(pinned=True, slab_bytes=1024))
    with pytest.raises(RuntimeError, match="pinned allocation failed") as caught:
        store.reserve_host_buffer(shape=(8,), dtype=torch.float32, parameter_name="weight")
    assert caught.value is failure

    pageable = HostMemPool(pinned=False, slab_bytes=1024).alloc(shape=(8,), dtype=torch.float32)
    assert not pageable.is_pinned()
    assert pageable.shape == (8,)


def test_a_slab_carved_under_inference_mode_takes_writes_outside_it():
    """A park under inference_mode may carve the slab whose next region a model compiled under no_grad fills."""
    from magi_compiler.passes.weight_offload.runtime.host_memory_pool import HostMemPool

    pool = HostMemPool(pinned=False, slab_bytes=1024)
    with torch.inference_mode():
        pool.alloc(shape=(8,), dtype=torch.float32).copy_(torch.ones(8))
    region = pool.alloc(shape=(8,), dtype=torch.float32)
    with torch.no_grad():
        region.copy_(torch.arange(8.0))
    torch.testing.assert_close(region, torch.arange(8.0))


@requires_cuda
def test_large_pinned_requests_register_through_torchs_cuda_runtime(monkeypatch):
    """A runtime-only install has no libcudart.so for a by-name lookup; the exact-size region must still pin."""
    from magi_compiler.cuda import cudart as cudart_lookup
    from magi_compiler.passes.weight_offload.runtime.host_memory_pool import EXACT_PINNED_MIN_BYTES, HostMemPool

    monkeypatch.setattr(cudart_lookup, "init_cudart", lambda: None)
    region = HostMemPool(pinned=True).alloc(shape=(EXACT_PINNED_MIN_BYTES,), dtype=torch.uint8)
    assert region.is_pinned()


@requires_cuda
def test_a_failed_host_registration_is_not_downgraded(monkeypatch):
    """A cudaHostRegister error must raise instead of returning pageable storage."""
    from magi_compiler.passes.weight_offload.runtime import host_memory_pool

    class _FailingRuntime:
        def cudaHostRegister(self, address, nbytes, flags):
            return 2

    monkeypatch.setattr(host_memory_pool.torch.cuda, "cudart", lambda: _FailingRuntime())
    with pytest.raises(RuntimeError, match="cudaHostRegister .* failed with error code 2"):
        host_memory_pool.HostMemPool(pinned=True).alloc(shape=(host_memory_pool.EXACT_PINNED_MIN_BYTES,), dtype=torch.uint8)


@requires_cuda
def test_many_shards_share_one_pinned_slab():
    """The sixteen small same-dtype shards share one backing pinned slab."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slots = [_park_weight_in_host_store(torch.randn(128, 32, device="cuda", dtype=torch.bfloat16)) for _ in range(16)]

    storages = {get_global_host_weight_store().host_buffer(s).untyped_storage().data_ptr() for s in slots}
    assert len(storages) == 1, f"expected one backing slab, got {len(storages)}"


@requires_cuda
def test_reserve_and_adopt_park_a_shard_that_was_never_on_the_device():
    """bind_host_buffer associates a filled host buffer with an empty CUDA stand-in.

    Rebinding the same stand-in returns its existing slot.
    """
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    host = get_global_host_weight_store().reserve_host_buffer((256, 64), torch.bfloat16, parameter_name="layers.0.w")
    assert host.is_pinned(), "a pageable source would make the load synchronous"
    host.copy_(torch.arange(256 * 64, dtype=torch.bfloat16).reshape(256, 64))

    stand_in = torch.empty(256, 64, device="cuda", dtype=torch.bfloat16)
    stand_in.untyped_storage().resize_(0)
    slot = get_global_host_weight_store().bind_host_buffer(host, stand_in, parameter_name="layers.0.w")

    assert (
        get_global_host_weight_store().slot_for_standin(stand_in) == slot
    ), "the source looks the slot up by the device tensor's identity"
    assert get_global_host_weight_store().parameter_name(slot) == "layers.0.w"
    assert (
        get_global_host_weight_store().slot_bytes(slot) == 256 * 64 * 2
    ), "a storage-free tensor still has to report its real size"
    assert get_global_host_weight_store().copy_source(slot).data_ptr() == host.data_ptr()

    assert get_global_host_weight_store().bind_host_buffer(host, stand_in, parameter_name="layers.0.w") == slot
    assert get_global_host_weight_store().weight_count() == 1, "adopting the same stand-in must be idempotent"

    # And the shard can still be handed back, which is what the placement pass
    # does for a load it cannot hide.
    get_global_host_weight_store().make_weights_resident([slot])
    torch.testing.assert_close(stand_in, host.cuda())


@requires_cuda
def test_adopt_refuses_a_device_tensor_that_still_holds_bytes():
    """Adopting one would leak it: the pool would believe the shard is parked
    while its device storage stays allocated for the life of the process."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    host = get_global_host_weight_store().reserve_host_buffer((32, 8), torch.bfloat16)
    with pytest.raises(ValueError, match="no storage behind it"):
        get_global_host_weight_store().bind_host_buffer(host, torch.empty(32, 8, device="cuda", dtype=torch.bfloat16))


@requires_cuda
def test_weights_without_h2d_load_are_restored_to_device():
    """Restore only this graph's weights without H2D loads; keep weights with loads offloaded.
    Other models' weights must stay parked until their graphs compile.
    """
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    loaded = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    orphan = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    other_model = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    expected = orphan.clone()
    loaded_slot = _park_weight_in_host_store(loaded, name="kept")
    orphan_slot = _park_weight_in_host_store(orphan, name="orphan")
    other_slot = _park_weight_in_host_store(other_model, name="other model")
    get_global_host_weight_store().mark_slot_with_h2d_load(loaded_slot)

    assert get_global_host_weight_store().make_weights_without_h2d_load_resident([loaded_slot, orphan_slot]) == ["orphan"]
    assert not get_global_host_weight_store().is_resident(loaded_slot), "a shard the graph loads must stay in host memory"
    assert get_global_host_weight_store().is_resident(orphan_slot)
    assert not get_global_host_weight_store().is_resident(other_slot), "another model's weight is not this graph's to restore"
    torch.testing.assert_close(orphan, expected)
    assert (
        get_global_host_weight_store().make_weights_without_h2d_load_resident([orphan_slot]) == []
    ), "already-restored shards must not be reported twice"


@requires_cuda
def test_make_resident_many_restores_values_and_is_idempotent():
    """Batch promotion restores every slot and counts its bytes only once."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    shards = [torch.randn(32, 16, device="cuda") for _ in range(4)]
    expected = [s.clone() for s in shards]
    slots = [_park_weight_in_host_store(s) for s in shards]
    assert get_global_host_weight_store().make_weights_resident(slots) == sum(s.numel() * s.element_size() for s in expected)
    assert get_global_host_weight_store().make_weights_resident(slots) == 0
    for slot, exp in zip(slots, expected):
        assert get_global_host_weight_store().is_resident(slot)
        torch.testing.assert_close(get_global_host_weight_store().copy_source(slot), exp)


@requires_cuda
def test_release_resident_many_falls_back_to_host_and_can_be_promoted_again():
    """A released slot must stop reading its freed device copy, and promotion must restore it."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    shard = torch.randn(32, 16, device="cuda")
    expected = shard.clone()
    slot = _park_weight_in_host_store(shard)
    get_global_host_weight_store().make_weights_resident([slot])

    assert get_global_host_weight_store().make_weights_offloaded([slot]) == expected.numel() * expected.element_size()
    assert shard.untyped_storage().nbytes() == 0
    assert not get_global_host_weight_store().is_resident(slot), "h2d_load would D2D-copy from freed storage"
    assert get_global_host_weight_store().copy_source(slot).device.type == "cpu"
    assert get_global_host_weight_store().make_weights_offloaded([slot]) == 0

    get_global_host_weight_store().make_weights_resident([slot])
    assert get_global_host_weight_store().is_resident(slot)
    torch.testing.assert_close(shard, expected)


@requires_cuda
def test_bandwidth_probe_is_plausible_and_reset_clears_its_cache():
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    bw = get_global_host_weight_store().h2d_bandwidth_bytes_per_ns()
    # bytes/ns == GB/s.  Anything outside this is a broken probe, not a slow bus.
    assert 1.0 < bw < 500.0, f"implausible H2D bandwidth {bw} GB/s"

    assert get_global_host_weight_store()._bandwidth_bytes_per_ns == bw
    get_global_host_weight_store().reset()
    assert get_global_host_weight_store()._bandwidth_bytes_per_ns is None


@pytest.mark.parametrize("probe_case", [pytest.param("probed", marks=requires_cuda), "setup-failed", "cuda-unavailable"])
def test_bandwidth_probe_of_a_single_rank_world_issues_no_collective(monkeypatch, probe_case):
    """A single-rank WORLD has no other rank to take turns with."""
    import torch.distributed as dist

    from magi_compiler.passes.weight_offload.runtime import bandwidth

    collectives = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    for name in ("barrier", "all_reduce", "broadcast", "all_gather_object"):
        monkeypatch.setattr(dist, name, lambda *args, _name=name, **kwargs: collectives.append(_name))
    if probe_case == "setup-failed":
        monkeypatch.setattr(bandwidth, "is_gpu_available", lambda: True)

        def failing_empty(*args, **kwargs):
            raise RuntimeError("pinned allocation failed")

        monkeypatch.setattr(bandwidth.torch, "empty", failing_empty)
        with pytest.raises(RuntimeError, match="pinned allocation failed"):
            bandwidth.measure_h2d_bandwidth_bytes_per_ns()
    elif probe_case == "cuda-unavailable":
        monkeypatch.setattr(bandwidth, "is_gpu_available", lambda: False)

        def unexpected_allocation(*args, **kwargs):
            pytest.fail("CUDA-unavailable fallback must not allocate probe buffers")

        monkeypatch.setattr(bandwidth.torch, "empty", unexpected_allocation)
        assert bandwidth.measure_h2d_bandwidth_bytes_per_ns() == bandwidth.FALLBACK_H2D_BYTES_PER_NS
    else:
        assert bandwidth.measure_h2d_bandwidth_bytes_per_ns() > 0
    assert collectives == []


def test_bandwidth_probe_takes_the_median_round(monkeypatch):
    """A round other host traffic disturbed reads off; the median drops it."""
    from magi_compiler.passes.weight_offload.runtime import bandwidth

    round_ns = [4e6, 1e6, 3e6, 2e6, 5e6]
    rounds = iter(round_ns)
    monkeypatch.setattr(bandwidth, "H2D_PROBE_ROUNDS", len(round_ns))
    monkeypatch.setattr(bandwidth, "is_gpu_available", lambda: True)
    monkeypatch.setattr(bandwidth, "_allocate_probe_buffers", lambda: (None, None))
    monkeypatch.setattr(bandwidth, "_measure_copy_time_ns", lambda *buffers: next(rounds))

    probed = bandwidth.measure_h2d_bandwidth_bytes_per_ns()

    assert probed == pytest.approx(bandwidth.H2D_PROBE_BYTES * bandwidth.H2D_PROBE_ITERATIONS / 3e6)
    assert next(rounds, None) is None


@requires_cuda
@pytest.mark.parametrize(
    "operation,failing_call",
    [
        pytest.param("allocation", 2, id="device-allocation"),
        pytest.param("copy", 1, id="warmup-copy"),
        pytest.param("copy", 3, id="timed-copy"),
        pytest.param("synchronize", 1, id="warmup-synchronize"),
        pytest.param("synchronize", 2, id="timed-synchronize"),
    ],
)
def test_bandwidth_probe_propagates_errors_without_caching(monkeypatch, operation, failing_call):
    """Probe failures must reach the caller without caching a guessed bandwidth."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    owner, method_name = {
        "allocation": (torch, "empty"),
        "copy": (torch.Tensor, "copy_"),
        "synchronize": (torch.cuda.Stream, "synchronize"),
    }[operation]
    original_method = getattr(owner, method_name)
    probe_error = RuntimeError(f"injected {operation} failure")
    call_count = 0

    def fail_selected_call(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == failing_call:
            raise probe_error
        return original_method(*args, **kwargs)

    store = get_global_host_weight_store()
    with monkeypatch.context() as patch:
        patch.setattr(owner, method_name, fail_selected_call)
        with pytest.raises(RuntimeError) as caught:
            store.h2d_bandwidth_bytes_per_ns()
    assert caught.value is probe_error
    assert store._bandwidth_bytes_per_ns is None
    assert store.h2d_bandwidth_bytes_per_ns() > 0


@requires_cuda
@pytest.mark.parametrize("elapsed_ms", [0.0, -1.0])
def test_bandwidth_probe_rejects_non_positive_duration(monkeypatch, elapsed_ms):
    """Invalid CUDA timing must fail instead of supplying a fallback scheduling cost."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    monkeypatch.setattr(torch.cuda.Event, "elapsed_time", lambda *args: elapsed_ms)
    store = get_global_host_weight_store()
    with pytest.raises(RuntimeError, match="non-positive duration"):
        store.h2d_bandwidth_bytes_per_ns()
    assert store._bandwidth_bytes_per_ns is None


# ------------------------------------------------------------------- the op


@requires_cuda
def test_h2d_load_runs_off_the_compute_stream(monkeypatch):
    """Observe the stream submitting the real copy, without timing assumptions."""
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD, get_h2d_stream

    local = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16)
    slot = _park_weight_in_host_store(local)
    compute_stream = torch.cuda.current_stream()
    load_stream = get_h2d_stream()
    copies = []
    original_copy = torch.Tensor.copy_

    def observe_copy(dst, src, non_blocking=False):
        if dst.is_cuda and src.device.type == "cpu":
            copies.append((torch.cuda.current_stream(), non_blocking))
        return original_copy(dst, src, non_blocking=non_blocking)

    # Keep the actual copy and stream handling intact; observe at submission.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", observe_copy)
        out = H2D_LOAD(local, slot)
    _WAIT_TENSOR_OP(out)
    torch.cuda.synchronize()

    assert load_stream != compute_stream, "H2D must have a stream of its own"
    assert copies == [(load_stream, True)], "the copy must be asynchronous and submitted on the load stream"


@requires_cuda
def test_wait_tensor_is_what_synchronizes_the_load():
    """``wait_tensor`` has to find a registered Work for the load's output.

    Without the registration it is a silent no-op -- the gather would then read a
    half-filled buffer, on a schedule that only misbehaves once the pass starts
    hoisting loads far enough for the race to open.
    """
    import torch._C._distributed_c10d as _c10d

    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    local = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16)
    expected = local.clone()
    slot = _park_weight_in_host_store(local)

    before = _c10d._get_work_registry_size()
    out = H2D_LOAD(local, slot)
    assert out.is_cuda and out.shape == expected.shape and out.dtype == expected.dtype
    assert _c10d._get_work_registry_size() == before + 1, "h2d_load must publish its event as a c10d Work"
    _WAIT_TENSOR_OP(out)
    # No device sync: wait_tensor alone must have ordered the compute stream
    # behind the copy, so reading `out` here is already safe.
    torch.testing.assert_close(out.float().cpu(), expected.float().cpu())


@requires_cuda
def test_h2d_load_paces_retired_loads_without_throttling_live_loads(monkeypatch):
    """Live hoisted loads stay unthrottled; only storage-freed loads enter the retired queue and pace future allocations."""
    from magi_compiler.passes.weight_offload.runtime import h2d_op, retired_staging

    # 1 MiB per weight shard.
    weights = [torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16) for _ in range(5)]
    expected = [w.clone() for w in weights]
    slots = [_park_weight_in_host_store(w) for w in weights]
    synchronized_events = []
    original_synchronize = torch.cuda.Event.synchronize

    def observe_synchronize(event):
        synchronized_events.append(event)
        return original_synchronize(event)

    monkeypatch.setattr(torch.cuda.Event, "synchronize", observe_synchronize)

    # Warm up the H2D copy stream and clone kernel before timing-sensitive stream sleeps.
    warmup_out = h2d_op.H2D_LOAD(weights[0], slots[0])
    _WAIT_TENSOR_OP(warmup_out)
    _ = warmup_out.clone()
    del warmup_out
    torch.cuda.synchronize()
    synchronized_events.clear()

    tracker = retired_staging._RetiredStagingTracker()
    monkeypatch.setattr(retired_staging, "_RETIRED_STAGING", tracker)

    # Keep recorded events pending while the host queues work.  Querying the
    # event is mocked instead of relying on the backend-specific duration of
    # ``torch.cuda._sleep``.
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    live_outputs = [h2d_op.H2D_LOAD(weight, slot) for weight, slot in zip(weights, slots)]
    assert len(tracker) == 0 and not synchronized_events, "live hoisted loads must never block the host"

    # A view shares the underlying storage, so dropping the original tensor must not retire the load early.
    # Avoid host syncs (like assert_close) here so the sleep keeps every device event pending.
    first_view = live_outputs[0].view(-1)
    _WAIT_TENSOR_OP(live_outputs[0])
    first_copy = first_view.view_as(expected[0]).clone()
    live_outputs[0] = None
    assert len(tracker) == 0
    del first_view
    assert len(tracker) == 1 and not synchronized_events

    # With only one retired load, the next allocation leaves it unsynchronized so the host does not drain the queue.
    unblocked_output = h2d_op.H2D_LOAD(weights[0], slots[0])
    assert len(tracker) == 1 and not synchronized_events

    # Retiring a second load puts 2 entries in the queue; the next allocation synchronizes the oldest while keeping the newest.
    _WAIT_TENSOR_OP(live_outputs[1])
    second_copy = live_outputs[1].clone()
    live_outputs[1] = None
    assert len(tracker) == 2
    paced_output = h2d_op.H2D_LOAD(weights[1], slots[1])
    assert (
        len(synchronized_events) == 2
    ), "must synchronize compute_release_event and load_done_event of the oldest retired load"
    assert len(tracker) == 1

    _WAIT_TENSOR_OP(unblocked_output)
    _WAIT_TENSOR_OP(paced_output)
    torch.testing.assert_close(first_copy, expected[0])
    torch.testing.assert_close(second_copy, expected[1])
    torch.testing.assert_close(unblocked_output, expected[0])
    torch.testing.assert_close(paced_output, expected[1])
    del unblocked_output, paced_output
    for out, want in zip(live_outputs[2:], expected[2:]):
        _WAIT_TENSOR_OP(out)
        torch.testing.assert_close(out, want)
    live_outputs.clear()
    torch.cuda.synchronize()


@requires_cuda
def test_h2d_load_coalesces_same_wave_retirements_and_keeps_latest_load_event(monkeypatch):
    """Multi-tensor ops free several offloaded tensors together; they must coalesce into one wave without draining the GPU."""
    from magi_compiler.passes.weight_offload.runtime import h2d_op, retired_staging

    weights = [torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    expected = [w.clone() for w in weights]
    slots = [_park_weight_in_host_store(w) for w in weights]
    synchronized_events = []
    recorded_copy_events = []
    original_synchronize = torch.cuda.Event.synchronize
    original_record = torch.cuda.Event.record

    def observe_synchronize(event):
        synchronized_events.append(event)
        return original_synchronize(event)

    def observe_record(event, stream=None):
        if stream is h2d_op.get_h2d_stream():
            recorded_copy_events.append(event)
        return original_record(event, stream)

    monkeypatch.setattr(torch.cuda.Event, "synchronize", observe_synchronize)
    monkeypatch.setattr(torch.cuda.Event, "record", observe_record)

    warmup_out = h2d_op.H2D_LOAD(weights[0], slots[0])
    _WAIT_TENSOR_OP(warmup_out)
    _ = warmup_out.clone()
    del warmup_out
    torch.cuda.synchronize()
    synchronized_events.clear()
    recorded_copy_events.clear()

    tracker = retired_staging._RetiredStagingTracker()
    monkeypatch.setattr(retired_staging, "_RETIRED_STAGING", tracker)

    # Keep recorded events pending while the host queues work.  Querying the
    # event is mocked instead of relying on the backend-specific duration of
    # ``torch.cuda._sleep``.
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    live_outputs = [h2d_op.H2D_LOAD(weight, slot) for weight, slot in zip(weights, slots)]
    first_wave_latest_copy_event = recorded_copy_events[1]

    # Retire two tensors from the same consumer op in reverse load order before the next allocation.
    _WAIT_TENSOR_OP(live_outputs[0])
    _WAIT_TENSOR_OP(live_outputs[1])
    wave_one_copies = [live_outputs[0].clone(), live_outputs[1].clone()]
    live_outputs[1] = None
    live_outputs[0] = None
    assert len(tracker) == 1 and not synchronized_events

    # Subsequent hoisted allocations must leave the single coalesced wave unsynchronized.
    unblocked_first = h2d_op.H2D_LOAD(weights[0], slots[0])
    unblocked_second = h2d_op.H2D_LOAD(weights[1], slots[1])
    assert len(tracker) == 1 and not synchronized_events

    # Retiring a second multi-tensor wave paces the next allocation by synchronizing wave 1 only.
    _WAIT_TENSOR_OP(live_outputs[2])
    _WAIT_TENSOR_OP(live_outputs[3])
    wave_two_copies = [live_outputs[2].clone(), live_outputs[3].clone()]
    live_outputs[2] = None
    live_outputs[3] = None
    assert len(tracker) == 2 and not synchronized_events

    paced_output = h2d_op.H2D_LOAD(weights[2], slots[2])
    assert len(synchronized_events) == 2
    assert first_wave_latest_copy_event in synchronized_events
    assert len(tracker) == 1

    for out, want in [
        (wave_one_copies[0], expected[0]),
        (wave_one_copies[1], expected[1]),
        (wave_two_copies[0], expected[2]),
        (wave_two_copies[1], expected[3]),
    ]:
        torch.testing.assert_close(out, want)
    for out, want in [(unblocked_first, expected[0]), (unblocked_second, expected[1]), (paced_output, expected[2])]:
        _WAIT_TENSOR_OP(out)
        torch.testing.assert_close(out, want)
    del unblocked_first, unblocked_second, paced_output
    torch.cuda.synchronize()


@requires_cuda
def test_h2d_load_meta_kernel_preserves_layout():
    """Inductor traces the op with fake tensors; a wrong meta shape shows up as a
    lowering error far away from here."""
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    with torch._subclasses.FakeTensorMode():
        shard = torch.empty(64, 16, device="cuda", dtype=torch.bfloat16)
        out = H2D_LOAD(shard, 0)
    assert out.shape == shard.shape and out.dtype == shard.dtype and out.device == shard.device


# ----------------------------------------------------------------- FX pass


def _lowered_weight_graph(mesh, name="model_fc1_weight_parameter", *, forward_dtype=None, rows=8, cols=4):
    """A lowered SimpleFSDP weight gather, plus the live DTensor behind it."""
    from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor

    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    full = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    sharded = torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]), requires_grad=False)
    replicated = distribute_tensor(full, mesh, [Replicate()])

    graph = fx.Graph()
    weight_node = graph.placeholder(name)
    weight_node.meta["example_value"] = sharded
    redistribute_node = graph.call_method(
        "redistribute", (weight_node,), {"placements": [Replicate()], "forward_dtype": forward_dtype, "backward_dtype": None}
    )
    redistribute_node.meta["example_value"] = replicated
    local_node = graph.call_method("to_local", (redistribute_node,), {"grad_placements": [Partial()]})
    local_node.meta["example_value"] = replicated._local_tensor
    graph.output((local_node,))
    graph_module = fx.GraphModule(torch.nn.Module(), graph)

    assert lower_prim_redistribute_to_collectives(graph_module) == 1
    return graph_module, sharded


def _find_nodes_by_target(graph_module, target):
    return [n for n in graph_module.graph.nodes if n.op == "call_function" and n.target is target]


@requires_cuda
def test_bind_and_insert_puts_the_load_between_the_shard_and_the_gather(dist_1rank):
    from magi_compiler.passes.weight_offload import (
        FsdpShardSource,
        bind_host_slots_to_graph,
        get_global_host_weight_store,
        insert_h2d_loads,
        is_host_offloaded,
    )
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    gm, param = _lowered_weight_graph(dist_1rank)
    slot = _park_weight_in_host_store(param._local_tensor, name="layers.3.mlp.w1")
    assert bind_host_slots_to_graph(gm, [param], FsdpShardSource()) == 1
    assert get_global_host_weight_store().parameter_name(slot) == "layers.3.mlp.w1"
    assert insert_h2d_loads(gm) == 1

    loads = _find_nodes_by_target(gm, H2D_LOAD)
    assert len(loads) == 1
    load = loads[0]
    assert load.args[0].op == "call_method" and load.args[0].target == "to_local"

    # The gather reads the loaded copy, through the load's wait -- not the shard,
    # whose storage no longer exists.
    (ag,) = _find_nodes_by_target(gm, _ALL_GATHER_OP)
    assert is_host_offloaded(ag)
    reachable = {load, *(n for n in gm.graph.nodes if n.op == "call_function" and n.target is _WAIT_TENSOR_OP)}
    assert any(a in reachable for a in ag.all_input_nodes)
    assert param._local_tensor.untyped_storage().nbytes() == 0


@requires_cuda
def test_load_sits_above_the_dtype_cast(dist_1rank):
    """Load the stored dtype before applying the graph's device-side cast."""
    from magi_compiler.passes.weight_offload import FsdpShardSource, bind_host_slots_to_graph, insert_h2d_loads
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    gm, param = _lowered_weight_graph(dist_1rank, forward_dtype=torch.float32)
    _park_weight_in_host_store(param._local_tensor)
    assert bind_host_slots_to_graph(gm, [param], FsdpShardSource()) == 1
    assert insert_h2d_loads(gm) == 1

    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    (load,) = _find_nodes_by_target(gm, H2D_LOAD)
    (cast,) = _find_nodes_by_target(gm, _TO_COPY)
    assert order[load] < order[cast]
    # and the cast reads the loaded shard, not the freed one
    assert any(isinstance(a, fx.Node) and a.target is _WAIT_TENSOR_OP for a in cast.all_input_nodes)


@requires_cuda
def test_second_graph_over_the_same_parameters_still_gets_its_loads(dist_1rank):
    """Every graph over the same parameters must insert loads while reusing adopted slots."""
    from magi_compiler.passes.weight_offload import FsdpShardSource, bind_host_slots_to_graph, insert_h2d_loads
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    gm1, param = _lowered_weight_graph(dist_1rank)
    _park_weight_in_host_store(param._local_tensor)
    assert bind_host_slots_to_graph(gm1, [param], FsdpShardSource()) == 1
    assert insert_h2d_loads(gm1) == 1
    assert param._local_tensor.untyped_storage().nbytes() == 0

    # A second graph over the same live parameter, as a second shape would give.
    gm2, _ = _lowered_weight_graph(dist_1rank)
    assert bind_host_slots_to_graph(gm2, [param], FsdpShardSource()) == 1, "the adopted shard is still a candidate"
    assert insert_h2d_loads(gm2) == 1, "the second graph needs its own load"

    slots = {n.args[1] for n in _find_nodes_by_target(gm2, H2D_LOAD)}
    assert slots == {n.args[1] for n in _find_nodes_by_target(gm1, H2D_LOAD)}, "both graphs must read the same slot"


def _twice_gathered_weight_graph(mesh, rows=8, cols=4):
    """One parameter, two independent gathers -- as a weight read by two branches."""
    from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor

    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    full = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    sharded = torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]), requires_grad=False)
    replicated = distribute_tensor(full, mesh, [Replicate()])

    graph = fx.Graph()
    weight_node = graph.placeholder("model_shared_weight_parameter")
    weight_node.meta["example_value"] = sharded
    outs = []
    for _ in range(2):
        redistribute_node = graph.call_method(
            "redistribute", (weight_node,), {"placements": [Replicate()], "forward_dtype": None, "backward_dtype": None}
        )
        redistribute_node.meta["example_value"] = replicated
        local_node = graph.call_method("to_local", (redistribute_node,), {"grad_placements": [Partial()]})
        local_node.meta["example_value"] = replicated._local_tensor
        outs.append(local_node)
    graph.output(tuple(outs))
    graph_module = fx.GraphModule(torch.nn.Module(), graph)

    assert lower_prim_redistribute_to_collectives(graph_module) == 2
    return graph_module, sharded


@requires_cuda
def test_a_weight_two_gathers_read_gets_a_load_for_each(dist_1rank):
    """Distinct to_local holders of one shard must each load the shared host slot."""
    from magi_compiler.passes.weight_offload import (
        FsdpShardSource,
        bind_host_slots_to_graph,
        get_global_host_weight_store,
        insert_h2d_loads,
    )
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    gm, param = _twice_gathered_weight_graph(dist_1rank)
    expected = param._local_tensor.clone()
    _park_weight_in_host_store(param._local_tensor)

    assert bind_host_slots_to_graph(gm, [param], FsdpShardSource()) == 2, "both gathers need a candidate"
    assert get_global_host_weight_store().weight_count() == 1, "one shard, one set of host bytes"
    torch.testing.assert_close(get_global_host_weight_store().host_buffer(0).cuda(), expected)

    assert insert_h2d_loads(gm) == 2
    loads = _find_nodes_by_target(gm, H2D_LOAD)
    assert {n.args[1] for n in loads} == {0}, "both loads read the one slot"

    # No gather may still be reading the holder whose storage is gone.
    for ag in _find_nodes_by_target(gm, _ALL_GATHER_OP):
        assert any(isinstance(a, fx.Node) and a.target is _WAIT_TENSOR_OP for a in ag.all_input_nodes), ag.format_node()


# Named to match what the passes look for: through torch 2.9 Dynamo captures a
# DTensor ``redistribute`` / ``to_local`` in an on-the-fly function of this name,
# and the predicates key off ``__name__``.
def prim_redistribute(x):
    return x


def prim_to_local(x):
    return x


def _replicated_weight_graph(mesh, rows=9, cols=64):
    """A replicated DTensor whose prim redistribute/to_local pair survives lowering.
    Offload must discover its weight holder without an all-gather to key off."""
    from torch.distributed.tensor import Replicate, distribute_tensor

    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    full = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    replicated = torch.nn.Parameter(distribute_tensor(full, mesh, [Replicate()]), requires_grad=False)

    graph = fx.Graph()
    weight_node = graph.placeholder("model_odd_weight_parameter")
    weight_node.meta["example_value"] = replicated
    redistribute_node = graph.call_function(prim_redistribute, (weight_node,))
    redistribute_node.meta["example_value"] = replicated
    local_node = graph.call_function(prim_to_local, (redistribute_node,))
    local_node.meta["example_value"] = replicated._local_tensor
    reader = graph.call_function(torch.ops.aten.relu.default, (local_node,))
    reader.meta["example_value"] = replicated._local_tensor
    graph.output((reader,))
    graph_module = fx.GraphModule(torch.nn.Module(), graph)

    assert lower_prim_redistribute_to_collectives(graph_module) == 0, "a replicated weight has nothing to lower"
    return graph_module, replicated


def _mixed_weight_graph(mesh, rows=8, cols=64, odd_rows=9):
    """One sharded weight and one replicated one, as a real model has them."""
    from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor

    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    full = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    shard = torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]), requires_grad=False)
    gathered = distribute_tensor(full, mesh, [Replicate()])
    repl = torch.nn.Parameter(
        distribute_tensor(torch.randn(odd_rows, cols, device="cuda", dtype=torch.bfloat16), mesh, [Replicate()]),
        requires_grad=False,
    )

    graph = fx.Graph()
    weight_node = graph.placeholder("model_fc1_weight_parameter")
    weight_node.meta["example_value"] = shard
    redistribute_node = graph.call_method(
        "redistribute", (weight_node,), {"placements": [Replicate()], "forward_dtype": None, "backward_dtype": None}
    )
    redistribute_node.meta["example_value"] = gathered
    local_node = graph.call_method("to_local", (redistribute_node,), {"grad_placements": [Partial()]})
    local_node.meta["example_value"] = gathered._local_tensor

    ungathered_weight_node = graph.placeholder("model_odd_weight_parameter")
    ungathered_weight_node.meta["example_value"] = repl
    ungathered_redistribute = graph.call_function(prim_redistribute, (ungathered_weight_node,))
    ungathered_redistribute.meta["example_value"] = repl
    ungathered_local = graph.call_function(prim_to_local, (ungathered_redistribute,))
    ungathered_local.meta["example_value"] = repl._local_tensor
    ungathered_reader = graph.call_function(torch.ops.aten.relu.default, (ungathered_local,))
    ungathered_reader.meta["example_value"] = repl._local_tensor

    graph.output((local_node, ungathered_reader))
    graph_module = fx.GraphModule(torch.nn.Module(), graph)

    assert lower_prim_redistribute_to_collectives(graph_module) == 1, "only the sharded weight has anything to lower"
    return graph_module, shard, repl


@requires_cuda
def test_a_replicated_weight_is_offloaded_even_though_nothing_gathers_it(dist_1rank):
    """Replicated DTensor weights receive H2D loads without downstream all-gathers."""
    from magi_compiler.passes.weight_offload import (
        FsdpShardSource,
        bind_host_slots_to_graph,
        get_global_host_weight_store,
        insert_h2d_loads,
    )
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    gm, param = _replicated_weight_graph(dist_1rank)
    expected = param._local_tensor.clone()
    _park_weight_in_host_store(param._local_tensor)

    assert bind_host_slots_to_graph(gm, [param], FsdpShardSource()) == 1
    assert param._local_tensor.untyped_storage().nbytes() == 0, "the full copy must leave the device"
    torch.testing.assert_close(get_global_host_weight_store().host_buffer(0).cuda(), expected)

    assert insert_h2d_loads(gm) == 1
    (load,) = _find_nodes_by_target(gm, H2D_LOAD)
    # The load reads the to_local, and the reader reads the load's wait -- not
    # the to_local, whose storage no longer exists.
    assert getattr(load.args[0].target, "__name__", "") == "prim_to_local"
    (reader,) = _find_nodes_by_target(gm, torch.ops.aten.relu.default)
    assert any(isinstance(a, fx.Node) and a.target is _WAIT_TENSOR_OP for a in reader.all_input_nodes)


@requires_cuda
def test_an_ungathered_weight_gets_a_load_to_itself(dist_1rank):
    """A replicated weight has no gather, but still one load, like every other weight.

    Its load sits in front of its own first reader -- a redistribute, not a
    placeholder -- and its readers read the loaded copy.
    """
    from magi_compiler.passes.weight_offload import FsdpShardSource, bind_host_slots_to_graph, insert_h2d_loads
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    gm, shard, repl = _mixed_weight_graph(dist_1rank)
    _park_weight_in_host_store(shard._local_tensor)
    _park_weight_in_host_store(repl._local_tensor)

    examples = {"model_fc1_weight_parameter": shard, "model_odd_weight_parameter": repl}
    plan, skipped = FsdpShardSource().collect_candidates(gm, examples)
    assert len(plan) == 2, ([c.parameter_name for c in plan], skipped)

    assert bind_host_slots_to_graph(gm, list(examples.values()), FsdpShardSource()) == 2
    assert insert_h2d_loads(gm) == 2
    loads = _find_nodes_by_target(gm, H2D_LOAD)
    assert len(loads) == 2
    assert {load.args[0].name for load in loads} == {c.weight_node.name for c in plan}


@requires_cuda
def test_an_unparked_shard_is_not_offloaded(dist_1rank):
    """Collect never copies a resident shard off the device."""
    from magi_compiler.passes.weight_offload import FsdpShardSource, bind_host_slots_to_graph

    gm, param = _lowered_weight_graph(dist_1rank)
    assert bind_host_slots_to_graph(gm, [param], FsdpShardSource()) == 0
    assert param._local_tensor.untyped_storage().nbytes() > 0


@requires_cuda
def test_a_dtensor_activation_named_like_a_weight_is_not_offloaded(dist_1rank):
    """Weight-ness comes from the live object, not the placeholder name: an activation changes every forward."""
    from magi_compiler.passes.weight_offload import FsdpShardSource

    gm, param = _replicated_weight_graph(dist_1rank)
    activation = param.detach()
    assert not isinstance(activation, torch.nn.Parameter)
    _park_weight_in_host_store(activation._local_tensor)

    plan, skipped = FsdpShardSource().collect_candidates(gm, {"model_odd_weight_parameter": activation})
    assert plan == [] and skipped["graph input is not a parameter"] == 1, skipped


@requires_cuda
def test_promotion_switches_the_source_and_updates_the_byte_accounting():
    """Promotion changes the source and savings, but not the managed byte total."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    shards = [torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    expected = shards[0].clone()
    slots = [_park_weight_in_host_store(shard) for shard in shards]
    slot = slots[0]
    total = get_global_host_weight_store().total_weight_bytes()
    assert get_global_host_weight_store().offloaded_bytes() == total
    assert get_global_host_weight_store().resident_bytes() == 0
    assert get_global_host_weight_store().copy_source(slot).device.type == "cpu"

    assert get_global_host_weight_store().make_weights_resident([slot]) == get_global_host_weight_store().slot_bytes(slot)
    assert get_global_host_weight_store().is_resident(slot)
    assert get_global_host_weight_store().copy_source(slot).is_cuda
    torch.testing.assert_close(get_global_host_weight_store().copy_source(slot), expected)
    assert not get_global_host_weight_store().is_resident(slots[1])
    assert get_global_host_weight_store().total_weight_bytes() == total
    assert get_global_host_weight_store().offloaded_bytes() == total - get_global_host_weight_store().slot_bytes(slot)
    assert get_global_host_weight_store().resident_bytes() == get_global_host_weight_store().slot_bytes(slot)
    assert get_global_host_weight_store().make_weights_resident([slot]) == 0, "promotion must be idempotent"


@requires_cuda
def test_a_promoted_load_still_returns_its_own_buffer():
    """Writing resident load outputs leaves their source weights unchanged."""
    import torch._C._distributed_c10d as _c10d

    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    shards = [torch.randn(128, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    expected = [s.clone() for s in shards]
    slots = [_park_weight_in_host_store(s) for s in shards]
    for slot in slots:
        get_global_host_weight_store().make_weights_resident([slot])

    before = _c10d._get_work_registry_size()
    outs = [H2D_LOAD(shard, slot) for shard, slot in zip(shards, slots)]
    assert _c10d._get_work_registry_size() == before, "resident loads must not register asynchronous Work"
    outs = [_WAIT_TENSOR_OP(out) for out in outs]
    torch.cuda.synchronize()

    for out, shard, want in zip(outs, shards, expected):
        assert out.data_ptr() != shard.data_ptr(), "the output must own its storage"
        torch.testing.assert_close(out, want)

    # Writing into the outputs, as a reusing kernel would, must leave the
    # weights alone.
    for out in outs:
        out.zero_()
    torch.cuda.synchronize()
    for shard, want in zip(shards, expected):
        torch.testing.assert_close(shard, want)


# --------------------------------------------------- host-first materialize


class _CompiledWeightModule(torch.nn.Module):
    """Stands in for a ``@magi_compile``'d submodule of a bigger model."""

    def __init__(self, rows: int, cols: int):
        super().__init__()
        self.big = torch.nn.Linear(cols, rows, bias=False)
        self.small = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.big(x)


def _shard_on_meta(mesh, rows: int, cols: int) -> torch.nn.Module:
    """A meta-built ``_Compiled`` sharded the way SimpleFSDP shards a model."""
    from torchtitan.experiments.simple_fsdp.simple_fsdp import data_parallel

    with torch.device("meta"):
        inner = _CompiledWeightModule(rows, cols).to(torch.bfloat16)
    root = torch.nn.Module()
    root.eager = torch.nn.Linear(4, 4, bias=False, device="meta", dtype=torch.bfloat16)
    root.inner = data_parallel(inner, mesh, mode="fully_shard", ac_mode="full")
    return root


def _registered_parameter(module: torch.nn.Module, name: str = "weight"):
    """The registered DTensor, not what the attribute returns.

    SimpleFSDP replaces ``weight`` with a property that runs the all-gather, so
    reading it would both hide the shard under its gathered form and, after the
    handoff, gather storage that no longer exists.  ``named_parameters`` reads
    ``_parameters`` directly for the same reason, which is what host-first sees.
    """
    return module._parameters[name]


def _install_host_first_hooks(instance, *, min_shard_mib=0.0):
    from magi_compiler.passes.weight_offload import install_host_first_hooks

    install_host_first_hooks(instance=instance, min_weight_bytes=int(min_shard_mib * 1024 * 1024))
    return instance


def _materialize_deferred_weights(module):
    """What the first compile does before its graph runs: copy the weights the first CUDA move deferred."""
    from magi_compiler.passes.weight_offload import materialize_deferred_host_weights

    materialize_deferred_host_weights(module=module, region_label=type(module).__name__)


def test_host_first_uses_the_current_class_apply_after_installation():
    """A sharding owner may replace the module class after hooks are installed."""

    class UpdatedLinear(torch.nn.Linear):
        def _apply(self, fn, recurse=True):
            self.class_apply_calls += 1
            return super()._apply(fn, recurse=recurse)

    module = _install_host_first_hooks(torch.nn.Linear(4, 4, bias=False))
    module.__class__ = UpdatedLinear
    module.class_apply_calls = 0
    module.double()

    assert module.class_apply_calls == 1
    assert module.weight.dtype is torch.float64


def test_host_first_module_survives_a_pickle_round_trip():
    """AOT guards pickle a guarded module with its ``__dict__``, the installed ``_apply`` included."""
    module = pickle.loads(pickle.dumps(_install_host_first_hooks(torch.nn.Linear(4, 4, bias=False))))
    module.double()

    assert module._apply.args == (module,)
    assert module.weight.dtype is torch.float64


@requires_cuda
@pytest.mark.parametrize("probe_stage", ["cpu_move", "cuda_move", "dtype"])
@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_host_first_propagates_apply_probe_errors(probe_stage, error_type):
    """A failing user conversion must not be treated as an unrelated _apply operation."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.weight_lifecycle import get_offload_state

    module = _install_host_first_hooks(torch.nn.Linear(4, 4, bias=False, dtype=torch.float64))
    if probe_stage == "dtype":
        module.cuda()
    weight_before = module.weight
    slot_before = get_global_host_weight_store().slot_for_standin(weight_before)
    parking_decided_before = get_offload_state(module).parking_decided
    probe_error = error_type("user conversion failed")

    def failing_conversion(tensor):
        if tensor.numel() != 0:
            return tensor
        if probe_stage == "cpu_move" or (probe_stage == "cuda_move" and tensor.is_cuda):
            raise probe_error
        if probe_stage == "dtype":
            if tensor.dtype == torch.float64:
                raise probe_error
            return tensor.double()
        return tensor

    with pytest.raises(error_type) as caught:
        module._apply(failing_conversion)
    assert caught.value is probe_error
    assert module.weight is weight_before
    assert get_global_host_weight_store().slot_for_standin(module.weight) == slot_before
    assert get_offload_state(module).parking_decided == parking_decided_before


@requires_cuda
def test_host_first_installation_and_parking_decision_are_not_repeated():
    """Reinstallation must preserve the threshold, and a later CUDA move must not reselect weights."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    module = _install_host_first_hooks(torch.nn.Linear(4, 4, bias=False), min_shard_mib=1.0)
    _install_host_first_hooks(module, min_shard_mib=0.0)
    module.cuda()
    assert get_global_host_weight_store().slot_for_standin(module.weight) is None

    module.cpu()
    module.weight = torch.nn.Parameter(torch.ones(1024, 1024))
    module.cuda()
    assert get_global_host_weight_store().slot_for_standin(module.weight) is None
    torch.testing.assert_close(module.weight, torch.ones_like(module.weight))


@requires_cuda
def test_empty_handoff_completes_after_all_parked_weights_are_reclaimed():
    """An external reader may reclaim every parked weight; handoff must still finish exactly once."""
    from magi_compiler.passes.weight_offload.weight_lifecycle import get_offload_state, handoff_host_weights_if_pending

    module = _install_host_first_hooks(torch.nn.Linear(4, 4, bias=False, device="meta"))
    assert not get_offload_state(module).handoff_pending
    module.to_empty(device="cuda")
    assert get_offload_state(module).handoff_pending

    # Bypass the instance hook, as an eager sibling does for a shared parameter.
    type(module)._apply(module, lambda tensor: torch.empty_like(tensor, device="cuda"))
    assert handoff_host_weights_if_pending(module) == 0
    assert not get_offload_state(module).handoff_pending
    assert get_offload_state(module).host_slots == ()
    assert handoff_host_weights_if_pending(module) == 0
    assert module.weight.untyped_storage().nbytes() > 0


@requires_cuda
def test_a_cuda_materializer_that_is_not_to_empty_is_refused_on_meta_weights():
    """to_empty is recognized by torch's lambda; any other CUDA _apply on meta weights,
    e.g. to_empty after torch rewrites it, must fail instead of skipping the offload."""
    module = _install_host_first_hooks(torch.nn.Linear(4, 4, bias=False, device="meta"))

    with pytest.raises(RuntimeError, match="is still on meta"):
        module._apply(lambda tensor: torch.empty_like(tensor, device="cuda"))
    assert module.weight.is_meta, "the refused materializer must not have run"


@requires_cuda
def test_an_enclosing_to_empty_parks_a_nested_instance_without_refusal():
    """The enclosing instance's to_empty reaches a nested one through its own materializer,
    which must still count as to_empty there."""
    with torch.device("meta"):
        root = torch.nn.Module()
        root.inner = _CompiledWeightModule(rows=256, cols=64)
    _install_host_first_hooks(root)
    _install_host_first_hooks(root.inner)

    root.to_empty(device=torch.device("cuda"))

    weight = root.inner.big.weight
    assert weight.device.type == "cpu", "the nested weight must be staged in host memory"


class _TiedWeightModule(torch.nn.Module):
    """Two projections over one weight, the way a model ties its output head to an embedding."""

    def __init__(self, rows: int, cols: int):
        super().__init__()
        self.a = torch.nn.Linear(cols, rows, bias=False)
        self.b = torch.nn.Linear(cols, rows, bias=False)

    def forward(self, x):
        return self.a(x) + self.b(x)


def _tied_on_meta(mesh, rows: int, cols: int) -> torch.nn.Module:
    """A meta-built, sharded ``_Tied`` whose two names really are one Parameter.

    Tied after the wrap because that is the only place it survives one:
    ``data_parallel`` walks the parameters and gives each its own DTensor, so a
    tie made in ``__init__`` comes out the other side as two shards.
    """
    from torchtitan.experiments.simple_fsdp.simple_fsdp import data_parallel

    with torch.device("meta"):
        inner = _TiedWeightModule(rows, cols).to(torch.bfloat16)
    root = torch.nn.Module()
    root.inner = data_parallel(inner, mesh, mode="fully_shard", ac_mode="full")
    root.inner.b._parameters["weight"] = _registered_parameter(root.inner.a)
    return root


def _tied_across_the_boundary(mesh, rows: int, cols: int, *, eager_first: bool) -> torch.nn.Module:
    """A model whose eager sibling shares one Parameter with the compiled subtree.

    ``_modules`` order decides which side's ``_apply`` reaches the shared object
    first, and the two orders arrive at host-first differently -- the eager side
    going first hands materialize a weight that already has storage, the compiled
    side going first has its host buffer reclaimed afterwards -- so the caller
    picks the order it means to test.
    """
    from torchtitan.experiments.simple_fsdp.simple_fsdp import data_parallel

    with torch.device("meta"):
        inner = _CompiledWeightModule(rows, cols).to(torch.bfloat16)
    wrapped = data_parallel(inner, mesh, mode="fully_shard", ac_mode="full")
    eager = torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=torch.bfloat16)

    root = torch.nn.Module()
    if eager_first:
        root.eager, root.inner = eager, wrapped
    else:
        root.inner, root.eager = wrapped, eager
    eager._parameters["weight"] = _registered_parameter(wrapped.big)  # one object, both sides of the boundary
    return root


def _assert_both_names_share_one_slot(root: torch.nn.Module) -> None:
    """Every name of a tied weight must reach the same slot, on CUDA, with no bytes."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slots = set()
    for name in ("a", "b"):
        local = _registered_parameter(getattr(root.inner, name))._local_tensor
        assert is_cuda_alike_device(local.device), f"{name} must be lowered against a CUDA parameter"
        assert local.untyped_storage().nbytes() == 0, f"{name} must carry no device bytes"
        slot = get_global_host_weight_store().slot_for_standin(local)
        assert slot is not None, f"{name} must resolve to a slot, or its reader gathers the empty stand-in"
        slots.add(slot)
    assert len(slots) == 1, "one shard means one slot, whichever name the graph arrives by"
    assert get_global_host_weight_store().weight_count() == 1, "a tied weight must not be adopted twice"


@requires_cuda
def test_a_shard_below_the_floor_is_materialized_on_the_device(dist_1rank):
    """The size floor is applied once, here: a shard below it keeps its device
    storage, so collect never finds a host slot for it."""
    root = _shard_on_meta(dist_1rank, rows=256, cols=64)
    _install_host_first_hooks(root.inner, min_shard_mib=1.0)  # 256x64 bf16 = 32 KiB, well under the floor

    root.to_empty(device=torch.device("cuda"))

    assert is_cuda_alike_device(_registered_parameter(root.inner.big)._local_tensor.device)
    assert is_cuda_alike_device(_registered_parameter(root.inner.small)._local_tensor.device)


@requires_cuda
def test_ordinary_device_moves_are_left_alone(dist_1rank):
    """A dtype cast after host-first materialization must not reserve another host buffer."""
    root = _shard_on_meta(dist_1rank, rows=256, cols=64)
    _install_host_first_hooks(root.inner)

    root.to_empty(device=torch.device("cuda"))
    before = _registered_parameter(root.inner.big)._local_tensor.data_ptr()
    root.inner.float()

    local = _registered_parameter(root.inner.big)._local_tensor
    assert local.dtype is torch.float32, "the cast must have happened"
    assert local.data_ptr() != before, "and produced its own storage rather than another reservation"


@requires_cuda
def test_device_moves_of_a_sharded_module_change_residency_not_tensors(dist_1rank):
    """torch's ``_apply`` swaps every DTensor parameter, which a traced module refuses.

    A move of a module with parked shards must complete the handoff and leave the
    stand-ins where the graph expects them instead.
    """
    root = _shard_on_meta(dist_1rank, rows=256, cols=64)
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))

    root.inner.to("cpu")

    local = _registered_parameter(root.inner.big)._local_tensor
    assert is_cuda_alike_device(local.device) and local.untyped_storage().nbytes() == 0


@requires_cuda
def test_a_host_built_module_parks_on_its_first_move_and_moves_the_rest_with_torch():
    """An unsharded model built and loaded on the host never calls ``to_empty``.

    Its first move to CUDA must park the offloadable weights instead of moving them,
    while small weights and buffers still follow every move, both ways. That move
    may come under inference mode; placement still promotes the stand-ins outside it.
    """
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    module = _install_host_first_hooks(
        _CompiledWeightModule(rows=256, cols=64), min_shard_mib=0.01
    )  # big: 64 KiB, small: 64 B
    module.register_buffer("scale", torch.ones(4))
    expected = module.big.weight.detach().clone()

    with torch.inference_mode():
        module.to("cuda")
    _materialize_deferred_weights(module)
    slot = get_global_host_weight_store().slot_for_standin(module.big.weight)
    assert slot is not None and module.big.weight.untyped_storage().nbytes() == 0
    torch.testing.assert_close(get_global_host_weight_store().host_buffer(slot), expected)
    assert is_cuda_alike_device(module.small.weight.device) and is_cuda_alike_device(module.scale.device)

    get_global_host_weight_store().make_weights_resident([slot])
    module.to("cpu")
    assert not get_global_host_weight_store().is_resident(slot) and is_cuda_alike_device(module.big.weight.device)
    assert module.small.weight.device.type == "cpu" and module.scale.device.type == "cpu"

    module.to("cuda")
    assert get_global_host_weight_store().is_resident(slot) and is_cuda_alike_device(module.small.weight.device)
    torch.testing.assert_close(module.big.weight.detach().cpu(), expected)


@requires_cuda
@pytest.mark.parametrize("assign", [False, True], ids=["copy", "assign"])
@pytest.mark.parametrize("load_target", ["parent", "compiled", "leaf"])
@pytest.mark.parametrize("resident", [False, True], ids=["offloaded", "resident"])
def test_checkpoint_load_after_handoff_is_rejected_before_any_write(assign, load_target, resident):
    """A reload must neither write empty stand-ins nor replace bindings or stale their host copies.
    Wherever the load enters, it must fail before touching any of the offloaded model's tensors."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    torch.manual_seed(0)
    root = torch.nn.Module()
    root.eager = torch.nn.Linear(4, 4, bias=False, device="cuda")
    root.compiled = _install_host_first_hooks(_CompiledWeightModule(rows=256, cols=64), min_shard_mib=0.01)
    root.compiled.register_buffer("scale", torch.ones(1))
    root.compiled.cuda()
    store = get_global_host_weight_store()
    standin = root.compiled.big.weight
    slot = store.slot_for_standin(standin)
    expected_host_weight = store.host_buffer(slot).clone()
    if resident:
        store.make_weights_resident([slot])
    parameters_before = dict(root.compiled.named_parameters())
    expected_small_weight = root.compiled.small.weight.detach().clone()
    target, rejected_key = {
        "parent": (root, "compiled.big.weight"),
        "compiled": (root.compiled, "big.weight"),
        "leaf": (root.compiled.big, "weight"),
    }[load_target]
    checkpoint = {name: torch.full(tensor.shape, 17.0, dtype=tensor.dtype) for name, tensor in target.state_dict().items()}

    with pytest.raises(RuntimeError, match=f"cannot load a checkpoint into {rejected_key} .*after host handoff"):
        target.load_state_dict(checkpoint, assign=assign)

    assert all(parameter is parameters_before[name] for name, parameter in root.compiled.named_parameters())
    assert store.slot_for_standin(root.compiled.big.weight) == slot
    assert store.is_resident(slot) == resident
    torch.testing.assert_close(store.host_buffer(slot), expected_host_weight)
    torch.testing.assert_close(root.compiled.small.weight, expected_small_weight)
    torch.testing.assert_close(root.compiled.scale, torch.ones_like(root.compiled.scale))
    if resident:
        torch.testing.assert_close(standin.cpu(), expected_host_weight)
    else:
        assert standin.untyped_storage().nbytes() == 0

    # The guard lives on the offloaded model's modules: torch's load_state_dict stays unpatched for everyone else.
    assert torch.nn.Module.load_state_dict.__module__ == "torch.nn.modules.module"
    assert not root._load_state_dict_pre_hooks and not root.eager._load_state_dict_pre_hooks
    assert not root.compiled.small._load_state_dict_pre_hooks
    root.eager.load_state_dict({"weight": torch.full((4, 4), 23.0)}, assign=assign)
    torch.testing.assert_close(root.eager.weight, torch.full_like(root.eager.weight, 23.0))


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
@pytest.mark.parametrize(
    "initial_device,assign",
    [
        pytest.param("cpu", False, id="host-copy"),
        pytest.param("cpu", True, id="host-assign"),
        pytest.param("meta", False, id="meta-copy"),
    ],
)
def test_checkpoint_load_before_handoff_reaches_compiled_execution(initial_device, assign):
    """Loading before a host-built CUDA move or into pending meta-built storage must preserve the checkpoint."""
    from magi_compiler import magi_compile
    from magi_compiler.config import CompileMode, CudaGraphMode
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    def patch(cfg):
        cfg.compile_mode = CompileMode.MAGI_COMPILE
        cfg.cudagraph_mode = CudaGraphMode.NONE
        cfg.disable_graph_split = True
        cfg.fsdp_config.cost_mode = "analytical"
        cfg.offload_config.graph_weight_offload = True
        cfg.offload_config.offload_min_shard_mib = 0
        cfg.offload_config.offload_h2d_bandwidth_gbps = 48.0
        return cfg

    torch.manual_seed(0)
    reference = _CompiledWeightModule(rows=256, cols=64).eval()
    checkpoint = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
    with torch.device(initial_device):
        module = _CompiledWeightModule(rows=256, cols=64).eval()
    module = magi_compile(module, config_patch=patch, dynamic_arg_dims={"x": 0})
    if initial_device == "meta":
        module.to_empty(device="cuda")
    module.load_state_dict(checkpoint, assign=assign)
    module.cuda()
    inputs = torch.randn(8, 64, device="cuda")
    reference.cuda()
    with torch.no_grad():
        expected = reference(inputs)
        torch.testing.assert_close(module(inputs), expected)
        torch.testing.assert_close(module(inputs), expected)
    store = get_global_host_weight_store()
    slot = store.slot_for_standin(module.big.weight)
    assert slot is not None and module.big.weight.untyped_storage().nbytes() == 0
    torch.testing.assert_close(store.host_buffer(slot), checkpoint["big.weight"])


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_a_meta_built_module_called_before_its_handoff_is_rejected():
    """Its weights are still in the loader's pageable staging until a device move hands them over."""
    from magi_compiler import magi_compile
    from magi_compiler.config import CompileMode, CudaGraphMode

    def patch(cfg):
        cfg.compile_mode = CompileMode.MAGI_COMPILE
        cfg.cudagraph_mode = CudaGraphMode.NONE
        cfg.disable_graph_split = True
        cfg.offload_config.graph_weight_offload = True
        cfg.offload_config.offload_min_shard_mib = 0
        return cfg

    with torch.device("meta"):
        module = _CompiledWeightModule(rows=256, cols=64).eval()
    module = magi_compile(module, config_patch=patch, dynamic_arg_dims={"x": 0})
    module.to_empty(device="cuda")
    with pytest.raises(RuntimeError, match="still in the pageable staging"):
        module(torch.randn(8, 64, device="cuda"))


def test_graph_weight_offload_refuses_split_graphs_before_parking_anything():
    """Each piecewise subgraph spends the residency budget again, so a split compile must fail at setup."""
    from magi_compiler import magi_compile
    from magi_compiler.config import CompileMode
    from magi_compiler.passes.weight_offload.weight_lifecycle import get_offload_state

    def patch(cfg):
        cfg.compile_mode = CompileMode.MAGI_COMPILE
        cfg.offload_config.graph_weight_offload = True
        cfg.disable_graph_split = False
        return cfg

    module = _CompiledWeightModule(rows=256, cols=64)
    with pytest.raises(ValueError, match="requires disable_graph_split=True"):
        magi_compile(module, config_patch=patch, dynamic_arg_dims={"x": 0})
    assert get_offload_state(module) is None


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_compiled_offload_reuses_retired_weight_buffers_when_host_runs_ahead():
    """Retired-load pacing must bound cached H2D weight blocks when a whole-model graph runs ahead of the GPU."""
    from magi_compiler import magi_compile
    from magi_compiler.config import CompileMode, CudaGraphMode

    class _DeepLinearStack(torch.nn.Module):
        def __init__(self, layer_count: int, hidden_dim: int) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=torch.bfloat16) for _ in range(layer_count)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x) * (1.0 / (x.shape[-1] ** 0.5))
            return x

    def patch(cfg):
        cfg.compile_mode = CompileMode.MAGI_COMPILE
        cfg.cudagraph_mode = CudaGraphMode.NONE
        cfg.disable_graph_split = True
        cfg.disable_cache = True
        cfg.fsdp_config.cost_mode = "analytical"
        cfg.offload_config.graph_weight_offload = True
        cfg.offload_config.offload_min_shard_mib = 0
        cfg.offload_config.offload_h2d_bandwidth_gbps = 48.0
        return cfg

    # 16 weights x 8 MiB = 128 MiB total, well above CUDACachingAllocator's 20 MiB large-pool segment size.
    layer_count = 16
    hidden_dim = 2048
    total_weight_bytes = layer_count * hidden_dim * hidden_dim * 2

    torch.manual_seed(0)
    reference = _DeepLinearStack(layer_count=layer_count, hidden_dim=hidden_dim).eval()
    module = _DeepLinearStack(layer_count=layer_count, hidden_dim=hidden_dim).eval()
    module.load_state_dict(reference.state_dict())
    expected = reference.cuda()(torch.ones(16, hidden_dim, device="cuda", dtype=torch.bfloat16)).cpu()
    del reference

    compiled_module = magi_compile(module, config_patch=patch, dynamic_arg_dims={"x": 0}).cuda()
    inputs = torch.ones(16, hidden_dim, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        _ = compiled_module(inputs)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_reserved_bytes = torch.cuda.memory_reserved()

    torch.cuda._sleep(500_000_000)
    with torch.no_grad():
        actual = compiled_module(inputs)
    torch.cuda.synchronize()
    reserved_growth_bytes = torch.cuda.max_memory_reserved() - baseline_reserved_bytes

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)
    assert reserved_growth_bytes < total_weight_bytes // 2, (
        f"retired-load pacing should reuse freed weight buffers instead of caching all {total_weight_bytes / 2**20:.1f} MiB "
        f"(reserved grew by {reserved_growth_bytes / 2**20:.1f} MiB)"
    )


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_a_training_graph_over_an_offloaded_weight_fails_to_compile():
    """A grad-requiring offloaded weight must not compile into a graph that silently drops its gradient."""
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    w = torch.nn.Parameter(torch.randn(512, 256, device="cuda", dtype=torch.bfloat16))
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    slot = _park_weight_in_host_store(w, name="w")

    def f(weight, inp):
        return inp @ _WAIT_TENSOR_OP(H2D_LOAD(weight, slot))

    with pytest.raises(Exception, match="h2d_load has no backward"):
        torch.compile(f, backend="inductor", fullgraph=True)(w, x)


@requires_cuda
@pytest.mark.parametrize(
    "cast",
    [lambda m: m.half(), lambda m: m.to(torch.bfloat16), lambda m: m.to("cuda", torch.float16)],
    ids=["half", "to-dtype", "to-device-and-dtype"],
)
def test_a_dtype_cast_after_handoff_is_refused_before_it_reads_a_stand_in(cast):
    """``model.cuda().half()`` must fail loudly rather than cast a storage-free stand-in."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    module = _install_host_first_hooks(_CompiledWeightModule(rows=256, cols=64), min_shard_mib=0.01)
    expected = module.big.weight.detach().clone()
    module.cuda()
    _materialize_deferred_weights(module)
    slot = get_global_host_weight_store().slot_for_standin(module.big.weight)
    assert slot is not None

    with pytest.raises(RuntimeError, match="already handed to host memory"):
        cast(module)

    assert module.big.weight.dtype is torch.float32 and module.small.weight.dtype is torch.float32
    assert get_global_host_weight_store().slot_for_standin(module.big.weight) == slot
    torch.testing.assert_close(get_global_host_weight_store().host_buffer(slot), expected)
    module.float()  # a cast that changes no stand-in's dtype stays allowed


@requires_cuda
def test_device_moves_free_and_repromote_only_this_instances_promoted_shards():
    """To the host frees this instance's promoted copies; back promotes exactly those.

    The pool is shared by every compiled model in the process, so another instance's
    residency must not move, and a shard the graph loads must stay in host memory.
    """
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    def build():
        with torch.device("meta"):
            module = _CompiledWeightModule(rows=256, cols=64)
        _install_host_first_hooks(module)
        module.to_empty(device=torch.device("cuda"))
        return module.to("cuda")

    model_a, model_b = build(), build()
    resident_slot_a, offloaded_slot_a, resident_slot_b = (
        get_global_host_weight_store().slot_for_standin(w)
        for w in (model_a.big.weight, model_a.small.weight, model_b.big.weight)
    )
    expected = get_global_host_weight_store().host_buffer(resident_slot_a).clone()
    get_global_host_weight_store().make_weights_resident([resident_slot_a, resident_slot_b])

    model_a.to("cpu")
    assert model_a.big.weight.untyped_storage().nbytes() == 0 and not get_global_host_weight_store().is_resident(
        resident_slot_a
    )
    assert get_global_host_weight_store().is_resident(resident_slot_b), "another model's residency must not move"

    model_a.to("cuda")
    assert get_global_host_weight_store().is_resident(resident_slot_a)
    assert not get_global_host_weight_store().is_resident(offloaded_slot_a)
    torch.testing.assert_close(model_a.big.weight.detach().cpu(), expected)


@requires_cuda
def test_host_first_materializes_hands_off_and_binds_the_compiled_subtree(dist_1rank):
    """Handoff must preserve loaded bytes and register CUDA stand-ins before tracing.
    Binding must resolve the slots through the parameters installed on the module."""
    from magi_compiler.passes.weight_offload import (
        FsdpShardSource,
        bind_host_slots_to_graph,
        get_global_host_weight_store,
        insert_h2d_loads,
    )
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD
    from magi_compiler.passes.weight_offload.weight_lifecycle import handoff_host_weights_if_pending

    root = _shard_on_meta(dist_1rank, rows=256, cols=64)
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))

    assert _registered_parameter(root.inner.big)._local_tensor.device.type == "cpu"
    assert is_cuda_alike_device(root.eager.weight.device), "the eager sibling must keep its device storage"

    weight = _registered_parameter(root.inner.big)
    expected = torch.arange(weight._local_tensor.numel(), dtype=torch.bfloat16).reshape(weight._local_tensor.shape)
    weight._local_tensor.copy_(expected)  # the loader

    assert handoff_host_weights_if_pending(root.inner) == 2
    assert handoff_host_weights_if_pending(root.inner) == 0, "handoff must not run twice"

    local = _registered_parameter(root.inner.big)._local_tensor
    assert is_cuda_alike_device(local.device), "the graph is lowered against the parameter's device"
    assert local.untyped_storage().nbytes() == 0, "no device bytes until the graph loads them"
    assert local.shape == expected.shape and local.dtype == expected.dtype

    slot = get_global_host_weight_store().slot_for_standin(local)
    assert slot is not None, "the source finds a pre-parked shard by its device tensor's identity"
    assert get_global_host_weight_store().is_pending(slot), "handoff defers the staging to the first compile"
    _materialize_deferred_weights(root.inner)
    torch.testing.assert_close(get_global_host_weight_store().host_buffer(slot), expected)
    assert get_global_host_weight_store().host_buffer(slot).is_pinned(), "the first compile pins what stays offloaded"
    # Bind while still offloaded, before the restoration check changes the source.
    param = _registered_parameter(root.inner.big)
    gm, _ = _lowered_weight_graph(dist_1rank, rows=256, cols=64)
    assert bind_host_slots_to_graph(gm, [param], FsdpShardSource()) == 1
    assert get_global_host_weight_store().weight_count() == 2, "binding must reuse the slots adopted by handoff"
    assert insert_h2d_loads(gm) == 1
    (load,) = _find_nodes_by_target(gm, H2D_LOAD)
    assert load.args[1] == slot

    get_global_host_weight_store().make_weights_resident([slot])
    torch.testing.assert_close(local.cpu(), expected)


@requires_cuda
def test_a_tied_shard_lands_on_one_slot(dist_1rank):
    """One Parameter under two names is one shard, and both names have to find it.

    The two halves of that come from opposite directions: ``named_parameters``
    dedupes, so the handoff sees the weight once and mints one slot, and
    ``swap_tensors`` rewrites the object rather than the registration, so that
    single pass lands on both names at no extra cost.
    """
    from magi_compiler.passes.weight_offload.weight_lifecycle import handoff_host_weights_if_pending

    root = _tied_on_meta(dist_1rank, rows=256, cols=64)
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))
    assert _registered_parameter(root.inner.a) is _registered_parameter(root.inner.b), "to_empty must leave the tie intact"

    assert handoff_host_weights_if_pending(root.inner) == 1, "a tied weight is one shard, not two"
    _assert_both_names_share_one_slot(root)


@requires_cuda
def test_handoff_fails_rather_than_re_register_a_weight_it_cannot_swap(dist_1rank):
    """A weight swap_tensors refuses must stop the handoff: re-registering it would break its identity."""
    import weakref

    from magi_compiler.passes.weight_offload.weight_lifecycle import handoff_host_weights_if_pending

    root = _tied_on_meta(dist_1rank, rows=256, cols=64)
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))
    # swap_tensors refuses a tensor that a live weakref points at.
    witness = weakref.ref(_registered_parameter(root.inner.a))
    with pytest.raises(RuntimeError, match="weakref"):
        handoff_host_weights_if_pending(root.inner)
    assert witness() is _registered_parameter(root.inner.a), "the registered Parameter keeps its identity"


@requires_cuda
@pytest.mark.parametrize("eager_first", [True, False], ids=["eager-first", "compiled-first"])
def test_handoff_preserves_a_weight_shared_with_the_eager_subtree(dist_1rank, eager_first):
    """A shared weight stays on the device in either module traversal order.

    Eager-first materializes it before host-first can park it; compiled-first
    reserves host bytes which eager then replaces before handoff.
    """
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.weight_lifecycle import handoff_host_weights_if_pending

    root = _tied_across_the_boundary(dist_1rank, rows=256, cols=64, eager_first=eager_first)
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))

    shared = _registered_parameter(root.eager)._local_tensor
    assert is_cuda_alike_device(shared.device), "materialize must leave the shared weight where the sibling put it"
    assert shared.untyped_storage().nbytes() > 0, "a weight the eager prologue reads must keep its storage"

    # ``small`` is not shared with anything, so declining ``big`` must not cost it its offload.
    assert handoff_host_weights_if_pending(root.inner) == 1, "declining one weight must not disable the rest"
    shared = _registered_parameter(root.eager)._local_tensor
    assert shared.untyped_storage().nbytes() > 0, "the handoff must not empty a weight it does not own"
    assert (
        get_global_host_weight_store().slot_for_standin(shared) is None
    ), "a weight the compiled graph does not own must never be adopted"


# ------------------------------------------------------------ real Inductor


@requires_cuda
def test_storage_freed_shard_survives_a_real_inductor_compile(dist_1rank):
    """An empty CUDA stand-in must survive Inductor input handling and repeated execution.
    Each load returns a separate filled buffer; it does not fill the stand-in."""
    from magi_compiler.passes.snode_utils import is_compute, is_h2d_load
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    seen = {"loads": 0, "compute_misclassified": 0}

    def probe(snodes):
        for snode in snodes:
            if is_h2d_load(snode):
                seen["loads"] += 1
                seen["compute_misclassified"] += int(is_compute(snode))
        return snodes

    w = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.gelu(x @ w.clone())
    slot = _park_weight_in_host_store(w)
    assert w.untyped_storage().nbytes() == 0

    def f(shard, inp):
        return torch.nn.functional.gelu(inp @ _WAIT_TENSOR_OP(H2D_LOAD(shard, slot)))

    # A cache hit would bypass the scheduler probe. Inductor's overlap scheduler
    # queries get_rank(), so this test explicitly requests dist_1rank.
    with torch._inductor.config.patch(
        force_disable_caches=True, reorder_for_compute_comm_overlap=True, reorder_for_compute_comm_overlap_passes=[probe]
    ):
        compiled = torch.compile(f, backend="inductor", fullgraph=True)
        out = compiled(w, x)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)

    # The host copy is not consumed by the first load: the artifact is replayable.
    torch.testing.assert_close(compiled(w, x), out)

    assert seen["loads"] == 1, "the load must reach the scheduler as its own snode"
    assert seen["compute_misclassified"] == 0, "a load must not be counted as compute"


@requires_cuda
def test_h2d_load_follows_a_baked_to_current_remap():
    """A cached kernel calls h2d_load with another process's slot integers."""
    from magi_compiler.passes.weight_offload.runtime import slot_remap
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    decoy = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    real = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)
    expected = real.clone()
    decoy_slot = _park_weight_in_host_store(decoy, name="decoy")
    real_slot = _park_weight_in_host_store(real, name="real")
    assert decoy_slot != real_slot
    assert slot_remap.resolve_runtime_host_slot(decoy_slot) == decoy_slot
    assert slot_remap.resolve_runtime_host_slot(real_slot) == real_slot

    out = H2D_LOAD(real, decoy_slot)
    _WAIT_TENSOR_OP(out)
    torch.cuda.synchronize()
    with slot_remap.using_slot_remap({decoy_slot: real_slot}):
        remapped = H2D_LOAD(real, decoy_slot)
        _WAIT_TENSOR_OP(remapped)
    torch.cuda.synchronize()

    assert not torch.equal(out, expected), "without a remap the baked slot reads the decoy"
    torch.testing.assert_close(remapped, expected)
    assert slot_remap.resolve_runtime_host_slot(decoy_slot) == decoy_slot, "remap must not leak past the context"


# --------------------------------------------------- plain parameters (no FSDP)


@pytest.fixture
def no_process_group():
    import torch.distributed as dist

    assert not dist.is_initialized(), "plain-parameter offload must work without a process group"


def _linear_graph(*params):
    """``x`` and some weights in, one matmul per weight out.

    Shaped like what Dynamo hands the backend: every parameter is lifted to a
    placeholder at the top, which is exactly why grouping cannot go by
    declaration order.
    """
    graph = fx.Graph()
    x = graph.placeholder("l_x_")
    x.meta["example_value"] = torch.empty(8, params[0].shape[0], device="meta", dtype=params[0].dtype)

    holders = []
    for i, p in enumerate(params):
        n = graph.placeholder(f"L_self_modules_layers_{i}_parameters_weight_")
        n.meta["example_value"] = p
        holders.append(n)

    out = x
    for n, p in zip(holders, params):
        out = graph.call_function(torch.matmul, (out, n))
        out.meta["example_value"] = torch.empty(8, p.shape[1], device="meta", dtype=p.dtype)
    graph.output((out,))
    gm = fx.GraphModule(torch.nn.Module(), graph)
    return gm, [None, *params]  # example_inputs: x has no live parameter behind it


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_a_plain_parameter_is_offloaded_without_any_fsdp():
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    w = torch.nn.Parameter(torch.randn(256, 256, device="cuda", dtype=torch.bfloat16))
    _park_weight_in_host_store(w, name="layers.0.weight")
    gm, examples = _linear_graph(w)

    source = PlainParamSource()
    assert bind_host_slots_to_graph(gm, examples, source) == 1
    assert w.untyped_storage().nbytes() == 0, "the stand-in must stay empty"
    assert insert_h2d_loads(gm) == 1

    (load,) = _find_nodes_by_target(gm, H2D_LOAD)
    assert load.args[1] == 0, "the load carries the host-pool slot"
    assert get_global_host_weight_store().parameter_name(0) == "layers.0.weight"

    # The matmul reads the loaded copy, not the freed placeholder.
    (mm,) = _find_nodes_by_target(gm, torch.matmul)
    assert any(getattr(a, "target", None) is _WAIT_TENSOR_OP for a in mm.all_input_nodes)


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_only_parameters_are_taken_not_activations():
    """Every graph input looks alike; only the ones that are the same every
    forward are worth moving."""
    w = torch.nn.Parameter(torch.randn(256, 256, device="cuda", dtype=torch.bfloat16))
    _park_weight_in_host_store(w)
    gm, examples = _linear_graph(w)
    # x's "live value" is a plain tensor, not a Parameter.
    examples[0] = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)

    assert bind_host_slots_to_graph(gm, examples, PlainParamSource()) == 1


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_each_load_sits_at_its_own_first_reader_not_at_the_declaration():
    """Dynamo lifts every parameter to the top of the graph, so their placeholder
    order says nothing about when they run.  A load placed by it would land layer
    N's weight before layer 0 runs."""
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    params = [torch.nn.Parameter(torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)) for _ in range(4)]
    for p in params:
        _park_weight_in_host_store(p)
    gm, examples = _linear_graph(*params)

    assert bind_host_slots_to_graph(gm, examples, PlainParamSource()) == 4
    assert insert_h2d_loads(gm) == 4

    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    loads = sorted(_find_nodes_by_target(gm, H2D_LOAD), key=order.__getitem__)
    assert len(loads) == len(params)
    layers = [int(load.args[0].name.split("layers_")[1].split("_")[0]) for load in loads]
    assert layers == list(range(len(params))), f"loads out of layer order: {layers}"
    first_readers = [min(next(iter(load.users)).users, key=order.__getitem__) for load in loads]
    for k in range(1, len(loads)):
        assert order[loads[k]] > order[first_readers[k - 1]], "a later layer's load went ahead of an earlier layer's compute"


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_unparked_plain_parameter_is_not_offloaded():
    small = torch.nn.Parameter(torch.randn(16, 16, device="cuda", dtype=torch.bfloat16))
    gm, examples = _linear_graph(small)

    assert bind_host_slots_to_graph(gm, examples, PlainParamSource()) == 0
    assert small.untyped_storage().nbytes() > 0


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_offload_survives_a_real_inductor_compile_without_fsdp():
    """Plain-parameter offload compiles and executes without an initialized process group."""
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD

    w = torch.nn.Parameter(torch.randn(512, 256, device="cuda", dtype=torch.bfloat16), requires_grad=False)
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    ref = x @ w.detach().clone()

    slot = _park_weight_in_host_store(w, name="w")

    def f(weight, inp):
        return inp @ _WAIT_TENSOR_OP(H2D_LOAD(weight, slot))

    # ``requires_grad=False`` is not incidental: ``magi::h2d_load``'s backward
    # raises, so a grad-requiring weight under grad mode fails to compile.
    with torch.no_grad():
        out = torch.compile(f, backend="inductor", fullgraph=True)(w, x)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


# --------------------------------------------------- host-first materialize


def _make_meta_module_tree() -> torch.nn.Module:
    """A meta-built model: compiled inner, eager sibling the prologue still reads."""
    with torch.device("meta"):
        root = torch.nn.Module()
        root.eager = torch.nn.Linear(4, 4, bias=False)
        root.inner = _CompiledWeightModule(rows=256, cols=256)
        root.to(torch.bfloat16)
    return root


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_plain_parameter_device_moves_are_left_alone():
    """A dtype cast after to_empty must not quietly re-reserve host memory."""
    root = _make_meta_module_tree()
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))
    before = root.inner.big.weight.data_ptr()
    root.inner.float()

    weight = root.inner.big.weight
    assert weight.dtype is torch.float32
    assert weight.data_ptr() != before


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_a_plain_parameter_below_the_floor_stays_on_the_device():
    root = _make_meta_module_tree()
    _install_host_first_hooks(root.inner, min_shard_mib=1.0)  # 256x256 bf16 = 128 KiB
    root.to_empty(device=torch.device("cuda"))

    assert is_cuda_alike_device(root.inner.big.weight.device)
    assert is_cuda_alike_device(root.inner.small.weight.device)


class _TransposedWeightModule(torch.nn.Module):
    """A weight held transposed, so its dense layout is not the contiguous one."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.empty(1024, 256, dtype=torch.bfloat16).t())

    def forward(self, x):
        return x @ self.w


class _ConvWeightModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(256, 256, 3, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.conv(x)


def _reference_materialized_layout(cls, memory_format=None) -> tuple[int, ...]:
    """Return the stride produced by unpatched to_empty for the comparison model."""
    with torch.device("meta"):
        root = torch.nn.Module()
        root.inner = cls()
        if memory_format is not None:
            root.inner = root.inner.to(memory_format=memory_format)
    root.to_empty(device=torch.device("cuda"))
    (param,) = root.inner.parameters()
    return param.stride()


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
@pytest.mark.parametrize(
    "model_cls,memory_format",
    [
        pytest.param(_TransposedWeightModule, None, id="transposed"),
        pytest.param(_ConvWeightModule, torch.channels_last, id="channels-last"),
    ],
)
def test_plain_parameter_keeps_the_layout_to_empty_would_give_it(model_cls, memory_format):
    """Decline non-contiguous weights: flat host reservations cannot preserve their layout."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.weight_lifecycle import handoff_host_weights_if_pending

    expected = _reference_materialized_layout(model_cls, memory_format=memory_format)
    with torch.device("meta"):
        root = torch.nn.Module()
        root.inner = model_cls()
        if memory_format is not None:
            root.inner.to(memory_format=memory_format)
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))

    (weight,) = root.inner.parameters()
    assert not weight.is_contiguous(), "the fixture must exercise a non-contiguous layout"
    assert is_cuda_alike_device(weight.device), "a declined weight must keep its device storage"
    assert weight.stride() == expected, "host-first must preserve the layout produced by to_empty"
    if memory_format is not None:
        assert weight.is_contiguous(memory_format=memory_format)
    assert handoff_host_weights_if_pending(root.inner) == 0, "nothing was parked, so nothing is handed over"
    assert get_global_host_weight_store().weight_count() == 0


@requires_cuda
@pytest.mark.usefixtures("no_process_group")
def test_plain_host_first_materializes_hands_off_and_binds_the_compiled_subtree():
    """Materialize on the host, hand off once, reuse the slots in FX, then restore."""
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.runtime.h2d_op import H2D_LOAD
    from magi_compiler.passes.weight_offload.weight_lifecycle import handoff_host_weights_if_pending

    root = _make_meta_module_tree()
    _install_host_first_hooks(root.inner)
    root.to_empty(device=torch.device("cuda"))
    assert root.inner.big.weight.device.type == "cpu"
    assert is_cuda_alike_device(root.eager.weight.device), "the eager path must keep its device storage"

    expected = torch.arange(root.inner.big.weight.numel(), dtype=torch.bfloat16).reshape(root.inner.big.weight.shape)
    with torch.no_grad():
        root.inner.big.weight.copy_(expected)

    assert handoff_host_weights_if_pending(root.inner) == 2
    assert handoff_host_weights_if_pending(root.inner) == 0, "handoff must not run twice"

    weight = root.inner.big.weight
    assert is_cuda_alike_device(weight.device), "the graph is lowered against the parameter's device"
    assert weight.untyped_storage().nbytes() == 0, "no device bytes until the graph loads them"
    assert weight.shape == expected.shape and weight.dtype == expected.dtype
    slot = get_global_host_weight_store().slot_for_standin(weight)
    assert slot is not None, "PlainParamSource finds the pre-parked Parameter by identity"
    assert get_global_host_weight_store().is_pending(slot), "handoff defers the staging to the first compile"
    _materialize_deferred_weights(root.inner)
    torch.testing.assert_close(get_global_host_weight_store().host_buffer(slot), expected)
    assert get_global_host_weight_store().host_buffer(slot).is_pinned(), "the first compile pins what stays offloaded"

    # Bind before restoring device storage, while the parameter is still offloaded.
    gm, examples = _linear_graph(weight)
    assert bind_host_slots_to_graph(gm, examples, PlainParamSource()) == 1
    assert get_global_host_weight_store().weight_count() == 2, "binding must reuse the slots adopted by handoff"
    assert insert_h2d_loads(gm) == 1
    (load,) = _find_nodes_by_target(gm, H2D_LOAD)
    assert load.args[1] == slot

    get_global_host_weight_store().make_weights_resident([slot])
    torch.testing.assert_close(weight.cpu(), expected)
