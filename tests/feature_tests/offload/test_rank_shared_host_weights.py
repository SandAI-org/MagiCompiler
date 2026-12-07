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

"""Shared-weight tests check cross-rank writes and NUMA placement via /proc/self/numa_maps."""

import errno
import json
import os
import re
import socket
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from magi_compiler.config import HostWeightSharing
from magi_compiler.passes.weight_offload.runtime import rank_shared_host_region as region_module
from magi_compiler.passes.weight_offload.runtime.rank_shared_host_region import (
    _NumaPolicy,
    _plan_host_chunks,
    _plan_host_rounds,
    _RankPlanInput,
    _WeightDescriptor,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

_OVERWRITE_VALUE = 7.0


def _free_port() -> str:
    with socket.socket() as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return str(probe_socket.getsockname()[1])


def _init_process_group(*, rank: int, world_size: int, port: str, backend: str = "gloo", timeout_seconds: int = 60) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timedelta(seconds=timeout_seconds))


def _failure_worker(rank: int, port: str, result_dir: str, failure_stage: str) -> None:
    from unittest.mock import patch

    from magi_compiler.passes.weight_offload import install_host_first_hooks, weight_lifecycle

    _init_process_group(rank=rank, world_size=2, port=port, timeout_seconds=30)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    failing_rank = 1 if failure_stage in ("plan", "reader_map", "reader_handoff") else 0
    module, attribute = {
        "plan": (region_module, "compute_tensor_fingerprint"),
        "create": (region_module, "_create_shared_memory_file"),
        "map": (region_module, "_map_and_pin_shared_memory_file"),
        "reader_map": (region_module, "_map_and_pin_shared_memory_file"),
        "fill": (weight_lifecycle, "_install_weight_standin"),
        "reader_handoff": (weight_lifecycle, "_install_weight_standin"),
    }[failure_stage]
    original = getattr(module, attribute)

    def fail_on_one_rank(*args, **kwargs):
        if rank == failing_rank:
            raise RuntimeError(f"injected {failure_stage} failure")
        return original(*args, **kwargs)

    torch.manual_seed(0)
    model = nn.Linear(256, 256, bias=False)
    try:
        with patch.object(module, attribute, fail_on_one_rank):
            install_host_first_hooks(model, min_weight_bytes=0, host_weight_sharing=HostWeightSharing.PER_HOST_FIRST)
            with pytest.raises(RuntimeError) as error:
                model.cuda()
        with open(os.path.join(result_dir, f"{rank}.txt"), "w") as result_file:
            result_file.write(str(error.value))
    finally:
        dist.destroy_process_group()


@requires_cuda
@pytest.mark.parametrize("failure_stage", ["plan", "create", "map", "fill", "reader_map", "reader_handoff"])
def test_a_single_rank_failure_reaches_every_rank(tmp_path, failure_stage: str) -> None:
    """Planning, writer and reader failures on one rank must reach every rank without a barrier timeout."""
    mp.spawn(_failure_worker, args=(_free_port(), str(tmp_path), failure_stage), nprocs=2, join=True)
    failing_rank = 1 if failure_stage in ("plan", "reader_map", "reader_handoff") else 0
    for rank in range(2):
        error_message = (tmp_path / f"{rank}.txt").read_text()
        assert f"rank {failing_rank}: RuntimeError: injected {failure_stage} failure" in error_message


class _ReplicatedModelWithExpert(nn.Module):
    """``dense`` is identical on every rank, ``expert`` differs per rank (like an EP shard)."""

    def __init__(self, rank: int):
        super().__init__()
        torch.manual_seed(0)
        self.dense = nn.Linear(256, 256, bias=False)
        torch.manual_seed(1 + rank)
        self.expert = nn.Linear(256, 256, bias=False)


def _numa_pages_of(tensor: torch.Tensor) -> dict[int, int]:
    """Pages per NUMA node that this process has mapped of the mapping holding ``tensor``."""
    address = tensor.data_ptr()
    with open("/proc/self/maps") as maps_file:
        mapping_starts = [int(line.split("-")[0], 16) for line in maps_file if _mapping_contains(line, address)]
    with open("/proc/self/numa_maps") as numa_maps_file:
        for line in numa_maps_file:
            fields = line.split()
            if int(fields[0], 16) in mapping_starts:
                node_page_matches = (re.fullmatch(r"N(\d+)=(\d+)", field) for field in fields)
                return {int(match[1]): int(match[2]) for match in node_page_matches if match}
    return {}


def _mapping_contains(maps_line: str, address: int) -> bool:
    start, end = (int(bound, 16) for bound in maps_line.split()[0].split("-"))
    return start <= address < end


def _park_and_probe_sharing_worker(
    rank: int, world_size: int, port: str, result_dir: str, scenario: str, sharing_scope: str
) -> None:
    from unittest.mock import patch

    from magi_compiler.passes.weight_offload import get_global_host_weight_store, install_host_first_hooks
    from magi_compiler.utils import numa

    _init_process_group(rank=rank, world_size=world_size, port=port)
    # Spread the ranks over the GPUs, so on a multi-socket machine they span NUMA nodes.
    device_index = rank * torch.cuda.device_count() // world_size
    torch.cuda.set_device(device_index)
    policy_results = []
    replace_policy = numa._replace_thread_memory_policy

    def record_policy_result(*, policy, nodes):
        saved_policy = None if scenario == "numa_policy_denied" else replace_policy(policy=policy, nodes=nodes)
        policy_results.append(saved_policy is not None)
        return saved_policy

    scenario_patches = [patch.object(numa, "_replace_thread_memory_policy", side_effect=record_policy_result)]
    if scenario == "fingerprint_collision":
        scenario_patches.append(patch.object(region_module, "compute_tensor_fingerprint", lambda tensor: b"collision"))
    elif scenario == "allocation_no_room":
        enospc = OSError(errno.ENOSPC, "injected allocation failure")
        scenario_patches.append(patch.object(region_module.os, "posix_fallocate", side_effect=enospc))
    try:
        with ExitStack() as patches:
            for scenario_patch in scenario_patches:
                patches.enter_context(scenario_patch)
            model = _ReplicatedModelWithExpert(rank)
            expected_weight_by_name = {name: param.detach().clone() for name, param in model.named_parameters()}
            install_host_first_hooks(model, min_weight_bytes=0, host_weight_sharing=sharing_scope)
            model.cuda()

        store = get_global_host_weight_store()
        host_buffer_by_name = {
            name: store.host_buffer(store.slot_for_tensor(param)) for name, param in model.named_parameters()
        }
        result = {
            "gpu_numa_node": numa.cuda_device_numa_node(device_index),
            "dense_page_numa_nodes": sorted(_numa_pages_of(host_buffer_by_name["dense.weight"])),
            "matches_own_weights": {
                name: torch.equal(host_buffer, expected_weight_by_name[name])
                for name, host_buffer in host_buffer_by_name.items()
            },
            "is_pinned": {name: host_buffer.is_pinned() for name, host_buffer in host_buffer_by_name.items()},
        }
        policies_by_rank = [None] * world_size
        dist.all_gather_object(policies_by_rank, policy_results)
        result["policy_results_by_rank"] = policies_by_rank

        dist.barrier()
        if rank == 0:
            for host_buffer in host_buffer_by_name.values():
                host_buffer.fill_(_OVERWRITE_VALUE)
        dist.barrier()
        result["sees_rank0_writes"] = {
            name: bool((host_buffer == _OVERWRITE_VALUE).all()) for name, host_buffer in host_buffer_by_name.items()
        }
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(result, result_file)
    finally:
        dist.destroy_process_group()


def _run_ranks(tmp_path, *, world_size: int, scenario: str, sharing_scope: str) -> list[dict]:
    mp.spawn(
        _park_and_probe_sharing_worker,
        args=(world_size, _free_port(), str(tmp_path), scenario, sharing_scope),
        nprocs=world_size,
        join=True,
    )
    results = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(world_size)]
    for rank, result in enumerate(results):
        assert all(result["matches_own_weights"].values()), f"rank {rank}: {result}"
        assert all(result["is_pinned"].values()), f"rank {rank}: {result}"
    return results


@requires_cuda
@pytest.mark.parametrize("scenario", ["default", "numa_policy_denied"])
def test_per_numa_first_shares_one_local_copy_per_node(tmp_path, scenario):
    world_size = 4 if torch.cuda.device_count() >= 4 else 2
    results = _run_ranks(tmp_path, world_size=world_size, scenario=scenario, sharing_scope=HostWeightSharing.PER_NUMA_FIRST)

    numa_nodes = [result["gpu_numa_node"] for result in results]
    rank_count_by_node = Counter(numa_nodes)
    sharing_nodes = [node for node in dict.fromkeys(numa_nodes) if rank_count_by_node[node] > 1]
    # The node whose copy each rank maps; "host" for the one copy of ranks each alone on its node.
    copy_by_rank = [
        node if rank_count_by_node[node] > 1 else sharing_nodes[0] if sharing_nodes else "host" for node in numa_nodes
    ]
    for rank, result in enumerate(results[1:], start=1):
        shares_rank0_copy = copy_by_rank[rank] == copy_by_rank[0]
        assert result["sees_rank0_writes"] == {"dense.weight": shares_rank0_copy, "expert.weight": False}, f"rank {rank}"
    for rank, result in enumerate(results):
        writer_policies = result["policy_results_by_rank"][copy_by_rank.index(copy_by_rank[rank])]
        page_nodes = sorted(set(numa_nodes)) if copy_by_rank[rank] == "host" else [copy_by_rank[rank]]
        if None in page_nodes:
            continue
        if scenario == "numa_policy_denied":
            assert writer_policies == [False]
        elif writer_policies == [True]:
            assert result["dense_page_numa_nodes"] == page_nodes, f"rank {rank}: {result}"


@requires_cuda
@pytest.mark.parametrize("scenario", ["default", "numa_policy_denied"])
def test_per_host_first_shares_one_copy_spread_over_the_ranks_nodes(tmp_path, scenario):
    world_size = 4 if torch.cuda.device_count() >= 4 else 2
    results = _run_ranks(tmp_path, world_size=world_size, scenario=scenario, sharing_scope=HostWeightSharing.PER_HOST_FIRST)

    for rank, result in enumerate(results[1:], start=1):
        assert result["sees_rank0_writes"] == {"dense.weight": True, "expert.weight": False}, f"rank {rank}"
    numa_nodes = {result["gpu_numa_node"] for result in results}
    if None in numa_nodes:
        return
    if scenario == "numa_policy_denied":
        assert results[0]["policy_results_by_rank"][0] == [False]
    elif results[0]["policy_results_by_rank"][0] == [True]:
        for rank, result in enumerate(results):
            assert result["dense_page_numa_nodes"] == sorted(numa_nodes), f"rank {rank}: {result}"


@requires_cuda
def test_a_fingerprint_collision_never_hands_a_rank_another_ranks_weight(tmp_path):
    """The reader compares bytes, so a weight whose sampled fingerprint matches but whose bytes differ stays private."""
    results = _run_ranks(
        tmp_path, world_size=2, scenario="fingerprint_collision", sharing_scope=HostWeightSharing.PER_HOST_FIRST
    )

    assert results[1]["sees_rank0_writes"] == {"dense.weight": True, "expert.weight": False}


@requires_cuda
def test_allocation_enospc_keeps_every_weight_private(tmp_path):
    results = _run_ranks(tmp_path, world_size=2, scenario="allocation_no_room", sharing_scope=HostWeightSharing.PER_HOST_FIRST)

    assert results[1]["sees_rank0_writes"] == {"dense.weight": False, "expert.weight": False}


def _mapping_pathname_of(tensor: torch.Tensor) -> str:
    """The file behind the mapping that holds ``tensor``; a shared region is a ``magi_offload_`` memfd."""
    with open("/proc/self/maps") as maps_file:
        for line in maps_file:
            if _mapping_contains(line, tensor.data_ptr()):
                fields = line.split(maxsplit=5)
                return fields[5].strip() if len(fields) == 6 else ""
    return ""


def _defer_and_materialize_worker(rank: int, world_size: int, port: str, result_dir: str) -> None:
    from magi_compiler.passes.weight_offload import (
        get_global_host_weight_store,
        install_host_first_hooks,
        materialize_deferred_host_weights,
    )

    _init_process_group(rank=rank, world_size=world_size, port=port)
    torch.cuda.set_device(rank * torch.cuda.device_count() // world_size)
    try:
        model = _ReplicatedModelWithExpert(rank)
        expected_weight_by_name = {name: param.detach().clone() for name, param in model.named_parameters()}
        install_host_first_hooks(
            model, min_weight_bytes=0, host_weight_sharing=HostWeightSharing.PER_HOST_FIRST, defer_host_materialization=True
        )
        model.cuda()
        store = get_global_host_weight_store()
        slot_by_name = {name: store.slot_for_tensor(param) for name, param in model.named_parameters()}
        if rank == 0:
            # What rank 0's placement alone would choose at compile time.
            store.make_weight_resident(slot_by_name["dense.weight"])

        materialize_deferred_host_weights(
            example_inputs=list(model.parameters()),
            host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
            region_label="deferred",
        )

        parameter_by_name = dict(model.named_parameters())
        result = {"device_only": {}, "matches_own_weights": {}, "in_shared_region": {}}
        for name, slot in slot_by_name.items():
            is_device_only = store.is_device_only(slot)
            copy = parameter_by_name[name].detach().cpu() if is_device_only else store.host_buffer(slot)
            result["device_only"][name] = is_device_only
            result["matches_own_weights"][name] = torch.equal(copy, expected_weight_by_name[name])
            result["in_shared_region"][name] = (not is_device_only) and "magi_offload_" in _mapping_pathname_of(copy)
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(result, result_file)
    finally:
        dist.destroy_process_group()


@requires_cuda
def test_a_deferred_weight_resident_on_one_rank_is_still_shared_by_the_others(tmp_path):
    """Placement is rank-local: a weight the writer keeps on the device must still reach the reader
    through the shared region, and the writer must keep no host copy of it."""
    mp.spawn(_defer_and_materialize_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    results = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(2)]

    for rank, result in enumerate(results):
        assert all(result["matches_own_weights"].values()), f"rank {rank}: {result}"
    assert results[0]["device_only"] == {"dense.weight": True, "expert.weight": False}
    assert results[1]["device_only"] == {"dense.weight": False, "expert.weight": False}
    assert results[1]["in_shared_region"] == {"dense.weight": True, "expert.weight": False}
    assert results[0]["in_shared_region"]["expert.weight"] is False


def _reader_skips_chunks_worker(rank: int, port: str, result_dir: str) -> None:
    from unittest.mock import patch

    from magi_compiler.passes.weight_offload import (
        get_global_host_weight_store,
        install_host_first_hooks,
        materialize_deferred_host_weights,
    )

    _init_process_group(rank=rank, world_size=2, port=port)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    torch.manual_seed(0)
    # Unequal sizes, so a later chunk's mapping overlaps an earlier, dropped one instead of matching it.
    model = nn.Sequential(*(nn.Linear(512, 256 * (1 + index % 5), bias=False) for index in range(16)))
    expected_weights = [layer.weight.detach().clone() for layer in model]
    try:
        with patch.object(region_module, "SHARED_MEMORY_CHUNK_BYTES", 1):
            install_host_first_hooks(
                model,
                min_weight_bytes=0,
                host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
                defer_host_materialization=True,
            )
            model.cuda()
            store = get_global_host_weight_store()
            slots = [store.slot_for_tensor(layer.weight) for layer in model]
            if rank == 1:
                for slot in slots[:3]:
                    store.make_weight_resident(slot)
            materialize_deferred_host_weights(
                example_inputs=list(model.parameters()),
                host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
                region_label="skips",
            )
        matches = [
            torch.equal(layer.weight.detach().cpu() if store.is_device_only(slot) else store.host_buffer(slot), expected)
            for layer, slot, expected in zip(model, slots, expected_weights)
        ]
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump({"matches_own_weights": matches}, result_file)
    finally:
        dist.destroy_process_group()


@requires_cuda
def test_a_reader_dropping_chunks_it_keeps_on_the_device_can_still_pin_later_chunks(tmp_path):
    """A reader whose resident weights fill whole chunks maps and drops those chunks; their CUDA host
    registration must go with the mapping, or a later chunk mapped over the same addresses fails to pin."""
    mp.spawn(_reader_skips_chunks_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)

    for rank in range(2):
        result = json.loads((tmp_path / f"{rank}.json").read_text())
        assert all(result["matches_own_weights"]), f"rank {rank}: {result}"


def _same_named_weights_worker(rank: int, port: str, result_dir: str) -> None:
    from magi_compiler.passes.weight_offload import (
        get_global_host_weight_store,
        install_host_first_hooks,
        materialize_deferred_host_weights,
    )

    _init_process_group(rank=rank, world_size=2, port=port)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    torch.manual_seed(0)
    # Moved to CUDA one at a time, so they are two deferred groups that both name their weight "weight".
    modules = [nn.Linear(256, 256, bias=False), nn.Linear(256, 256, bias=False)]
    expected_weights = [module.weight.detach().clone() for module in modules]
    try:
        for module in modules:
            install_host_first_hooks(
                module,
                min_weight_bytes=0,
                host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
                defer_host_materialization=True,
            )
            module.cuda()
        store = get_global_host_weight_store()
        slots = [store.slot_for_tensor(module.weight) for module in modules]
        if rank == 0:
            # The writer keeps the second weight on the device; the reader offloads both.
            store.make_weight_resident(slots[1])
        materialize_deferred_host_weights(
            example_inputs=[module.weight for module in modules],
            host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
            region_label="same_names",
        )
        result = {"device_only": [], "matches_own_weights": [], "in_shared_region": []}
        for module, slot, expected_weight in zip(modules, slots, expected_weights):
            is_device_only = store.is_device_only(slot)
            copy = module.weight.detach().cpu() if is_device_only else store.host_buffer(slot)
            result["device_only"].append(is_device_only)
            result["matches_own_weights"].append(torch.equal(copy, expected_weight))
            result["in_shared_region"].append((not is_device_only) and "magi_offload_" in _mapping_pathname_of(copy))
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(result, result_file)
    finally:
        dist.destroy_process_group()


@requires_cuda
def test_same_named_weights_of_two_deferred_groups_keep_their_own_bytes(tmp_path):
    """A parameter name is unique only within the module it was deferred with. One graph reading two
    such modules must not hand the writer's offloaded weight the bytes of its same-named resident one."""
    mp.spawn(_same_named_weights_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)
    results = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(2)]

    for rank, result in enumerate(results):
        assert result["matches_own_weights"] == [True, True], f"rank {rank}: {result}"
    assert results[0]["device_only"] == [False, True]
    assert results[0]["in_shared_region"] == [True, False]
    assert results[1]["in_shared_region"] == [True, True]


def _release_after_sharing_worker(rank: int, port: str, result_dir: str) -> None:
    import weakref
    from unittest.mock import patch

    from magi_compiler.passes.weight_offload import (
        get_global_host_weight_store,
        install_host_first_hooks,
        materialize_deferred_host_weights,
    )

    _init_process_group(rank=rank, world_size=2, port=port)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    try:
        model = _ReplicatedModelWithExpert(rank)
        install_host_first_hooks(
            model, min_weight_bytes=0, host_weight_sharing=HostWeightSharing.PER_HOST_FIRST, defer_host_materialization=True
        )
        model.cuda()
        store = get_global_host_weight_store()
        original_ref_by_name = {
            name: weakref.ref(store.pending_source(store.slot_for_tensor(param))) for name, param in model.named_parameters()
        }
        alive_originals_at_each_allocation = []
        reserve_host_buffer = store.reserve_host_buffer

        def record_alive_originals(**kwargs):
            alive_originals_at_each_allocation.append(
                sorted(name for name, ref in original_ref_by_name.items() if ref() is not None)
            )
            return reserve_host_buffer(**kwargs)

        with patch.object(store, "reserve_host_buffer", side_effect=record_alive_originals):
            materialize_deferred_host_weights(
                example_inputs=list(model.parameters()),
                host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
                region_label="release",
            )
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(alive_originals_at_each_allocation, result_file)
    finally:
        dist.destroy_process_group()


@requires_cuda
def test_a_shared_weights_cpu_original_is_freed_before_the_private_copies(tmp_path):
    """``dense`` is shared and ``expert`` differs per rank, so ``expert`` gets a private copy after the
    shared rounds; by then ``dense``'s CPU original must already be gone on every rank."""
    mp.spawn(_release_after_sharing_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)

    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == [["expert.weight"]], f"rank {rank}"


def _plan_input(
    nbytes_by_weight_name: dict[str, int],
    *,
    hostname: str = "host",
    numa_node: int | None = None,
    expert_fingerprint: bytes = b"",
) -> _RankPlanInput:
    return _RankPlanInput(
        hostname=hostname,
        numa_node=numa_node,
        descriptor_by_weight_name={
            name: _WeightDescriptor(
                shape=(nbytes,),
                dtype=torch.uint8,
                nbytes=nbytes,
                fingerprint=name.encode() + (expert_fingerprint if name == "expert" else b""),
            )
            for name, nbytes in nbytes_by_weight_name.items()
        },
    )


@requires_cuda
def test_shared_regions_register_through_torchs_cuda_runtime(monkeypatch):
    """A runtime-only install has no libcudart.so for a by-name lookup; the shared mapping must still pin."""
    from magi_compiler.cuda import cudart as cudart_lookup

    monkeypatch.setattr(cudart_lookup, "init_cudart", lambda: None)
    region_nbytes = 1 << 20
    # A memfd, as a writer creates: a kernel may refuse to page-lock a writable mapping of an ordinary file.
    file_descriptor = region_module._create_shared_memory_file(region_label="pin_test", nbytes=region_nbytes, numa_policy=None)
    try:
        region = region_module._map_and_pin_shared_memory_file(path=f"/proc/self/fd/{file_descriptor}", nbytes=region_nbytes)
    finally:
        os.close(file_descriptor)
    assert region.is_pinned()


def test_a_python_without_os_memfd_create_still_creates_a_memfd(monkeypatch):
    """A conda Python built on glibc 2.17 has no ``os.memfd_create``; the region is created through libc instead."""
    monkeypatch.delattr(os, "memfd_create", raising=False)
    region_nbytes = 1 << 20
    file_descriptor = region_module._create_shared_memory_file(
        region_label="no_os_memfd", nbytes=region_nbytes, numa_policy=None
    )
    try:
        assert os.readlink(f"/proc/self/fd/{file_descriptor}").startswith("/memfd:magi_offload_no_os_memfd")
        assert os.fstat(file_descriptor).st_size == region_nbytes
        assert not os.get_inheritable(file_descriptor)
    finally:
        os.close(file_descriptor)


def _preferred(node: int) -> _NumaPolicy:
    return _NumaPolicy(page_policy="preferred", numa_nodes=(node,))


def _interleave(*nodes: int) -> _NumaPolicy:
    return _NumaPolicy(page_policy="interleave", numa_nodes=nodes)


def _copies(chunks) -> list[tuple[tuple[int, ...], _NumaPolicy | None, list[str]]]:
    return [(chunk.ranks, chunk.numa_policy, list(chunk.slice_by_weight_name)) for chunk in chunks]


def _host_copies(numa_nodes: list[int | None], weights_by_rank: list[dict[str, int]], sharing_scope: HostWeightSharing):
    plan_input_by_rank = {
        rank: _plan_input(weights, numa_node=numa_node)
        for rank, (numa_node, weights) in enumerate(zip(numa_nodes, weights_by_rank))
    }
    return _copies(_plan_host_chunks(plan_input_by_rank, sharing_scope=sharing_scope))


@pytest.mark.parametrize("sharing_scope", [HostWeightSharing.PER_NUMA_FIRST, HostWeightSharing.PER_HOST_FIRST])
def test_ranks_share_only_with_ranks_of_their_host_that_hold_the_same_bytes(sharing_scope):
    weights = {"dense": 40, "norm": 40, "expert": 40}
    rounds_by_host = _plan_host_rounds(
        [
            _plan_input(weights, hostname="host_a", expert_fingerprint=b"0"),
            _plan_input(weights, hostname="host_a", expert_fingerprint=b"1"),
            _plan_input(weights, hostname="host_b"),
            _plan_input(weights, hostname="host_c"),
        ],
        sharing_scope=sharing_scope,
    )

    ((chunk,),) = rounds_by_host["host_a"]
    assert chunk.ranks == (0, 1)
    # Every weight starts on the private pool's alignment.
    assert {name: weight_slice.byte_offset for name, weight_slice in chunk.slice_by_weight_name.items()} == {
        "dense": 0,
        "norm": 512,
    }
    assert chunk.nbytes == 1024
    # A rank alone on its host shares nothing, however many hosts hold the same bytes.
    assert rounds_by_host["host_b"] == () and rounds_by_host["host_c"] == ()


@pytest.mark.parametrize(
    "sharing_scope, expected_copies",
    [
        (
            HostWeightSharing.PER_NUMA_FIRST,
            [((0, 1, 2, 3), _preferred(0), ["dense"]), ((4, 5, 6, 7), _preferred(1), ["dense"])],
        ),
        (HostWeightSharing.PER_HOST_FIRST, [(tuple(range(8)), _interleave(0, 1), ["dense"])]),
    ],
)
def test_the_replicas_of_a_shard_across_nodes_share_one_copy_either_way(sharing_scope, expected_copies):
    """EP 4 x EDP 2, EP innermost, on a host with GPUs 0-3 on node 0: ranks r and r + 4 hold the same experts."""
    weights_by_rank = [{"dense": 40, f"expert{rank % 4}": 40} for rank in range(8)]

    copies = _host_copies([rank // 4 for rank in range(8)], weights_by_rank, sharing_scope)

    assert copies == expected_copies + [((expert, expert + 4), _interleave(0, 1), [f"expert{expert}"]) for expert in range(4)]


@pytest.mark.parametrize("sharing_scope", [HostWeightSharing.PER_NUMA_FIRST, HostWeightSharing.PER_HOST_FIRST])
def test_holders_on_one_node_keep_one_copy_on_it(sharing_scope):
    """EP 4 x EDP 2, EDP innermost: ranks 2k and 2k + 1 hold the same experts, on one node."""
    weights_by_rank = [{f"expert{rank // 2}": 40} for rank in range(8)]

    copies = _host_copies([rank // 4 for rank in range(8)], weights_by_rank, sharing_scope)

    assert copies == [((2 * expert, 2 * expert + 1), _preferred(expert // 2), [f"expert{expert}"]) for expert in range(4)]


@pytest.mark.parametrize(
    "numa_nodes, expected_per_numa_first, expected_per_host_first",
    [
        # A holder alone on its node maps the copy of the other.
        ([0, 0, 1], [((0, 1, 2), _preferred(0))], [((0, 1, 2), _interleave(0, 1))]),
        ([0, 1, 1], [((0, 1, 2), _preferred(1))], [((0, 1, 2), _interleave(0, 1))]),
        # ... the copy of the lowest node with one.
        ([0, 0, 1, 1, 2], [((0, 1, 4), _preferred(0)), ((2, 3), _preferred(1))], [((0, 1, 2, 3, 4), _interleave(0, 1, 2))]),
        # Holders alone on their nodes share one copy over those nodes only.
        ([0, 2], [((0, 1), _interleave(0, 2))], [((0, 1), _interleave(0, 2))]),
        # An unknown node leaves the copy to the default policy.
        ([None, None, None], [((0, 1, 2), None)], [((0, 1, 2), None)]),
        ([0, 0, None], [((0, 1, 2), _preferred(0))], [((0, 1, 2), None)]),
    ],
)
def test_where_the_copies_of_a_weight_go(numa_nodes, expected_per_numa_first, expected_per_host_first):
    weights_by_rank = [{"dense": 40}] * len(numa_nodes)

    for sharing_scope, expected in (
        (HostWeightSharing.PER_NUMA_FIRST, expected_per_numa_first),
        (HostWeightSharing.PER_HOST_FIRST, expected_per_host_first),
    ):
        copies = _host_copies(numa_nodes, weights_by_rank, sharing_scope)
        assert copies == [(ranks, policy, ["dense"]) for ranks, policy in expected], sharing_scope


def test_a_weight_one_rank_holds_stays_private():
    copies = _host_copies([0, 1], [{"dense": 40, "shard0": 40}, {"dense": 40, "shard1": 40}], HostWeightSharing.PER_NUMA_FIRST)

    assert copies == [((0, 1), _interleave(0, 1), ["dense"])]


def test_a_round_parks_the_copies_of_disjoint_ranks_together():
    """Each node's dense copy and each shard's copy park at once; a rank takes part in one chunk a round."""
    weights_by_rank = [{"dense": 40, f"expert{rank % 4}": 40} for rank in range(8)]
    plan_input_by_rank = [_plan_input(weights, numa_node=rank // 4) for rank, weights in enumerate(weights_by_rank)]

    (rounds,) = _plan_host_rounds(plan_input_by_rank, sharing_scope=HostWeightSharing.PER_NUMA_FIRST).values()

    assert [[chunk.ranks for chunk in chunks] for chunks in rounds] == [
        [(0, 1, 2, 3), (4, 5, 6, 7)],
        [(0, 4), (1, 5), (2, 6), (3, 7)],
    ]


def test_each_host_plans_its_own_rounds(monkeypatch):
    monkeypatch.setattr(region_module, "SHARED_MEMORY_CHUNK_BYTES", 512)
    plan_input_by_rank = [
        _plan_input({"a": 512, "b": 512}, hostname="host_a"),
        _plan_input({"a": 512, "b": 512}, hostname="host_a"),
        _plan_input({"a": 512}, hostname="host_b"),
        _plan_input({"a": 512}, hostname="host_b"),
    ]

    rounds_by_host = _plan_host_rounds(plan_input_by_rank, sharing_scope=HostWeightSharing.PER_HOST_FIRST)

    ranks_by_round_by_host = {
        hostname: [[chunk.ranks for chunk in chunks] for chunks in rounds] for hostname, rounds in rounds_by_host.items()
    }
    assert ranks_by_round_by_host == {"host_a": [[(0, 1)], [(0, 1)]], "host_b": [[(2, 3)]]}


def test_retired_sharing_names_say_what_replaced_them():
    for retired, current in (("per_numa_node", "per_numa_first"), ("per_host_interleaved", "per_host_first")):
        with pytest.raises(ValueError, match=f"is now '{current}'"):
            HostWeightSharing(retired)


def test_chunks_split_at_the_chunk_size_and_larger_weights_stand_alone(monkeypatch):
    monkeypatch.setattr(region_module, "SHARED_MEMORY_CHUNK_BYTES", 1024)
    plan_input = _plan_input({"small_a": 512, "small_b": 512, "large": 1536, "small_c": 512})

    chunks = _plan_host_chunks({0: plan_input, 1: plan_input}, sharing_scope=HostWeightSharing.PER_HOST_FIRST)

    assert [chunk.nbytes for chunk in chunks] == [1024, 1536, 512]
    assert [
        {name: weight_slice.byte_offset for name, weight_slice in chunk.slice_by_weight_name.items()} for chunk in chunks
    ] == [{"small_a": 0, "small_b": 512}, {"large": 0}, {"small_c": 0}]


_WEIGHT_BYTES = 4 << 20
_NUMA_NODE_COUNT = 2


def _chunk_peak_worker(rank: int, port: str, result_dir: str, weight_counts: tuple[int, ...], shared_state) -> None:
    from unittest.mock import patch

    from magi_compiler.passes.weight_offload import weight_lifecycle

    remaining_bytes, allocated_bytes, peak_extra_bytes, lock = shared_state
    _init_process_group(rank=rank, world_size=len(weight_counts), port=port, timeout_seconds=30)
    torch.manual_seed(0)
    model = nn.ParameterList([nn.Parameter(torch.randn(1024, 1024)) for _ in range(weight_counts[rank])])
    parameters = [([name], param) for name, param in model.named_parameters()]
    initial_bytes = sum(weight_counts) * _WEIGHT_BYTES
    allocation_sizes = []
    create_region = region_module._create_shared_memory_file
    previous_threads = torch.get_num_threads()

    def create_and_count(**kwargs) -> int:
        file_descriptor = create_region(**kwargs)
        with lock:
            allocated_bytes.value += kwargs["nbytes"]
            peak_extra_bytes.value = max(peak_extra_bytes.value, sum(remaining_bytes) + allocated_bytes.value - initial_bytes)
        allocation_sizes.append(kwargs["nbytes"])
        return file_descriptor

    def release_original(*, names: list[str], param: nn.Parameter, host_buffer: torch.Tensor) -> int:
        torch.testing.assert_close(host_buffer, param.detach(), rtol=0, atol=0)
        with lock:
            remaining_bytes[rank] -= param.numel() * param.element_size()
        param.data = torch.empty(0)
        return 0

    numa_node = rank * _NUMA_NODE_COUNT // len(weight_counts)
    try:
        with (
            patch.object(region_module, "SHARED_MEMORY_CHUNK_BYTES", _WEIGHT_BYTES),
            patch.object(region_module, "_gpu_numa_node", return_value=numa_node),
            patch.object(region_module, "_create_shared_memory_file", side_effect=create_and_count),
            patch.object(
                region_module,
                "_map_and_pin_shared_memory_file",
                side_effect=lambda path, nbytes: torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8),
            ),
            patch.object(weight_lifecycle, "_install_weight_standin", side_effect=release_original),
        ):
            parking_plan = region_module.plan_shared_host_parking(
                tensor_by_weight_name={names[0]: param.detach() for names, param in parameters},
                region_label="peak_test",
                sharing_scope=HostWeightSharing.PER_NUMA_FIRST,
            )
            assert allocation_sizes == [], "planning must not allocate shared pages"
            _, shared_bytes = weight_lifecycle._park_parameters(cpu_parameters=parameters, parking_plan=parking_plan)
        assert shared_bytes == weight_counts[rank] * _WEIGHT_BYTES
        assert torch.get_num_threads() == previous_threads
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(allocation_sizes, result_file)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("weight_counts", [(6, 6, 6, 6), (6, 6, 3, 3)])
def test_node_copies_park_concurrently_within_one_chunk_each(tmp_path, weight_counts: tuple[int, ...]) -> None:
    """Each node's copy allocates its next chunk only after its readers released the last one's originals."""
    context = mp.get_context("spawn")
    shared_state = (
        context.RawArray("q", [count * _WEIGHT_BYTES for count in weight_counts]),
        context.Value("q", 0, lock=False),
        context.Value("q", 0, lock=False),
        context.Lock(),
    )
    mp.spawn(_chunk_peak_worker, args=(_free_port(), str(tmp_path), weight_counts, shared_state), nprocs=4, join=True)

    remaining_bytes, _, peak_extra_bytes, _ = shared_state
    assert list(remaining_bytes) == [0] * 4
    assert peak_extra_bytes.value <= _NUMA_NODE_COUNT * _WEIGHT_BYTES
    allocation_sizes = [size for rank in range(4) for size in json.loads((tmp_path / f"{rank}.json").read_text())]
    assert allocation_sizes == [_WEIGHT_BYTES] * (weight_counts[0] + weight_counts[2])


def _replica_parking_worker(rank: int, port: str, result_dir: str) -> None:
    from unittest.mock import patch

    from magi_compiler.passes.weight_offload import weight_lifecycle

    _init_process_group(rank=rank, world_size=4, port=port, timeout_seconds=30)
    torch.manual_seed(0)
    dense = nn.Parameter(torch.randn(1024, 1024))
    torch.manual_seed(1 + rank % 2)
    expert = nn.Parameter(torch.randn(1024, 1024))
    parameters = [(["dense"], dense), (["expert"], expert)]
    allocation_sizes = []
    create_region = region_module._create_shared_memory_file

    def create_and_count(**kwargs) -> int:
        allocation_sizes.append(kwargs["nbytes"])
        return create_region(**kwargs)

    def check_handoff(*, names: list[str], param: nn.Parameter, host_buffer: torch.Tensor) -> int:
        torch.testing.assert_close(host_buffer, param.detach(), rtol=0, atol=0)
        return 0

    try:
        with (
            patch.object(region_module, "_gpu_numa_node", return_value=None),
            patch.object(region_module, "_create_shared_memory_file", side_effect=create_and_count),
            patch.object(
                region_module,
                "_map_and_pin_shared_memory_file",
                side_effect=lambda path, nbytes: torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8),
            ),
            patch.object(weight_lifecycle, "_install_weight_standin", side_effect=check_handoff),
        ):
            parking_plan = region_module.plan_shared_host_parking(
                tensor_by_weight_name={names[0]: param.detach() for names, param in parameters},
                region_label="replica_test",
                sharing_scope=HostWeightSharing.PER_HOST_FIRST,
            )
            _, shared_bytes = weight_lifecycle._park_parameters(cpu_parameters=parameters, parking_plan=parking_plan)
        result = {
            "group_size_by_weight_name": parking_plan.group_size_by_weight_name,
            "shared_bytes": shared_bytes,
            "allocation_sizes": allocation_sizes,
        }
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(result, result_file)
    finally:
        dist.destroy_process_group()


def test_the_replicas_of_a_shard_park_one_copy_of_it(tmp_path) -> None:
    """Ranks 0 and 2 hold one expert shard, 1 and 3 another, all four the dense weight: three regions, not five."""
    mp.spawn(_replica_parking_worker, args=(_free_port(), str(tmp_path)), nprocs=4, join=True)

    results = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(4)]
    assert [result["group_size_by_weight_name"] for result in results] == [{"dense": 4, "expert": 2}] * 4
    assert [result["shared_bytes"] for result in results] == [2 * _WEIGHT_BYTES] * 4
    # Rank 0 writes the dense weight and its shard, rank 1 the other shard.
    assert [result["allocation_sizes"] for result in results] == [[_WEIGHT_BYTES, _WEIGHT_BYTES], [_WEIGHT_BYTES], [], []]


def _asymmetric_parking_worker(rank: int, port: str, result_dir: str, scenario: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate

    from magi_compiler.passes.weight_offload import get_global_host_weight_store, install_host_first_hooks

    _init_process_group(rank=rank, world_size=2, port=port, timeout_seconds=30)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    torch.manual_seed(0)
    model = nn.Linear(8, 8, bias=False)
    try:
        if scenario == "dtensor":
            mesh = init_device_mesh("cuda", (2,))
            if rank == 1:
                model.weight = nn.Parameter(DTensor.from_local(model.weight.cuda(), mesh, [Replicate()], run_check=False))
        elif rank == 1:
            if scenario == "already_cuda":
                model.cuda()
            else:
                model = nn.Identity()
        install_host_first_hooks(model, min_weight_bytes=0, host_weight_sharing=HostWeightSharing.PER_HOST_FIRST)
        model.cuda()
        store = get_global_host_weight_store()
        parked_weights = [store.slot_for_tensor(param) is not None for param in model.parameters()]
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(parked_weights, result_file)
    finally:
        get_global_host_weight_store().reset()
        dist.destroy_process_group()


@requires_cuda
@pytest.mark.parametrize("scenario", ["empty", "already_cuda", "dtensor"])
def test_ineligible_rank_still_joins_parking(tmp_path, scenario: str) -> None:
    """Ranks without eligible CPU parameters must join negotiation without parking DTensors or CUDA weights."""
    mp.spawn(_asymmetric_parking_worker, args=(_free_port(), str(tmp_path), scenario), nprocs=2, join=True)
    assert json.loads((tmp_path / "0.json").read_text()) == [True]
    assert not any(json.loads((tmp_path / "1.json").read_text()))


def _compiled_inference_worker(rank: int, port: str, result_dir: str, sharing_scope: str) -> None:
    from magi_compiler import magi_compile
    from magi_compiler.config import CompileConfig, CompileMode, CudaGraphMode
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    _init_process_group(rank=rank, world_size=2, port=port, backend="cpu:gloo,cuda:nccl", timeout_seconds=180)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    # Compare CPU reference and CUDA compilation without TF32 rounding differences.
    torch.set_float32_matmul_precision("highest")
    store = get_global_host_weight_store()
    outputs = []
    try:
        with torch.no_grad():
            for mode in (HostWeightSharing.OFF, sharing_scope):
                torch.manual_seed(0)
                model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.GELU(), nn.Linear(64, 64, bias=False))
                inputs = torch.randn(8, 64)
                expected_output = model(inputs).cuda()

                def configure(config: CompileConfig) -> CompileConfig:
                    config.compile_mode = CompileMode.MAGI_COMPILE
                    config.cudagraph_mode = CudaGraphMode.NONE
                    config.disable_graph_split = True
                    config.fsdp_config.cost_mode = "analytical"
                    config.offload_config.graph_weight_offload = True
                    config.offload_config.offload_min_shard_mib = 0
                    config.offload_config.offload_h2d_bandwidth_gbps = 20.0
                    config.offload_config.offload_host_weight_sharing = mode
                    return config

                compiled = magi_compile(model, config_patch=configure, dynamic_arg_dims={"input": 0})
                model.cuda()
                device_inputs = inputs.cuda()
                for _ in range(2):
                    actual_output = compiled(device_inputs)
                    torch.testing.assert_close(actual_output, expected_output, rtol=1e-4, atol=1e-5)
                assert store.offloaded_bytes() > 0
                outputs.append(actual_output.cpu())
                del actual_output, compiled, model
                torch._dynamo.reset()
                store.reset()
        for output in outputs[1:]:
            torch.testing.assert_close(output, outputs[0], rtol=0, atol=0)
        with open(os.path.join(result_dir, f"{rank}.txt"), "w") as result_file:
            result_file.write("shared and private inference match")
    finally:
        store.reset()
        dist.destroy_process_group()


@requires_cuda
@pytest.mark.parametrize("sharing_scope", [HostWeightSharing.PER_NUMA_FIRST, HostWeightSharing.PER_HOST_FIRST])
def test_public_compile_config_shared_inference_matches_private(tmp_path, sharing_scope: str) -> None:
    """Both sharing modes must preserve compiled H2D execution and match the private-copy output on every rank."""
    mp.spawn(_compiled_inference_worker, args=(_free_port(), str(tmp_path), sharing_scope), nprocs=2, join=True)
    for rank in range(2):
        assert (tmp_path / f"{rank}.txt").read_text() == "shared and private inference match"


def _classify_deferred_sharing_worker(rank: int, port: str, result_dir: str) -> None:
    from magi_compiler.passes.weight_offload import (
        classify_deferred_host_weight_sharing,
        get_global_host_weight_store,
        install_host_first_hooks,
    )

    _init_process_group(rank=rank, world_size=2, port=port, timeout_seconds=30)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    store = get_global_host_weight_store()
    try:
        model = _ReplicatedModelWithExpert(rank)
        install_host_first_hooks(
            model, min_weight_bytes=0, host_weight_sharing=HostWeightSharing.PER_HOST_FIRST, defer_host_materialization=True
        )
        model.cuda()
        classify_deferred_host_weight_sharing(
            example_inputs=list(model.parameters()),
            host_weight_sharing=HostWeightSharing.PER_HOST_FIRST,
            region_label="classify",
        )
        group_size_by_name = {
            name: store.host_sharing_group_size(store.slot_for_tensor(param)) for name, param in model.named_parameters()
        }
        with open(os.path.join(result_dir, f"{rank}.json"), "w") as result_file:
            json.dump(group_size_by_name, result_file)
    finally:
        store.reset()
        dist.destroy_process_group()


@requires_cuda
def test_classify_deferred_host_weight_sharing_distinguishes_shared_and_private(tmp_path) -> None:
    """Before placement runs, deferred classification must tag identical weights with group size and EP shards with 1."""
    mp.spawn(_classify_deferred_sharing_worker, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == {"dense.weight": 2, "expert.weight": 1}
