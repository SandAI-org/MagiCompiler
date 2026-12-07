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

"""Rank-shared pinned CPU weights backed by anonymous memfd regions.

Parking is a WORLD collective: every rank enters for the same models in the same order,
including ranks without eligible weights. One gather finds, on each host, the ranks that hold each
weight identically (its holders): all of them for a replicated weight, a shard's replicas for the
shard (an expert parallel rank's experts under expert data parallelism). The sharing scope places
the copies of a weight among its holders, by their GPUs' NUMA nodes, and each copy's weights pack
into chunks. Round k parks, on every host, chunks no rank takes part in twice: writers allocate and
fill, one exchange publishes them, readers map and byte-compare, and a second exchange confirms
every handoff before writers close their memfd. An allocation-time ENOSPC keeps that chunk's
weights private."""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import socket
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.distributed as dist

from magi_compiler.config import HostWeightSharing
from magi_compiler.utils import magi_logger
from magi_compiler.utils.dist_utils import get_cpu_gloo_group
from magi_compiler.utils.hash import as_flat_bytes, compute_tensor_fingerprint
from magi_compiler.utils.numa import NumaPagePolicy, cuda_device_numa_node, numa_page_policy

from .host_memory_pool import ALIGN_BYTES, _register_host_memory, _unregister_host_memory

# Arbitrary; a round grows a host's transient pageable-plus-shared peak by its chunks there, at most one per two ranks.
SHARED_MEMORY_CHUNK_BYTES = 256 << 20


@dataclass(frozen=True)
class _WeightDescriptor:
    """What two ranks compare to decide that they hold the same weight."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    fingerprint: bytes


@dataclass(frozen=True)
class _RankPlanInput:
    hostname: str
    # The NUMA node of the rank's GPU; None where the platform does not say.
    numa_node: int | None
    descriptor_by_weight_name: dict[str, _WeightDescriptor]


@dataclass(frozen=True)
class _WeightSlice:
    byte_offset: int
    descriptor: _WeightDescriptor


@dataclass(frozen=True)
class _NumaPolicy:
    page_policy: NumaPagePolicy
    numa_nodes: tuple[int, ...]


@dataclass(frozen=True)
class _Chunk:
    slice_by_weight_name: Mapping[str, _WeightSlice]
    nbytes: int
    # The ranks that share the chunk's copy: the first writes it, the others read it.
    ranks: tuple[int, ...] = ()
    # Where the writer puts the copy's pages; None: the default policy.
    numa_policy: _NumaPolicy | None = None


_EMPTY_CHUNK = _Chunk(slice_by_weight_name={}, nbytes=0)


class SharedHostChunk:
    """One parking round; leaving the context closes the writer's memfd, so enter it around ``finish``."""

    def __init__(self, *, plan: SharedHostParkingPlan, chunk: _Chunk) -> None:
        self.writer_rank = chunk.ranks[0] if chunk.ranks else None
        self.is_writer = dist.get_rank() == self.writer_rank
        self.is_shared = chunk.nbytes > 0
        self.group_size = len(chunk.ranks) if self.is_shared else 1
        self.weight_names = tuple(chunk.slice_by_weight_name)
        self._plan = plan
        self._chunk = chunk
        self._writer_fd: int | None = None
        self._writer_error: Exception | None = None
        self._region_path: str | None = None
        self._mapped_region: torch.Tensor | None = None

    def __enter__(self) -> SharedHostChunk:
        if not (self.is_writer and self.is_shared):
            return self
        try:
            self._writer_fd = _create_shared_memory_file(
                region_label=self._plan.region_label, nbytes=self._chunk.nbytes, numa_policy=self._chunk.numa_policy
            )
            # Readers open the memfd through procfs, so the ranks of a host must share a PID namespace.
            self._region_path = f"/proc/{os.getpid()}/fd/{self._writer_fd}"
            self._mapped_region = _map_and_pin_shared_memory_file(path=self._region_path, nbytes=self._chunk.nbytes)
        except Exception as error:
            if isinstance(error, OSError) and error.errno == errno.ENOSPC:
                magi_logger.warning(
                    "host offload: a %s shared chunk hit ENOSPC; its weights stay private", self._plan.region_label
                )
                self.is_shared = False
            else:
                self._writer_error = error
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._writer_fd is not None:
            os.close(self._writer_fd)
            self._writer_fd = None

    @property
    def shared_bytes(self) -> int:
        if not self.is_shared:
            return 0
        return sum(weight_slice.descriptor.nbytes for weight_slice in self._chunk.slice_by_weight_name.values())

    def host_buffer(self, weight_name: str) -> torch.Tensor:
        """The pinned view of ``weight_name`` in the region; readers have one only after ``map_writer_region``."""
        assert self._mapped_region is not None, f"host offload: the shared region of {weight_name!r} is not mapped"
        weight_slice = self._chunk.slice_by_weight_name[weight_name]
        descriptor = weight_slice.descriptor
        weight_bytes = self._mapped_region[weight_slice.byte_offset : weight_slice.byte_offset + descriptor.nbytes]
        return weight_bytes.view(descriptor.dtype).view(descriptor.shape)

    def holds_identical_copy(self, weight_name: str, tensor: torch.Tensor) -> bool:
        return torch.equal(as_flat_bytes(self.host_buffer(weight_name)), as_flat_bytes(tensor))

    def publish(self, *, writer_error: Exception | None) -> None:
        """Every rank: agree on the writers' allocation and fill; readers learn their writer's path and fallback."""
        local_error = self._writer_error if self._writer_error is not None else writer_error
        statuses = _all_gather(
            (self.is_shared, self._region_path, _error_message(local_error)), gloo_group=self._plan.gloo_group
        )
        _raise_for_errors(errors=[status[2] for status in statuses], phase="writer", local_error=local_error)
        if self.writer_rank is not None:
            self.is_shared, self._region_path, _ = statuses[self.writer_rank]

    def map_writer_region(self) -> None:
        if not self.is_writer and self.is_shared:
            self._mapped_region = _map_and_pin_shared_memory_file(path=self._region_path, nbytes=self._chunk.nbytes)

    def finish(self, *, reader_error: Exception | None) -> None:
        """Every rank: the writer's memfd must stay open until this exchange confirms every reader mapped it."""
        _exchange_errors(local_error=reader_error, phase="reader handoff", gloo_group=self._plan.gloo_group)


@dataclass(frozen=True)
class SharedHostParkingPlan:
    rank: int
    # This rank's chunk of each round, _EMPTY_CHUNK in a round it takes no part in.
    chunk_by_round: tuple[_Chunk, ...]
    round_count: int
    region_label: str
    parking_threads: int
    gloo_group: dist.ProcessGroup

    @property
    def group_size_by_weight_name(self) -> dict[str, int]:
        """How many ranks share each weight this rank parks in a shared chunk."""
        return {name: len(chunk.ranks) for chunk in self.chunk_by_round for name in chunk.slice_by_weight_name}

    def open_chunk(self, round_index: int) -> SharedHostChunk:
        """Every rank, every round: one with no chunk in round ``round_index`` takes part with an empty one."""
        chunk = self.chunk_by_round[round_index] if round_index < len(self.chunk_by_round) else _EMPTY_CHUNK
        return SharedHostChunk(plan=self, chunk=chunk)


def plan_shared_host_parking(
    *, tensor_by_weight_name: Mapping[str, torch.Tensor], region_label: str, sharing_scope: HostWeightSharing
) -> SharedHostParkingPlan | None:
    """Collective over WORLD: call for the same models in the same order and with the same sharing_scope.

    Ranks without eligible CPU weights pass an empty mapping. Returns None everywhere when no host can share."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return None
    gloo_group = get_cpu_gloo_group()
    if gloo_group is None:
        magi_logger.warning("host offload: no gloo group, %s keeps a private host copy on every rank", region_label)
        return None

    local_plan_input, collection_error = None, None
    try:
        local_plan_input = _collect_plan_input(tensor_by_weight_name=tensor_by_weight_name)
    except Exception as error:
        collection_error = error
    gathered = _all_gather((local_plan_input, _error_message(collection_error)), gloo_group=gloo_group)
    _raise_for_errors(errors=[error for _, error in gathered], phase="plan input collection", local_error=collection_error)
    plan_input_by_rank = [plan_input for plan_input, _ in gathered]

    rounds_by_host = _plan_host_rounds(plan_input_by_rank, sharing_scope=sharing_scope)
    round_count = max(len(rounds) for rounds in rounds_by_host.values())
    if round_count == 0:
        return None
    rank = dist.get_rank()
    host_ranks = [
        peer for peer, plan_input in enumerate(plan_input_by_rank) if plan_input.hostname == local_plan_input.hostname
    ]
    host_rounds = rounds_by_host[local_plan_input.hostname]
    if rank == host_ranks[0]:
        _log_host_plan(
            region_label=region_label,
            sharing_scope=sharing_scope,
            host_rounds=host_rounds,
            plan_input_by_host_rank={peer: plan_input_by_rank[peer] for peer in host_ranks},
        )
    return SharedHostParkingPlan(
        rank=rank,
        chunk_by_round=tuple(next((chunk for chunk in chunks if rank in chunk.ranks), _EMPTY_CHUNK) for chunks in host_rounds),
        round_count=round_count,
        region_label=region_label,
        # Every rank of a host copies or compares at once; split its CPUs instead of oversubscribing them.
        parking_threads=min(torch.get_num_threads(), max(1, len(os.sched_getaffinity(0)) // len(host_ranks))),
        gloo_group=gloo_group,
    )


def _all_gather(value: object, *, gloo_group: dist.ProcessGroup) -> list:
    gathered = [None] * dist.get_world_size(group=gloo_group)
    dist.all_gather_object(gathered, value, group=gloo_group)
    return gathered


def _error_message(error: Exception | None) -> str | None:
    return None if error is None else f"{type(error).__name__}: {error}"


def _raise_for_errors(*, errors: list[str | None], phase: str, local_error: Exception | None) -> None:
    failures = [f"rank {rank}: {error}" for rank, error in enumerate(errors) if error is not None]
    if failures:
        raise RuntimeError(f"host offload: shared host region {phase} failed: {'; '.join(failures)}") from local_error


def _exchange_errors(*, local_error: Exception | None, phase: str, gloo_group: dist.ProcessGroup) -> None:
    errors = _all_gather(_error_message(local_error), gloo_group=gloo_group)
    _raise_for_errors(errors=errors, phase=phase, local_error=local_error)


def _collect_plan_input(*, tensor_by_weight_name: Mapping[str, torch.Tensor]) -> _RankPlanInput:
    return _RankPlanInput(
        hostname=socket.gethostname(),
        numa_node=_gpu_numa_node(),
        descriptor_by_weight_name={name: _describe_weight(tensor) for name, tensor in tensor_by_weight_name.items()},
    )


def _gpu_numa_node() -> int | None:
    return cuda_device_numa_node(torch.cuda.current_device())


def _describe_weight(tensor: torch.Tensor) -> _WeightDescriptor:
    return _WeightDescriptor(
        shape=tuple(tensor.shape),
        dtype=tensor.dtype,
        nbytes=tensor.numel() * tensor.element_size(),
        fingerprint=compute_tensor_fingerprint(tensor),
    )


def _plan_host_rounds(
    plan_input_by_rank: list[_RankPlanInput], *, sharing_scope: HostWeightSharing
) -> dict[str, tuple[tuple[_Chunk, ...], ...]]:
    """Every host's rounds, so each rank knows how many WORLD rounds parking takes."""
    ranks_by_host: dict[str, list[int]] = {}
    for rank, plan_input in enumerate(plan_input_by_rank):
        ranks_by_host.setdefault(plan_input.hostname, []).append(rank)
    return {
        hostname: _schedule_rounds(
            _plan_host_chunks({rank: plan_input_by_rank[rank] for rank in ranks}, sharing_scope=sharing_scope)
        )
        for hostname, ranks in ranks_by_host.items()
    }


def _plan_host_chunks(
    plan_input_by_host_rank: Mapping[int, _RankPlanInput], *, sharing_scope: HostWeightSharing
) -> tuple[_Chunk, ...]:
    """Chunk the copies of the weights two or more ranks of the host hold identically, one copy's ranks and placement
    after another in the order its lowest rank holds them; larger weights stand alone."""
    holders_by_weight_key: dict[tuple[str, _WeightDescriptor], list[int]] = {}
    for rank, plan_input in plan_input_by_host_rank.items():
        for weight_key in plan_input.descriptor_by_weight_name.items():
            holders_by_weight_key.setdefault(weight_key, []).append(rank)
    numa_node_by_rank = {rank: plan_input.numa_node for rank, plan_input in plan_input_by_host_rank.items()}
    weight_keys_by_copy: dict[tuple[tuple[int, ...], _NumaPolicy | None], list[tuple[str, _WeightDescriptor]]] = {}
    for weight_key, holders in holders_by_weight_key.items():
        for copy in _place_copies(holders, numa_node_by_rank=numa_node_by_rank, sharing_scope=sharing_scope):
            weight_keys_by_copy.setdefault(copy, []).append(weight_key)
    return tuple(
        chunk
        for (ranks, numa_policy), weight_keys in weight_keys_by_copy.items()
        for chunk in _pack_chunks(weight_keys, ranks=ranks, numa_policy=numa_policy)
    )


def _place_copies(
    holders: list[int], *, numa_node_by_rank: Mapping[int, int | None], sharing_scope: HostWeightSharing
) -> list[tuple[tuple[int, ...], _NumaPolicy | None]]:
    """The copies of one weight: each copy's ranks, ascending, and where its pages go."""
    if len(holders) < 2:
        return []
    if sharing_scope is HostWeightSharing.PER_HOST_FIRST:
        return [(tuple(holders), _policy_over([numa_node_by_rank[rank] for rank in holders]))]
    holders_by_node: dict[int | None, list[int]] = {}
    for rank in holders:
        holders_by_node.setdefault(numa_node_by_rank[rank], []).append(rank)
    sharing_nodes = [node for node, node_holders in holders_by_node.items() if len(node_holders) > 1]
    if not sharing_nodes:
        return [(tuple(holders), _policy_over(list(holders_by_node)))]
    lone_holders = [node_holders[0] for node_holders in holders_by_node.values() if len(node_holders) == 1]
    copies = []
    for node in sharing_nodes:
        ranks = holders_by_node[node] + (lone_holders if node == sharing_nodes[0] else [])
        copies.append((tuple(sorted(ranks)), _policy_over([node])))
    return copies


def _policy_over(numa_nodes: list[int | None]) -> _NumaPolicy | None:
    """Preferred on one node, interleaved over several; None (the default policy) if any node is unknown."""
    if None in numa_nodes:
        return None
    distinct_nodes = tuple(sorted(set(numa_nodes)))
    return _NumaPolicy(page_policy="preferred" if len(distinct_nodes) == 1 else "interleave", numa_nodes=distinct_nodes)


def _schedule_rounds(chunks: tuple[_Chunk, ...]) -> tuple[tuple[_Chunk, ...], ...]:
    """Each chunk into the first round none of its ranks takes part in yet, so a rank writes or reads one chunk a
    round while the copies of disjoint ranks (each node's own, a shard's) park at once."""
    rounds: list[list[_Chunk]] = []
    busy_ranks_by_round: list[set[int]] = []
    for chunk in chunks:
        round_index = next(
            (index for index, busy_ranks in enumerate(busy_ranks_by_round) if busy_ranks.isdisjoint(chunk.ranks)), len(rounds)
        )
        if round_index == len(rounds):
            rounds.append([])
            busy_ranks_by_round.append(set())
        rounds[round_index].append(chunk)
        busy_ranks_by_round[round_index].update(chunk.ranks)
    return tuple(tuple(chunks_of_round) for chunks_of_round in rounds)


def _pack_chunks(
    weight_keys: list[tuple[str, _WeightDescriptor]], *, ranks: tuple[int, ...], numa_policy: _NumaPolicy | None
) -> list[_Chunk]:
    """Pack the weights ``ranks`` share into chunks of up to SHARED_MEMORY_CHUNK_BYTES; larger ones stand alone."""
    chunks = []
    slice_by_weight_name: dict[str, _WeightSlice] = {}
    chunk_bytes = 0

    def close_chunk() -> None:
        chunks.append(
            _Chunk(slice_by_weight_name=slice_by_weight_name, nbytes=chunk_bytes, ranks=ranks, numa_policy=numa_policy)
        )

    for name, descriptor in weight_keys:
        # Aligned like the private pool's regions, which also keeps every dtype view legal.
        aligned_bytes = (descriptor.nbytes + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES
        if slice_by_weight_name and chunk_bytes + aligned_bytes > SHARED_MEMORY_CHUNK_BYTES:
            close_chunk()
            slice_by_weight_name, chunk_bytes = {}, 0
        slice_by_weight_name[name] = _WeightSlice(byte_offset=chunk_bytes, descriptor=descriptor)
        chunk_bytes += aligned_bytes
    if slice_by_weight_name:
        close_chunk()
    return chunks


def _log_host_plan(
    *,
    region_label: str,
    sharing_scope: HostWeightSharing,
    host_rounds: tuple[tuple[_Chunk, ...], ...],
    plan_input_by_host_rank: Mapping[int, _RankPlanInput],
) -> None:
    """The host's shared copies by placement, and what its ranks keep private."""
    copy_bytes_by_page_policy = {"preferred": 0, "interleave": 0, "default": 0}
    shared_names_by_rank: dict[int, set[str]] = {rank: set() for rank in plan_input_by_host_rank}
    for chunk in (chunk for chunks in host_rounds for chunk in chunks):
        page_policy = chunk.numa_policy.page_policy if chunk.numa_policy is not None else "default"
        copy_bytes_by_page_policy[page_policy] += chunk.nbytes
        for rank in chunk.ranks:
            shared_names_by_rank[rank].update(chunk.slice_by_weight_name)
    private_bytes = sum(
        descriptor.nbytes
        for rank, plan_input in plan_input_by_host_rank.items()
        for name, descriptor in plan_input.descriptor_by_weight_name.items()
        if name not in shared_names_by_rank[rank]
    )
    magi_logger.info(
        "host offload: %s %s on %s: shared copies %.2f GiB node-local, %.2f GiB interleaved, %.2f GiB unplaced; "
        "%.2f GiB private over %d ranks; %d rounds",
        region_label,
        sharing_scope.value,
        next(iter(plan_input_by_host_rank.values())).hostname,
        copy_bytes_by_page_policy["preferred"] / 2**30,
        copy_bytes_by_page_policy["interleave"] / 2**30,
        copy_bytes_by_page_policy["default"] / 2**30,
        private_bytes / 2**30,
        len(plan_input_by_host_rank),
        len(host_rounds),
    )


# <linux/memfd.h>
_MFD_CLOEXEC = 0x0001


def _memfd_create(name: str) -> int:
    """A close-on-exec memfd. A Python built against a glibc older than 2.27 (conda's 2.17 sysroot, as some vendor
    images ship) has no ``os.memfd_create``; the running glibc's ``memfd_create`` makes the same call."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, os.MFD_CLOEXEC)
    memfd_create = ctypes.CDLL(None, use_errno=True).memfd_create
    memfd_create.argtypes, memfd_create.restype = (ctypes.c_char_p, ctypes.c_uint), ctypes.c_int
    file_descriptor = memfd_create(name.encode(), _MFD_CLOEXEC)
    if file_descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return file_descriptor


def _create_shared_memory_file(*, region_label: str, nbytes: int, numa_policy: _NumaPolicy | None) -> int:
    file_descriptor = _memfd_create(f"magi_offload_{region_label}")
    try:
        page_policy = (
            nullcontext()
            if numa_policy is None
            else numa_page_policy(policy=numa_policy.page_policy, nodes=numa_policy.numa_nodes)
        )
        # Allocate every page now, under the NUMA policy, so a capacity failure is ENOSPC here, not SIGBUS on fill.
        with page_policy:
            os.posix_fallocate(file_descriptor, 0, nbytes)
    except BaseException:
        os.close(file_descriptor)
        raise
    return file_descriptor


def _map_and_pin_shared_memory_file(*, path: str, nbytes: int) -> torch.Tensor:
    """The mapping stays registered while any view of it lives and is unregistered before it is unmapped.

    A rank that adopts no weight of a chunk drops its mapping right away; a registration left behind
    would make a later mapping that reuses those addresses fail to register."""
    with open(path, "r+b") as region_file:
        mapping = mmap.mmap(region_file.fileno(), nbytes, flags=mmap.MAP_SHARED)
    mapped_region = torch.frombuffer(mapping, dtype=torch.uint8)
    pin_error_message = (
        f"host offload: could not pin the shared host region {path}, which magi::h2d_load needs; this requires CUDA "
        "host registration of memfd mappings, else set offload_config.offload_host_weight_sharing='off'."
    )
    try:
        _register_host_memory(mapped_region)
    except RuntimeError as error:
        raise RuntimeError(pin_error_message) from error
    if not mapped_region.is_pinned():
        raise RuntimeError(pin_error_message)
    weakref.finalize(mapping, _unregister_host_memory, mapped_region.data_ptr())
    return mapped_region
