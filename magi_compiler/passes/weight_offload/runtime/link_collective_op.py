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

"""NCCL collectives queued on a link stream, so the transfers on one physical link run one at a time.

Each ``magi::link_*`` op takes the schema of the ``_c10d_functional`` collective it
replaces at codegen (see ``RouteCollectivesToLinkStream``), with one overload per link:

* ``.pcie``   -- queued on the H2D load stream: without NVLink, loads, gathers and all-to-alls share PCIe;
* ``.nvlink`` -- queued on one stream all collectives share: they share NVLink, loads do not.

Standard c10d collectives allocate outputs on the compute stream (paced via
``retired_staging``) and launch directly on the high-priority link stream with
``asyncOp=False`` so NCCL does not contend behind full-SM compute kernels on its
default-priority internal stream. When a model registers a custom CUDA kernel for
``_c10d_functional::all_to_all_single``, ``magi::link_all_to_all_single`` dispatches
through that functional op on the link stream instead.

Each collective starts only after transfers queued before it on the link stream and
publishes an ``EventWork`` so the graph's ``wait_tensor`` stays unchanged.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import torch
import torch._C._distributed_c10d as _c10d
import torch.distributed.distributed_c10d as _dist_c10d

from magi_compiler.cuda.event_work import EventWork

from ...snode_utils import ALL_GATHER_OP, ALL_TO_ALL_OP, COALESCED_ALL_GATHER_OP
from ...transfer_overlap import LinkSharing
from .h2d_op import get_h2d_stream
from .retired_staging import track_retired_staging, wait_for_retired_staging

_LINK_COLLECTIVE_LIBRARY = torch.library.Library("magi", "FRAGMENT")

_FUNCTIONAL_ALL_TO_ALL = torch.ops._c10d_functional.all_to_all_single.default
_FUNCTIONAL_WAIT = torch.ops._c10d_functional.wait_tensor.default


@lru_cache(maxsize=1)
def get_nvlink_stream() -> torch.cuda.Stream:
    """The stream every collective queues on when the collectives share NVLink."""
    return torch.cuda.Stream(priority=-1)


_LINK_STREAM_GETTER_BY_LINK: dict[LinkSharing, Callable[[], torch.cuda.Stream]] = {
    LinkSharing.PCIE: get_h2d_stream,
    LinkSharing.NVLINK: get_nvlink_stream,
}

_LINK_OP_NAME_BY_COLLECTIVE = {
    ALL_GATHER_OP: "link_all_gather",
    COALESCED_ALL_GATHER_OP: "link_all_gather_coalesced",
    ALL_TO_ALL_OP: "link_all_to_all_single",
}


def link_kernel_name(collective_op: torch._ops.OpOverload, link_sharing: LinkSharing) -> str:
    """The Python kernel name of the link op that queues ``collective_op`` on ``link_sharing``'s link stream."""
    assert link_sharing.collectives_take_turns, "collectives keep NCCL's own streams when link sharing is off"
    return f"torch.ops.magi.{_LINK_OP_NAME_BY_COLLECTIVE[collective_op]}.{link_sharing.value}"


def link_op(collective_op: torch._ops.OpOverload, link_sharing: LinkSharing) -> torch._ops.OpOverload:
    """The link op that queues ``collective_op`` on ``link_sharing``'s link stream."""
    assert link_sharing.collectives_take_turns, "collectives keep NCCL's own streams when link sharing is off"
    return getattr(getattr(torch.ops.magi, _LINK_OP_NAME_BY_COLLECTIVE[collective_op]), link_sharing.value)


def _queue_behind_compute(link_stream: torch.cuda.Stream) -> None:
    # Inputs come from the compute stream, and an output allocated there may reuse a block it just freed.
    link_stream.wait_stream(torch.cuda.current_stream())


def _publish_link_completion(
    outputs: list[torch.Tensor], link_stream: torch.cuda.Stream, wait_for_collective: Callable[[], object] | None = None
) -> None:
    """Hold the link stream behind the collective, and hand the graph's ``wait_tensor`` an event after it."""
    compute_stream = torch.cuda.current_stream(link_stream.device)
    with torch.cuda.stream(link_stream):
        if wait_for_collective is not None:
            # The link stream, not compute, waits for NCCL here.
            wait_for_collective()
        collective_done_event = torch.cuda.Event()
        collective_done_event.record(link_stream)
    track_retired_staging(
        outputs, compute_stream=compute_stream, transfer_stream=link_stream, done_event=collective_done_event
    )
    for tensor in outputs:
        _c10d._register_work(tensor, EventWork(collective_done_event))


def _link_all_gather(link_stream: torch.cuda.Stream, shard: torch.Tensor, group_size: int, group_name: str) -> torch.Tensor:
    wait_for_retired_staging()
    # Allocated on the compute stream, like the load outputs; record_stream keeps it until the link is past it.
    shard = shard.contiguous()
    gathered = torch.empty(_gathered_shape(shard, group_size), dtype=shard.dtype, device=shard.device)
    _queue_behind_compute(link_stream)
    process_group = _dist_c10d._resolve_process_group(group_name)
    options = _c10d.AllgatherOptions()
    options.asyncOp = False
    with torch.cuda.stream(link_stream):
        # asyncOp=False runs NCCL directly on link_stream (priority=-1) instead of ProcessGroupNCCL's
        # default priority=0 internal stream, preventing SM starvation behind full-SM compute kernels.
        work = process_group._allgather_base(gathered, shard, options)
    shard.record_stream(link_stream)
    gathered.record_stream(link_stream)
    _publish_link_completion([gathered], link_stream, work.wait if work is not None else None)
    return gathered


def _link_all_gather_coalesced(
    link_stream: torch.cuda.Stream, shards: list[torch.Tensor], group_size: int, group_name: str
) -> list[torch.Tensor]:
    if not shards:
        return []
    wait_for_retired_staging()
    shards = [shard.contiguous() for shard in shards]
    gathered = [torch.empty(_gathered_shape(shard, group_size), dtype=shard.dtype, device=shard.device) for shard in shards]
    _queue_behind_compute(link_stream)
    process_group = _dist_c10d._resolve_process_group(group_name)
    options = _c10d.AllgatherOptions()
    options.asyncOp = False
    with torch.cuda.stream(link_stream):
        with _dist_c10d._coalescing_manager(process_group, device=shards[0].device, async_ops=False):
            for output_tensor, shard in zip(gathered, shards):
                process_group._allgather_base(output_tensor, shard, options)
    for tensor in (*shards, *gathered):
        tensor.record_stream(link_stream)
    _publish_link_completion(gathered, link_stream)
    return gathered


def _has_custom_all_to_all_cuda_kernel() -> bool:
    return torch._C._dispatch_has_kernel_for_dispatch_key("_c10d_functional::all_to_all_single", "CUDA")


def _link_all_to_all_single(
    link_stream: torch.cuda.Stream,
    send_tensor: torch.Tensor,
    output_split_sizes: list[int],
    input_split_sizes: list[int],
    group_name: str,
) -> torch.Tensor:
    send_tensor = send_tensor.contiguous()
    if _has_custom_all_to_all_cuda_kernel():
        compute_stream = torch.cuda.current_stream()
        _queue_behind_compute(link_stream)
        with torch.cuda.stream(link_stream):
            # Model registered a custom CUDA kernel for the functional op: run it on the link stream.
            received = _FUNCTIONAL_ALL_TO_ALL(send_tensor, output_split_sizes, input_split_sizes, group_name)
        send_tensor.record_stream(link_stream)
        received.record_stream(compute_stream)
        _publish_link_completion([received], link_stream, lambda: _FUNCTIONAL_WAIT(received))
        return received

    # Standard c10d path: allocate on compute_stream (like _link_all_gather and H2D loads) to avoid
    # creating a separate, unshareable per-stream caching-allocator segment pool on link_stream.
    wait_for_retired_staging()
    output_shape = _all_to_all_output_shape(send_tensor, output_split_sizes)
    received = torch.empty(output_shape, dtype=send_tensor.dtype, device=send_tensor.device)
    _queue_behind_compute(link_stream)
    process_group = _dist_c10d._resolve_process_group(group_name)
    options = _c10d.AllToAllOptions()
    options.asyncOp = False
    with torch.cuda.stream(link_stream):
        work = process_group.alltoall_base(received, send_tensor, output_split_sizes, input_split_sizes, options)
    send_tensor.record_stream(link_stream)
    received.record_stream(link_stream)
    _publish_link_completion([received], link_stream, work.wait if work is not None else None)
    return received


def _gathered_shape(shard: torch.Tensor, group_size: int) -> list[int]:
    return [shard.shape[0] * group_size, *shard.shape[1:]]


def _all_to_all_output_shape(send_tensor: torch.Tensor, output_split_sizes: list[int]) -> list[int]:
    return [sum(output_split_sizes), *send_tensor.shape[1:]]


def _link_all_gather_meta(shard: torch.Tensor, group_size: int, group_name: str) -> torch.Tensor:
    return shard.new_empty(_gathered_shape(shard, group_size))


def _link_all_gather_coalesced_meta(shards: list[torch.Tensor], group_size: int, group_name: str) -> list[torch.Tensor]:
    return [shard.new_empty(_gathered_shape(shard, group_size)) for shard in shards]


def _link_all_to_all_single_meta(
    send_tensor: torch.Tensor, output_split_sizes: list[int], input_split_sizes: list[int], group_name: str
) -> torch.Tensor:
    return send_tensor.new_empty(_all_to_all_output_shape(send_tensor, output_split_sizes))


_LINK_OP_DEFINITIONS = {
    # op name: (schema after the name, CUDA kernel taking the link stream first, Meta kernel)
    "link_all_gather": ("(Tensor input, int group_size, str group_name) -> Tensor", _link_all_gather, _link_all_gather_meta),
    "link_all_gather_coalesced": (
        "(Tensor[] inputs, int group_size, str group_name) -> Tensor[]",
        _link_all_gather_coalesced,
        _link_all_gather_coalesced_meta,
    ),
    "link_all_to_all_single": (
        "(Tensor input, SymInt[] output_split_sizes, SymInt[] input_split_sizes, str group_name) -> Tensor",
        _link_all_to_all_single,
        _link_all_to_all_single_meta,
    ),
}


def _on_link_stream(cuda_kernel: Callable, get_link_stream: Callable[[], torch.cuda.Stream]) -> Callable:
    def kernel(*args, **kwargs):
        return cuda_kernel(get_link_stream(), *args, **kwargs)

    return kernel


def _register_link_collective_ops() -> None:
    for op_name, (schema, cuda_kernel, meta_kernel) in _LINK_OP_DEFINITIONS.items():
        for link_sharing, get_link_stream in _LINK_STREAM_GETTER_BY_LINK.items():
            overload_name = f"{op_name}.{link_sharing.value}"
            _LINK_COLLECTIVE_LIBRARY.define(overload_name + schema)
            _LINK_COLLECTIVE_LIBRARY.impl(overload_name, _on_link_stream(cuda_kernel, get_link_stream), "CUDA")
            _LINK_COLLECTIVE_LIBRARY.impl(overload_name, meta_kernel, "Meta")


_register_link_collective_ops()
