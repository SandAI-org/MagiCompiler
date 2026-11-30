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

"""``magi::h2d_load``: pull an offloaded weight shard back onto the device.

Modelled on ``magi::ce_all_gather``: the copy runs on a stream of its own and
publishes a CUDA event as a c10d ``Work``, so the ordinary
``_c10d_functional::wait_tensor`` is what synchronizes it.  That choice is what
makes the load schedulable -- Inductor lowers the op to a ``FallbackKernel`` and
the wait to a ``_WaitKernel``, which are two snodes the reorder passes can move
independently, rather than one opaque blocking copy.

``shard`` is the parameter's local stand-in -- a CUDA tensor whose storage was
never filled, after host-first adopt.  It is here to carry shape/dtype/device
and to give the graph a real data edge from the weight placeholder.  The bytes
come from ``slot``.
"""

from __future__ import annotations

import weakref
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch._C._distributed_c10d as _c10d

from magi_compiler.cuda.event_work import EventWork

from .host_weights import get_global_host_weight_store
from .slot_remap import resolve_runtime_host_slot

_H2D_OP_LIBRARY = torch.library.Library("magi", "FRAGMENT")
_H2D_LOAD_SCHEMA = "h2d_load(Tensor shard, int slot) -> Tensor"


@lru_cache(maxsize=1)
def get_h2d_stream() -> torch.cuda.Stream:
    """The one stream every offloaded weight load is submitted on.

    A single stream serializes the loads, which is what the reorder pass assumes
    when it hands each load a disjoint run of compute to hide behind: the DMA
    engines would not go faster for being asked twice at once anyway.
    Without NVLink, NCCL collectives that share the PCIe link queue here too (``link_collective_op``).
    """
    return torch.cuda.Stream()


@dataclass(frozen=True)
class _RetiredLoadEntry:
    compute_release_event: torch.cuda.Event
    load_done_event: torch.cuda.Event

    def is_completed(self) -> bool:
        return self.compute_release_event.query() and self.load_done_event.query()

    def synchronize(self) -> None:
        self.compute_release_event.synchronize()
        self.load_done_event.synchronize()


class _RetiredLoads:
    """Host-freed H2D loads whose device work may not have finished, oldest first."""

    def __init__(self) -> None:
        self._entries: deque[_RetiredLoadEntry] = deque()

    def __len__(self) -> int:
        return len(self._entries)

    def wait_before_alloc(self) -> None:
        while self._entries and self._entries[0].is_completed():
            self._entries.popleft()
        # Keep the newest retired load unsynchronized so the host can enqueue the next consumer before blocking.
        while len(self._entries) > 1:
            self._entries.popleft().synchronize()

    def record_retired_load(self, *, compute_stream: torch.cuda.Stream, load_done_event: torch.cuda.Event) -> None:
        compute_release_event = compute_stream.record_event()
        self._entries.append(_RetiredLoadEntry(compute_release_event=compute_release_event, load_done_event=load_done_event))


_RETIRED_LOADS = _RetiredLoads()


def _h2d_load(shard: torch.Tensor, slot: int) -> torch.Tensor:
    # Resident slots copy from the device; other slots copy from pinned host storage.
    slot = resolve_runtime_host_slot(slot)
    store = get_global_host_weight_store()
    copy_source = store.validated_copy_source(shard=shard, slot=slot)
    if store.is_resident(slot):
        # D2D runs on the compute stream without a Work; wait_tensor is then a no-op.
        # Keep a separate output: Inductor may reuse a fallback output's storage,
        # so aliasing the parameter would let a later kernel overwrite its weights.
        loaded_weight = torch.empty(copy_source.shape, dtype=copy_source.dtype, device=shard.device)
        loaded_weight.copy_(copy_source)
        return loaded_weight

    # Wait for the oldest host-freed loads before allocating so the caching allocator can reuse their blocks.
    _RETIRED_LOADS.wait_before_alloc()
    compute_stream = torch.cuda.current_stream(shard.device)
    # Allocate on the consuming compute stream;
    # record_stream below prevents reuse while the H2D stream is still writing.
    loaded_weight = torch.empty(copy_source.shape, dtype=copy_source.dtype, device=shard.device)

    copy_stream = get_h2d_stream()
    # loaded_weight may reuse a block the compute stream freed before its kernel finishes;
    # the H2D stream must wait for the compute stream before writing it.
    copy_stream.wait_stream(compute_stream)
    with torch.cuda.stream(copy_stream):
        loaded_weight.copy_(copy_source, non_blocking=True)
        load_done_event = torch.cuda.Event()
        load_done_event.record(copy_stream)
    loaded_weight.record_stream(copy_stream)
    if loaded_weight.nbytes > 0:
        # Tracking storage retirement leaves live hoisted loads unthrottled until their last view is dropped.
        finalizer = weakref.finalize(
            loaded_weight.untyped_storage(),
            _RETIRED_LOADS.record_retired_load,
            compute_stream=compute_stream,
            load_done_event=load_done_event,
        )
        finalizer.atexit = False
    # The registry takes ownership of the Work.
    _c10d._register_work(loaded_weight, EventWork(load_done_event))
    return loaded_weight


def _h2d_load_meta(shard: torch.Tensor, slot: int) -> torch.Tensor:
    return torch.empty_like(shard)


def _h2d_load_bwd(ctx, grad: torch.Tensor):
    # AOTAutograd traces the joint graph at compile time, so this fires before the first step runs.
    raise RuntimeError(
        "magi::h2d_load has no backward: offload_config.graph_weight_offload is inference-only, "
        "and an offloaded weight would silently get no gradient. Run the compiled module under "
        "torch.no_grad() or torch.inference_mode(), set requires_grad=False on its weights, "
        "or disable offload_config.graph_weight_offload for training."
    )


def _register_h2d_load_op() -> None:
    _H2D_OP_LIBRARY.define(_H2D_LOAD_SCHEMA)
    _H2D_OP_LIBRARY.impl("h2d_load", _h2d_load, "CUDA")
    _H2D_OP_LIBRARY.impl("h2d_load", _h2d_load_meta, "Meta")
    torch.library.register_autograd("magi::h2d_load", _h2d_load_bwd, lib=_H2D_OP_LIBRARY)


_register_h2d_load_op()

# Importing this module is what makes the op exist, so this is always bound.
H2D_LOAD = torch.ops.magi.h2d_load.default
