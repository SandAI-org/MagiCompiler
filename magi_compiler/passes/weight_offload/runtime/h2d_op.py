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
    return torch.cuda.Stream(priority=-1)


class _RetiredLoadWave:
    """Loads retired since the previous H2D allocation, tracked by the latest event on each stream."""

    def __init__(self) -> None:
        self._compute_release_events: dict[torch.cuda.Stream, torch.cuda.Event] = {}
        self._load_done_events: dict[torch.cuda.Stream, tuple[int, torch.cuda.Event]] = {}

    def record(
        self,
        *,
        compute_stream: torch.cuda.Stream,
        compute_release_event: torch.cuda.Event,
        copy_stream: torch.cuda.Stream,
        load_order: int,
        load_done_event: torch.cuda.Event,
    ) -> None:
        # Later retirements on the same compute stream strictly dominate earlier ones.
        self._compute_release_events[compute_stream] = compute_release_event
        # Tensors may be freed out of load order; keep the highest load_order per copy stream.
        previous = self._load_done_events.get(copy_stream)
        if previous is None or load_order > previous[0]:
            self._load_done_events[copy_stream] = (load_order, load_done_event)

    def is_completed(self) -> bool:
        return all(event.query() for event in self._compute_release_events.values()) and all(
            event.query() for _, event in self._load_done_events.values()
        )

    def synchronize(self) -> None:
        for event in self._compute_release_events.values():
            event.synchronize()
        for _, event in self._load_done_events.values():
            event.synchronize()


class _RetiredLoads:
    """Host-freed H2D loads grouped into retirement waves between allocations, oldest first."""

    def __init__(self) -> None:
        self._sealed_waves: deque[_RetiredLoadWave] = deque()
        self._pending_wave: _RetiredLoadWave | None = None
        self._next_load_order: int = 0

    def __len__(self) -> int:
        return len(self._sealed_waves) + (1 if self._pending_wave is not None else 0)

    def next_load_order(self) -> int:
        load_order = self._next_load_order
        self._next_load_order += 1
        return load_order

    def wait_before_alloc(self) -> None:
        if self._pending_wave is not None:
            self._sealed_waves.append(self._pending_wave)
            self._pending_wave = None
        while self._sealed_waves and self._sealed_waves[0].is_completed():
            self._sealed_waves.popleft()
        # Keep the newest retirement wave unsynchronized so a multi-tensor consumer op
        # does not drain the GPU queue on the very next H2D allocation.
        while len(self._sealed_waves) > 1:
            self._sealed_waves.popleft().synchronize()

    def record_retired_load(
        self,
        *,
        compute_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        load_order: int,
        load_done_event: torch.cuda.Event,
    ) -> None:
        compute_release_event = compute_stream.record_event()
        if self._pending_wave is None:
            self._pending_wave = _RetiredLoadWave()
        self._pending_wave.record(
            compute_stream=compute_stream,
            compute_release_event=compute_release_event,
            copy_stream=copy_stream,
            load_order=load_order,
            load_done_event=load_done_event,
        )


_RETIRED_LOADS = _RetiredLoads()


def wait_for_retired_staging() -> None:
    """Pace staging allocations against older retired waves so record_stream blocks recycle promptly."""
    _RETIRED_LOADS.wait_before_alloc()


def track_retired_staging(
    tensors: list[torch.Tensor],
    *,
    compute_stream: torch.cuda.Stream,
    transfer_stream: torch.cuda.Stream,
    done_event: torch.cuda.Event,
) -> None:
    """Register finalizers so host-freed cross-stream staging outputs join the next retirement wave."""
    load_order = _RETIRED_LOADS.next_load_order()
    for tensor in tensors:
        if tensor.nbytes > 0:
            finalizer = weakref.finalize(
                tensor.untyped_storage(),
                _RETIRED_LOADS.record_retired_load,
                compute_stream=compute_stream,
                copy_stream=transfer_stream,
                load_order=load_order,
                load_done_event=done_event,
            )
            finalizer.atexit = False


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

    # Wait for the oldest host-freed wave before allocating so the caching allocator can reuse its blocks.
    _RETIRED_LOADS.wait_before_alloc()
    compute_stream = torch.cuda.current_stream(shard.device)
    # Allocate on the consuming compute stream;
    # record_stream below prevents reuse while the H2D stream is still writing.
    loaded_weight = torch.empty(copy_source.shape, dtype=copy_source.dtype, device=shard.device)

    copy_stream = get_h2d_stream()
    # loaded_weight may reuse a block the compute stream freed before its kernel finishes;
    # the H2D stream must wait for the compute stream before writing it.
    copy_stream.wait_stream(compute_stream)
    load_order = _RETIRED_LOADS.next_load_order()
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
            copy_stream=copy_stream,
            load_order=load_order,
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
