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

"""Retired-wave pacing for cross-stream staging buffers (H2D loads and link collectives).

Staging outputs are allocated on the compute stream and populated on a transfer stream with
``record_stream``. When the host runs ahead of the GPU, freed blocks stay locked by pending
cross-stream events until older waves finish; pacing new allocations against older retired
waves lets PyTorch's caching allocator recycle them without draining the newest wave.
"""

from __future__ import annotations

import weakref
from collections import deque
from collections.abc import Sequence

import torch


class _RetiredStagingWave:
    """Staging buffers retired since the previous allocation, tracked by the latest event per stream."""

    def __init__(self) -> None:
        self._compute_release_events: dict[torch.cuda.Stream, torch.cuda.Event] = {}
        self._transfer_done_events: dict[torch.cuda.Stream, tuple[int, torch.cuda.Event]] = {}

    def record(
        self,
        *,
        compute_stream: torch.cuda.Stream,
        compute_release_event: torch.cuda.Event,
        transfer_stream: torch.cuda.Stream,
        transfer_order: int,
        done_event: torch.cuda.Event,
    ) -> None:
        # Later retirements on the same compute stream strictly dominate earlier ones.
        self._compute_release_events[compute_stream] = compute_release_event
        # Tensors may be freed out of launch order; keep the highest transfer_order per transfer stream.
        previous = self._transfer_done_events.get(transfer_stream)
        if previous is None or transfer_order > previous[0]:
            self._transfer_done_events[transfer_stream] = (transfer_order, done_event)

    def is_completed(self) -> bool:
        return all(event.query() for event in self._compute_release_events.values()) and all(
            event.query() for _, event in self._transfer_done_events.values()
        )

    def synchronize(self) -> None:
        for event in self._compute_release_events.values():
            event.synchronize()
        for _, event in self._transfer_done_events.values():
            event.synchronize()


class _RetiredStagingTracker:
    """Host-freed cross-stream staging buffers grouped into retirement waves, oldest first."""

    def __init__(self) -> None:
        self._sealed_waves: deque[_RetiredStagingWave] = deque()
        self._pending_wave: _RetiredStagingWave | None = None
        self._next_transfer_order: int = 0

    def __len__(self) -> int:
        return len(self._sealed_waves) + (1 if self._pending_wave is not None else 0)

    def next_transfer_order(self) -> int:
        transfer_order = self._next_transfer_order
        self._next_transfer_order += 1
        return transfer_order

    def wait_before_alloc(self) -> None:
        if self._pending_wave is not None:
            self._sealed_waves.append(self._pending_wave)
            self._pending_wave = None
        while self._sealed_waves and self._sealed_waves[0].is_completed():
            self._sealed_waves.popleft()
        # Keep the newest retirement wave unsynchronized so a multi-tensor consumer op
        # does not drain the GPU queue on the very next staging allocation.
        while len(self._sealed_waves) > 1:
            self._sealed_waves.popleft().synchronize()

    def record_retired(
        self,
        *,
        compute_stream: torch.cuda.Stream,
        transfer_stream: torch.cuda.Stream,
        transfer_order: int,
        done_event: torch.cuda.Event,
    ) -> None:
        compute_release_event = compute_stream.record_event()
        if self._pending_wave is None:
            self._pending_wave = _RetiredStagingWave()
        self._pending_wave.record(
            compute_stream=compute_stream,
            compute_release_event=compute_release_event,
            transfer_stream=transfer_stream,
            transfer_order=transfer_order,
            done_event=done_event,
        )


_RETIRED_STAGING = _RetiredStagingTracker()


def wait_for_retired_staging() -> None:
    """Pace staging allocations against older retired waves so record_stream blocks recycle promptly."""
    _RETIRED_STAGING.wait_before_alloc()


def track_retired_staging(
    tensors: Sequence[torch.Tensor],
    *,
    compute_stream: torch.cuda.Stream,
    transfer_stream: torch.cuda.Stream,
    done_event: torch.cuda.Event,
) -> None:
    """Register finalizers so host-freed cross-stream staging outputs join the next retirement wave."""
    transfer_order = _RETIRED_STAGING.next_transfer_order()
    for tensor in tensors:
        if tensor.nbytes > 0:
            # Tracking storage retirement leaves live hoisted buffers unthrottled until their last view is dropped.
            finalizer = weakref.finalize(
                tensor.untyped_storage(),
                _RETIRED_STAGING.record_retired,
                compute_stream=compute_stream,
                transfer_stream=transfer_stream,
                transfer_order=transfer_order,
                done_event=done_event,
            )
            finalizer.atexit = False
