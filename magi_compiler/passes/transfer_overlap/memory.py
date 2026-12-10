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

"""Device memory held by transfer buffers, over the snode index space.

A buffer is live over the closed range ``[start_index, free_after_index]``:
``rebuild_node_order`` inserts a task's moving nodes *before* the node at its
launch index, so that node already sees the new buffer while the earlier
buffer's last user still reads the old one.  Two ranges therefore overlap iff
``earlier.free_after_index >= later.start_index``.
"""

from __future__ import annotations

from bisect import insort


def _live_range_events(start_index: int, free_after_index: int, transfer_bytes: int) -> tuple[tuple[int, int], ...]:
    """A closed live range as byte deltas: ``+bytes`` at its start, ``-bytes`` just after its last reader.

    Sorted with others, a range's ``-bytes`` lands before the ``+bytes`` of one starting right after it.
    """
    return (start_index, transfer_bytes), (free_after_index + 1, -transfer_bytes)


class InflightMemoryBudget:
    """Occupancy of an in-flight byte budget by closed live ranges."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = budget_bytes
        self._byte_delta_events: list[tuple[int, int]] = []  # ``_live_range_events`` of every reserved range, sorted

    def reserve_live_range(self, start_index: int, free_after_index: int, transfer_bytes: int) -> None:
        for event in _live_range_events(start_index, free_after_index, transfer_bytes):
            insort(self._byte_delta_events, event)

    def release_live_range(self, start_index: int, free_after_index: int, transfer_bytes: int) -> None:
        for event in _live_range_events(start_index, free_after_index, transfer_bytes):
            self._byte_delta_events.remove(event)

    def earliest_start_index(self, free_after_index: int, transfer_bytes: int) -> int:
        """Earliest index ``i`` where ``[i, free_after_index]`` still fits ``transfer_bytes`` in the budget."""
        remaining_bytes = self.budget_bytes - transfer_bytes
        last_blocked_index = -1
        occupied_bytes = 0
        previous_index = 0
        for event_index, delta_bytes in self._byte_delta_events:
            if previous_index > free_after_index:
                break
            if occupied_bytes > remaining_bytes and previous_index < event_index:
                last_blocked_index = max(last_blocked_index, min(event_index - 1, free_after_index))
            occupied_bytes += delta_bytes
            previous_index = event_index
        return last_blocked_index + 1


def inflight_peak_bytes(tasks, start_index_by_anchor) -> int:
    """Peak live bytes.

    ``start_index_by_anchor`` maps an anchor to where its buffer comes alive; a
    task without an entry is not counted.
    """
    byte_delta_events: list[tuple[int, int]] = []
    for task in tasks:
        start_index = start_index_by_anchor.get(task.anchor)
        if start_index is not None:
            byte_delta_events.extend(_live_range_events(start_index, task.free_after_index, task.transfer_bytes))
    byte_delta_events.sort()
    peak_bytes = live_bytes = 0
    for _, delta_bytes in byte_delta_events:
        live_bytes += delta_bytes
        peak_bytes = max(peak_bytes, live_bytes)
    return peak_bytes


def weight_storage_peak_bytes(tasks, launch_index_by_anchor, original_index_by_node, resident_anchors) -> int:
    """Peak transfer storage: resident weights, which hold their bytes for the whole graph,
    plus every load output's live range, the resident ones' separate D2D copies included.

    A task without a launch index runs at its original position.  Only weight
    storage, not the device's total memory.
    """
    resident_bytes = sum(task.transfer_bytes for task in tasks if task.anchor in resident_anchors)
    start_index_by_anchor = {
        task.anchor: launch_index_by_anchor.get(task.anchor, original_index_by_node[task.anchor]) for task in tasks
    }
    return resident_bytes + inflight_peak_bytes(tasks, start_index_by_anchor)
