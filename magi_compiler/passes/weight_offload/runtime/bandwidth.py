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

"""Probe of the pinned host-to-device bandwidth the load placement is priced at.

The result is cached on the process's ``HostWeightStore`` (see
``HostWeightStore.h2d_bandwidth_bytes_per_ns``); this module only runs the probe.
Over a multi-rank WORLD the probe is collective, so it runs where every rank
compiles together (``build_transfer_overlap_passes``), not where only a rank that
compiles a load does.
"""

from __future__ import annotations

import socket
import statistics
from collections import Counter

import torch
import torch.distributed as dist

from magi_compiler.utils.device import is_gpu_available
from magi_compiler.utils.dist_utils import get_cpu_gloo_group

H2D_PROBE_BYTES = 64 << 20

FALLBACK_H2D_BYTES_PER_NS = 20.0
"""~20 GB/s: a conservative PCIe Gen4 x16 pinned transfer, used when CUDA is
unavailable. Under-estimating bandwidth over-estimates the load, which makes the
reorder pass hoist further than needed -- slower but never incorrect."""


H2D_PROBE_ITERATIONS = 20

H2D_PROBE_ROUNDS = 5
"""Timed rounds, of which the median counts, dropping a round other host traffic disturbed."""


def _allocate_probe_buffers() -> tuple[torch.Tensor, torch.Tensor]:
    """Pinned source and device destination with the driver's mapping warmed."""
    host_source = torch.empty(H2D_PROBE_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
    device_destination = torch.empty(H2D_PROBE_BYTES, dtype=torch.uint8, device="cuda")
    for _ in range(2):
        device_destination.copy_(host_source, non_blocking=True)
    torch.cuda.current_stream().synchronize()
    return host_source, device_destination


def _measure_copy_time_ns(host_source: torch.Tensor, device_destination: torch.Tensor) -> float:
    """Nanoseconds for ``H2D_PROBE_ITERATIONS`` back-to-back copies."""
    stream = torch.cuda.current_stream()
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_event.record(stream)
    for _ in range(H2D_PROBE_ITERATIONS):
        device_destination.copy_(host_source, non_blocking=True)
    end_event.record(stream)
    stream.synchronize()
    return start_event.elapsed_time(end_event) * 1e6


def measure_h2d_bandwidth_bytes_per_ns() -> float:
    """Pinned H2D bandwidth in bytes per nanosecond, as a rank sees its host link alone, the same on every rank.

    Over a multi-rank WORLD every rank must call it together: the ranks of a host take turns, and every rank takes
    the median of all the readings.  Ranks probing at once collide by chance and read anywhere between the link alone
    and the link all of them saturate, which no load sees either: at run time loads interleave with compute and
    collectives, so pricing them at the saturated link hoists them further than they need."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return _measure_alone()
    group, rank, world_size = get_cpu_gloo_group(), dist.get_rank(), dist.get_world_size()
    hosts = [None] * world_size
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    readings = [None] * world_size
    for turn in range(max(Counter(hosts).values())):
        if turn == hosts[:rank].count(hosts[rank]):
            readings[rank] = _measure_alone()
        dist.barrier(group=group)
    dist.all_gather_object(readings, readings[rank], group=group)
    return statistics.median(readings)


def _measure_alone() -> float:
    """This rank's probe: the median of ``H2D_PROBE_ROUNDS`` rounds."""
    if not is_gpu_available():
        return FALLBACK_H2D_BYTES_PER_NS
    buffers = _allocate_probe_buffers()
    elapsed_ns = statistics.median(_measure_copy_time_ns(*buffers) for _ in range(H2D_PROBE_ROUNDS))
    if elapsed_ns <= 0:
        raise RuntimeError(f"host offload: H2D bandwidth probe returned a non-positive duration: {elapsed_ns} ns")
    return H2D_PROBE_BYTES * H2D_PROBE_ITERATIONS / elapsed_ns
