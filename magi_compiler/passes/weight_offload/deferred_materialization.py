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

"""Copy deferred weights to their final place once compilation has chosen the resident ones.

A host-built model's first CUDA move parks the weights
its peers hold identically and only defers the rest: each slot reads a zero placeholder and keeps its CPU
original. Compilation reads nothing else, and its placement makes some slots resident. Before the compiled
graph first runs, every deferred weight of the models it reads is copied once: a resident one into its
device storage with no host copy, any other into this rank's pinned host memory.
"""

from __future__ import annotations

import ctypes
import gc
from typing import Any, Sequence

import torch
from torch.distributed.tensor import DTensor

from magi_compiler.utils import magi_logger

from .runtime.host_weights import HostWeightStore, get_global_host_weight_store


def materialize_deferred_host_weights(example_inputs: Sequence[Any], *, region_label: str) -> None:
    """Complete every deferred slot of the models whose weights this compiled graph reads.
    Other models' slots wait for their own first compile, which has not chosen their resident ones yet."""
    store = get_global_host_weight_store()
    graph_input_slots = _host_slots_of_graph_inputs(example_inputs=example_inputs, store=store)
    pending_slots = store.pending_slots_in_groups_of(graph_input_slots)
    if not pending_slots:
        return
    resident_slots = [slot for slot in pending_slots if store.is_resident(slot)]
    offloaded_slots = [slot for slot in pending_slots if not store.is_resident(slot)]
    # Residents first, then one slot at a time, so each CPU original is freed before the next host copy.
    for slot in resident_slots:
        store.complete_pending_slot_on_device(slot)
    for slot in offloaded_slots:
        store.complete_pending_slot_in_host_buffer(slot, _copy_into_private_host_buffer(store=store, slot=slot))
    _release_host_memory()
    magi_logger.info(
        "host offload: %s materialized %d deferred weight(s): %.1f MiB resident on the device only, "
        "%.1f MiB in private pinned host memory",
        region_label,
        len(pending_slots),
        sum(store.slot_bytes(slot) for slot in resident_slots) / 2**20,
        sum(store.slot_bytes(slot) for slot in offloaded_slots) / 2**20,
    )


def _release_host_memory() -> None:
    """Return freed CPU originals' heap pages and cached host blocks to the OS."""
    gc.collect()
    if torch.cuda.is_available():
        torch._C._host_emptyCache()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def _host_slots_of_graph_inputs(*, example_inputs: Sequence[Any], store: HostWeightStore) -> list[int]:
    host_slots = []
    for graph_input in example_inputs or ():
        local_tensor = graph_input._local_tensor if isinstance(graph_input, DTensor) else graph_input
        if not isinstance(local_tensor, torch.Tensor):
            continue
        host_slot = store.slot_for_tensor(local_tensor)
        if host_slot is not None:
            host_slots.append(host_slot)
    return host_slots


def _copy_into_private_host_buffer(*, store: HostWeightStore, slot: int) -> torch.Tensor:
    cpu_original = store.pending_source(slot)
    host_buffer = store.reserve_host_buffer(
        shape=cpu_original.shape, dtype=cpu_original.dtype, parameter_name=store.parameter_name(slot)
    )
    host_buffer.copy_(cpu_original)
    return host_buffer
