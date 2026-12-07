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

"""Manage weight materialization, host handoff, and device residency.

Park eligible weights in pinned memory on meta to_empty or the first CPU-to-CUDA move.
On that first move, weights a group of ranks holds identically can be parked once per
NUMA node or per host in a rank-shared region (``runtime/rank_shared_host_region.py``).
With sharing on, to_empty stages a meta-built model's weights in pageable memory instead,
and its handoff parks the loaded bytes the same way.
With ``defer_host_materialization`` that move only defers the weights; ``deferred_materialization.py``
copies them once the first compile has chosen which stay resident.

After initialization, handoff installs storage-free CUDA stand-ins before tracing;
it temporarily allocates one local shard. Tied registrations share a reservation
and slot. Externally materialized weights stay resident; reclaimed weights are reported.
Device moves update residency without replacing traced stand-ins. Other tensors
use the class's _apply; DTensor movement stays with the sharding owner.

Moving a module to the host releases its promoted device copies; moving it back
restores exactly those copies. Slots are tracked per instance so moving one
compiled model does not change another model's residency.

Dtype contract: finish every dtype conversion before parking, i.e. before the
first CUDA move of a host-built model or before ``to_empty`` of a meta-built one.
Weights are parked in the dtype they have at that moment and stay in it.
Supported later calls are pure device moves (``.cuda()``, ``.cpu()``, ``.to(device)``).
A cast that visibly changes a handed-over stand-in's dtype is refused; anything
else, e.g. ``.to(device, dtype)``, is unsupported and not reliably detected.

Load checkpoints before the first CUDA move of a host-built model, or between
to_empty and handoff for a meta-built model. After handoff, load_state_dict is
refused before it writes any of the model's parameters or buffers, whether it
enters through the model, a submodule, or a parent; only the model's own modules
are guarded, so a parent load may already have written modules it visited first.
Custom loaders that write tensors directly must also finish before handoff.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Literal, Sequence

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Replicate, Shard

from magi_compiler.utils import magi_logger
from magi_compiler.utils.torch_threads import intra_op_threads

from .runtime.host_weights import get_global_host_weight_store, zero_placeholder_host_buffers
from .runtime.rank_shared_host_region import (
    HostWeightSharing,
    SharedHostChunk,
    SharedHostParkingPlan,
    plan_shared_host_parking,
)

_TO_EMPTY_QUALNAME = "Module.to_empty.<locals>.<lambda>"
"""Only ``to_empty`` materializes; dtype casts and other ``_apply`` uses keep torch behavior."""


@dataclass
class OffloadState:
    hooks_installed: bool = False
    min_weight_bytes: int = 0
    host_weight_sharing: HostWeightSharing = "off"
    defer_host_materialization: bool = False
    # Meta-built with sharing on: to_empty left the weights in pageable staging for handoff to park.
    parks_at_handoff: bool = False
    parking_decided: bool = False
    handoff_status: Literal["not_started", "pending", "complete"] = "not_started"
    parked_parameter_names: tuple[str, ...] = ()
    host_slots: tuple[int, ...] = ()
    released_slots: tuple[int, ...] = ()


def get_offload_state(instance: object) -> OffloadState | None:
    # Optional framework extension: ordinary modules and compiled functions have no offload state.
    return getattr(instance, "_magi_offload_state", None)


def get_or_create_offload_state(module: nn.Module) -> OffloadState:
    state = get_offload_state(module)
    if state is None:
        state = OffloadState()
        module._magi_offload_state = state
    return state


def record_handoff_slots(module: nn.Module, slots: Sequence[int]) -> None:
    state = get_or_create_offload_state(module)
    state.host_slots = tuple(slots)
    state.handoff_status = "complete"


def is_handoff_complete(module: nn.Module) -> bool:
    state = get_offload_state(module)
    return state is not None and state.handoff_status == "complete"


def _collect_subtree_host_slots(module: nn.Module) -> list[int]:
    # A nested compiled instance may have parked its own weights.
    host_slots = []
    for child in module.modules():
        state = get_offload_state(child)
        if state is not None:
            host_slots.extend(state.host_slots)
    return host_slots


def update_residency_for_device_move(
    *, host_slots: Sequence[int], released_slots: tuple[int, ...], module_name: str, to_host: bool
) -> tuple[int, ...]:
    """Apply a device move to the supplied slots; return the slots left released on the host."""
    if to_host:
        return _release_resident_weights(host_slots=host_slots, released_slots=released_slots, module_name=module_name)
    return _restore_released_weights(released_slots=released_slots, module_name=module_name)


def _release_resident_weights(
    *, host_slots: Sequence[int], released_slots: tuple[int, ...], module_name: str
) -> tuple[int, ...]:
    store = get_global_host_weight_store()
    resident_slots = [slot for slot in host_slots if store.is_resident(slot)]
    if not resident_slots:
        return released_slots
    torch.cuda.synchronize()
    released_bytes = store.release_resident_weights(resident_slots)
    magi_logger.info(
        "host offload: %s moved to host; freed %d promoted weight(s) (%.1f MiB) on the device",
        module_name,
        len(resident_slots),
        released_bytes / 2**20,
    )
    return released_slots + tuple(resident_slots)


def _restore_released_weights(*, released_slots: tuple[int, ...], module_name: str) -> tuple[int, ...]:
    if not released_slots:
        return ()
    restored_bytes = get_global_host_weight_store().make_weights_resident(released_slots)
    magi_logger.info(
        "host offload: %s moved to device; promoted %d weight(s) (%.1f MiB) back, the rest load in the graph",
        module_name,
        len(released_slots),
        restored_bytes / 2**20,
    )
    return ()


def _local_weight_tensor(param: torch.Tensor) -> torch.Tensor:
    """The tensor whose bytes we park: a DTensor's local shard, or the Parameter itself."""
    return param._local_tensor if isinstance(param, DTensor) else param


def _is_offloadable(param: object) -> bool:
    """Must agree with the weight sources: plain Parameters or single Shard(0)/Replicate DTensors.
    ``restore_weights_without_h2d_load`` restores parked weights that no graph loads."""
    if isinstance(param, DTensor):
        placements = param.placements
        if len(placements) != 1:
            return False
        placement = placements[0]
        return isinstance(placement, Replicate) or (isinstance(placement, Shard) and placement.dim == 0)
    return isinstance(param, nn.Parameter)


def _normalize_parameter_name(name: str) -> str:
    """``layers.0.attn.wq.parametrizations.weight.original`` -> ``layers.0.attn.wq.weight``."""
    parts = [p for p in name.split(".") if p not in ("parametrizations", "original")]
    return ".".join(parts) or name


def _rebuild_dtensor(param: DTensor, local: torch.Tensor) -> DTensor:
    """Preserve DTensor metadata without moving ``local`` to the mesh device.
    ``DTensor.from_local`` would copy a host reservation onto CUDA."""
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    meta = param._spec.tensor_meta
    spec = DTensorSpec(param._spec.mesh, param._spec.placements, tensor_meta=TensorMeta(meta.shape, meta.stride, local.dtype))
    return DTensor(local, spec, requires_grad=False)


def _swap_parameter_payload(param: nn.Parameter, new_data) -> None:
    """Swap ``new_data`` into ``param`` in place before tracing.
    Identity must survive: tied registrations, optimizers and hooks hold this object."""
    torch.utils.swap_tensors(param, nn.Parameter(new_data, requires_grad=param.requires_grad))


def _collect_parked_parameters(module: nn.Module) -> list[tuple[list[str], nn.Parameter]]:
    """Group CPU payloads by Parameter identity, retaining every tied registration.
    After CUDA ``to_empty``, these are the weights redirected into host slabs."""
    parameters_by_identity: dict[int, tuple[list[str], nn.Parameter]] = {}
    for name, param in module.named_parameters(recurse=True, remove_duplicate=False):
        if isinstance(param, DTensor):
            is_parked = param._local_tensor.device.type == "cpu" and param.device_mesh.device_type != "cpu"
        else:
            is_parked = param.device.type == "cpu"
        if is_parked:
            parameters_by_identity.setdefault(id(param), ([], param))[0].append(name)
    return list(parameters_by_identity.values())


def _warn_missing_parked_weights(
    module: nn.Module, parked_parameters: list[tuple[list[str], nn.Parameter]], expected_names: tuple[str, ...]
) -> None:
    """Report weights parked here but re-materialized by an external ``_apply``.
    They remain readable on the device but no longer save offload memory."""
    if not expected_names:
        return
    parked_names = {_normalize_parameter_name(name) for names, _ in parked_parameters for name in names}
    missing_names = [name for name in expected_names if name not in parked_names]
    if missing_names:
        magi_logger.warning(
            "host offload: %d weight(s) reclaimed before handoff (%s); offload skipped, check ties outside %s",
            len(missing_names),
            ", ".join(missing_names[:8]) + (" ..." if len(missing_names) > 8 else ""),
            type(module).__name__,
        )


def _probe_move_device(fn) -> torch.device | None:
    """Where ``fn`` moves a tensor between host and CUDA, or None if it does not or also casts it.
    Judged by effect, not name, so a caller's own move function is recognized too.

    The probe has the default dtype, so ``.to(device, dtype)`` with that same dtype
    reads as a pure move and parked weights skip its cast; see the module's dtype contract."""
    probe = torch.empty(0)
    moved = fn(probe)
    if not isinstance(moved, torch.Tensor) or moved.dtype != probe.dtype:
        return None
    if moved.is_cuda:
        return moved.device
    moved_back = fn(torch.empty(0, device="cuda"))
    return moved_back.device if moved_back.dtype == probe.dtype and moved_back.device.type == "cpu" else None


def _reject_cast_after_handoff(module: nn.Module, fn) -> None:
    """Raise if ``fn`` would change a stand-in's dtype: torch would read its empty
    CUDA storage, and the host slot and any compiled load keep the old dtype.

    A guard for the common ``model.cuda().half()``, not a complete classifier;
    the supported path is to cast before parking (see the module's dtype contract)."""
    probed_dtype_devices = set()
    for name, param in module.named_parameters():
        local_weight = _local_weight_tensor(param)
        dtype_device = (local_weight.dtype, local_weight.device)
        if dtype_device in probed_dtype_devices or get_global_host_weight_store().slot_for_tensor(local_weight) is None:
            continue
        probed_dtype_devices.add(dtype_device)
        converted_probe = fn(torch.empty(0, dtype=local_weight.dtype, device=local_weight.device))
        if isinstance(converted_probe, torch.Tensor) and converted_probe.dtype != local_weight.dtype:
            raise RuntimeError(
                f"host offload: cannot cast {type(module).__name__}.{_normalize_parameter_name(name)} from {local_weight.dtype} to "
                f"{converted_probe.dtype}: its weights were already handed to host memory. Finish every dtype "
                "conversion before the first CUDA move (host-built model) or before to_empty (meta-built "
                "model), e.g. model.half().cuda() instead of model.cuda().half(); or disable "
                "offload_config.graph_weight_offload."
            )


def _is_enclosing_host_materialization(fn) -> bool:
    """Whether ``fn`` is an enclosing compiled instance's ``to_empty`` reaching this one;
    that instance already chose this module's meta weights for its own host buffers."""
    return isinstance(fn, partial) and fn.func is _allocate_parameter_storage


def _reject_unrecognized_meta_materialization(module: nn.Module) -> None:
    """Raise before a CUDA ``_apply`` that is not ``to_empty`` reaches meta weights.

    Without this, a torch change to ``to_empty``'s lambda would silently materialize
    every weight on the device instead of parking it."""
    for name, param in module.named_parameters():
        if _local_weight_tensor(param).is_meta:
            raise RuntimeError(
                f"host offload: {type(module).__name__}.{_normalize_parameter_name(name)} is still on meta, and "
                "a CUDA _apply that is not nn.Module.to_empty would materialize it on the device instead of "
                "in host memory. Materialize meta-built models with module.to_empty(device=...); if this "
                f"already is to_empty, torch changed its implementation and _TO_EMPTY_QUALNAME "
                f"({_TO_EMPTY_QUALNAME!r}) must be updated."
            )


def _has_dtensor_parameters(module: nn.Module) -> bool:
    return any(isinstance(p, DTensor) for p in module.parameters())


def _can_park_on_first_cuda_move(module: nn.Module) -> bool:
    """Unsharded and fully materialized, with at least one CPU parameter."""
    params = list(module.parameters())
    if any(isinstance(p, DTensor) or p.is_meta for p in params):
        return False
    return any(p.device.type == "cpu" for p in params)


def _skip_managed_weights(fn):
    """``fn`` for everything but the stand-ins, whose placement is the pool's."""

    def apply_to_unmanaged_tensor(tensor):
        return tensor if get_global_host_weight_store().slot_for_tensor(tensor) is not None else fn(tensor)

    return apply_to_unmanaged_tensor


# A move may arrive under inference mode, and placement later writes these stand-ins outside it.
@torch.inference_mode(False)
def _swap_in_storage_free_standin(param: nn.Parameter, like: torch.Tensor) -> torch.Tensor:
    """Give ``param`` a storage-free CUDA payload shaped like ``like``; return the tensor slots key on.
    Stand-in construction temporarily allocates one full shard."""
    device = torch.device("cuda", torch.cuda.current_device())
    device_standin_buffer = torch.empty(like.shape, dtype=like.dtype, device=device)
    device_standin_buffer.untyped_storage().resize_(0)
    new_data = (
        _rebuild_dtensor(param=param, local=device_standin_buffer) if isinstance(param, DTensor) else device_standin_buffer
    )
    _swap_parameter_payload(param=param, new_data=new_data)
    # Host slots are keyed by the post-swap tensor identity used during tracing.
    return _local_weight_tensor(param)


def _install_weight_standin(names: list[str], param: nn.Parameter, host_buffer: torch.Tensor) -> int:
    """Swap one weight for a storage-free CUDA stand-in and adopt its filled host buffer. Returns its slot."""
    device_standin = _swap_in_storage_free_standin(param=param, like=host_buffer)
    return get_global_host_weight_store().bind_host_buffer(
        host_buffer=host_buffer, device_standin=device_standin, parameter_name=_normalize_parameter_name(names[0])
    )


@torch.inference_mode(False)
def _install_weight_standins(module: nn.Module, parked_parameters: list[tuple[list[str], nn.Parameter, torch.Tensor]]) -> int:
    """Install a stand-in for each filled host buffer and record the slots. Returns the bytes handed over."""
    host_slots = [
        _install_weight_standin(names=names, param=param, host_buffer=host_buffer)
        for names, param, host_buffer in parked_parameters
    ]
    record_handoff_slots(module=module, slots=host_slots)
    _guard_checkpoint_loads(module=module, host_slots=host_slots)
    return sum(host_buffer.numel() * host_buffer.element_size() for _, _, host_buffer in parked_parameters)


def _collect_cpu_parameters_to_park(module: nn.Module, min_weight_bytes: int) -> list[tuple[list[str], nn.Parameter]]:
    """Contiguous CPU weights of at least ``min_weight_bytes``, grouped by identity with every tied registration."""
    parameters_by_identity: dict[int, tuple[list[str], nn.Parameter]] = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        if param.device.type != "cpu" or param.numel() * param.element_size() < min_weight_bytes:
            continue
        if param.is_contiguous():
            parameters_by_identity.setdefault(id(param), ([], param))[0].append(name)
    return list(parameters_by_identity.values())


def _park_in_private_host_buffer(names: list[str], param: nn.Parameter) -> int:
    """Copy one weight into this rank's own pinned pool and hand it over; returns its slot."""
    local_weight = _local_weight_tensor(param)
    host_buffer = get_global_host_weight_store().reserve_host_buffer(
        shape=local_weight.shape, dtype=local_weight.dtype, parameter_name=_normalize_parameter_name(names[0])
    )
    host_buffer.copy_(local_weight.detach())
    return _install_weight_standin(names=names, param=param, host_buffer=host_buffer)


def _park_in_shared_chunk(names: list[str], param: nn.Parameter, chunk: SharedHostChunk) -> int:
    if not chunk.is_shared:
        return _park_in_private_host_buffer(names=names, param=param)
    local_weight = _local_weight_tensor(param).detach()
    host_buffer = chunk.host_buffer(names[0])
    if chunk.is_writer:
        host_buffer.copy_(local_weight)
    elif not chunk.holds_identical_copy(names[0], local_weight):
        magi_logger.warning(
            "host offload: %s matched the shared copy's fingerprint but not its bytes; this rank keeps a private copy",
            _normalize_parameter_name(names[0]),
        )
        return _park_in_private_host_buffer(names=names, param=param)
    slot = _install_weight_standin(names=names, param=param, host_buffer=host_buffer)
    store = get_global_host_weight_store()
    # Skip when unit tests mock _install_weight_standin without registering a slot.
    if store.slot_for_tensor(_local_weight_tensor(param)) == slot:
        store.set_host_sharing_group_size(slot, chunk.group_size)
    return slot


def _park_shared_chunk(chunk: SharedHostChunk, chunk_parameters: list[tuple[list[str], nn.Parameter]]) -> list[int]:
    """Writers fill before ``publish``; readers adopt the writer's pages before ``finish``."""
    host_slots = []
    writer_error = None
    if chunk.is_writer:
        try:
            host_slots = [_park_in_shared_chunk(names=names, param=param, chunk=chunk) for names, param in chunk_parameters]
        except Exception as error:
            writer_error = error
    chunk.publish(writer_error=writer_error)
    reader_error = None
    if not chunk.is_writer:
        try:
            chunk.map_writer_region()
            host_slots = [_park_in_shared_chunk(names=names, param=param, chunk=chunk) for names, param in chunk_parameters]
        except Exception as error:
            reader_error = error
    chunk.finish(reader_error=reader_error)
    return host_slots


def _park_parameters(
    cpu_parameters: list[tuple[list[str], nn.Parameter]], parking_plan: SharedHostParkingPlan | None
) -> tuple[list[int], int]:
    """Returns the slots and the bytes parked in rank-shared regions.
    Private weights park after the last round: no collective follows, so a local failure cannot strand peers."""
    parameters_by_name = {names[0]: (names, param) for names, param in cpu_parameters}
    slots_by_name = {}
    shared_bytes = 0
    with nullcontext() if parking_plan is None else intra_op_threads(parking_plan.parking_threads):
        for round_index in range(0 if parking_plan is None else parking_plan.round_count):
            with parking_plan.open_chunk(round_index) as chunk:
                chunk_parameters = [parameters_by_name[name] for name in chunk.weight_names]
                slots_by_name.update(
                    zip(chunk.weight_names, _park_shared_chunk(chunk=chunk, chunk_parameters=chunk_parameters))
                )
                shared_bytes += chunk.shared_bytes
    for names, param in cpu_parameters:
        if names[0] not in slots_by_name:
            slots_by_name[names[0]] = _park_in_private_host_buffer(names=names, param=param)
    return [slots_by_name[names[0]] for names, _ in cpu_parameters], shared_bytes


def _plan_and_park_parameters(
    module: nn.Module, *, cpu_parameters: list[tuple[list[str], nn.Parameter]], host_weight_sharing: HostWeightSharing
) -> tuple[list[int], int]:
    """Park each weight, in a rank-shared region where peers hold the same bytes; returns the slots and shared bytes.
    Collective unless sharing is off: every rank plans, even one without weights to park."""
    parking_plan = (
        None
        if host_weight_sharing == "off"
        else plan_shared_host_parking(
            tensor_by_weight_name={names[0]: _local_weight_tensor(param).detach() for names, param in cpu_parameters},
            region_label=type(module).__name__,
            sharing_scope=host_weight_sharing,
        )
    )
    return _park_parameters(cpu_parameters=cpu_parameters, parking_plan=parking_plan)


@torch.inference_mode(False)
def _park_cpu_parameters(module: nn.Module, *, min_weight_bytes: int, host_weight_sharing: HostWeightSharing) -> int:
    """Hand off each weight before copying the next to avoid retaining all pageable originals."""
    cpu_parameters = (
        _collect_cpu_parameters_to_park(module=module, min_weight_bytes=min_weight_bytes)
        if _can_park_on_first_cuda_move(module)
        else []
    )
    host_slots, shared_bytes = _plan_and_park_parameters(
        module=module, cpu_parameters=cpu_parameters, host_weight_sharing=host_weight_sharing
    )
    if not host_slots:
        return 0
    record_handoff_slots(module=module, slots=host_slots)
    _guard_checkpoint_loads(module=module, host_slots=host_slots)
    store = get_global_host_weight_store()
    magi_logger.info(
        "host offload: %s parked %d CPU weight(s), %.1f MiB, on first CUDA move; %.1f MiB in a rank-shared region",
        type(module).__name__,
        len(host_slots),
        sum(store.slot_bytes(slot) for slot in host_slots) / 2**20,
        shared_bytes / 2**20,
    )
    return len(host_slots)


@torch.inference_mode(False)
def _defer_cpu_parameters(module: nn.Module, *, min_weight_bytes: int) -> int:
    """Hand a host-built module's offloadable weights over without reading or pinning their bytes.
    Returns the number deferred; ``materialize_deferred_host_weights`` copies them after compilation."""
    if not _can_park_on_first_cuda_move(module):
        return 0
    cpu_parameters = _collect_cpu_parameters_to_park(module=module, min_weight_bytes=min_weight_bytes)
    if not cpu_parameters:
        return 0
    store = get_global_host_weight_store()
    deferred_group_id = store.new_deferred_group_id()
    placeholders = zero_placeholder_host_buffers([(param.shape, param.dtype) for _, param in cpu_parameters])
    host_slots = []
    for (names, param), placeholder in zip(cpu_parameters, placeholders):
        # Taken before the swap, so it keeps the CPU original's storage.
        cpu_original = param.detach()
        device_standin = _swap_in_storage_free_standin(param=param, like=cpu_original)
        host_slots.append(
            store.bind_deferred_weight(
                placeholder=placeholder,
                device_standin=device_standin,
                parameter_name=_normalize_parameter_name(names[0]),
                pending_source=cpu_original,
                deferred_group_id=deferred_group_id,
            )
        )
    record_handoff_slots(module=module, slots=host_slots)
    _guard_checkpoint_loads(module=module, host_slots=host_slots)
    magi_logger.info(
        "host offload: %s deferred %d CPU weight(s), %.1f MiB, on first CUDA move; "
        "they are copied once its first compile has chosen the resident ones",
        type(module).__name__,
        len(host_slots),
        sum(store.slot_bytes(slot) for slot in host_slots) / 2**20,
    )
    return len(host_slots)


def _call_class_apply(module: nn.Module, fn, recurse: bool):
    # A sharding owner may replace the module class after hooks are installed.
    return type(module)._apply(module, fn, recurse=recurse)


def _apply_with_host_offload(self: nn.Module, fn, recurse: bool = True):
    state: OffloadState = self._magi_offload_state
    # Meta-built (e.g. SimpleFSDP): to_empty(cuda) puts eligible weights in the pool, handoff pending.
    if getattr(fn, "__qualname__", "") == _TO_EMPTY_QUALNAME:
        if state.defer_host_materialization:
            raise RuntimeError(
                f"host offload: {type(self).__name__} is built on meta, but defer_host_materialization supports "
                "host-built models only: to_empty would allocate host buffers before compilation picks residents"
            )
        return _materialize_host_weights(module=self, fn=fn, recurse=recurse, min_weight_bytes=state.min_weight_bytes)
    # None unless fn is a pure host<->CUDA move: dtype casts and other conversions get None.
    # Combined device+dtype moves are unsupported once weights are parked (module docstring).
    target = _probe_move_device(fn)
    if target is not None and target.type == "cuda" and not _is_enclosing_host_materialization(fn):
        _reject_unrecognized_meta_materialization(module=self)
    # Decided once per instance. Weights on the host at the first CUDA move are parked: built on
    # the host, or built on CUDA and moved to the host first. Weights already on CUDA never are.
    if target is not None and target.type == "cuda" and not state.parking_decided:
        state.parking_decided = True
        if state.defer_host_materialization:
            _defer_cpu_parameters(module=self, min_weight_bytes=state.min_weight_bytes)
        else:
            _park_cpu_parameters(
                module=self, min_weight_bytes=state.min_weight_bytes, host_weight_sharing=state.host_weight_sharing
            )
    if target is None:
        _reject_cast_after_handoff(module=self, fn=fn)
    if target is None or state.handoff_status == "not_started":
        return _call_class_apply(module=self, fn=fn, recurse=recurse)
    # A device move of a module that owns host slots: hand off first if to_empty left it pending.
    handoff_host_weights_if_pending(self)
    state.released_slots = update_residency_for_device_move(
        host_slots=_collect_subtree_host_slots(self),
        released_slots=state.released_slots,
        module_name=type(self).__name__,
        to_host=target.type == "cpu",
    )
    # Sharded: the sharding owner moves its DTensors in place, so nothing else moves here.
    # Unsharded: the remaining tensors move normally, the stand-ins stay where the pool put them.
    return (
        self
        if _has_dtensor_parameters(self)
        else _call_class_apply(module=self, fn=_skip_managed_weights(fn), recurse=recurse)
    )


def _select_meta_weight_names(module: nn.Module, *, recurse: bool, min_weight_bytes: int) -> dict[int, str]:
    # Resolve candidates before _apply starts swapping parameter objects.
    selected_names_by_param_id = {}
    materialized_weight_names = []
    noncontiguous_weight_names = []
    for name, param in module.named_parameters(recurse=recurse):
        if not _is_offloadable(param):
            continue
        local_weight = _local_weight_tensor(param)
        # Layout and materialization diagnostics include only size-eligible weights.
        if local_weight.numel() * local_weight.element_size() < min_weight_bytes:
            continue
        if not local_weight.is_contiguous():
            # Flat host reservations and H2D outputs cannot preserve this stride.
            noncontiguous_weight_names.append(_normalize_parameter_name(name))
            continue
        if not local_weight.is_meta:
            # An eager module may share this already materialized weight;
            # emptying it at handoff would leave that reader without an H2D load.
            materialized_weight_names.append(_normalize_parameter_name(name))
            continue
        selected_names_by_param_id[id(param)] = _normalize_parameter_name(name)

    if noncontiguous_weight_names:
        magi_logger.warning(
            "host offload: %d non-contiguous weight(s) of %s stay on device to preserve layout (%s)",
            len(noncontiguous_weight_names),
            type(module).__name__,
            ", ".join(noncontiguous_weight_names[:8]) + (" ..." if len(noncontiguous_weight_names) > 8 else ""),
        )

    if materialized_weight_names:
        magi_logger.warning(
            "host offload: %d already-materialized weight(s) of %s stay on device for possible external readers (%s)",
            len(materialized_weight_names),
            type(module).__name__,
            ", ".join(materialized_weight_names[:8]) + (" ..." if len(materialized_weight_names) > 8 else ""),
        )

    return selected_names_by_param_id


def _host_buffer_for_meta_weight(local_weight: torch.Tensor, *, name: str, stage_for_parking: bool) -> torch.Tensor:
    """Where ``to_empty`` points one meta weight for its loader to fill: pageable staging that the handoff
    parks and then frees, or the pinned slot this rank keeps for good."""
    if stage_for_parking:
        return torch.empty(local_weight.shape, dtype=local_weight.dtype, device="cpu")
    return get_global_host_weight_store().reserve_host_buffer(
        shape=local_weight.shape, dtype=local_weight.dtype, parameter_name=name
    )


def _allocate_parameter_storage(
    tensor: torch.Tensor,
    *,
    materialize_tensor,
    selected_names_by_param_id: dict[int, str],
    host_buffers_by_param_id: dict[int, torch.Tensor],
    stage_for_parking: bool,
) -> torch.Tensor:
    name = selected_names_by_param_id.get(id(tensor))
    if name is None:
        return materialize_tensor(tensor)
    host_buffer = host_buffers_by_param_id.get(id(tensor))
    if host_buffer is None:
        host_buffer = _host_buffer_for_meta_weight(
            _local_weight_tensor(tensor), name=name, stage_for_parking=stage_for_parking
        )
        host_buffers_by_param_id[id(tensor)] = host_buffer
    return _rebuild_dtensor(param=tensor, local=host_buffer) if isinstance(tensor, DTensor) else host_buffer


def _materialize_host_weights(module: nn.Module, fn, recurse: bool, *, min_weight_bytes: int):
    # fn is to_empty's own empty_like, recognized by qualname above.
    target = fn(torch.empty(0, device="meta")).device
    if target.type != "cuda":
        return _call_class_apply(module=module, fn=fn, recurse=recurse)
    state: OffloadState = module._magi_offload_state
    state.parking_decided = True
    selected_names_by_param_id = _select_meta_weight_names(module=module, recurse=recurse, min_weight_bytes=min_weight_bytes)
    if not selected_names_by_param_id:
        return _call_class_apply(module=module, fn=fn, recurse=recurse)

    # A pinned reservation stays this rank's own. Ranks can only compare bytes once the loader has
    # written them, so sharing takes the load in pageable staging and parks it at handoff instead.
    state.parks_at_handoff = state.host_weight_sharing != "off"
    # _apply visits every tied registration; reuse one host buffer for all of them.
    host_buffers_by_param_id: dict[int, torch.Tensor] = {}
    allocate_parameter_storage = partial(
        _allocate_parameter_storage,
        materialize_tensor=fn,
        selected_names_by_param_id=selected_names_by_param_id,
        host_buffers_by_param_id=host_buffers_by_param_id,
        stage_for_parking=state.parks_at_handoff,
    )
    result = _call_class_apply(module=module, fn=allocate_parameter_storage, recurse=recurse)
    state.handoff_status = "pending"
    state.parked_parameter_names = tuple(selected_names_by_param_id.values())
    parked_bytes = sum(buffer.numel() * buffer.element_size() for buffer in host_buffers_by_param_id.values())
    magi_logger.info(
        "host offload: %s materialized %d weight(s), %.1f MiB, for %s, in %s",
        type(module).__name__,
        len(host_buffers_by_param_id),
        parked_bytes / 2**20,
        target,
        "pageable staging the handoff will park" if state.parks_at_handoff else "pinned host memory",
    )
    return result


def _reject_checkpoint_load_after_handoff(
    module: nn.Module,
    state_dict,
    prefix: str,
    local_metadata,
    strict,
    missing_keys,
    unexpected_keys,
    error_msgs,
    *,
    offloaded_weight_name: str,
) -> None:
    raise RuntimeError(
        f"host offload: cannot load a checkpoint into {prefix}{offloaded_weight_name} ({type(module).__name__}) "
        "after host handoff. Load checkpoints before the first CUDA move of a host-built model, or after to_empty "
        "and before handoff for a meta-built model. Recreate the model to load different weights."
    )


def _guard_checkpoint_loads(module: nn.Module, host_slots: Sequence[int]) -> None:
    """Refuse ``load_state_dict`` into ``module``'s weights that ``host_slots`` handed off.

    load_state_dict runs a module's pre-hooks before writing it or anything below it,
    so guarding every ancestor of such a weight inside ``module`` refuses a load that
    enters through ``module``, any submodule, or a parent before it writes ``module``.
    """
    store = get_global_host_weight_store()
    handed_off_slots = set(host_slots)
    modules_by_name = dict(module.named_modules(remove_duplicate=False))
    offloaded_weight_name_by_guarded_module: dict[nn.Module, str] = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        if store.slot_for_tensor(_local_weight_tensor(param)) not in handed_off_slots:
            continue
        name_parts = name.split(".")
        for depth in range(len(name_parts)):
            ancestor = modules_by_name[".".join(name_parts[:depth])]
            offloaded_weight_name_by_guarded_module.setdefault(ancestor, ".".join(name_parts[depth:]))
    for guarded_module, offloaded_weight_name in offloaded_weight_name_by_guarded_module.items():
        guarded_module.register_load_state_dict_pre_hook(
            partial(_reject_checkpoint_load_after_handoff, offloaded_weight_name=offloaded_weight_name)
        )


def install_host_first_hooks(
    instance: nn.Module,
    *,
    min_weight_bytes: int,
    host_weight_sharing: HostWeightSharing = "off",
    defer_host_materialization: bool = False,
) -> None:
    """Install host-first allocation and residency-aware moves once per module.
    Finish dtype conversion before parking. Sharing makes the first CUDA move a WORLD collective;
    with ``defer_host_materialization`` that collective moves to the end of the module's compiles,
    and for a meta-built module to its handoff."""
    state = get_or_create_offload_state(instance)
    if state.hooks_installed:
        return
    state.min_weight_bytes = min_weight_bytes
    state.host_weight_sharing = host_weight_sharing
    state.defer_host_materialization = defer_host_materialization
    instance._apply = _apply_with_host_offload.__get__(instance, type(instance))
    state.hooks_installed = True
    magi_logger.info("host offload: %s will materialize its offloadable weights in host memory", type(instance).__name__)


@torch.inference_mode(False)
def _park_staged_parameters(
    module: nn.Module, *, parked_parameters: list[tuple[list[str], nn.Parameter]], host_weight_sharing: HostWeightSharing
) -> int:
    """Park a meta-built module's loaded staging buffers and hand the weights over.
    Each staging buffer is freed as soon as its weight is parked, so parking adds little on top of the staging."""
    host_slots, shared_bytes = _plan_and_park_parameters(
        module=module, cpu_parameters=parked_parameters, host_weight_sharing=host_weight_sharing
    )
    record_handoff_slots(module=module, slots=host_slots)
    if not host_slots:
        return 0
    _guard_checkpoint_loads(module=module, host_slots=host_slots)
    store = get_global_host_weight_store()
    magi_logger.info(
        "host offload: %s parked %d staged weight(s), %.1f MiB, at handoff; %.1f MiB in a rank-shared region",
        type(module).__name__,
        len(host_slots),
        sum(store.slot_bytes(slot) for slot in host_slots) / 2**20,
        shared_bytes / 2**20,
    )
    return len(host_slots)


def handoff_host_weights_if_pending(instance: object) -> int:
    """Complete the handoff for ``instance`` if its weights are still on the host."""
    state = get_offload_state(instance)
    if state is None or state.handoff_status != "pending":
        return 0
    return handoff_host_weights(instance)


def handoff_host_weights(module: nn.Module) -> int:
    """Install storage-free CUDA stand-ins and return the number of weights handed off.

    Run after checkpoint loading and weight post-processing, but before Dynamo
    traces devices."""
    state = get_or_create_offload_state(module)
    parked_parameters = _collect_parked_parameters(module)
    expected_names = state.parked_parameter_names
    # Consume the record once; a repeated handoff would otherwise report every name missing.
    state.parked_parameter_names = ()
    _warn_missing_parked_weights(module=module, parked_parameters=parked_parameters, expected_names=expected_names)
    if state.parks_at_handoff:
        return _park_staged_parameters(
            module=module, parked_parameters=parked_parameters, host_weight_sharing=state.host_weight_sharing
        )
    if not parked_parameters:
        record_handoff_slots(module=module, slots=())
        return 0

    # Detach plain Parameters before swap_tensors replaces their host payload.
    handed_off_bytes = _install_weight_standins(
        module=module,
        parked_parameters=[(names, param, _local_weight_tensor(param).detach()) for names, param in parked_parameters],
    )
    magi_logger.info(
        "host offload: handed off %d weight(s), %.1f MiB, for %s; their CUDA stand-ins have no storage",
        len(parked_parameters),
        handed_off_bytes / 2**20,
        type(module).__name__,
    )
    return len(parked_parameters)
