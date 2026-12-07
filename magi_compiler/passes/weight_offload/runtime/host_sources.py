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

"""CPU weights whose bytes are produced when the weight offload reads them.

A checkpoint loader may give a host-built model weights that hold no bytes yet: a CPU tensor over memory it never
writes, registered with ``fill(dst, byte_offset)``, which writes the weight's bytes ``[byte_offset, byte_offset +
dst.numel())`` into the flat uint8 CPU tensor ``dst``. A weight read from an encrypted file, say, then never has a
decrypted copy in anonymous memory: with ``defer_host_materialization`` its first CUDA move defers it, and its one copy
after compilation (into pinned host or device memory) is filled straight from the file. The weight offload reads such
a weight only through this module; a source weight its first CUDA move does not defer is filled into ordinary memory
first. Anything else that reads the tensor reads memory the loader never wrote.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable

import torch

from magi_compiler.utils.hash import as_flat_bytes

Fill = Callable[[torch.Tensor, int], None]

# Bounce buffer per fill of a device or non-contiguous destination, and per block of a comparison.
_CHUNK_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _Source:
    start: int
    nbytes: int
    fill: Fill


# By start address; a weight is found by the source whose bytes contain its data pointer.
_sources: dict[int, _Source] = {}
_starts: list[int] = []


def register_host_source(tensor: torch.Tensor, fill: Fill) -> None:
    """Have the weight offload read ``tensor``'s bytes through ``fill`` instead of its memory, until it is unregistered."""
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("host offload: a host source must be a contiguous CPU tensor")
    start = tensor.data_ptr()
    if start in _sources:
        raise ValueError(f"host offload: a host source is already registered at {start:#x}")
    _sources[start] = _Source(start=start, nbytes=tensor.numel() * tensor.element_size(), fill=fill)
    bisect.insort(_starts, start)


def unregister_host_source(tensor: torch.Tensor) -> None:
    """Forget the source registered at ``tensor``'s data pointer, if any; its memory may then be reused."""
    start = tensor.data_ptr()
    if _sources.pop(start, None) is not None:
        _starts.remove(start)


def _find(tensor: torch.Tensor) -> tuple[Fill, int] | None:
    """``(fill, byte offset)`` of the source holding ``tensor``, or None for an ordinary tensor."""
    if not _starts or tensor.device.type != "cpu":
        return None
    address = tensor.data_ptr()
    index = bisect.bisect_right(_starts, address) - 1
    if index < 0:
        return None
    source = _sources[_starts[index]]
    offset = address - source.start
    if offset >= source.nbytes:
        return None
    if not tensor.is_contiguous() or offset + tensor.numel() * tensor.element_size() > source.nbytes:
        raise RuntimeError("host offload: a view of a host source must be contiguous and inside it")
    return source.fill, offset


def is_host_source(tensor: torch.Tensor) -> bool:
    return _find(tensor) is not None


def copy_from(dst: torch.Tensor, src: torch.Tensor) -> None:
    """``dst.copy_(src)``, filling ``dst`` from ``src``'s source when it has one."""
    found = _find(src)
    if found is None:
        dst.copy_(src)
        return
    fill, offset = found
    if dst.shape != src.shape or dst.dtype != src.dtype or not dst.is_contiguous():
        raise RuntimeError(f"host offload: a host source fills a contiguous {src.dtype} {tuple(src.shape)} tensor only")
    flat_dst = as_flat_bytes(dst)
    if dst.device.type == "cpu":
        fill(flat_dst, offset)
        return
    nbytes = flat_dst.numel()
    bounce = torch.empty(min(_CHUNK_BYTES, nbytes), dtype=torch.uint8, pin_memory=True)
    for at in range(0, nbytes, _CHUNK_BYTES):
        piece = bounce[: min(_CHUNK_BYTES, nbytes - at)]
        fill(piece, offset + at)
        # Synchronous: the next fill overwrites the bounce buffer.
        flat_dst[at : at + piece.numel()].copy_(piece)


def materialize(tensor: torch.Tensor) -> torch.Tensor:
    """A new CPU tensor holding ``tensor``'s bytes."""
    out = torch.empty_like(tensor)
    copy_from(out, tensor)
    return out


def equal(buffer: torch.Tensor, src: torch.Tensor) -> bool:
    """Whether CPU ``buffer`` holds ``src``'s bytes, block by block when ``src`` has a source."""
    found = _find(src)
    if found is None:
        return torch.equal(as_flat_bytes(buffer), as_flat_bytes(src))
    fill, offset = found
    flat = as_flat_bytes(buffer)
    nbytes = src.numel() * src.element_size()
    if flat.numel() != nbytes:
        return False
    block = torch.empty(min(_CHUNK_BYTES, nbytes), dtype=torch.uint8)
    for at in range(0, nbytes, _CHUNK_BYTES):
        piece = block[: min(_CHUNK_BYTES, nbytes - at)]
        fill(piece, offset + at)
        if not torch.equal(flat[at : at + piece.numel()], piece):
            return False
    return True


def byte_reader(tensor: torch.Tensor) -> Callable[[int, int], memoryview] | None:
    """``read(start, count)`` of ``tensor``'s bytes for :func:`~magi_compiler.utils.hash.compute_tensor_fingerprint`,
    so a source fills only the sampled blocks; None for an ordinary tensor."""
    found = _find(tensor)
    if found is None:
        return None
    fill, offset = found

    def read(start: int, count: int) -> memoryview:
        block = torch.empty(count, dtype=torch.uint8)
        fill(block, offset + start)
        return memoryview(block.numpy())

    return read
