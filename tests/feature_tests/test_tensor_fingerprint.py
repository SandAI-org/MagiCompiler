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

"""Unit tests for compute_tensor_fingerprint."""

import ctypes
import mmap
import os
import sys

import torch

from magi_compiler.utils.hash import compute_tensor_fingerprint


def test_fingerprint_identical_tensors():
    """Two tensors with the same seed produce the same fingerprint."""
    torch.manual_seed(42)
    t1 = torch.randn(4, 8, dtype=torch.bfloat16)
    torch.manual_seed(42)
    t2 = torch.randn(4, 8, dtype=torch.bfloat16)

    assert compute_tensor_fingerprint(t1) == compute_tensor_fingerprint(t2)


def test_fingerprint_different_tensors():
    """Two tensors with different seeds produce different fingerprints."""
    torch.manual_seed(42)
    t1 = torch.randn(4, 8, dtype=torch.bfloat16)
    torch.manual_seed(123)
    t2 = torch.randn(4, 8, dtype=torch.bfloat16)

    assert compute_tensor_fingerprint(t1) != compute_tensor_fingerprint(t2)


def test_fingerprint_detects_single_element_change():
    """Changing one element changes the fingerprint (small tensors are hashed whole)."""
    torch.manual_seed(42)
    w = torch.randn(4, 8, dtype=torch.bfloat16)
    changed = w.clone()
    changed[2, 3] += 1.0

    assert compute_tensor_fingerprint(w) != compute_tensor_fingerprint(changed)


def test_fingerprint_samples_the_middle_of_large_tensors():
    """Large tensors equal at both ends but different in between still differ."""
    a = torch.zeros(1 << 20, dtype=torch.bfloat16)
    b = a.clone()
    b[1000:-1000] = 1.0

    assert compute_tensor_fingerprint(a) != compute_tensor_fingerprint(b)
    assert compute_tensor_fingerprint(a) == compute_tensor_fingerprint(a.clone())
    assert compute_tensor_fingerprint(a) != compute_tensor_fingerprint(a.view(1024, 1024))


def test_fingerprint_touches_bounded_pages_on_file_mmap(tmp_path):
    """Block sampling must touch O(1) OS pages on a large file-backed mmap tensor."""
    if sys.platform != "linux":
        return
    page_size = os.sysconf("SC_PAGE_SIZE")
    size = 16 << 20
    backing = tmp_path / "weights.bin"
    with open(backing, "wb") as handle:
        handle.write(bytes(size))
        handle.flush()
        os.fsync(handle.fileno())
    fd = os.open(backing, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
        mm = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    try:
        tensor = torch.frombuffer(mm, dtype=torch.uint8)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
        libc.mincore.restype = ctypes.c_int
        num_pages = size // page_size
        vec = (ctypes.c_ubyte * num_pages)()
        assert libc.mincore(ctypes.c_void_p(tensor.data_ptr()), ctypes.c_size_t(size), vec) == 0
        before_pages = sum(1 for entry in vec if entry & 1)
        if before_pages > num_pages // 2:
            # Filesystem (e.g. tmpfs) ignores POSIX_FADV_DONTNEED; cannot measure fault count.
            return
        digest = compute_tensor_fingerprint(tensor)
        assert len(digest) == 32
        assert libc.mincore(ctypes.c_void_p(tensor.data_ptr()), ctypes.c_size_t(size), vec) == 0
        faulted_pages = sum(1 for entry in vec if entry & 1) - before_pages
        # Linux readahead can pull a few contiguous pages per block, still far below 4096 scattered pages.
        assert faulted_pages < 256, f"expected bounded page faults, got {faulted_pages}/{num_pages} faulted pages"
    finally:
        del tensor
        mm.close()
