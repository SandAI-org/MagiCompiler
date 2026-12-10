# Copyright (c) 2025 SandAI. All Rights Reserved.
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

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from magi_compiler.config import triton_cache_dump_path

_HELPER = Path(__file__).parent / "cache_reuse_helper" / "aot_cache_env_helper.py"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_aot_calls_run_under_the_triton_cache_of_their_compile(tmp_path: Path):
    """A compile builds its Triton kernels into MagiCompiler's Triton cache. AOT calls, the first one after a compile
    and every one after a load, must look them up there too, not in the caller's ``TRITON_CACHE_DIR``."""
    cache_root = tmp_path / "cache"
    env = {**os.environ, "MAGI_COMPILE_CACHE_ROOT_DIR": str(cache_root), "TRITON_CACHE_DIR": str(tmp_path / "caller")}
    runs = []
    for name in ("compile", "load"):
        output = tmp_path / f"{name}.json"
        proc = subprocess.run([sys.executable, str(_HELPER), "--output", str(output)], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"{name} process failed\nstderr:\n{proc.stderr}"
        runs.append(json.loads(output.read_text()))

    expected = [triton_cache_dump_path(str(cache_root)).as_posix()]
    compiled, loaded = runs
    assert compiled == {"aot_loaded": False, "correct": True, "triton_cache_dirs": expected}
    assert loaded == {"aot_loaded": True, "correct": True, "triton_cache_dirs": expected}
