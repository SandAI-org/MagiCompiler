# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_HELPER = Path(__file__).parent / "cache_reuse_helper" / "aot_offload_scalar_helper.py"


def _run(tmp_path: Path, name: str, model: str, env: dict[str, str]) -> dict:
    """The helper's events in a process that runs *model*, written to ``{name}.json``."""
    output = tmp_path / f"{name}.json"
    cmd = [sys.executable, str(_HELPER), "--output", str(output), "--model", model]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"{name} process failed\nstderr:\n{proc.stderr}"
    return json.loads(output.read_text())


def _compile_then_load(tmp_path: Path, model: str, **env: str) -> list[dict]:
    """The helper's events in a process that AOT-compiles *model*, then in one that loads it."""
    env = {**os.environ, "MAGI_COMPILE_CACHE_ROOT_DIR": str(tmp_path / "cache"), **env}
    return [_run(tmp_path, name, model, env) for name in ("compile", "load")]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_aot_offload_keeps_python_scalar_inputs_on_cpu(tmp_path: Path):
    """An AOT compile reaches the backend after Dynamo deleted its ``grapharg`` meta, and AOT artifacts drop node meta.
    Lifted Python scalars must still stay on CPU there: on CUDA the compile failed (``aten._local_scalar_dense``) and
    fell back to JIT with a warning, so nothing was saved and every process compiled from scratch."""
    compiled, loaded = _compile_then_load(tmp_path, "float_attribute", MAGI_COMPILE_OFFLOAD_CONFIG__MODEL_CPU_OFFLOAD="1")
    assert compiled == {"aot_compile_error": None, "aot_loaded": False, "correct": True}
    assert loaded == {"aot_compile_error": None, "aot_loaded": True, "correct": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_aot_compiles_and_loads_a_functools_wraps_forward(tmp_path: Path):
    """``aot_compile_fullgraph`` bound the inputs to the wrapped function's parameters but traced the wrapper's
    ``*args, **kwargs``: "Attempted to read undefined local variable", then a JIT fallback that saved nothing."""
    compiled, loaded = _compile_then_load(tmp_path, "wrapped_forward")
    assert compiled == {"aot_compile_error": None, "aot_loaded": False, "correct": True}
    assert loaded == {"aot_compile_error": None, "aot_loaded": True, "correct": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_aot_replay_without_its_backend_cache_compiles_again(tmp_path: Path):
    """A replay whose backend cache is gone has to compile, and the Python float makes that compile restart, which
    only Dynamo can retrace: the replay compiles the entry again instead of failing."""
    env = {**os.environ, "MAGI_COMPILE_CACHE_ROOT_DIR": str(tmp_path / "cache")}
    _run(tmp_path, "compile", "float_attribute", env)
    shutil.rmtree(tmp_path / "cache" / "magi_cache")

    loaded = _run(tmp_path, "load", "float_attribute", env)
    assert loaded["correct"] and loaded["aot_compile_error"] is None
    assert (tmp_path / "cache" / "magi_cache").exists()
