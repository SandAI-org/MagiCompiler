# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_assert_cache_hit_succeeds_with_restart_analysis(tmp_path: Path):
    """A bake whose compile restarted for its floats passes a verify under assert_cache_hit: the verify's one
    trace starts from those floats and loads the artifact.

      process-1  — compile (bake): warms the cache, encounters RestartAnalysis
      process-2  — load with MAGI_COMPILE_ASSERT_CACHE_HIT=1 (verify)
    """
    helper_path = Path(__file__).parent / "cache_reuse_helper" / "restart_analysis_cache_helper.py"
    cache_root = tmp_path / "cache"
    out_bake = tmp_path / "bake.json"
    out_verify = tmp_path / "verify.json"

    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = "info"
    env["MAGI_COMPILE_CACHE_ROOT_DIR"] = str(cache_root)

    # ── Process 1: bake (warm cache) ──────────────────────────────────
    cmd_bake = [sys.executable, str(helper_path), "--output", str(out_bake)]
    p_bake = subprocess.run(cmd_bake, env=env, capture_output=True, text=True)
    assert p_bake.returncode == 0, f"bake process failed\nstdout:\n{p_bake.stdout}\nstderr:\n{p_bake.stderr}"
    assert (
        "standalone_compile raised RestartAnalysis" in p_bake.stderr
    ), "bake process did not encounter RestartAnalysis — test precondition violated"

    # ── Process 2: verify (assert_cache_hit) ──────────────────────────
    verify_env = {**env, "MAGI_COMPILE_ASSERT_CACHE_HIT": "1"}
    cmd_verify = [sys.executable, str(helper_path), "--output", str(out_verify)]
    p_verify = subprocess.run(cmd_verify, env=verify_env, capture_output=True, text=True)

    assert p_verify.returncode == 0, (
        f"verify (assert_cache_hit) failed after a bake that restarted.\n" f"stderr:\n{p_verify.stderr}"
    )

    # Sanity-check: outputs should be numerically close
    payload_bake = json.loads(out_bake.read_text())
    payload_verify = json.loads(out_verify.read_text())
    assert payload_verify["shape"] == payload_bake["shape"]
    assert abs(payload_bake["sum"] - payload_verify["sum"]) < 1e-2


HELPER = Path(__file__).parent / "cache_reuse_helper" / "restart_analysis_cache_helper.py"


def _run_helper(
    tmp_path: Path, name: str, *args: str, assert_cache_hit: bool = False
) -> tuple[subprocess.CompletedProcess, dict]:
    """One helper process on the cache under ``tmp_path``, as a bake or a deploy that loads it is."""
    env = {**os.environ, "MAGI_LOGGING_LEVEL": "info", "MAGI_COMPILE_CACHE_ROOT_DIR": str(tmp_path / "cache")}
    if assert_cache_hit:
        env["MAGI_COMPILE_ASSERT_CACHE_HIT"] = "1"
    output = tmp_path / f"{name}.json"
    proc = subprocess.run(
        [sys.executable, str(HELPER), "--output", str(output), *args], env=env, capture_output=True, text=True
    )
    return proc, json.loads(output.read_text()) if output.exists() else {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_assert_cache_hit_loads_a_model_after_another_model_restarted_in_the_same_process(tmp_path: Path):
    """Bakes compile one model each, a deploy compiles both in one process: the first model's restart must not keep
    its float specialized into the second's trace, which then names the same float."""
    for tag in "ab":
        bake, _ = _run_helper(tmp_path, f"bake_{tag}", "--tags", tag)
        assert bake.returncode == 0, bake.stderr

    verify, payload = _run_helper(tmp_path, "verify", "--tags", "a,b", assert_cache_hit=True)
    assert verify.returncode == 0, verify.stderr
    assert "standalone_compile raised RestartAnalysis" not in verify.stderr, verify.stderr
    names = payload["float_specializations"]
    assert names[: len(names) // 2] == names[len(names) // 2 :], "the models name different floats"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_cold_compile_traces_once_when_the_trace_fixed_its_floats(tmp_path: Path):
    """LayerNorm's eps is fixed while Dynamo traces, so the first trace drops it as an input: no restart, and a deploy
    loads what the bake wrote."""
    bake, payload = _run_helper(tmp_path, "bake", "--no-clamp")
    assert bake.returncode == 0, bake.stderr
    assert "standalone_compile raised RestartAnalysis" not in bake.stderr, bake.stderr
    assert payload["float_specializations"], "LayerNorm's eps was not specialized"

    verify, _ = _run_helper(tmp_path, "verify", "--no-clamp", assert_cache_hit=True)
    assert verify.returncode == 0, verify.stderr
