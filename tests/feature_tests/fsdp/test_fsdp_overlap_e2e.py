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

"""End-to-end FSDP-overlap chain test: a small SimpleFSDP-sharded model through
``magi_compile`` with ``fsdp_config.enable_overlap`` -- exercising the whole
chain (redistribute lowering -> bucketing -> FsdpOverlapReorder) in one real compile.

Driven via a ``torchrun`` subprocess helper (fsdp_overlap_helper/e2e_helper.py); we
assert on stdout markers + returncode.

- SINGLE rank (world=1): chain runs, compiles, output matches eager.  (At world=1 the
  weights are Replicate() so there is nothing to gather -- this only proves the chain
  is wired and does not break the compile.)
- MULTI rank (world=2, needs >=2 GPUs): weights are real Shard(0) DTensors, so the
  graph has weight all-gathers -- the reorder pass actually repositions them (asserted
  via the backend's "repositioned N/M" INFO log).  This is the true full-chain test.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

_FSDP_E2E_HELPER_PATH = Path(__file__).parent / "fsdp_overlap_helper" / "e2e_helper.py"

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_torchrun = pytest.mark.skipif(shutil.which("torchrun") is None, reason="requires torchrun")


def _run_fsdp_e2e(nproc: int, cost_mode: str, port: str, backend: str = "inductor") -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = "info"  # so the backend's chain INFO logs are captured
    return subprocess.run(
        [
            "torchrun",
            f"--nproc_per_node={nproc}",
            f"--master_port={port}",
            str(_FSDP_E2E_HELPER_PATH),
            "--cost-mode",
            cost_mode,
            "--backend",
            backend,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


@requires_cuda
@requires_torchrun
def test_e2e_single_rank():
    """world=1: whole overlap chain compiles + runs + output matches eager."""
    process_result = _run_fsdp_e2e(1, "analytical", "29641")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-4000:]}"
    assert "E2E_COMPILED" in process_result.stdout, combined_log[-4000:]
    assert "E2E_PASS" in process_result.stdout, combined_log[-4000:]
    # the chain was actually invoked
    assert "FSDP fullgraph overlap" in combined_log, combined_log[-4000:]


@requires_cuda
@requires_torchrun
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_e2e_multi_rank_full_chain():
    """world=2: real Shard(0) weights -> the reorder repositions real weight
    all-gathers.  Asserts the full chain ran (no deadlock, output correct, and the
    reorder pass touched >=1 gather)."""
    process_result = _run_fsdp_e2e(2, "analytical", "29642")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-4000:]}"
    assert "E2E_PASS" in process_result.stdout, combined_log[-4000:]
    # the reorder pass ran on a graph WITH weight all-gathers (Shard(0) at world>1)
    assert "FSDP overlap reorder: repositioned" in combined_log, (
        "reorder pass did not run on any weight all-gather at world=2\n" + combined_log[-4000:]
    )


@requires_cuda
@requires_torchrun
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_e2e_multi_rank_profile_sync():
    """world=2 with profile_sync cost mode: exercises warm_and_sync's rank-lockstep
    real measurement path end to end."""
    process_result = _run_fsdp_e2e(2, "profile_sync", "29643")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-4000:]}"
    assert "E2E_PASS" in process_result.stdout, combined_log[-4000:]


@requires_cuda
@requires_torchrun
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs")
def test_e2e_multi_rank_eager_backend():
    """world=2 on the eager backend: the FX piece is priced in rank lockstep, the same
    bucketing merges gathers, and the same reorder places every merged launch.

    Whether a launch moves is the cost model's call: these gathers outlast the compute,
    so a launch can only start when the one before it is done, wherever it sits.
    """
    process_result = _run_fsdp_e2e(2, "profile_sync", "29644", backend="eager")
    combined_log = process_result.stdout + process_result.stderr
    assert process_result.returncode == 0, f"helper failed:\n{combined_log[-4000:]}"
    assert "E2E_PASS" in process_result.stdout, combined_log[-4000:]
    assert "shared ops measured in rank lockstep" in combined_log, combined_log[-4000:]
    buckets = re.search(r"FSDP auto bucket: (\d+) bucket\(s\) from \d+ weight gather\(s\); \d+ -> (\d+) launch", combined_log)
    assert buckets is not None and int(buckets.group(1)) > 0, combined_log[-4000:]
    placed = re.search(r"FSDP overlap reorder: repositioned \d+/(\d+)", combined_log)
    assert placed is not None and placed.group(1) == buckets.group(2), combined_log[-4000:]
