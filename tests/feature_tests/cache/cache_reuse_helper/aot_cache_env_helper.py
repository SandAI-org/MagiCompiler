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

"""Subprocess worker for test_aot_cache_env.py: calls an AOT-compiled model once and reports the Triton cache dir a
custom op inside it ran under."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn

from magi_compiler import magi_compile
from magi_compiler.magi_backend.magi_compiler_base import MagiCompileState

TRITON_CACHE_DIRS: list[str | None] = []


@torch.library.custom_op("magi_test::aot_record_triton_cache_dir", mutates_args=())
def _record_triton_cache_dir(x: torch.Tensor) -> torch.Tensor:
    TRITON_CACHE_DIRS.append(os.environ.get("TRITON_CACHE_DIR"))
    return x.clone()


@_record_triton_cache_dir.register_fake
def _(x):
    return torch.empty_like(x)


@magi_compile(dynamic_arg_dims={"x": 0}, config_patch=lambda c: c.model_copy(update={"aot": True}))
class RecordingModule(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _record_triton_cache_dir(x * 2) + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    loaded = []
    load_artifacts = MagiCompileState.load_aot_compile_artifacts
    MagiCompileState.load_aot_compile_artifacts = lambda self: loaded.append(load_artifacts(self)) or loaded[-1]

    x = torch.randn(16, 8, device="cuda")
    out = RecordingModule()(x)
    args.output.write_text(
        json.dumps(
            {
                "aot_loaded": bool(any(loaded)),
                "correct": torch.allclose(out, x * 2 + 1),
                "triton_cache_dirs": sorted(set(TRITON_CACHE_DIRS), key=str),
            }
        )
    )


if __name__ == "__main__":
    main()
