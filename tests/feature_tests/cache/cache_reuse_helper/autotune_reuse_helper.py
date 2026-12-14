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

"""Subprocess worker for test_autotune_at_compile_time.py: calls a compiled pointwise model once and reports how many
Inductor kernels autotuned on that call."""

import argparse
import json

import torch
from torch._inductor.runtime.triton_heuristics import CachingAutotuner

from magi_compiler import magi_compile


@magi_compile(dynamic_arg_dims={"x": 0})
class Pointwise(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sin() * 2 + x.cos()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tuned = []
    benchmark_all_configs = CachingAutotuner.benchmark_all_configs

    def record(self, *args, **kwargs):
        tuned.append(self.fn.__name__)
        return benchmark_all_configs(self, *args, **kwargs)

    CachingAutotuner.benchmark_all_configs = record
    x = torch.randn(4096, 64, device="cuda", generator=torch.Generator("cuda").manual_seed(2026))
    out = Pointwise()(x)
    torch.cuda.synchronize()
    with open(args.output, "w") as f:
        json.dump({"tuned": tuned, "correct": torch.allclose(out, x.sin() * 2 + x.cos())}, f)


if __name__ == "__main__":
    main()
