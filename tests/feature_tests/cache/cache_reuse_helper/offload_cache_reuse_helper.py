# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._dynamo.utils import counters

from magi_compiler import magi_compile
from magi_compiler.config import CudaGraphMode
from magi_compiler.magi_backend.magi_compiler_base import MagiCompileState
from magi_compiler.passes.weight_offload import get_global_host_weight_store
from magi_compiler.utils import compilation_counter

DEVICE = "cuda"
DTYPE = torch.bfloat16
HIDDEN = 256
BATCH = 4


class TinyOffloadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _patch_offload(cfg, *, fsdp: bool, cost_mode: str, aot: bool):
    cfg.aot = aot
    cfg.offload_config.graph_weight_offload = True
    cfg.offload_config.offload_min_shard_mib = 0
    cfg.offload_config.offload_max_device_weight_mib = 4
    cfg.offload_config.offload_h2d_bandwidth_gbps = 20.0
    cfg.fsdp_config.enable_overlap = fsdp
    cfg.fsdp_config.cost_mode = cost_mode
    cfg.cudagraph_mode = CudaGraphMode.NONE
    cfg.disable_graph_split = True
    return cfg


def _record_aot_loads() -> list[bool]:
    """Whether each AOT artifact load hit, appended as the states try them."""
    loaded = []
    load = MagiCompileState.load_aot_compile_artifacts

    def recording_load(state):
        loaded.append(bool(load(state)))
        return loaded[-1]

    MagiCompileState.load_aot_compile_artifacts = recording_load
    return loaded


def _bind_unrelated_weight() -> None:
    """Bind a weight of another layout to the host store first, so the model's weights take other slots."""
    store = get_global_host_weight_store()
    device_standin = torch.empty(3, device=DEVICE, dtype=torch.float32)
    host_buffer = store.reserve_host_buffer(tuple(device_standin.shape), device_standin.dtype, parameter_name="unrelated")
    host_buffer.zero_()
    device_standin.untyped_storage().resize_(0)
    store.bind_host_buffer(host_buffer, device_standin, parameter_name="unrelated")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--distributed", action="store_true", help="join the torchrun WORLD with an unsharded model")
    parser.add_argument("--cost-mode", choices=["profile_sync", "analytical"], default=None)
    parser.add_argument("--aot", action="store_true")
    parser.add_argument("--bind-unrelated-weight-first", action="store_true")
    args = parser.parse_args()
    is_distributed = args.fsdp or args.distributed
    cost_mode = args.cost_mode or ("profile_sync" if args.fsdp else "analytical")

    if is_distributed:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("cpu:gloo,cuda:nccl", timeout=timedelta(seconds=60))
    else:
        # A plain single-GPU model: offload scheduling must not need a process group.
        assert not dist.is_initialized()

    aot_loaded = _record_aot_loads()
    if args.bind_unrelated_weight_first:
        _bind_unrelated_weight()
    torch._dynamo.reset()
    torch.manual_seed(2026)
    weight = torch.randn(HIDDEN, HIDDEN, dtype=DTYPE)
    torch.manual_seed(7)
    x_cpu = torch.randn(BATCH, HIDDEN, dtype=DTYPE)

    with torch.device("meta"):
        model = TinyOffloadNet()
        model.to(DTYPE)
    if args.fsdp:
        from torch.distributed.device_mesh import init_device_mesh
        from torchtitan.experiments.simple_fsdp.simple_fsdp import data_parallel

        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
        model = data_parallel(model, mesh, mode="fully_shard", ac_mode="full")
    model = magi_compile(
        model,
        dynamic_arg_dims={"x": 0},
        config_patch=partial(_patch_offload, fsdp=args.fsdp, cost_mode=cost_mode, aot=args.aot),
        model_tag="offload_cache",
    )
    model.to_empty(device=DEVICE)
    with torch.no_grad():
        if args.fsdp:
            local_weight = next(model.parameters())._local_tensor
            local_weight.copy_(weight.chunk(dist.get_world_size())[dist.get_rank()])
        else:
            model.fc.weight.copy_(weight)
    # Loaded: this move hands the staged weights over.
    model.to(DEVICE)

    x = x_cpu.to(device=DEVICE)
    with torch.no_grad():
        out = model(x)
        expected = torch.nn.functional.linear(x, weight.to(device=DEVICE))
    torch.testing.assert_close(out, expected)

    payload = {
        "shape": list(out.shape),
        "sum": float(out.float().sum().item()),
        "mean": float(out.float().mean().item()),
        "weight_count": get_global_host_weight_store().weight_count(),
        "resident_bytes": get_global_host_weight_store().resident_bytes(),
        "fx_graph_cache_hits": counters["inductor"]["fxgraph_cache_hit"],
        "fx_graph_cache_misses": counters["inductor"]["fxgraph_cache_miss"],
        "autograd_cache_hits": counters["aot_autograd"]["autograd_cache_hit"],
        "inductor_compiles": compilation_counter.num_inductor_compiles,
        "eager_compiles": compilation_counter.num_eager_compiles,
        "artifacts_saved": compilation_counter.num_compiled_artifacts_saved,
        "aot_loaded": any(aot_loaded),
    }
    output_path = Path(args.output)
    if is_distributed:
        output_path = output_path.with_suffix(f".rank{dist.get_rank()}.json")
    with output_path.open("w") as f:
        json.dump(payload, f)
    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
