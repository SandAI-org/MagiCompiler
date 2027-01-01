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

"""Unit tests for the SimpleFSDP weight redistribute lowering pass
(``magi_compiler.passes.fsdp_overlap.lower_prim_redistribute_to_collectives``).

The pass matches a redistribute + to_local pair whose input is a weight
placeholder carrying a ``Shard(0)`` DTensor ``example_value``, and rewrites it
into explicit ``all_gather_into_tensor`` + ``wait_tensor``.  Dynamo emits that
pair in two shapes -- ``prim_redistribute`` / ``prim_to_local`` call_functions
through torch 2.9, plain ``redistribute`` / ``to_local`` call_methods from 2.12 --
and both are covered here, because a shape the pass fails to match produces no
error, just an un-lowered graph.  Neither shape can be constructed by calling
into torch, so the graphs are synthetic, with REAL 1-rank DTensor metas.

Uses a 1-rank process group + device mesh (GPU required).
"""

import os

import pytest
import torch
import torch.fx as fx

from magi_compiler.utils.device import is_gpu_available

requires_cuda = pytest.mark.skipif(not is_gpu_available(), reason="requires a CUDA-like accelerator")


@pytest.fixture(scope="module")
def dist_1rank():
    """A single-rank process group + cuda device mesh (module-scoped)."""
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29661")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    created = False
    if not dist.is_initialized():
        backend = "nccl" if is_gpu_available() else "gloo"
        dist.init_process_group(backend)
        created = True
    torch.cuda.set_device(0)
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cuda", (1,))
    yield mesh
    if created:
        dist.destroy_process_group()


# named functions whose __name__ is EXACTLY "prim_redistribute" / "prim_to_local"
# (the pass matches node.target.__name__ against those strings).
def _make_prim(name):
    def f(x):
        return x

    f.__name__ = name
    return f


prim_redistribute = _make_prim("prim_redistribute")
prim_to_local = _make_prim("prim_to_local")


def _build_redistribute_graph(mesh, weight_name, dtype=torch.bfloat16, rows=8, cols=4):
    """weight(Shard0 DTensor) -> prim_redistribute(Replicate) -> prim_to_local -> out."""
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    full = torch.randn(rows, cols, device="cuda", dtype=dtype)
    sharded = distribute_tensor(full, mesh, [Shard(0)])
    replicated = distribute_tensor(full, mesh, [Replicate()])

    g = fx.Graph()
    w = g.placeholder(weight_name)
    w.meta["example_value"] = sharded
    rd = g.call_function(prim_redistribute, (w,))
    rd.meta["example_value"] = replicated
    tl = g.call_function(prim_to_local, (rd,))
    tl.meta["example_value"] = replicated._local_tensor
    g.output((tl,))
    return fx.GraphModule(torch.nn.Module(), g)


def _build_method_redistribute_graph(mesh, weight_name, *, forward_dtype=None, dtype=torch.bfloat16, rows=8, cols=4):
    """The same chain in the shape Dynamo emits from torch 2.12 on.

    There is no on-the-fly prim anymore: the method call itself is traced, and the
    placements and dtypes that used to live in the prim's closure ride along in
    ``kwargs``.  A pass that only knows the older shape leaves this graph
    un-lowered, and the only symptom is a copy-engine rewrite that finds nothing.
    """
    from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor

    full = torch.randn(rows, cols, device="cuda", dtype=dtype)
    sharded = distribute_tensor(full, mesh, [Shard(0)])
    replicated = distribute_tensor(full, mesh, [Replicate()])

    g = fx.Graph()
    w = g.placeholder(weight_name)
    w.meta["example_value"] = sharded
    rd = g.call_method(
        "redistribute", (w,), {"placements": [Replicate()], "forward_dtype": forward_dtype, "backward_dtype": None}
    )
    rd.meta["example_value"] = replicated
    tl = g.call_method("to_local", (rd,), {"grad_placements": [Partial()]})
    tl.meta["example_value"] = replicated._local_tensor
    g.output((tl,))
    return fx.GraphModule(torch.nn.Module(), g)


_ALL_GATHER_OP = torch.ops._c10d_functional.all_gather_into_tensor.default
_WAIT_TENSOR_OP = torch.ops._c10d_functional.wait_tensor.default
_TO_COPY = torch.ops.aten._to_copy.default


def _targets(gm):
    return [n.target for n in gm.graph.nodes if n.op == "call_function"]


@requires_cuda
def test_lowering_rewrites_shard0_weight(dist_1rank):
    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    gm = _build_redistribute_graph(dist_1rank, "model_fc1_weight_parameter")
    n = lower_prim_redistribute_to_collectives(gm)

    assert n == 1, "one Shard(0) weight redistribute should be lowered"
    targets = _targets(gm)
    assert _ALL_GATHER_OP in targets
    assert _WAIT_TENSOR_OP in targets
    # the prims are gone, replaced by explicit collectives
    assert prim_redistribute not in targets and prim_to_local not in targets
    # the gather is tagged so the bucketing pass can find it
    from magi_compiler.passes.fsdp_overlap import is_weight_ag

    tagged = [x for x in gm.graph.nodes if is_weight_ag(x)]
    assert len(tagged) == 1


@requires_cuda
def test_lowering_skips_non_weight_input(dist_1rank):
    """A redistribute whose input placeholder is NOT weight-named is left untouched."""
    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    gm = _build_redistribute_graph(dist_1rank, "some_activation")  # not weight/param/bias
    n = lower_prim_redistribute_to_collectives(gm)
    assert n == 0
    targets = _targets(gm)
    assert _ALL_GATHER_OP not in targets
    assert prim_redistribute in targets  # untouched


@requires_cuda
def test_lowering_rewrites_method_shaped_redistribute(dist_1rank):
    """The 2.12+ shape must lower exactly like the prim one, marked gather included."""
    from magi_compiler.passes.fsdp_overlap import is_weight_ag, lower_prim_redistribute_to_collectives

    gm = _build_method_redistribute_graph(dist_1rank, "model_fc1_weight_parameter")
    assert lower_prim_redistribute_to_collectives(gm) == 1

    targets = _targets(gm)
    assert _ALL_GATHER_OP in targets and _WAIT_TENSOR_OP in targets
    methods = [n.target for n in gm.graph.nodes if n.op == "call_method"]
    assert "redistribute" not in methods  # consumed; only the to_local of the shard is left
    assert len([x for x in gm.graph.nodes if is_weight_ag(x)]) == 1


@requires_cuda
def test_lowering_reads_forward_dtype_from_method_kwargs(dist_1rank):
    """Mixed precision is a kwarg on the method node, not a closure variable: miss
    it and the gather moves the shard in its stored dtype, silently."""
    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    gm = _build_method_redistribute_graph(dist_1rank, "layer_weight", forward_dtype=torch.float32)
    assert lower_prim_redistribute_to_collectives(gm) == 1

    cast = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _TO_COPY]
    assert len(cast) == 1
    assert cast[0].kwargs["dtype"] is torch.float32
    ag = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _ALL_GATHER_OP]
    assert ag[0].args[0] is cast[0]  # the gather moves the cast shard, not the stored one


@requires_cuda
def test_a_one_rank_mesh_in_a_multi_rank_job_reads_its_local_shard(dist_1rank, monkeypatch):
    """Expert parallelism as wide as the job leaves each expert mesh one rank.

    That shard is the whole weight, so there is nothing to gather: the gather would
    be a device copy of the full weight, priced by the bucketing as if it were a
    collective.  The cast still runs, and nothing is tagged as a weight gather.
    """
    import torch.distributed as dist

    from magi_compiler.passes.fsdp_overlap import is_weight_ag, lower_prim_redistribute_to_collectives

    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 8)
    gm = _build_method_redistribute_graph(dist_1rank, "layer_weight", forward_dtype=torch.float32)
    assert lower_prim_redistribute_to_collectives(gm) == 0

    targets = _targets(gm)
    assert _ALL_GATHER_OP not in targets and _WAIT_TENSOR_OP not in targets
    assert not any(is_weight_ag(n) for n in gm.graph.nodes)
    methods = [n.target for n in gm.graph.nodes if n.op == "call_method"]
    assert "redistribute" not in methods and methods.count("to_local") == 1

    (out,) = [n for n in gm.graph.nodes if n.op == "output"][0].args[0]
    assert out.target is _TO_COPY and out.kwargs["dtype"] is torch.float32
    assert out.args[0].op == "call_method" and out.args[0].target == "to_local"


@requires_cuda
def test_lowering_records_shard_evenness_on_the_gather(dist_1rank):
    """The gather carries whether its ``Shard(0)`` divides evenly.

    This is the flag the copy-engine rewrite and the bucketing read to decide the
    transport, and it has to be present: a missing key reads as falsy, i.e. "even",
    which is exactly the wrong default.  It is computed from F and world, so it is the
    same on every rank -- unlike the local shard length, which is what makes the pad
    appear on the trailing ranks only.
    """
    from magi_compiler.passes.fsdp_overlap import UNEVEN_SHARD, lower_prim_redistribute_to_collectives

    gm = _build_redistribute_graph(dist_1rank, "layer_weight", rows=8)
    assert lower_prim_redistribute_to_collectives(gm) == 1

    ag = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _ALL_GATHER_OP]
    assert UNEVEN_SHARD in ag[0].meta
    assert ag[0].meta[UNEVEN_SHARD] is False  # 8 rows over a 1-rank mesh


@requires_cuda
def test_lowering_gather_and_wait_are_separate_nodes(dist_1rank):
    """Launch and wait must be DISTINCT nodes (so the reorder can move the launch
    independently of the wait) -- the whole point of lowering."""
    from magi_compiler.passes.fsdp_overlap import lower_prim_redistribute_to_collectives

    gm = _build_redistribute_graph(dist_1rank, "layer_weight")
    lower_prim_redistribute_to_collectives(gm)
    ag = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _ALL_GATHER_OP]
    wait = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _WAIT_TENSOR_OP]
    assert len(ag) == 1 and len(wait) == 1
    assert wait[0].args[0] is ag[0]  # wait consumes the gather's output
