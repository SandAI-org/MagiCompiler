# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compile-cache reuse when ``graph_weight_offload`` is on.

The artifact bakes process-local host-pool slots.  A sidecar records which
weight each integer referred to; a later process remaps those integers onto
the slots it minted.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from magi_compiler.config import CompileConfig
from magi_compiler.magi_backend.magi_backend import CompilerManager
from magi_compiler.passes.weight_offload.cache.offload_cache import OffloadCache
from magi_compiler.passes.weight_offload.cache.slot_table import (
    collect_host_slot_table,
    match_host_slot_tables,
    refresh_resident_flags,
    slot_identity,
)
from magi_compiler.passes.weight_offload.node_meta import mark_host_slot

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def reset_host_weight_store():
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    get_global_host_weight_store().reset()
    yield
    get_global_host_weight_store().reset()


def _slot_metadata(name, shape, dtype="torch.bfloat16", nbytes=32, resident=False):
    return {"name": name, "shape": shape, "dtype": dtype, "nbytes": nbytes, "resident": resident}


def test_match_host_slot_tables_remaps_when_identities_agree():
    sidecar = {7: _slot_metadata("layers.0.w", (8, 4)), 8: _slot_metadata("layers.1.w", (4, 4))}
    current = {0: _slot_metadata("layers.0.w", (8, 4)), 1: _slot_metadata("layers.1.w", (4, 4))}
    assert match_host_slot_tables(sidecar, current) == {7: 0, 8: 1}


def test_match_host_slot_tables_rejects_a_name_set_mismatch():
    sidecar = {0: _slot_metadata("layers.0.w", (8, 4))}
    current = {0: _slot_metadata("layers.0.w", (8, 4)), 1: _slot_metadata("layers.1.w", (4, 4))}
    assert match_host_slot_tables(sidecar, current) is None


def test_match_host_slot_tables_rejects_duplicate_identities():
    sidecar = {0: _slot_metadata("tied", (2, 2)), 1: _slot_metadata("tied", (2, 2))}
    current = {0: _slot_metadata("tied", (2, 2))}
    assert match_host_slot_tables(sidecar, current) is None


def test_slot_identity_uses_name_and_layout():
    assert slot_identity(_slot_metadata("w", (2, 2))) == ("w", (2, 2), "torch.bfloat16")
    assert slot_identity(_slot_metadata("w", (2, 2))) != slot_identity(_slot_metadata("w", (2, 3)))


@pytest.mark.parametrize(
    "sidecar",
    [
        {0: {"name": "w"}},
        {0: _slot_metadata("w", None)},
        {0: _slot_metadata("w", (2, -1))},
        {0: _slot_metadata("w", (2, 2), dtype=None)},
        {0: _slot_metadata("w", (2, 2), nbytes="32")},
        {0: _slot_metadata("w", (2, 2), resident="False")},
        {0: _slot_metadata("w", (2, 2)), "0": _slot_metadata("other", (2, 2))},
    ],
    ids=[
        "missing-field",
        "missing-shape",
        "negative-dimension",
        "invalid-dtype",
        "invalid-bytes",
        "invalid-resident",
        "duplicate-slot",
    ],
)
def test_invalid_sidecar_entries_are_cache_misses(tmp_path, sidecar):
    """Malformed fields must miss before slot matching or restoring any resident storage."""
    cache = _make_offload_cache(tmp_path)
    cache.host_slots_path.write_text(repr(sidecar))
    assert cache.prepare_graph_replay(fx.symbolic_trace(nn.Identity())) == "offload host_slots sidecar missing"
    assert not cache.can_replay_artifact()


def test_sidecar_normalizes_slot_ids_and_shapes_at_load(tmp_path):
    cache = _make_offload_cache(tmp_path)
    metadata = _slot_metadata("w", [2, 2])
    del metadata["resident"]
    cache.host_slots_path.write_text(repr({"7": metadata}))
    assert cache._load_sidecar() == {7: _slot_metadata("w", (2, 2))}


@requires_cuda
def test_collect_and_refresh_read_the_live_pool():
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    device_standin = torch.randn(16, 8, device="cuda", dtype=torch.bfloat16)
    host_buffer = get_global_host_weight_store().reserve_host_buffer(
        tuple(device_standin.shape), device_standin.dtype, parameter_name="layers.0.w"
    )
    host_buffer.copy_(device_standin.detach())
    device_standin.untyped_storage().resize_(0)
    slot = get_global_host_weight_store().bind_host_buffer(host_buffer, device_standin, parameter_name="layers.0.w")

    g = fx.Graph()
    node = g.placeholder("L_self_modules_layers_0_parameters_weight_")
    mark_host_slot(node, slot)
    g.output((node,))
    gm = fx.GraphModule(nn.Module(), g)

    root = nn.Module()
    root.graph = object()  # An unrelated attribute must not hide the nested FX graph.
    root.add_module("compiled", gm)
    table = collect_host_slot_table(root)
    assert table == collect_host_slot_table(gm)
    assert set(table) == {slot}
    assert table[slot]["name"] == "layers.0.w"
    assert table[slot]["shape"] == (16, 8)
    assert table[slot]["resident"] is False

    get_global_host_weight_store().make_weights_resident([slot])
    refreshed = refresh_resident_flags(table)
    assert refreshed[slot]["resident"] is True


def test_disabled_offload_cache_is_a_noop(tmp_path: Path):
    cache = OffloadCache(enabled=False)
    cache.initialize(tmp_path)

    assert cache.can_replay_artifact()
    assert cache.can_store_artifact()
    assert cache._cached_to_current_slots is None
    cache.save_slot_sidecar()
    assert cache.host_slots_path is not None
    assert not cache.host_slots_path.exists()


def _make_offload_cache(tmp_path: Path) -> OffloadCache:
    cache = OffloadCache(enabled=True)
    cache.initialize(tmp_path)
    return cache


@pytest.mark.parametrize("replace_fails", [False, True])
def test_sidecar_replacement_preserves_old_contents_until_commit(tmp_path, monkeypatch, replace_fails):
    """A failed sidecar update must leave the previous file intact and remove the temporary file."""
    cache = _make_offload_cache(tmp_path)
    previous_contents = repr({7: _slot_metadata("previous_weight", (2, 2))})
    cache.host_slots_path.write_text(previous_contents)
    replace_path = Path.replace

    def inspect_replacement(source, destination):
        assert source.parent == destination.parent
        assert ast.literal_eval(source.read_text()) == {}
        assert destination.read_text() == previous_contents
        if replace_fails:
            raise OSError("simulated replacement failure")
        return replace_path(source, destination)

    monkeypatch.setattr(Path, "replace", inspect_replacement)
    if replace_fails:
        with pytest.raises(OSError, match="simulated replacement failure"):
            cache.save_slot_sidecar()
        assert cache.host_slots_path.read_text() == previous_contents
    else:
        cache.save_slot_sidecar()
        assert ast.literal_eval(cache.host_slots_path.read_text()) == {}
    assert list(tmp_path.iterdir()) == [cache.host_slots_path]


def _make_offload_manager(tmp_path: Path) -> CompilerManager:
    conf = CompileConfig()
    conf.offload_config.graph_weight_offload = True
    compiler_manager = CompilerManager(conf)
    compiler_manager.initialize_cache(tmp_path)
    return compiler_manager


def _make_slot_tagged_graph(slot: int) -> fx.GraphModule:
    g = fx.Graph()
    node = g.placeholder("w")
    mark_host_slot(node, slot)
    g.output((node,))
    return fx.GraphModule(nn.Module(), g)


def _park_test_weight(name: str = "w", shape=(8, 8)):
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    device_standin = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    host_buffer = get_global_host_weight_store().reserve_host_buffer(
        tuple(device_standin.shape), device_standin.dtype, parameter_name=name
    )
    host_buffer.copy_(device_standin.detach())
    device_standin.untyped_storage().resize_(0)
    slot = get_global_host_weight_store().bind_host_buffer(host_buffer, device_standin, parameter_name=name)
    return slot, device_standin


@requires_cuda
@pytest.mark.parametrize("peer_sidecar_miss", [False, True])
def test_residents_restore_only_after_all_required_sidecars_match(tmp_path: Path, monkeypatch, peer_sidecar_miss):
    """A peer's miss must veto residency restoration and slot remapping even when this sidecar matches."""
    from magi_compiler.passes.transfer_overlap import rank_sync
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slot, device_standin = _park_test_weight()
    sidecar = {
        99: {
            "name": "w",
            "shape": (8, 8),
            "dtype": str(device_standin.dtype),
            "nbytes": get_global_host_weight_store().slot_bytes(slot),
            "resident": True,
        }
    }
    cache = _make_offload_cache(tmp_path)
    cache.host_slots_path.write_text(repr(sidecar))

    def any_rank_missed(local_miss):
        assert not local_miss
        return peer_sidecar_miss

    monkeypatch.setattr(rank_sync, "any_rank_has_flag", any_rank_missed)
    reason = cache.prepare_graph_replay(_make_slot_tagged_graph(slot), sync_across_ranks=True)
    assert (reason is not None) == peer_sidecar_miss
    assert cache.can_replay_artifact() == (not peer_sidecar_miss)
    assert cache.can_store_artifact() == peer_sidecar_miss
    assert cache._cached_to_current_slots == (None if peer_sidecar_miss else {99: slot})
    assert get_global_host_weight_store().is_resident(slot) == (not peer_sidecar_miss)


@requires_cuda
def test_bind_misses_without_sidecar(tmp_path: Path):
    slot, _ = _park_test_weight()
    cache = _make_offload_cache(tmp_path)

    assert "sidecar missing" in cache.prepare_graph_replay(_make_slot_tagged_graph(slot))
    assert not cache.can_replay_artifact()
    assert cache.can_store_artifact()
    assert cache._cached_to_current_slots is None


@requires_cuda
def test_save_writes_host_slots_sidecar(tmp_path: Path):
    slot, _ = _park_test_weight()
    cache = _make_offload_cache(tmp_path)
    assert cache.prepare_graph_replay(_make_slot_tagged_graph(slot)) is not None
    cache.save_slot_sidecar()

    raw = ast.literal_eval(cache.host_slots_path.read_text())
    assert raw[slot]["name"] == "w"
    assert tuple(raw[slot]["shape"]) == (8, 8)
    assert raw[slot]["resident"] is False


@requires_cuda
def test_replay_does_not_rewrite_sidecar(tmp_path: Path):
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slot, device_standin = _park_test_weight()
    sidecar = {
        3: {
            "name": "w",
            "shape": (8, 8),
            "dtype": str(device_standin.dtype),
            "nbytes": get_global_host_weight_store().slot_bytes(slot),
            "resident": False,
        }
    }
    cache = _make_offload_cache(tmp_path)
    cache.host_slots_path.write_text(repr(sidecar))
    assert cache.prepare_graph_replay(_make_slot_tagged_graph(slot)) is None
    cache.save_slot_sidecar()
    assert ast.literal_eval(cache.host_slots_path.read_text()) == sidecar


@requires_cuda
def test_bind_miss_drops_compile_indices(tmp_path: Path):
    from magi_compiler.magi_backend._cache_data_cls import CacheEntry, CacheHandle

    slot, _ = _park_test_weight()
    compiler_manager = _make_offload_manager(tmp_path)
    compiler_manager.cache[CacheEntry(None, 0, "inductor_standalone")] = CacheHandle("k", str(tmp_path))
    compiler_manager.bind_offload_cache(_make_slot_tagged_graph(slot), sync_across_ranks=False)

    assert compiler_manager.cache == {}
    assert not compiler_manager.offload_cache.can_replay_artifact()
    assert compiler_manager.offload_cache._cached_to_current_slots is None


@requires_cuda
def test_bind_hit_keeps_compile_indices(tmp_path: Path):
    from magi_compiler.magi_backend._cache_data_cls import CacheEntry, CacheHandle
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slot, device_standin = _park_test_weight()
    sidecar = {
        3: {
            "name": "w",
            "shape": (8, 8),
            "dtype": str(device_standin.dtype),
            "nbytes": get_global_host_weight_store().slot_bytes(slot),
            "resident": False,
        }
    }
    compiler_manager = _make_offload_manager(tmp_path)
    entry = CacheEntry(None, 0, "inductor_standalone")
    compiler_manager.cache[entry] = CacheHandle("k", str(tmp_path))
    compiler_manager.offload_cache.host_slots_path.write_text(repr(sidecar))
    compiler_manager.bind_offload_cache(_make_slot_tagged_graph(slot), sync_across_ranks=False)

    assert entry in compiler_manager.cache
    assert compiler_manager.offload_cache.can_replay_artifact()


@requires_cuda
def test_replay_does_not_store_a_mixed_slot_artifact(tmp_path: Path):
    from magi_compiler.magi_backend._cache_data_cls import CacheEntry, CacheHandle
    from magi_compiler.passes.weight_offload import get_global_host_weight_store

    slot, device_standin = _park_test_weight()
    sidecar = {
        3: {
            "name": "w",
            "shape": (8, 8),
            "dtype": str(device_standin.dtype),
            "nbytes": get_global_host_weight_store().slot_bytes(slot),
            "resident": False,
        }
    }
    compiler_manager = _make_offload_manager(tmp_path)
    compiler_manager.offload_cache.host_slots_path.write_text(repr(sidecar))
    compiler_manager.bind_offload_cache(_make_slot_tagged_graph(slot), sync_across_ranks=False)
    assert compiler_manager.offload_cache._cached_to_current_slots == {3: slot}
    assert not compiler_manager.offload_cache.can_store_artifact()

    stored = compiler_manager._maybe_store_cache_entry(
        CacheEntry(None, 0, "inductor_standalone"), CacheHandle("k", str(tmp_path)), None, "k"
    )
    assert stored is False
    assert compiler_manager.cache == {}


@requires_cuda
def test_wrap_loaded_applies_slot_remap(tmp_path: Path):
    from magi_compiler.passes.weight_offload import get_global_host_weight_store
    from magi_compiler.passes.weight_offload.runtime import slot_remap

    slot, device_standin = _park_test_weight()
    sidecar = {
        99: {
            "name": "w",
            "shape": (8, 8),
            "dtype": str(device_standin.dtype),
            "nbytes": get_global_host_weight_store().slot_bytes(slot),
            "resident": False,
        }
    }
    cache = _make_offload_cache(tmp_path)
    cache.host_slots_path.write_text(repr(sidecar))
    cache.prepare_graph_replay(_make_slot_tagged_graph(slot))

    seen: list[int] = []

    def compiled():
        seen.append(slot_remap.resolve_runtime_host_slot(99))
        return "ok"

    assert cache.wrap_with_slot_remap(compiled)() == "ok"
    assert seen == [slot]


@requires_cuda
def test_save_to_file_writes_host_slots_sidecar(tmp_path: Path):
    slot, _ = _park_test_weight()
    compiler_manager = _make_offload_manager(tmp_path)
    compiler_manager.bind_offload_cache(_make_slot_tagged_graph(slot), sync_across_ranks=False)
    compiler_manager.save_to_file()

    raw = ast.literal_eval(compiler_manager.offload_cache.host_slots_path.read_text())
    assert raw[slot]["name"] == "w"
    assert tuple(raw[slot]["shape"]) == (8, 8)
    assert raw[slot]["resident"] is False


@requires_cuda
@pytest.mark.parametrize(
    ("baked_index", "reason"), [(True, "offload host_slots sidecar missing"), (False, "no compile cache under ")]
)
def test_bind_miss_raises_when_assert_cache_hit(tmp_path: Path, baked_index: bool, reason: str):
    """Without a bake under this hash the whole directory is empty, so the sidecar, read first, is missing too; the
    error names the directory instead, as a verify on a GPU reporting another device name than the bake's hit it."""
    slot, _ = _park_test_weight()
    conf = CompileConfig()
    conf.offload_config.graph_weight_offload = True
    conf.assert_cache_hit = True
    if baked_index:
        (tmp_path / "subgraph_indices.py").write_text("{}")
    compiler_manager = CompilerManager(conf)
    compiler_manager.initialize_cache(tmp_path)
    with pytest.raises(RuntimeError, match=f"MAGI_COMPILE_ASSERT_CACHE_HIT: {reason}"):
        compiler_manager.bind_offload_cache(_make_slot_tagged_graph(slot), sync_across_ranks=False)


def _compile_then_replay(
    tmp_path: Path, helper: str, *args: str, replay_args: tuple[str, ...] = (), **env: str
) -> list[dict]:
    """Run ``helper`` twice on one cache, in fresh processes: the first compiles, the second replays, with
    ``replay_args`` too."""
    helper_path = Path(__file__).parents[1] / "cache_reuse_helper" / helper
    env = {**os.environ, "MAGI_COMPILE_CACHE_ROOT_DIR": str(tmp_path / "cache"), **env}
    reports = []
    for name, phase_args in (("compile", ()), ("replay", replay_args)):
        report_path = tmp_path / f"{name}.json"
        result = subprocess.run(
            [sys.executable, str(helper_path), *args, *phase_args, "--output", str(report_path)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{name} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        reports.append(json.loads(report_path.read_text()))
    return reports


@requires_cuda
def test_aot_replay_offloads_like_its_compile(tmp_path: Path):
    """An AOT replay skips Dynamo, yet finds each weight's host slot from the live weights as its compile did,
    and loads the graph its compile cached instead of compiling one for the call's concrete sizes."""
    compiled, replayed = _compile_then_replay(tmp_path, "offload_cache_reuse_helper.py", "--aot")
    assert not compiled["aot_loaded"] and replayed["aot_loaded"]
    assert compiled["resident_bytes"] > 0
    assert replayed["inductor_compiles"] == 0
    for key in ("sum", "weight_count", "resident_bytes"):
        assert replayed[key] == compiled[key], key


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("model_args", [["--distributed"], ["--fsdp"]], ids=["plain_param", "fsdp"])
def test_aot_replay_rewrites_the_traced_graph_again(tmp_path: Path, model_args: list[str]):
    """The AOT artifact holds the graph Dynamo traced, not the one the passes rewrote in place, so a replay rewrites
    it as its compile did: one load a weight, not the compile's load and its own, and a SimpleFSDP gather lowered
    again, so its weight keeps its load instead of turning resident. With no compile cache to load pieces from, the
    eager replay places the loads again, so its log counts them."""
    helper_path = Path(__file__).parents[1] / "cache_reuse_helper" / "offload_cache_reuse_helper.py"
    env = {
        **os.environ,
        "MAGI_COMPILE_BACKEND": "eager",
        "MAGI_COMPILE_DISABLE_CACHE": "1",
        "MAGI_LOGGING_LEVEL": "info",
        "MAGI_COMPILE_CACHE_ROOT_DIR": str(tmp_path / "cache"),
    }
    reports, logs = [], []
    for phase in ("compile", "replay"):
        result = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", str(helper_path)]
            + [*model_args, "--aot", "--output", str(tmp_path / f"{phase}.json")],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, f"{phase} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        reports.append([json.loads((tmp_path / f"{phase}.rank{rank}.json").read_text()) for rank in range(2)])
        logs.append(result.stdout + result.stderr)

    for compiled, replayed in zip(*reports):
        assert not compiled["aot_loaded"] and replayed["aot_loaded"]
        assert replayed["sum"] == compiled["sum"]
    compiled_loads, replayed_loads = (re.findall(r"Hoisted \d+/(\d+) load", log) for log in logs)
    assert compiled_loads and replayed_loads == compiled_loads
    assert "without graph loads" not in logs[1]


@requires_cuda
def test_aot_retrace_caches_where_its_replay_looks(tmp_path: Path):
    """A Python float makes the AOT compile retrace after TensorifyScalarRestartAnalysis. The retrace keys its cache
    like the first trace, as the replay does: otherwise the replay misses the offload sidecar, compiles for the call's
    concrete sizes, and raises the restart again with no Dynamo to catch it."""
    reports = _compile_then_replay(
        tmp_path,
        "aot_offload_scalar_helper.py",
        MAGI_COMPILE_DISABLE_GRAPH_SPLIT="true",
        MAGI_COMPILE_OFFLOAD_CONFIG__GRAPH_WEIGHT_OFFLOAD="true",
        MAGI_COMPILE_OFFLOAD_CONFIG__OFFLOAD_MIN_SHARD_MIB="0",
        MAGI_COMPILE_OFFLOAD_CONFIG__OFFLOAD_MAX_DEVICE_WEIGHT_MIB="0",
    )

    assert [report["aot_loaded"] for report in reports] == [False, True]
    assert all(report["correct"] for report in reports)
    assert len(list((tmp_path / "cache" / "magi_cache").glob("*/*/"))) == 1


@requires_cuda
@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize("compile_cache", ["hit", "disabled"])
def test_aot_replay_loads_from_its_own_host_slots(tmp_path: Path, backend: str, compile_cache: str):
    """An AOT replay whose weights take other host slots than its compile's, behind a weight bound first, loads
    each weight from its own slot: from the cached pieces through the sidecar, which either backend replays without
    compiling, or, with no compile cache, from the graph Dynamo traced, on which it binds its own slots."""
    env = {"MAGI_COMPILE_BACKEND": backend}
    if compile_cache == "disabled":
        env["MAGI_COMPILE_DISABLE_CACHE"] = "1"
    compiled, replayed = _compile_then_replay(
        tmp_path, "offload_cache_reuse_helper.py", "--aot", replay_args=("--bind-unrelated-weight-first",), **env
    )
    assert not compiled["aot_loaded"] and replayed["aot_loaded"]
    assert replayed["weight_count"] == compiled["weight_count"] + 1
    assert replayed["sum"] == compiled["sum"]
    assert (replayed[f"{backend}_compiles"] == 0) == (compile_cache == "hit")


@requires_cuda
@pytest.mark.parametrize("sidecar_failure", [None, "missing", "mismatch"])
def test_offload_cache_reuse_across_processes(tmp_path: Path, sidecar_failure: str | None):
    """A sidecar miss must rebuild residency despite warm Torch caches, then allow artifact replay."""
    helper_path = Path(__file__).parents[1] / "cache_reuse_helper" / "offload_cache_reuse_helper.py"
    cache_root = tmp_path / "cache"
    cold_run_report_path = tmp_path / "bake.json"
    replay_report_path = tmp_path / "verify.json"

    env = os.environ.copy()
    env["MAGI_LOGGING_LEVEL"] = "info"
    env["MAGI_COMPILE_CACHE_ROOT_DIR"] = str(cache_root)

    cold_run_result = subprocess.run(
        [sys.executable, str(helper_path), "--output", str(cold_run_report_path)], env=env, capture_output=True, text=True
    )
    assert (
        cold_run_result.returncode == 0
    ), f"bake failed\nstdout:\n{cold_run_result.stdout}\nstderr:\n{cold_run_result.stderr}"

    sidecars = list(cache_root.rglob("host_slots.py"))
    assert sidecars, "bake must persist host_slots.py next to subgraph_indices.py"
    sidecar = ast.literal_eval(sidecars[0].read_text())
    assert sidecar, "bake must record at least one offloaded weight"
    assert any(metadata["resident"] for metadata in sidecar.values())
    cold_run_report = json.loads(cold_run_report_path.read_text())
    assert cold_run_report["resident_bytes"] > 0

    if sidecar_failure is not None:
        if sidecar_failure == "missing":
            sidecars[0].unlink()
        else:
            mismatched_sidecar = {slot: {**metadata, "name": "different_weight"} for slot, metadata in sidecar.items()}
            sidecars[0].write_text(repr(mismatched_sidecar))
        rebuild_report_path = tmp_path / "rebuild.json"
        rebuild_result = subprocess.run(
            [sys.executable, str(helper_path), "--output", str(rebuild_report_path)], env=env, capture_output=True, text=True
        )
        assert (
            rebuild_result.returncode == 0
        ), f"rebuild failed\nstdout:\n{rebuild_result.stdout}\nstderr:\n{rebuild_result.stderr}"
        rebuild_report = json.loads(rebuild_report_path.read_text())
        assert rebuild_report["resident_bytes"] == cold_run_report["resident_bytes"]
        # A compile reloads the artifact it saved, one hit per miss; a warm entry would add a hit without a miss.
        assert rebuild_report["fx_graph_cache_hits"] == rebuild_report["fx_graph_cache_misses"]
        assert rebuild_report["autograd_cache_hits"] == 0
        assert rebuild_report["fx_graph_cache_misses"] > 0
        rebuilt_sidecar = ast.literal_eval(sidecars[0].read_text())
        assert rebuilt_sidecar == sidecar

    verify_env = {**env, "MAGI_COMPILE_ASSERT_CACHE_HIT": "1"}
    replay_result = subprocess.run(
        [sys.executable, str(helper_path), "--output", str(replay_report_path)], env=verify_env, capture_output=True, text=True
    )
    assert replay_result.returncode == 0, (
        f"verify (assert_cache_hit) failed under graph_weight_offload.\n" f"stderr:\n{replay_result.stderr}"
    )
    assert "compile cache reusable" in replay_result.stderr or "Directly load" in replay_result.stderr, (
        "verify should have remapped the sidecar and loaded the artifact\n" f"stderr:\n{replay_result.stderr}"
    )

    replay_report = json.loads(replay_report_path.read_text())
    assert replay_report["resident_bytes"] == cold_run_report["resident_bytes"]
    assert cold_run_report["weight_count"] >= 1
    assert replay_report["weight_count"] == cold_run_report["weight_count"]
    assert replay_report["shape"] == cold_run_report["shape"]
    assert abs(cold_run_report["sum"] - replay_report["sum"]) < 1e-2


@requires_cuda
def test_offload_cache_hits_after_bake_restart_analysis(tmp_path: Path):
    """A bake whose first trace restarts must save under the cache dir the first trace of a verify opens.

    The retrace re-entered ``_init_cache`` with the overlap passes of the first trace in the Inductor config, whose
    ``str()`` holds object addresses: the bake saved under a per-process hash, and the verify missed its sidecar.
    """
    helper_path = Path(__file__).parents[1] / "cache_reuse_helper" / "offload_restart_analysis_helper.py"
    cache_root = tmp_path / "cache"
    env = {**os.environ, "MAGI_LOGGING_LEVEL": "info", "MAGI_COMPILE_CACHE_ROOT_DIR": str(cache_root)}

    bake_result = subprocess.run(
        [sys.executable, str(helper_path), "--output", str(tmp_path / "bake.json")], env=env, capture_output=True, text=True
    )
    assert bake_result.returncode == 0, f"bake failed\nstderr:\n{bake_result.stderr}"
    assert "standalone_compile raised RestartAnalysis" in bake_result.stderr, "precondition: the bake must restart"
    cache_dirs = [path for path in cache_root.glob("magi_cache/*/*") if path.is_dir()]
    assert len(cache_dirs) == 1, f"the restarted trace must reuse the first trace's cache dir, got {cache_dirs}"
    assert (cache_dirs[0] / "host_slots.py").exists()

    verify_result = subprocess.run(
        [sys.executable, str(helper_path), "--output", str(tmp_path / "verify.json")],
        env={**env, "MAGI_COMPILE_ASSERT_CACHE_HIT": "1"},
        capture_output=True,
        text=True,
    )
    assert verify_result.returncode == 0, f"verify (assert_cache_hit) failed\nstderr:\n{verify_result.stderr}"
    assert "Directly load" in verify_result.stderr
    bake_report = json.loads((tmp_path / "bake.json").read_text())
    verify_report = json.loads((tmp_path / "verify.json").read_text())
    assert abs(bake_report["sum"] - verify_report["sum"]) < 1e-2
    first_trace, retrace = bake_report["traced_passes"]
    assert first_trace == ["SnodeCostProfile", "H2dLoadReorder"]
    assert retrace == first_trace, "the retrace must not stack the first trace's passes"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("sidecar_failure", ["missing", "corrupt"])
@pytest.mark.parametrize(
    "model_args", [["--fsdp"], ["--distributed", "--cost-mode", "profile_sync"]], ids=["fsdp", "plain_param_profile_sync"]
)
def test_sidecar_miss_on_one_rank_recompiles_every_rank(tmp_path: Path, sidecar_failure: str, model_args: list[str]):
    """One rank's sidecar failure must recompile every rank and produce reusable artifacts.

    Inductor issues WORLD collectives in both modes, so a rank replaying its artifact alone would hang its peer.
    """
    helper_path = Path(__file__).parents[1] / "cache_reuse_helper" / "offload_cache_reuse_helper.py"
    cache_root = tmp_path / "cache"
    env = {**os.environ, "MAGI_LOGGING_LEVEL": "info", "MAGI_COMPILE_CACHE_ROOT_DIR": str(cache_root)}

    def run_phase(phase: str, *, assert_cache_hit: bool = False) -> list[dict]:
        phase_env = {**env, "MAGI_COMPILE_ASSERT_CACHE_HIT": str(int(assert_cache_hit))}
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                str(helper_path),
                *model_args,
                "--output",
                str(tmp_path / f"{phase}.json"),
            ],
            env=phase_env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, f"{phase} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        return [json.loads((tmp_path / f"{phase}.rank{rank}.json").read_text()) for rank in range(2)]

    cold_reports = run_phase("cold")
    assert all(report["weight_count"] > 0 and report["artifacts_saved"] > 0 for report in cold_reports)
    [rank1_sidecar] = cache_root.glob("magi_cache/*_rank_1_*/**/host_slots.py")
    if sidecar_failure == "missing":
        rank1_sidecar.unlink()
    else:
        rank1_sidecar.write_text("{0: {'name':")

    rebuilt_reports = run_phase("rebuilt")
    for report in rebuilt_reports:
        assert report["inductor_compiles"] > 0 and report["artifacts_saved"] > 0
        assert report["fx_graph_cache_misses"] > 0
        # A compile reloads the artifact it saved, one hit per miss; a warm entry would add a hit without a miss.
        assert report["fx_graph_cache_hits"] == report["fx_graph_cache_misses"]
        assert report["autograd_cache_hits"] == 0

    replay_reports = run_phase("replay", assert_cache_hit=True)
    for cold, rebuilt, replay in zip(cold_reports, rebuilt_reports, replay_reports):
        assert replay["inductor_compiles"] == 0
        assert replay["resident_bytes"] == rebuilt["resident_bytes"] == cold["resident_bytes"] > 0
        assert rebuilt["sum"] == replay["sum"] == cold["sum"]
