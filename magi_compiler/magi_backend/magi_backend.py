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

import ast
import dataclasses
import json
import pprint
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from magi_compiler.utils import OrderedSet

import torch
import torch.fx as fx
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.exc import TensorifyScalarRestartAnalysis
from torch._dynamo.symbolic_convert import TensorifyState
from torch._guards import detect_fake_mode

import magi_compiler.utils.envs as envs
from magi_compiler.config import CompileConfig, CompileMode, CudaGraphMode, inductor_compile_config_hash, magi_cache_dump_path
from magi_compiler.magi_depyf.timeline import observe_lifecycle, observe_lifecycle_context
from magi_compiler.offload.offload_warpper import OffloadWrapper, is_python_scalar_input, mark_python_scalar_inputs
from magi_compiler.passes import CustomJointGraphPartitionFn, FullGraphPassManager, PostGradPassManager, pass_context
from magi_compiler.passes.weight_offload import OffloadCache, materialize_deferred_host_weights
from magi_compiler.utils import compilation_counter, compute_code_hash, compute_graph_hash, compute_hash, magi_logger
from magi_compiler.utils.visualize import save_fx_graph_visualization

from ._cache_data_cls import CacheEntry, CacheHandle
from .compile_artifacts import MagiSerializableFunction
from .cuda_graph_mgr import gen_wrap_func_for_cudagraph
from .partition_rules import resolve_defined_ops
from .piecewise_backend import PiecewiseBackend
from .piecewise_compiler import CompilerInterface, EagerAdaptor, InductorStandaloneAdaptor
from .weight_transfer_pipeline import WeightTransferPipeline

_OVERLAP_PASSES_KEY = "reorder_for_compute_comm_overlap_passes"

compilation_start_time: float = 0.0

# The float inputs ("zf0", ...) the last compile under a model's cache directory specialized after its
# TensorifyScalarRestartAnalysis, with the cache hash they were recorded under.
FLOAT_SPECIALIZATIONS_FILE = "float_specializations.json"
# The floats this compile's first trace was seeded with, until its backend has checked them.
SEEDED_FLOAT_SPECIALIZATIONS: ContextVar[frozenset[str] | None] = ContextVar("magi_seeded_floats", default=None)


def seed_float_specializations(model_cache_dir: Path) -> frozenset[str]:
    """Specialize the floats the last compile under ``model_cache_dir`` restarted for, so its graph traces once."""
    path = model_cache_dir / FLOAT_SPECIALIZATIONS_FILE
    names = frozenset(json.loads(path.read_text())["names"]) if path.exists() else frozenset()
    for name in names:
        TensorifyState.specialize(name)
    return names


def _print_with_shape_and_time(runtime_shape: int | None, prefix: str = ""):
    elapsed = time.time() - compilation_start_time
    if runtime_shape is None:
        magi_logger.info("%s for dynamic shape, took %.3f s", prefix, elapsed)
    else:
        magi_logger.info("%s for shape %s, took %.3f s", prefix, str(runtime_shape), elapsed)


@dataclasses.dataclass
class SplitItem:
    submod_name: str
    graph_id: int
    is_splitting_graph: bool
    graph: fx.GraphModule


def make_compiler(compile_config: CompileConfig) -> CompilerInterface:
    if compile_config.backend == "inductor":
        # Use standalone_compile with PyTorch 2.8+
        assert hasattr(torch._inductor, "standalone_compile"), "standalone_compile not found in PyTorch Inductor"
        magi_logger.info("Using InductorStandaloneAdaptor")
        return InductorStandaloneAdaptor(compile_config)
    else:
        assert compile_config.backend == "eager", f"Invalid backend for MagiCompiler: {compile_config.backend}"
        magi_logger.info("Using EagerAdaptor")
        return EagerAdaptor()


class CompilerManager:
    """
    Manage the compilation process, including graph compilation, compile artifacts caching and loading.

    The cache is a dict mapping `(runtime_shape, graph_index, backend_name)` to `any_data` returned from the compiler.

    When serializing the cache, we save it to a Python file for readability. We don't use json here because json doesn't support int as key.
    """

    def __init__(self, compile_config: CompileConfig):
        self.cache: dict[CacheEntry, CacheHandle] = dict()
        self._remaining_restart_skips: dict[int, int] = {}
        # A trace seeded with the floats its cache recorded is already the graph their restarts produce: its
        # artifacts load directly instead of after replaying those restarts.
        self.graph_is_final = False
        self.compile_config = compile_config
        self.compiler = make_compiler(compile_config)
        self.disable_cache = compile_config.disable_cache
        self.offload_cache = OffloadCache(compile_config.offload_config.graph_weight_offload)

    @property
    def hash(self) -> str:
        return self.compiler.hash

    @contextmanager
    def compile_context(
        self, runtime_shape: int | None = None, graph_index: int | None = None, expect_restart_analysis: bool = False
    ):
        """Provide compilation context for the duration of compilation to set
        any torch global properties we want to scope to a single Inductor
        compilation (e.g. pass context)."""
        torch_cache_context = nullcontext()
        if not self.offload_cache.can_replay_artifact():
            from torch.compiler import config as compiler_config

            # Without a matching sidecar, scheduling must rebuild residency.
            # A fresh AOT/FX key forces compilation while preserving artifact export.
            torch_cache_context = compiler_config.patch(
                cache_key_tag=f"{compiler_config.cache_key_tag}:offload:{uuid.uuid4().hex}"
            )
        with (
            torch_cache_context,
            observe_lifecycle_context("pass_context", runtime_shape=runtime_shape, subgraph_index=graph_index),
            pass_context(runtime_shape, graph_index, expect_restart_analysis),
        ):
            yield

    def initialize_cache(self, cache_dir: Path):
        """
        Initialize the cache directory for the compiler.

        The organization of the cache directory is as follows:
        cache_dir=/path/to/magi_cache/model_{tag}_rank_{rank}_{topology}/hash_str/[prefix/]
        inside cache_dir, there will be:
        - subgraph_indices.py
        - host_slots.py (when graph_weight_offload is on)
        - computation_graph.py

        for multiple prefixes, they can share the same base cache dir of
        /path/to/magi_cache/model_{tag}_rank_{rank}_{topology}/hash_str/ to store some
        common compilation artifacts.
        """

        self.cache_dir: Path = cache_dir
        self.cache_file_path: Path = cache_dir / "subgraph_indices.py"
        self.offload_cache.initialize(cache_dir)

        if self.disable_cache:
            magi_logger.info("MagiCompiler's cache is disabled.")
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        magi_logger.info("Using cache directory: %s for MagiCompiler", cache_dir)
        self.cache = {}

        if self.cache_file_path.exists():
            # load the cache from the file
            with self.cache_file_path.open() as f:
                # Parse Python literals using ast.literal_eval, which is a safe alternative to eval().
                raw = ast.literal_eval(f.read())
                for entry, handle in raw.items():
                    cache_entry = CacheEntry(*entry)
                    cache_handle = CacheHandle(*handle)
                    self.cache[cache_entry] = cache_handle
        else:
            # No persisted cache on disk -- clear any ghost restart-skip state
            # left by a prior (incomplete) compilation in the same process.
            self._remaining_restart_skips = {}

        self.compiler.initialize_cache(cache_dir=self.cache_dir)

    def save_to_file(self):
        if self.disable_cache:
            return
        # serialize to a literal-friendly dict
        serializable = {
            (e.runtime_shape, e.graph_index, e.backend_name): (h.key, h.path, h.restart_analysis_count)
            for e, h in self.cache.items()
        }
        printer = pprint.PrettyPrinter(indent=4)
        data = printer.pformat(serializable)
        with self.cache_file_path.open("w") as f:
            f.write(data)
        self.offload_cache.save_slot_sidecar()

    def bind_offload_cache(self, graph: fx.GraphModule, *, sync_across_ranks: bool) -> None:
        """Match the host_slots sidecar to this process's bound weights.

        On a match, install baked->current remap and replay the resident set
        the placement pass chose at bake time.  On a miss, drop the piecewise
        indices so ``load()`` cannot replay an artifact whose slot integers
        belong to another pool.  ``sync_across_ranks`` turns one rank's miss
        into a miss on every rank; it is required whenever Inductor issues
        WORLD collectives, since only missing ranks enter Inductor.
        """
        if self.disable_cache:
            return
        reason = self.offload_cache.prepare_graph_replay(graph, sync_across_ranks=sync_across_ranks)
        if reason is not None:
            self.cache.clear()
            self._remaining_restart_skips = {}
            if self.compile_config.assert_cache_hit:
                raise RuntimeError(
                    f"MAGI_COMPILE_ASSERT_CACHE_HIT: {self._unbaked_cache_dir() or reason}. Re-bake the compile cache."
                )

    def _unbaked_cache_dir(self) -> str | None:
        """Why nothing can hit when no bake wrote this hash's directory, else None.

        Every lookup misses there, and the first one (the host_slots sidecar, or a subgraph's index entry) would
        otherwise be reported as the cause."""
        if self.cache_file_path.exists():
            return None
        return (
            f"no compile cache under {self.cache_dir}: nothing was baked under this hash, which covers the compile and "
            "Inductor configs, the device name, the torch build, the traced code, and the graph and its inputs"
        )

    @observe_lifecycle("compiler_manager_load")
    def load(self, graph: fx.GraphModule, example_inputs: list[Any], cache_entry: CacheEntry) -> Callable | None:
        if not self.offload_cache.can_replay_artifact():
            return None
        if cache_entry not in self.cache:
            return None

        cache_handle = self.cache[cache_entry]

        artifact_dir = Path(cache_handle.path)
        if not artifact_dir.exists():
            magi_logger.warning("Stale cache entry removed (artifact dir missing): %s", cache_handle.path)
            del self.cache[cache_entry]
            return None

        if cache_entry.graph_index not in self._remaining_restart_skips:
            self._remaining_restart_skips[cache_entry.graph_index] = cache_handle.restart_analysis_count
        remaining = self._remaining_restart_skips[cache_entry.graph_index]
        if remaining > 0 and not self.graph_is_final:
            remaining_after = remaining - 1
            self._remaining_restart_skips[cache_entry.graph_index] = remaining_after
            magi_logger.info(
                "skip artifact load due to prior RestartAnalysis: "
                f"{cache_handle.key=} {cache_entry.runtime_shape=} {cache_entry.graph_index=} {remaining_after=}"
            )
            return None

        _print_with_shape_and_time(
            cache_entry.runtime_shape,
            f"Directly load the {cache_entry.graph_index}-th graph from {cache_entry.backend_name} via handle {cache_handle}",
        )
        compiled = self.compiler.load(graph, example_inputs, cache_entry, cache_handle)
        compiled = self.offload_cache.wrap_with_slot_remap(compiled) if compiled else None
        return compiled

    @observe_lifecycle("compiler_manager_compile")
    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: tuple[torch.fx.node.Argument, ...],
        inductor_compile_config: dict[str, Any],
        graph_index: int = 0,
        num_graphs: int = 1,
        runtime_shape: int | None = None,
    ) -> Callable:
        import time

        # Step0: update some global metrics
        compilation_counter.num_backend_compilations += 1
        if graph_index == 0:
            global compilation_start_time
            compilation_start_time = time.time()

        # Step1: Try loading from the cache.
        cache_entry = CacheEntry(runtime_shape, graph_index, self.compiler.name)
        compiled_graph = self.load(graph, example_inputs, cache_entry)
        if compiled_graph is not None:
            return compiled_graph

        expect_restart_analysis = False
        if self.compile_config.assert_cache_hit:
            if cache_entry not in self.cache:
                if unbaked := self._unbaked_cache_dir():
                    raise RuntimeError(f"MAGI_COMPILE_ASSERT_CACHE_HIT: {unbaked}. Re-bake the compile cache.")
                raise RuntimeError(
                    f"MAGI_COMPILE_ASSERT_CACHE_HIT: cache miss for runtime_shape={runtime_shape} "
                    f"graph_index={graph_index}. The pre-baked compile cache does not cover this subgraph."
                )
            cache_handle = self.cache[cache_entry]
            if cache_handle.restart_analysis_count == 0 or self.graph_is_final:
                raise RuntimeError(
                    f"MAGI_COMPILE_ASSERT_CACHE_HIT: cache load failed for runtime_shape={runtime_shape} "
                    f"graph_index={graph_index}. Cache entry exists but artifact could not be loaded "
                    f"(restart_analysis_count=0)."
                )
            # restart_analysis_count > 0 — restart-analysis replay in progress.
            # Fall through to normal compile path: standalone_compile will trigger
            # TensorifyScalarRestartAnalysis (same as bake), dynamo re-traces, and
            # on retry load() succeeds (graph shape matches cached artifact).
            expect_restart_analysis = True

        # Step2: Compile the graph
        key = f"artifact_shape_{runtime_shape}_subgraph_{graph_index}"

        with self.compile_context(runtime_shape, graph_index, expect_restart_analysis):
            compiled_graph, cache_handle = self.compiler.compile(
                graph, example_inputs, inductor_compile_config, runtime_shape, key
            )
            assert compiled_graph is not None, "Failed to compile the graph"
        if expect_restart_analysis:
            # An Inductor cache hit skips the post-grad passes, so the PostGradPassManager check never ran.
            raise RuntimeError(
                f"MAGI_COMPILE_ASSERT_CACHE_HIT: expected a restart-analysis replay for runtime_shape={runtime_shape} "
                f"graph_index={graph_index} but the compile returned without restarting."
            )

        # Step3: Store the artifact in the cache
        self._maybe_store_cache_entry(cache_entry, cache_handle, runtime_shape, key)
        _print_with_shape_and_time(runtime_shape, f"Compile the {graph_index}/{num_graphs} graph")

        return compiled_graph

    @observe_lifecycle("compiler_manager_cache_store")
    def _maybe_store_cache_entry(
        self, cache_entry: CacheEntry, cache_handle: CacheHandle | None, runtime_shape: int | None, key: str
    ) -> bool:
        if self.disable_cache:
            return False
        if not self.offload_cache.can_store_artifact():
            # Replay session: artifacts on disk use baked slots.  A freshly
            # compiled graph would bake this process's slots; mixing the two
            # under one sidecar is unsafe.
            return False
        if cache_handle is None:
            self.cache.pop(cache_entry, None)
            return False

        prev_handle = self.cache.get(cache_entry)
        if prev_handle is None:
            compilation_counter.num_cache_entries += 1
        self.cache[cache_entry] = cache_handle
        return True


def _device_is_cpu(val) -> bool:
    """Check whether *val* represents a CPU device (torch.device or str)."""
    if isinstance(val, torch.device):
        return val.type == 'cpu'
    return isinstance(val, str) and val == 'cpu'


def _recursive_to_device(val, target_device: int):
    """Recursively move tensor-like *val* (or nested list/tuple) to *target_device*."""
    if isinstance(val, (list, tuple)):
        items = [_recursive_to_device(v, target_device) for v in val]
        return type(val)(items) if any(n is not o for n, o in zip(items, val)) else val
    if hasattr(val, 'device') and str(val.device) == 'cpu':
        new_val = val.to(target_device)
        if isinstance(val, torch.nn.Parameter):
            new_val = torch.nn.Parameter(new_val, requires_grad=val.requires_grad)
        return new_val
    return val


def fix_graph_device_placement(module: torch.nn.Module):
    """Rewrite CPU device refs and example_values to CUDA in an FX graph."""
    for _, child in module.named_children():
        fix_graph_device_placement(child)

    if not isinstance(module, torch.fx.GraphModule):
        return

    needs_recompile = False
    target_device = torch.cuda.current_device()

    for node in module.graph.nodes:
        if node.op == 'call_function' and 'device' in node.kwargs:
            if _device_is_cpu(node.kwargs['device']):
                node.update_kwarg('device', torch.device('cuda', target_device))
                needs_recompile = True

        if node.op == 'call_method' and node.target == 'to':
            new_args = list(node.args)
            changed = False
            for i, arg in enumerate(new_args):
                if _device_is_cpu(arg):
                    new_args[i] = torch.device('cuda', target_device)
                    changed = True
            if changed:
                node.args = tuple(new_args)
                needs_recompile = True
            if 'device' in node.kwargs and _device_is_cpu(node.kwargs['device']):
                node.update_kwarg('device', torch.device('cuda', target_device))
                needs_recompile = True

    cpu_fix_count = 0
    for node in module.graph.nodes:
        ev = node.meta.get('example_value')
        if ev is None:
            continue
        new_ev = _recursive_to_device(ev, target_device)
        if new_ev is not ev:
            node.meta['example_value'] = new_ev
            needs_recompile = True
            cpu_fix_count += 1

    if needs_recompile:
        magi_logger.info('[fix_device] fixed %d CPU example_values to cuda:%s', cpu_fix_count, target_device)
        module.recompile()


class _LastGraphCompiled(Exception):
    """Ends the interpreter run once the last submodule to compile is compiled: what comes after only feeds the graph output."""


class PiecewiseCompileInterpreter(torch.fx.Interpreter):
    """
    Code adapted from `torch.fx.passes.shape_prop.ShapeProp`.
    It runs the given graph with fake inputs, and compile some submodules specified by `compile_submod_names` with compilation configs.

    NOTE: the order in `compile_submod_names` matters, because it will be used to determine the order of the compiled piecewise graphs.
    The first graph will handle logging, and the last graph has some special cudagraph output handling.
    """

    def __init__(
        self,
        module: torch.fx.GraphModule,
        compiler_manager: CompilerManager,
        compile_submod_names: list[str],
        compile_config: CompileConfig,
        inductor_config: dict[str, Any],
    ):
        super().__init__(module)

        self.fake_mode = detect_fake_mode()
        self.compiler_manager = compiler_manager
        self.compile_submod_names = compile_submod_names
        self.compile_config = compile_config
        self.inductor_config = inductor_config
        # extra_traceback is attribute of torch.fx.Interpreter, when it is True, it annoyingly dumps the torch.fx.Graph on errors.
        self.extra_traceback = False

    @observe_lifecycle("piecewise_compile")
    def run(self, *args):
        fake_args = self._build_fake_args(args)
        if self.compile_config.offload_config.model_cpu_offload:
            fix_graph_device_placement(self.module)
            placeholders = [node for node in self.module.graph.nodes if node.op == "placeholder"]
            for i, (arg, node) in enumerate(zip(fake_args, placeholders, strict=True)):
                if isinstance(arg, torch.Tensor) and not is_python_scalar_input(node):
                    fake_args[i] = arg.cuda()

        with self.fake_mode, enable_python_dispatcher():
            try:
                super().run(*fake_args)
            except _LastGraphCompiled:
                pass

    def _build_fake_args(self, args: tuple) -> list:
        """Convert real tensor args to FakeTensors.

        When ``TracingContext.tensor_to_context`` is populated (JIT mode),
        ``from_tensor()`` can look up the correct ``SymbolicContext`` for each
        tensor and only symbolise the dimensions that Dynamo marked dynamic.

        In AOT-compile mode the ``TracingContext`` created around the backend
        call is **empty** (see ``aot_compile_fullgraph``), so ``from_tensor()``
        falls back to making *every* non-0/1 dimension symbolic.  This produces
        unexpected derived expressions (e.g. ``(s49 + 5) // 6``) and triggers
        Inductor codegen ordering errors.

        Fix: prefer the ``example_value`` FakeTensors that Dynamo already
        attached to the graph's placeholder nodes – they carry exactly the
        right mix of concrete and symbolic dimensions.
        """
        from torch._guards import TracingContext
        from torch._subclasses.fake_tensor import FakeTensor

        tc = TracingContext.try_get()
        has_tensor_context = tc is not None and hasattr(tc, "tensor_to_context") and len(tc.tensor_to_context) > 0

        if has_tensor_context:
            # JIT path: TracingContext has the full symbolic context mapping.
            # from_tensor() will look it up automatically.
            return [self.fake_mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in args]

        # AOT path: TracingContext.tensor_to_context is empty (aot_compile_fullgraph
        # wraps the backend in a fresh TracingContext that lacks the mapping).
        # Without this mapping, from_tensor() symbolises ALL non-0/1 dims.
        # Fix: extract DimDynamic info from graph placeholder example_values
        # (which Dynamo populated correctly) and pass it explicitly.
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic, StatefulSymbolicContext

        placeholder_example_values: list = []
        for node in self.module.graph.nodes:
            if node.op == "placeholder":
                placeholder_example_values.append(node.meta.get("example_value"))

        fake_args = []
        for i, t in enumerate(args):
            if isinstance(t, FakeTensor):
                fake_args.append(t)
            elif isinstance(t, torch.Tensor):
                ev = placeholder_example_values[i] if i < len(placeholder_example_values) else None
                if isinstance(ev, FakeTensor):
                    dynamic_sizes = [
                        DimDynamic.DYNAMIC if isinstance(s, torch.SymInt) else DimDynamic.STATIC for s in ev.shape
                    ]
                    source = ConstantSource(f"ph_{i}")
                    sym_ctx = StatefulSymbolicContext(dynamic_sizes=dynamic_sizes, tensor_source=source)
                    fake_args.append(self.fake_mode.from_tensor(t, source=source, symbolic_context=sym_ctx))
                else:
                    fake_args.append(self.fake_mode.from_tensor(t))
            else:
                fake_args.append(t)
        return fake_args

    @staticmethod
    def _restride_outputs(target: str, output: Any, output_strides: list | None) -> Any:
        """Update FakeTensor output strides to match what Inductor will produce.

        ``standalone_compile`` may change the memory layout of a subgraph's
        outputs (e.g. mm output padding, kernel fusion).  The downstream
        subgraph will be compiled with the FakeTensor strides that flow out of
        this method, so they **must** reflect Inductor's actual output layout.

        ``output_strides`` comes from Inductor's ``set_tracing_context_output_strides``
        which evaluates symbolic stride expressions to concrete ints.  When the
        FakeTensor already has a symbolic stride (e.g. ``5120*s93``), replacing it
        with a concrete value (e.g. ``20244480``) would specialize that dimension
        and break dynamic-shape compilation for other sequence lengths.  We only
        apply restride for dimensions where *both* sides are statically known
        (concrete ints) and differ.
        """
        if not output_strides:
            return output

        outputs: list[Any]
        is_tuple = isinstance(output, (tuple, list))
        outputs = list(output) if is_tuple else [output]

        for i, strides in enumerate(output_strides):
            if strides is None or i >= len(outputs):
                continue
            t = outputs[i]
            if not isinstance(t, torch.Tensor) or t.dim() == 0:
                continue

            old_strides = t.stride()
            new_strides = list(old_strides)
            changed = False
            for d, (old_s, new_s) in enumerate(zip(old_strides, strides)):
                if isinstance(old_s, torch.SymInt) or isinstance(new_s, torch.SymInt):
                    continue
                if old_s != new_s:
                    new_strides[d] = new_s
                    changed = True

            if not changed:
                continue
            magi_logger.info("Restriding output %d of '%s': %s -> %s", i, target, tuple(old_strides), tuple(new_strides))
            outputs[i] = t.as_strided(t.shape, new_strides)

        return type(output)(outputs) if is_tuple else outputs[0]

    def call_module(
        self, target: torch.fx.node.Target, args: tuple[torch.fx.node.Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        assert isinstance(target, str)
        if target not in self.compile_submod_names:
            return super().call_module(target, args, kwargs)

        index = self.compile_submod_names.index(target)
        is_last_graph = index == len(self.compile_submod_names) - 1
        # Fake outputs feed the next submodules to compile; nothing reads the last one's, and running it costs seconds.
        output = None if is_last_graph else super().call_module(target, args, kwargs)
        submod = self.fetch_attr(target)
        sym_shape_indices = [i for i, x in enumerate(args) if isinstance(x, torch.SymInt)]
        magi_logger.info(f"Compiling {target=}, {sym_shape_indices=}, {args=}")

        compiled_graph_for_dynamic_shape = self.compiler_manager.compile(
            submod,
            args,
            self.inductor_config,
            graph_index=index,
            num_graphs=len(self.compile_submod_names),
            runtime_shape=None,
        )

        output_strides = getattr(self.compiler_manager.compiler, "_last_output_strides", None)
        output = self._restride_outputs(target, output, output_strides)

        piecewise_backend = PiecewiseBackend(
            submod,
            compiled_graph_for_dynamic_shape,
            self.compile_config,
            self.inductor_config,
            index,
            len(self.compile_submod_names),
            sym_shape_indices,
            self.compiler_manager,
        )

        if self.compile_config.cudagraph_mode != CudaGraphMode.PIECEWISE:
            self.module.__dict__[target] = piecewise_backend
        else:
            wrapped_backend = gen_wrap_func_for_cudagraph(
                func=piecewise_backend, mode_prefix=CudaGraphMode.PIECEWISE.name.lower(), target_prefix=target
            )

            self.module.__dict__[target] = wrapped_backend
            magi_logger.info(
                f"Wrapped piecewise submodule {target} (index {index}) with CUDA Graph "
                f"[PIECEWISE mode, first_graph={piecewise_backend.is_first_graph}, last_graph={piecewise_backend.is_last_graph}]"
            )

        if is_last_graph:
            raise _LastGraphCompiled
        return output


class MagiBackend:
    """
    The compilation backend for `torch.compile` with MagiCompiler.
    It is used for compilation mode of `CompileMode.MAGI_COMPILE`,
    where we customize the compilation.

    The major work of this backend is to split the graph into
    piecewise graphs, and pass them to the piecewise backend.

    This backend also adds the PostGradPassManager to Inductor config,
    which handles the post-grad passes.
    """

    def __init__(
        self,
        compile_config: CompileConfig,
        model_tag: str,
        traced_files: "OrderedSet",
        inductor_compile_config: dict[str, Any],
        compile_obj: object | None = None,
    ):
        self.compile_config = compile_config
        self.model_tag = model_tag
        # The @magi_compile'd module or function, whose deferred host weights complete after its first compile.
        self.compile_obj = compile_obj
        self.traced_files = traced_files
        self.inductor_compile_config = inductor_compile_config
        self._configure_custom_passes()
        self._inductor_compile_config_hash = inductor_compile_config_hash(self.inductor_compile_config)
        # A RestartAnalysis retrace rebuilds the overlap passes from these, not from the first trace's.
        self._default_overlap_passes = self.inductor_compile_config.get(_OVERLAP_PASSES_KEY)
        self.compiler_manager: CompilerManager = CompilerManager(self.compile_config)
        self._called_once = False

    def _configure_custom_passes(self):
        # Custom pass 1: full graph passes between Dynamo and AOTAutograd
        self.full_graph_pass_manager = FullGraphPassManager(self.compile_config.pass_config)

        # Custom pass 2: custom partitioner function
        custom_partitioner_fn = CustomJointGraphPartitionFn()
        partitioner_key = self.compile_config.custom_partitioner_fn
        if partitioner_key in self.inductor_compile_config:
            existing_fn = self.inductor_compile_config[partitioner_key]
            assert isinstance(existing_fn, CustomJointGraphPartitionFn)
            assert existing_fn.uuid() == custom_partitioner_fn.uuid()
        self.inductor_compile_config[partitioner_key] = custom_partitioner_fn

        # Custom pass 3: post-grad passes after AOTAutograd
        post_grad_pass_manager = PostGradPassManager()
        post_grad_pass_manager.configure(self.compile_config.pass_config)

        post_grad_key = self.compile_config.post_grad_pass
        if post_grad_key in self.inductor_compile_config:
            existing_pass = self.inductor_compile_config[post_grad_key]
            assert isinstance(existing_pass, PostGradPassManager)
            assert existing_pass.uuid() == post_grad_pass_manager.uuid()

        self.inductor_compile_config[post_grad_key] = post_grad_pass_manager

        post_grad_pass_manager.snapshot_original_inductor_configs(self.inductor_compile_config)

    def _init_cache(self, graph: fx.GraphModule, example_inputs) -> str:
        hash_key = compute_hash(
            [
                self.compile_config.hash,
                self._inductor_compile_config_hash,
                self.compiler_manager.hash,
                compute_code_hash(self.traced_files),
                compute_graph_hash(graph, example_inputs),
            ]
        )

        # Path: .../model_{model_tag}_rank_{rank}_{topology}/{hash}/
        self.local_magi_cache_path: Path = magi_cache_dump_path(self.compile_config.cache_root_dir, self.model_tag) / hash_key
        self.local_magi_cache_path.mkdir(parents=True, exist_ok=True)
        self.compiler_manager.initialize_cache(self.local_magi_cache_path)
        self._check_seeded_float_specializations(hash_key)

    def _check_seeded_float_specializations(self, hash_key: str) -> None:
        """A first trace seeded with the floats recorded under this hash is the graph their restart produced, so its
        artifacts load without replaying that restart. Floats recorded under another hash (other code or configs)
        may be ones this graph keeps dynamic: it retraces without them."""
        seeded = SEEDED_FLOAT_SPECIALIZATIONS.get()
        if not seeded:
            return
        SEEDED_FLOAT_SPECIALIZATIONS.set(None)
        recorded = json.loads((self.local_magi_cache_path.parent / FLOAT_SPECIALIZATIONS_FILE).read_text())
        if recorded["hash"] == hash_key:
            self.compiler_manager.graph_is_final = True
            return
        TensorifyState.clear()
        raise TensorifyScalarRestartAnalysis()

    def _record_float_specializations(self) -> None:
        if self.compiler_manager.disable_cache or self.compiler_manager.graph_is_final:
            return
        record = {"hash": self.local_magi_cache_path.name, "names": sorted(TensorifyState.force_specializations)}
        (self.local_magi_cache_path.parent / FLOAT_SPECIALIZATIONS_FILE).write_text(json.dumps(record))

    @observe_lifecycle("weight_transfer_pipeline")
    def _apply_weight_transfer_pipeline(self, graph: fx.GraphModule, example_inputs) -> None:
        weight_transfer_pipeline = WeightTransferPipeline(
            fsdp_config=self.compile_config.fsdp_config,
            offload_config=self.compile_config.offload_config,
            transfer_link_sharing=self.compile_config.transfer_link_sharing,
            cudagraph_mode=self.compile_config.cudagraph_mode,
            disable_graph_split=self.compile_config.disable_graph_split,
        )
        # Out of the cache key (see __init__): CompileConfig.hash already covers the fsdp/offload configs they come from.
        passes = weight_transfer_pipeline.rewrite_graph_and_build_scheduler_passes(
            graph=graph, example_inputs=example_inputs, default_passes=self._default_overlap_passes
        )
        if passes is not None:
            self.inductor_compile_config["reorder_for_compute_comm_overlap"] = True
            self.inductor_compile_config[_OVERLAP_PASSES_KEY] = passes
        if self.compile_config.offload_config.graph_weight_offload:
            self.compiler_manager.bind_offload_cache(
                graph, sync_across_ranks=weight_transfer_pipeline.compiles_in_rank_lockstep
            )

    @observe_lifecycle("graph_split")
    def _split_graph(self, graph: fx.GraphModule, example_inputs) -> tuple[fx.GraphModule, list[SplitItem]]:
        # Step 1: resolve the splitting ops.
        if self.compile_config.disable_graph_split:
            assert (
                self.compile_config.cudagraph_mode != CudaGraphMode.PIECEWISE
            ), "disable_graph_split is incompatible with cudagraph_mode=PIECEWISE"
            fx_split_ops = []
            magi_logger.info(
                "disable_graph_split=True: skipping FX-level graph split; compiling the whole graph as one submod"
            )
        else:
            fx_split_ops = self.compile_config.splitting_ops or []
        resolved_ops: list[torch._ops.OpOverload] = resolve_defined_ops(fx_split_ops)
        magi_logger.info(f"Setting up FX-level graph split with ops: {fx_split_ops=}")
        magi_logger.info(f"Resolved splitting ops for FX-level graph split: {resolved_ops=}")

        # Step 2: split graph by ops, we split graph based on resolved_ops, which becomes the partitioned single graph.
        subgraph_id = 0
        node_to_subgraph_id = {}
        split_op_graphs = []
        for node in graph.graph.nodes:
            if node.op in ("output", "placeholder"):
                continue
            # Match node.target against resolved_ops, node.target can be OpOverloadPacket, need to check .default
            if node.op == "call_function" and (
                node.target in resolved_ops or (hasattr(node.target, "default") and node.target.default in resolved_ops)
            ):
                magi_logger.info(f"Splitting graph at {node=} with {node.target=}")
                subgraph_id += 1
                node_to_subgraph_id[node] = subgraph_id
                split_op_graphs.append(subgraph_id)
                subgraph_id += 1
            else:
                node_to_subgraph_id[node] = subgraph_id

        # Step 3: split the graph based on node_to_subgraph_id
        # pytorch might reorder the nodes and the semantics of the graph will change when we have mutations in the graph, if we don't set keep_original_order=True
        split_gm = torch.fx.passes.split_module.split_module(
            graph, None, lambda node: node_to_subgraph_id[node], keep_original_order=True
        )

        # Step 4: fetch all the submodules
        piecewise_graphs = []
        names = [name for (name, module) in split_gm.named_modules()]
        for name in names:
            # Only keep the top-level modules, skip recursive child modules or the root module
            if "." in name or name == "":
                continue

            module = getattr(split_gm, name)
            assert isinstance(module, fx.GraphModule), f"Expected fx.GraphModule, got {type(module)}"

            graph_id = int(name.replace("submod_", ""))
            piecewise_graphs.append(SplitItem(name, graph_id, (graph_id in split_op_graphs), module))
        # sort by integer graph_id, rather than string name
        piecewise_graphs.sort(key=lambda x: x.graph_id)

        # Step 5: visualize the split graph
        if envs.MAGI_ENABLE_FX_GRAPH_VIZ:
            save_fx_graph_visualization(split_gm.graph, sub_dir="after_split", filename="split_gm_root")
            for item in piecewise_graphs:
                save_fx_graph_visualization(item.graph.graph, sub_dir="after_split", filename=item.submod_name)

        return split_gm, piecewise_graphs

    @observe_lifecycle("magi_backend_call")
    def __call__(self, graph: fx.GraphModule, example_inputs) -> MagiSerializableFunction:
        assert not self._called_once, "MagiBackend can only be called once cause compilation is a one-time process"
        magi_logger.info("Dynamo traced files (for compilation cache):\n%s", "\n".join(self.traced_files))
        compilation_counter.num_graphs_seen += 1

        self._init_cache(graph=graph, example_inputs=example_inputs)

        mark_python_scalar_inputs(graph)
        self.full_graph_pass_manager(graph)

        # Bind weights on the unsplit graph and install the corresponding scheduler passes.
        self._apply_weight_transfer_pipeline(graph, example_inputs)

        split_gm, piecewise_graphs = self._split_graph(graph, example_inputs)

        submod_names_to_compile = [item.submod_name for item in piecewise_graphs if not item.is_splitting_graph]
        compilation_counter.num_piecewise_graphs_seen += len(piecewise_graphs)
        compilation_counter.num_piecewise_capturable_graphs_seen += len(submod_names_to_compile)
        magi_logger.info(f"Piecewise modules waiting for compilation: {submod_names_to_compile}")

        offload_config = self.compile_config.offload_config

        # Compile piecewise submodules with symbolic shapes
        # NOTE: `tensorify_python_scalars` pass triggers dynamo recapture by raising `TensorifyScalarRestartAnalysis` error.
        # So that we need to update `_called_once` after all compilation is done.

        PiecewiseCompileInterpreter(
            split_gm, self.compiler_manager, submod_names_to_compile, self.compile_config, self.inductor_compile_config
        ).run(*example_inputs)

        if offload_config.graph_weight_offload and isinstance(self.compile_obj, torch.nn.Module):
            # Placement has fixed the resident weights, and Dynamo runs the graph on real inputs right after.
            materialize_deferred_host_weights(module=self.compile_obj, region_label=self.model_tag)

        self._record_float_specializations()
        self._called_once = True

        # TODO: Support DBO (Dynamic Batching Orchestration) and NAT here.
        # TODO: Support TokenFlow graph forking here.

        if self.compile_config.offload_config.model_cpu_offload:
            split_gm = OffloadWrapper(split_gm, self.compile_config)

        runnable_gm = split_gm
        if self.compile_config.cudagraph_mode == CudaGraphMode.FULL:
            runnable_gm = gen_wrap_func_for_cudagraph(func=split_gm, mode_prefix=CudaGraphMode.FULL.name.lower())

        return MagiSerializableFunction(
            graph, self.model_tag, runnable_gm, traced_files=list(self.traced_files), compile_config=self.compile_config
        )


def init_backend(
    compile_config: CompileConfig,
    model_tag: str,
    traced_files: "OrderedSet",
    inductor_config: dict[str, Any],
    compile_obj: object | None = None,
) -> str | Callable:
    """
    Initialize the backend based on CompileConfig.
    """
    if compile_config.compile_mode is None or compile_config.compile_mode == CompileMode.NONE:
        raise ValueError("No compilation mode is set.")

    from torch._dynamo.backends.registry import list_backends

    torch_backends = list_backends(exclude_tags=tuple())
    magi_logger.info("Supported torch backends: %s", torch_backends)
    if compile_config.compile_mode == CompileMode.TORCH_COMPILE:
        assert compile_config.backend in torch_backends, f"Invalid backend for torch compilation: {compile_config.backend}"
        return compile_config.backend
    elif compile_config.compile_mode == CompileMode.MAGI_COMPILE:
        assert compile_config.backend in ["eager", "inductor"], f"Invalid backend for MagiCompiler: {compile_config.backend}"
        return MagiBackend(compile_config, model_tag, traced_files, inductor_config, compile_obj=compile_obj)
    else:
        raise ValueError(f"Invalid compile mode: {compile_config.compile_mode}")
