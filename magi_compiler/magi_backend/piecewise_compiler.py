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

import contextlib
import re
import shutil
import uuid
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import torch.fx as fx
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from magi_compiler.magi_depyf.timeline import observe_lifecycle
from magi_compiler.utils import compilation_counter, compute_hash, magi_logger

from ._cache_data_cls import CacheEntry, CacheHandle
from .compile_artifacts import dumps_graph_module, loads_graph_module


@contextlib.contextmanager
def _nonce_autograd_cache_key_on_keying_failure():
    """Fall back to a nonce AOTAutograd cache key when a graph cannot be keyed.

    Backport of ``torch._functorch.config.bypass_autograd_cache_key`` (what
    ``torch._dynamo.aot_compile`` relies on). Our PyTorch version
    (2.9.0a0+nv25.10) does not include it.

    Root cause: AOTAutograd refuses to key graphs whose call_function targets
    are outside its allowlist, e.g. the ``prim_redistribute`` / ``prim_to_local``
    closures Dynamo emits for SimpleFSDP DTensor params (upstream Issue #167349).
    Without a key nothing is recorded, so ``CompiledArtifact.save()`` fails with
    ``aot_autograd: []`` and every subgraph is recompiled on the next run.

    A nonce is safe because MagiCompiler finds artifacts by its own cache path,
    never by this key. uuid4 instead of upstream's ``random.random()``: ranks and
    runs seeded alike share one cache dir and must not generate the same key.
    """
    from torch._functorch._aot_autograd import autograd_cache

    orig_autograd_cache_key = autograd_cache.autograd_cache_key
    nonce_keys: list[str] = []

    def _key_or_nonce(*args, **kwargs):
        try:
            return orig_autograd_cache_key(*args, **kwargs)
        except Exception as e:
            nonce_key = "a" + uuid.uuid4().hex
            nonce_keys.append(nonce_key)
            magi_logger.info("AOTAutograd cannot key this graph, using nonce key %s: %s", nonce_key, e)
            return nonce_key, []

    autograd_cache.autograd_cache_key = _key_or_nonce
    try:
        yield
    finally:
        autograd_cache.autograd_cache_key = orig_autograd_cache_key
        # Entries under a nonce key can never be looked up again; don't let them pile up in the shared cache dir.
        for nonce_key in nonce_keys:
            shutil.rmtree(autograd_cache.AOTAutogradCache._get_tmp_dir_for_key(nonce_key), ignore_errors=True)


@contextlib.contextmanager
def _require_32bit_indexing_for_every_shape():
    """Let Inductor pick int32 indexing only for sizes free of symbols; any dynamic size uses int64.

    Inductor's ``expr_fits_within_32bit`` falls back to the size hint of the first compile's
    example input and installs a ``<= INT32_MAX`` guard to protect that choice. MagiCompiler
    reuses one dynamic-shape artifact for all later shapes without checking those guards, so a
    graph first compiled on a small input (e.g. a 10s video) overflows its int32 offsets on a
    larger one (e.g. a 30s video). A symbolic proof is no way out: ``statically_known_true``
    takes the guards and runtime asserts recorded while tracing as axioms, and those too only
    held for the first input. Every size with a free symbol therefore uses int64; a static size
    keeps int32 when it fits.

    ``simd`` and ``triton_utils`` import the function by name, so both bindings are patched:
    ``simd`` covers pointwise/reduction kernels and the ``INDEX_DTYPE`` of Triton templates,
    ``triton_utils`` covers size arguments of user-defined Triton kernels.
    """
    import sympy
    import torch._inductor.codegen.simd as simd_codegen
    import torch._inductor.codegen.triton_utils as triton_utils_codegen

    int32_max = torch.iinfo(torch.int32).max

    def _fits_within_32bit_for_every_shape(expr) -> bool:
        expr = sympy.sympify(expr)
        return not expr.free_symbols and bool(expr <= int32_max)

    with patch.object(simd_codegen, "expr_fits_within_32bit", _fits_within_32bit_for_every_shape):
        with patch.object(triton_utils_codegen, "expr_fits_within_32bit", _fits_within_32bit_for_every_shape):
            yield


def _placeholder_names(graph: fx.GraphModule) -> list[str]:
    return [str(node.target) for node in graph.graph.nodes if node.op == "placeholder"]


def _summarize_compile_input(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)},dtype={value.dtype},device={value.device})"
    if isinstance(value, torch.SymInt):
        return f"SymInt({value})"
    return type(value).__name__


@contextlib.contextmanager
def _scope_deferred_runtime_asserts(example_inputs: list[Any]):
    """Temporarily narrow ``deferred_runtime_asserts`` to only those whose
    backed symbols are reachable from the current piecewise sub-graph's inputs.

    Inductor's ``GraphLowering`` copies the *entire*
    ``shape_env.deferred_runtime_asserts`` dict and later emits each assert as
    a Python statement referencing the symbol name.  When ``standalone_compile``
    is called with ``from_tracing_context`` on a piecewise sub-graph, the
    shared ``ShapeEnv`` may contain asserts that reference backed SymInts
    absent from this sub-graph's placeholders (e.g. ``s90``), causing a
    ``NameError`` at runtime.

    This context manager scopes the dict for the duration of
    ``standalone_compile`` and restores the original afterwards so subsequent
    sub-graphs see the full set.
    """
    import sympy
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental.symbolic_shapes import SymTypes, free_unbacked_symbols

    context = torch._guards.TracingContext.try_get()
    if context is None or context.fake_mode is None:
        yield
        return
    shape_env = context.fake_mode.shape_env
    if not shape_env.deferred_runtime_asserts:
        yield
        return

    # Collect all backed symbols reachable from this sub-graph's inputs.
    # e.g. sub-graph inputs: x(s77, 64), u0, u1, u2 → reachable = {s77}
    reachable: set[sympy.Symbol] = set()
    for inp in example_inputs:
        if isinstance(inp, SymTypes):
            # SymInt input, e.g. unbacked u0 → {u0}
            reachable |= inp.node.expr.free_symbols
        elif isinstance(inp, torch.Tensor):
            if isinstance(inp, FakeTensor):
                for s in inp.shape:
                    if isinstance(s, torch.SymInt):
                        # Tensor dim, e.g. x.shape[0] = s77 → {s77}
                        reachable |= s.node.expr.free_symbols

    # Filter: keep only asserts whose backed symbols all exist in this sub-graph.
    # e.g. Eq(u0+u1+u2, s77): backed={s77} ⊆ {s77} → keep
    #      Eq(u0+u1+u2, s90): backed={s90} ⊄ {s77} → drop (s90 is in another sub-graph)
    original: dict[sympy.Symbol, list[sympy.Expr]] = shape_env.deferred_runtime_asserts
    filtered: dict[sympy.Symbol, list[sympy.Expr]] = {}
    for sym, ras in original.items():
        kept: list[sympy.Expr] = []
        for ra in ras:
            # all_symbols - unbacked_symbols = backed symbols only
            backed_in_expr = ra.expr.free_symbols - free_unbacked_symbols(ra.expr)
            if backed_in_expr <= reachable:
                kept.append(ra)
            else:
                magi_logger.debug(
                    "Filtering unreachable deferred assert for sub-graph: " "sym=%s expr=%s missing=%s",
                    sym,
                    ra.expr,
                    backed_in_expr - reachable,
                )
        if kept:
            filtered[sym] = kept
    shape_env.deferred_runtime_asserts = filtered
    try:
        yield
    finally:
        shape_env.deferred_runtime_asserts = original


def _read_generated_code_expected_arity(path: str) -> int | None:
    try:
        for py_file in sorted(Path(path).rglob("*.py")):
            # Graph partition emits ``Runner.call(self, args)``; without it the wrapper is a module-level ``call(args)``.
            m = re.search(r"def call\((?:self, )?args\):\n\s+([^\n]+)= args", py_file.read_text())
            if m is not None:
                return len([x for x in m.group(1).split(",") if x.strip()])
        return None
    except Exception:
        return None


def _load_artifact(graph: fx.GraphModule, path: str) -> Callable:
    inductor_compiled_graph = torch._inductor.CompiledArtifact.load(path=path, format="unpacked")

    from torch._inductor.compile_fx import graph_returns_tuple

    is_return_tuple = graph_returns_tuple(graph)

    def compiled_graph_wrapper(*args):
        graph_output = inductor_compiled_graph(*args)
        if is_return_tuple:
            return graph_output
        else:
            return graph_output[0]

    return compiled_graph_wrapper


def _intercept_inductor_output_strides() -> tuple[contextlib.AbstractContextManager, list[tuple[int, ...] | None]]:
    """Create a context manager that captures the output strides Inductor
    reports during ``standalone_compile``.

    ``standalone_compile`` creates its own ``TracingContext`` that is destroyed
    when its ``with`` block exits, so the strides it writes are lost.  We
    intercept ``set_tracing_context_output_strides`` to capture them.

    Returns ``(context_manager, captured_list)``; the caller should enter the
    context manager around the ``standalone_compile`` call, then read
    ``captured_list`` afterwards.
    """
    import torch._inductor.output_code as output_code_mod
    import torch._inductor.utils as inductor_utils

    original_fn = inductor_utils.set_tracing_context_output_strides
    captured: list[tuple[int, ...] | None] = []

    def _hook(example_inputs, compiled_graph):
        original_fn(example_inputs, compiled_graph)
        ctx = torch._guards.TracingContext.try_get()
        if ctx is not None and ctx.output_strides is not None:
            captured.extend(ctx.output_strides)

    @contextlib.contextmanager
    def _ctx():
        inductor_utils.set_tracing_context_output_strides = _hook
        original_ref = getattr(output_code_mod, "set_tracing_context_output_strides", None)
        if original_ref is not None:
            output_code_mod.set_tracing_context_output_strides = _hook
        try:
            yield
        finally:
            inductor_utils.set_tracing_context_output_strides = original_fn
            if original_ref is not None:
                output_code_mod.set_tracing_context_output_strides = original_fn

    return _ctx(), captured


def _register_custom_op_fallbacks(graph: fx.GraphModule) -> None:
    """Give each custom op in *graph* (and its subgraphs) that Inductor cannot lower the fallback Inductor would create
    on meeting it, with the layout constraint it would pick.

    Inductor creates that fallback itself, but up to PT 2.12 it first formats the op's IR arguments into an INFO log
    line, whatever the log level: each argument prints the extern kernels upstream of it, a shared one once per path,
    so an op first met deep in a chain of custom ops formats a string exponential in the chain's depth. A model's
    graph under graph weight offload, one graph for the whole model, never finished compiling.
    """
    from torch._inductor import config as inductor_config
    from torch._inductor.decomposition import decompositions
    from torch._inductor.lowering import FALLBACK_ALLOW_LIST, lowerings, make_fallback, tag_to_layout_constraint
    from torch._library.utils import get_layout_constraint_tag, is_builtin

    if not inductor_config.implicit_fallbacks:
        return
    for module in graph.modules():
        if not isinstance(module, fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.op != "call_function":
                continue
            target = node.target
            # ``torch.ops.ns.op(x)`` leaves the packet in a Dynamo graph; Inductor meets one of its overloads.
            if isinstance(target, torch._ops.OpOverloadPacket):
                ops = [getattr(target, name) for name in target.overloads()]
            else:
                ops = [target]
            for op in ops:
                if (
                    isinstance(op, torch._ops.OpOverload)
                    and not is_builtin(op)
                    and op not in lowerings
                    and op not in decompositions
                    and op.name().split(".")[0] not in FALLBACK_ALLOW_LIST
                ):
                    tag = get_layout_constraint_tag(op, with_default=True)
                    make_fallback(op, layout_constraint=tag_to_layout_constraint(tag))


class CompilerInterface:
    """
    The interface for a compiler that can be used by MagiCompiler.
    """

    # The name of the compiler, e.g. inductor. This is a class-level attribute.
    name: str

    @abstractmethod
    def initialize_cache(self, cache_dir: Path):
        """
        when the MagiCompiler process uses `cache_dir` as the cache directory,
        the compiler should initialize itself with the cache directory,
        e.g. by re-directing its own cache directory to a sub-directory.

        prefix can be used in combination with cache_dir to figure out the base
        cache directory, e.g. there're multiple parts of model being compiled,
        but we want to share the same cache directory for all of them.

        e.g.
        cache_dir = "/path/to/dir/backbone", prefix = "backbone"
        cache_dir = "/path/to/dir/eagle_head", prefix = "eagle_head"
        """
        pass

    @property
    @abstractmethod
    def hash(self) -> str:
        """
        Gather all the relevant information from the config, to compute a hash so that we can cache the compiled model.

        This function should only consider the information that is specific to the compiler.
        """
        return ""

    @abstractmethod
    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        inductor_compile_config: dict[str, Any],
        runtime_shape: int | None = None,
        key: str | None = None,
    ) -> tuple[Callable | None, Any | None]:
        """
        Compile the graph with the given example inputs and compiler config,
        with a runtime shape. If the `runtime_shape` is None, it means
        the `example_inputs` have a dynamic shape. Otherwise, the
        `runtime_shape` specifies the shape of the inputs.
        Right now we only support one variable shape for all inputs, which is the sequence length
        (number of tokens) during inference.

        Dynamo will make sure `graph(*example_inputs)` is valid.

        The function should return a compiled callable function, as well as
        a handle that can be used to directly load the compiled function.

        The handle should be a plain Python object, preferably a string or a
        file path for readability.

        If the compiler doesn't support caching, it should return None for the
        handle. If the compiler fails to compile the graph, it should return
        None for the compiled function as well.

        `key` is required for StandaloneInductorAdapter, it specifies where to
        save the compiled artifact. The compiled artifact gets saved to
        `cache_dir/key`.
        """
        return None, None

    @abstractmethod
    def load(
        self, graph: fx.GraphModule, example_inputs: list[Any], cache_entry: CacheEntry, cache_handle: CacheHandle
    ) -> Callable:
        """
        Load the compiled function from the handle. Raises an error if the handle is invalid.

        The handle is the second return value of the `compile` function.
        """
        raise NotImplementedError("caching is not supported")


class InductorStandaloneAdaptor(CompilerInterface):
    """
    The adaptor for the Inductor compiler, which requires PyTorch 2.8+.

    Mainly reuses the standalone_compile function from PyTorch Inductor.
    """

    name = "inductor_standalone"

    def __init__(self, compile_config):
        from magi_compiler.config import CompileConfig

        self.compile_config: CompileConfig = compile_config
        self._last_output_strides: list[tuple[int, ...] | None] | None = None

    @property
    def hash(self) -> str:
        # summarize system state and pytorch state
        from torch._inductor.codecache import CacheBase, torch_key

        factors: list[Any] = [CacheBase.get_system(), torch_key()]
        return compute_hash(factors)

    def initialize_cache(self, cache_dir: Path):
        self.cache_dir: Path = cache_dir

    @observe_lifecycle("compiler_compile")
    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        inductor_compile_config: dict[str, Any],
        runtime_shape: int | None = None,
        key: str | None = None,
    ) -> tuple[Callable | None, CacheHandle | None]:
        # Step1: Update compile settings
        compilation_counter.num_inductor_compiles += 1

        # Runtime autotuning uses concrete input sizes;
        # compile-time benchmarks of unbacked dimensions can exceed input storage.
        # Graph partition only serves Inductor's own CUDA graphs, which MagiCompiler never enables; before PT 2.10 its
        # free-symbol walk is exponential in the depth of a chain of multi-output extern kernels (custom ops).
        current_config: dict[str, Any] = {"triton.autotune_at_compile_time": False, "graph_partition": False}
        if inductor_compile_config is not None:
            current_config.update(inductor_compile_config)
        if isinstance(runtime_shape, int):
            current_config.update(
                {
                    "max_autotune": self.compile_config.enable_inductor_max_autotune,
                    "coordinate_descent_tuning": self.compile_config.enable_inductor_coordinate_descent_tuning,
                }
            )
            dynamic_shapes = "from_example_inputs"
        else:
            dynamic_shapes = "from_tracing_context"

        # Step2: Compile the graph
        _register_custom_op_fallbacks(graph)
        import torch._functorch.config as functorch_config
        from torch._inductor import standalone_compile

        scope_asserts = (
            _scope_deferred_runtime_asserts(example_inputs)
            if dynamic_shapes == "from_tracing_context"
            else contextlib.nullcontext()
        )
        stride_ctx, captured_strides = _intercept_inductor_output_strides()
        index_dtype_ctx = (
            _require_32bit_indexing_for_every_shape()
            if self.compile_config.pass_config.force_int64_indexing_for_dynamic_shapes
            else contextlib.nullcontext()
        )

        try:
            with (
                scope_asserts,
                _nonce_autograd_cache_key_on_keying_failure(),
                functorch_config.patch(autograd_cache_allow_custom_autograd_functions=True),
                stride_ctx,
                index_dtype_ctx,
            ):
                compiled_graph = standalone_compile(
                    graph, example_inputs, dynamic_shapes=dynamic_shapes, options={"config_patches": current_config}
                )
        except torch._dynamo.exc.RestartAnalysis as e:
            magi_logger.info(
                "standalone_compile raised RestartAnalysis: type=%s key=%s runtime_shape=%s "
                "restart_reason=%s placeholder_count=%s example_input_count=%s",
                type(e).__name__,
                key,
                runtime_shape,
                getattr(e, "restart_reason", None),
                len(_placeholder_names(graph)),
                len(example_inputs),
            )
            raise

        self._last_output_strides = captured_strides if captured_strides else None

        # Step3: Save the compiled artifact
        # autograd_cache_allow_custom_autograd_functions=True is required above so that
        # autograd_function_apply (a HigherOrderOperator) does not bypass AOTAutograd cache
        # key computation, which would leave aot_autograd_artifacts empty and cause save() to fail.
        # _nonce_autograd_cache_key_on_keying_failure() does the same for graphs that still cannot
        # be keyed, e.g. those with SimpleFSDP DTensor params.
        assert key is not None
        if hasattr(self, "cache_dir") and self.cache_dir is not None:
            try:
                path: Path = self.cache_dir / key
                compiled_graph.save(path=path.as_posix(), format="unpacked")
                compilation_counter.num_compiled_artifacts_saved += 1
                # A kernel saves its autotune pick beside the source it runs from, and a load runs the artifact's
                # copy of that source: run that copy here too, so the picks land where the next load looks.
                compiled_graph = _load_artifact(graph, path.as_posix())
                return compiled_graph, CacheHandle(key, path.as_posix())
            except Exception as e:
                magi_logger.warning("Failed to save compiled artifact for key '%s', skipping cache: %s", key, e)

        return compiled_graph, None

    def load(
        self, graph: fx.GraphModule, example_inputs: list[Any], cache_entry: CacheEntry, cache_handle: CacheHandle
    ) -> Callable | None:
        assert isinstance(cache_handle.key, str) and cache_handle.key is not None
        assert isinstance(cache_handle.path, str) and cache_handle.path is not None

        # AOTAutograd flattens tensor-subclass inputs such as DTensor (PyTorch 2.12 passes two values per DTensor),
        # so the generated code's arity only matches the graph's when there are none.
        if any(is_traceable_wrapper_subclass(x) for x in example_inputs):
            expected_arity = None
        else:
            expected_arity = _read_generated_code_expected_arity(cache_handle.path)
        actual_arity = len(example_inputs)
        summarized_inputs = [_summarize_compile_input(x) for x in example_inputs[:8]]
        magi_logger.info(
            "artifact load ABI observe: key=%s runtime_shape=%s graph_index=%s "
            "placeholder_count=%s example_input_count=%s expected_input_count=%s sample_inputs=%s",
            cache_handle.key,
            cache_entry.runtime_shape,
            cache_entry.graph_index,
            len(_placeholder_names(graph)),
            actual_arity,
            expected_arity,
            summarized_inputs,
        )
        if expected_arity is not None and expected_arity != actual_arity:
            magi_logger.info(
                "skip artifact load because ABI arity mismatch: key=%s runtime_shape=%s graph_index=%s "
                "expected_input_count=%s actual_input_count=%s",
                cache_handle.key,
                cache_entry.runtime_shape,
                cache_entry.graph_index,
                expected_arity,
                actual_arity,
            )
            return None

        return _load_artifact(graph, cache_handle.path)


EAGER_GRAPH_PASSES_KEY = "magi_eager_graph_passes"
"""``inductor_compile_config`` key of the passes ``EagerAdaptor`` calls with each FX piece, editing it in
place, where Inductor's scheduler runs ``reorder_for_compute_comm_overlap_passes`` on its nodes."""


class EagerAdaptor(CompilerInterface):
    """Runs each FX piece as it is, after its graph passes. It caches the piece those passes leave, so that a load
    skips them: the eager cost profile times every node on the card, and in lockstep with every rank."""

    name = "eager"
    artifact_file = "graph_module.pkl"

    def __init__(self):
        self.cache_dir: Path | None = None

    @property
    def hash(self) -> str:
        # A piece pickles node by node, its ops by name.
        return compute_hash([torch.__version__, "graph_pickler"])

    def initialize_cache(self, cache_dir: Path):
        self.cache_dir = cache_dir

    @observe_lifecycle("compiler_compile")
    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        inductor_compile_config: dict[str, Any],
        runtime_shape: int | None = None,
        key: str | None = None,
    ) -> tuple[Callable | None, CacheHandle | None]:
        compilation_counter.num_eager_compiles += 1
        # The split interpreter calls this under fake mode; the passes time real kernels and exchange with peers.
        with unset_fake_temporarily():
            # Every runtime shape runs this same graph, so its passes run once, on the general-shape compile.
            if runtime_shape is None:
                for graph_pass in (inductor_compile_config or {}).get(EAGER_GRAPH_PASSES_KEY, ()):
                    graph_pass(graph)
            if self.cache_dir is None or key is None:
                return graph, None
            path = self.cache_dir / key
            try:
                path.mkdir(parents=True, exist_ok=True)
                (path / self.artifact_file).write_bytes(dumps_graph_module(graph))
            except Exception as e:
                magi_logger.warning("Failed to save eager piece for key '%s', skipping cache: %s", key, e)
                return graph, None
        compilation_counter.num_compiled_artifacts_saved += 1
        return graph, CacheHandle(key, path.as_posix())

    def load(
        self, graph: fx.GraphModule, example_inputs: list[Any], cache_entry: CacheEntry, cache_handle: CacheHandle
    ) -> Callable:
        with unset_fake_temporarily():
            return loads_graph_module((Path(cache_handle.path) / self.artifact_file).read_bytes())
