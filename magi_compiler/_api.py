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

import functools
import inspect
import os
import weakref
from contextlib import contextmanager, nullcontext
from typing import Callable
from unittest.mock import patch

import torch
from torch import nn
from torch._dynamo.exc import TensorifyScalarRestartAnalysis
from torch._dynamo.guards import GuardsStatePickler
from torch._dynamo.output_graph import OutputGraph
from torch._dynamo.symbolic_convert import InliningInstructionTranslator, TensorifyState

from magi_compiler.config import inductor_cache_dump_path, magi_depyf_dump_path, triton_cache_dump_path
from magi_compiler.magi_backend.compile_artifacts import guards_reducer_override
from magi_compiler.magi_backend.float_specializations import remove_frozen_float_inputs
from magi_compiler.magi_backend.magi_compiler_base import MagiCompileState
from magi_compiler.utils import compilation_counter, envs, magi_logger
from magi_compiler.utils.compile_time_monitor import CompileMonitor

from .config import CompileConfig, CompileMode


# =============================================================================
# Workaround: TorchInductor autotune get_raw_stream
# =============================================================================
# TorchInductor autotune code blocks may reference get_raw_stream() without
# defining it, causing "name 'get_raw_stream' is not defined" at runtime.
# Register it as a builtin so the exec'd autotune snippets can always find it.
def _patch_get_raw_stream():
    try:
        import builtins

        from torch._C import _cuda_getCurrentRawStream as _get_raw_stream
    except Exception:
        return
    if not hasattr(builtins, "get_raw_stream"):
        builtins.get_raw_stream = _get_raw_stream


_patch_get_raw_stream()


# =============================================================================
# Dynamo Config Isolation
# =============================================================================
_DEFAULT_DYNAMO_CONFIG: dict = torch._dynamo.config.get_config_copy()


@contextmanager
def _isolated_dynamo_config():
    """
    Context manager that provides an isolated dynamo config environment.

    Ensures that any changes made to torch._dynamo.config within this block
    do not leak out to the global state.
    """
    with torch._dynamo.config.patch(**_DEFAULT_DYNAMO_CONFIG):
        yield


def get_attr_name_for_wrapper_installed_flag() -> str:
    return "_magi_wrapper_installed"


def get_attr_name_for_bound_wrapper_flag(entry_name: str) -> str:
    """Name the marker saying *entry_name* has already been patched on this instance.

    Deliberately not the class-level flag: the class decorator sets that one and then
    patches each new instance from __init__, and an instance inherits it, so reading it
    here would skip the patching it is supposed to guard. Per method, so an instance can
    carry more than one entry point.
    """
    return f"_magi_wrapper_installed_for_{entry_name}"


def get_attr_name_for_state(entry_name: str) -> str:
    """Name the attribute holding an entry point's compile state, one per topology.

    The state owns the captured bytecode and AOT artifacts that _run_orchestration's fast
    paths replay directly, without going through dynamo's guards. Those artifacts have the
    ProcessGroup they traced with baked in, because a ProcessGroup is not something dynamo
    can turn into a graph input. So a runtime that changes CP/DP between calls -- what
    adaptive DP does between requests -- needs one state per topology; a shared one would
    replay the first topology's graph under every later one. Keyed this way each topology
    compiles once and is reused whenever the runtime returns to it.

    MAGI_COMPILE_TOPOLOGY_KEY is set by the runtime on every mesh change; empty means a
    single fixed topology, i.e. the plain name.
    """
    topology = os.environ.get("MAGI_COMPILE_TOPOLOGY_KEY", "")
    suffix = f"__{topology}" if topology else ""
    return f"_magi_state_for_{entry_name}{suffix}"


def _run_orchestration(state: MagiCompileState, args, kwargs):
    """
    Central orchestration logic for magi_compile.

    Dispatch order:
    0. TORCH_COMPILE — short-circuit before MAGI-specific logic.
    1. JIT Fast Path: If bytecode is already captured, swap and run.
    2. AOT Fast Path: If AOT artifacts exist, load, swap, and run.
    3. First-time Compilation (MAGI_COMPILE only):
       - Run Dynamo tracing/compilation.
       - Capture compiled bytecode (for future JIT fast path).
       - (Optional) Perform AOT compilation and save artifacts.
    """
    compile_mode = state.compile_config.compile_mode

    if compile_mode == CompileMode.TORCH_COMPILE:
        if state.compiled_entry is None:
            state._ensure_compiled()
            # First invocation triggers lazy Dynamo tracing; apply the
            # isolated config so _DEFAULT_DYNAMO_CONFIG overrides take effect.
            with _isolated_dynamo_config():
                return state.compiled_entry(*args, **kwargs)
        return state.compiled_entry(*args, **kwargs)

    # --- MAGI_COMPILE path below ---

    # JIT Fast Path
    if state.jit_compiled_code is not None:
        with state.dispatch_to_compiled_fwd(mode="jit") as compiled_runtime_invoker:
            return compiled_runtime_invoker(*args, **kwargs)

    # AOT Fast Path
    if state.compile_config.aot:
        try:
            with _compile_cache_env(state.compile_config.cache_root_dir):
                if state.aot_compiled_fn or state.load_aot_compile_artifacts():
                    with state.dispatch_to_compiled_fwd(mode="aot") as compiled_runtime_invoker:
                        return compiled_runtime_invoker(*args, **kwargs)
        except TensorifyScalarRestartAnalysis:
            # A replay compiles only once the backend cache it rebuilds from is gone, and only Dynamo can retrace.
            magi_logger.warning("AOT replay of %s missed its backend cache: compiling it again", state.original_code_for_hook)
            state.aot_compiled_fn = None

    # First compilation
    _apply_shape_marks(state, args, kwargs)

    magi_logger.info(f"Start compiling function {state.original_code_for_hook}")
    torch._dynamo.eval_frame.remove_from_cache(state.original_code_for_hook)
    CompileMonitor().start()

    try:
        with _compilation_context(state):
            state._ensure_compiled()

            if state.compile_config.aot:
                try:
                    state.aot_compile(*args, **kwargs)
                except RuntimeError as e:
                    # A graph AOT cannot compile still runs, compiled JIT.
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        raise
                    magi_logger.warning(
                        "AOT compile failed (%s: %s), falling back to JIT path for %s",
                        type(e).__name__,
                        e,
                        state.original_code_for_hook,
                    )
                    state.compile_config = state.compile_config.model_copy(update={"aot": False})
                    state.compiled_entry = None
                    torch._dynamo.reset()
                    state._ensure_compiled()
                    with state._jit_capture_compiled_bytecode():
                        return state.compiled_entry(*args, **kwargs)
            else:
                with state._jit_capture_compiled_bytecode():
                    return state.compiled_entry(*args, **kwargs)

        if state.compile_config.aot:
            state.save_aot_compile_artifacts()
            with (
                _compile_cache_env(state.compile_config.cache_root_dir),
                state.dispatch_to_compiled_fwd(mode="aot") as compiled_runtime_invoker,
            ):
                return compiled_runtime_invoker(*args, **kwargs)
    finally:
        CompileMonitor().end()
        state.traced_files.clear()


# The tag names the object's cache dir, so it may name only one live object per process; an AOT replay's
# rebuilt backend finds its object by it.
_TAG_OWNERS: weakref.WeakValueDictionary[str, object] = weakref.WeakValueDictionary()


def _resolve_model_tag(model_tag: str | Callable[[object], str | None] | None, compile_obj: object) -> str:
    """The given tag, else ``{call order}_{class/function name}``, unique by the call order."""
    tag = model_tag(compile_obj) if callable(model_tag) else model_tag
    if tag is None:
        tag = f"{compilation_counter.num_models_seen}_{getattr(compile_obj, '__name__', type(compile_obj).__name__)}"
    owner = _TAG_OWNERS.setdefault(tag, compile_obj)
    if owner is not compile_obj:
        raise ValueError(f"model_tag {tag!r} is already used by another live {type(owner).__name__} in this process")
    return tag


def _lazy_init_magi_state(
    state_holder: object,
    compile_obj: object,
    dynamic_arg_dims: dict[str, int | list[int]] | None,
    conf: CompileConfig,
    model_tag: str | Callable[[object], str | None] | None,
    target_method_name: str | None,
    state_attr: str,
):
    """Lazily initialize MagiCompileState and attach it on ``state_attr``."""
    if getattr(state_holder, state_attr, None) is not None:
        return

    compilation_counter.num_models_seen += 1
    model_tag = _resolve_model_tag(model_tag, compile_obj)

    setattr(
        state_holder,
        state_attr,
        MagiCompileState(
            compile_obj, conf, model_tag=model_tag, dynamic_arg_dims=dynamic_arg_dims, target_method_name=target_method_name
        ),
    )


def _magi_compile_class(
    cls: type, dynamic_arg_dims: dict[str, int | list[int]], conf: CompileConfig, model_tag: str, method_name: str
):
    """Install class-level compilation for ``method_name``.

    This wraps ``cls.__init__`` so every new instance is patched by
    ``_magi_compile_bound_method`` after initialization.
    """
    compile_flag_attr = get_attr_name_for_wrapper_installed_flag()
    if getattr(cls, compile_flag_attr, False):
        return cls

    if not callable(getattr(cls, method_name, None)):
        raise AttributeError(f"{cls.__name__} has no callable method '{method_name}'")

    old_init = cls.__init__

    @functools.wraps(old_init)
    def wrapped_init(self, *args, **kwargs):
        old_init(self, *args, **kwargs)
        _magi_compile_bound_method(self, dynamic_arg_dims, conf, model_tag, method_name=method_name)

    cls.__init__ = wrapped_init
    setattr(cls, compile_flag_attr, True)
    return cls


def _magi_compile_bound_method(
    instance: object, dynamic_arg_dims: dict[str, int | list[int]], conf: CompileConfig, model_tag: str, method_name: str
):
    """Patch one instance method with compiled routing."""
    if not callable(getattr(instance, method_name, None)):
        raise AttributeError(f"{instance.__class__.__name__} instance has no callable method '{method_name}'")

    installed_attr = get_attr_name_for_bound_wrapper_flag(method_name)
    if getattr(instance, installed_attr, False):
        return instance

    if isinstance(instance, nn.Module) and conf.offload_config.graph_weight_offload:
        if conf.compile_mode != CompileMode.MAGI_COMPILE:
            raise ValueError(
                "offload_config.graph_weight_offload requires compile_mode=MAGI_COMPILE: "
                "host-first parks selected weights as empty CUDA stand-ins and only the Magi "
                f"backend inserts magi::h2d_load. Got compile_mode={conf.compile_mode.value}. "
                "TORCH_COMPILE and NONE skip that rewrite and would read the empty stand-in."
            )
        if not conf.disable_graph_split:
            raise ValueError(
                "offload_config.graph_weight_offload requires disable_graph_split=True: the residency "
                "budget (offload_max_device_weight_mib) is spent once per Inductor compile, so every "
                "piecewise subgraph would spend it again, and no load can be hoisted across a split. "
                f"Set disable_graph_split=True in {type(instance).__name__}'s config_patch, or disable "
                "graph_weight_offload for this model."
            )
        from magi_compiler.passes.weight_offload import install_host_first_hooks

        install_host_first_hooks(
            instance=instance,
            min_weight_bytes=conf.offload_config.offload_min_shard_mib * 1024 * 1024,
            host_weight_sharing=conf.offload_config.offload_host_weight_sharing,
        )

    old_method = getattr(instance, method_name)

    @torch.compiler.disable()
    def new_call(*args, **kwargs):
        # Per call, not per wrap: the name carries the topology, and adaptive DP changes
        # topology between calls. Binding it at construction pinned every later call to
        # the topology that happened to be live back then.
        state_attr = get_attr_name_for_state(method_name)
        state = getattr(instance, state_attr, None)
        if state is None:
            _lazy_init_magi_state(instance, instance, dynamic_arg_dims, conf, model_tag, method_name, state_attr)
            state = getattr(instance, state_attr)

        if torch.compiler.is_compiling():
            return old_method(*args, **kwargs)

        from magi_compiler.passes.weight_offload import reject_pending_handoff

        reject_pending_handoff(instance)

        return _run_orchestration(state, args, kwargs)

    setattr(instance, method_name, new_call)
    setattr(instance, installed_attr, True)
    return instance


def _magi_compile_function(func: Callable, dynamic_arg_dims: dict[str, int | list[int]], conf: CompileConfig, model_tag: str):
    """Wrap a function entry with compiled routing."""
    if getattr(func, get_attr_name_for_wrapper_installed_flag(), False):
        return func

    @torch.compiler.disable()
    @functools.wraps(func)  # for the original function name and docstring
    def wrapper(*args, **kwargs):
        state_attr = get_attr_name_for_state("function")  # per call: see _magi_compile_bound_method
        state = getattr(wrapper, state_attr, None)
        if state is None:
            _lazy_init_magi_state(wrapper, func, dynamic_arg_dims, conf, model_tag, None, state_attr)
            state = getattr(wrapper, state_attr)

        if torch.compiler.is_compiling():
            return func(*args, **kwargs)

        return _run_orchestration(state, args, kwargs)

    setattr(wrapper, get_attr_name_for_wrapper_installed_flag(), True)
    return wrapper


def _resolve_nested_arg(bound_args: inspect.BoundArguments, key: str):
    """
    resolve the actual argument value from the key in dynamic_arg_dims.
    support nested arguments, e.g. "arg.attr"
    """
    if "." in key:
        base_k, *path = key.split(".")
    else:
        base_k, path = key, []

    arg = bound_args.arguments.get(base_k)
    if arg is None:
        return None

    for field in path:
        if arg is None:
            break
        if isinstance(arg, dict):
            arg = arg[field]
        else:
            arg = getattr(arg, field)
    return arg


def _apply_shape_marks(state: MagiCompileState, args, kwargs):
    """
    Main entry point for applying dynamic and static shape marks.

    This is called just before Dynamo tracing to ensure dimensions are
    correctly generalized in the captured graph.
    """
    sig = inspect.signature(state.original_entry)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    dynamic_records = _mark_dynamic_shapes(state, bound)

    _mark_static_shapes(bound, dynamic_records, owner=state.obj if state.target_method_name else None)


def _mark_dynamic_shapes(state: MagiCompileState, bound):
    """
    Manually mark dynamic dimensions for arguments specified in dynamic_arg_dims.
    """
    dynamic_records = {}

    for k, dims in state.dynamic_arg_dims.items():
        arg = _resolve_nested_arg(bound, k)
        if arg is None:
            continue

        dims = [dims] if isinstance(dims, int) else dims
        assert isinstance(arg, torch.Tensor), f"Expected tensor for {k}, got {type(arg)}"

        final_dims = [arg.ndim + d if d < 0 else d for d in dims]

        for d in final_dims:
            dim_size = arg.shape[d]
            if dim_size <= 1:
                raise ValueError(
                    f"Argument '{k}' has size {dim_size} on dynamic dim {d}. "
                    "PyTorch Dynamo specializes on 0/1 sizes (see "
                    "https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/"
                    "dynamic_shapes_zero_one_specialization.html), "
                    "so this dimension will NOT be treated as dynamic. "
                    "Use an initial input with size >= 2 on dynamic dims to enable shape generalization."
                )

        torch._dynamo.mark_dynamic(arg, final_dims)

        dynamic_records[id(arg)] = set(final_dims)

    return dynamic_records


def _mark_static_shapes(bound, dynamic_records, owner=None):
    """
    Mark static dimensions for tensors that are not marked as dynamic,
    dynamic_records is a dictionary that maps the id of the tensor to the set of dynamic dimensions.
    """
    visited = set()

    def traverse_and_mark(obj):
        obj_id = id(obj)
        if obj_id in visited or isinstance(obj, (int, float, str, bool, type(None))):
            return
        visited.add(obj_id)

        if isinstance(obj, torch.Tensor):
            dyn_dims = dynamic_records.get(obj_id, set())
            for dim_idx in range(obj.ndim):
                if dim_idx not in dyn_dims:
                    torch._dynamo.mark_static(obj, dim_idx)
            return

        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                traverse_and_mark(item)

        elif isinstance(obj, dict):
            for val in obj.values():
                traverse_and_mark(val)

        elif hasattr(obj, '__dict__'):
            for val in vars(obj).values():
                traverse_and_mark(val)

        elif hasattr(obj, '__slots__'):
            for slot in obj.__slots__:
                if hasattr(obj, slot):
                    traverse_and_mark(getattr(obj, slot))

    for arg_val in bound.arguments.values():
        traverse_and_mark(arg_val)

    if owner is not None:
        traverse_and_mark(owner)


@contextmanager
def _compile_cache_env(cache_root_dir: str):
    """Point the Inductor and Triton caches into magi's managed cache tree.

    Compiles run under it, and so do AOT loads and calls: those launch the kernels a compile built, and Triton builds a
    custom op's kernels on their first launch, so outside of it they would miss what the compile cached.
    """
    with (
        # Scope only the cache env vars; patch.dict(os.environ, ...) clears and restores the whole environ on exit,
        # wiping unrelated env vars set by lazy imports during compilation.
        envs.set_env_var("TORCHINDUCTOR_CACHE_DIR", inductor_cache_dump_path(cache_root_dir).as_posix()),
        envs.set_env_var("TRITON_CACHE_DIR", triton_cache_dump_path(cache_root_dir).as_posix()),
        # Enable Triton autotune result disk cache.  With
        # autotune_at_compile_time=False, autotuning runs on the first
        # forward pass.  This flag persists the selected configs as
        # .autotune.json in TRITON_CACHE_DIR (which points to
        # persistent AFS).  Subsequent cold starts (verify pods) read
        # the cached results and skip benchmarking entirely,
        # eliminating ~3-5 min first-forward overhead.
        envs.set_env_var("TRITON_CACHE_AUTOTUNING", "1"),
    ):
        yield


@contextmanager
def _compilation_context(state: MagiCompileState):
    """Active only during first-time Dynamo tracing + inductor compilation.

    Isolates all dynamo config changes so they do not leak to the caller.

    Dynamo config patches:
    - assume_static_by_default=False: Python int attrs (e.g. group_size_cpu)
      become SymInt graph inputs instead of specialized constants.
    - enable_cpp_symbolic_shape_guards=False: C++ guards do not support
      the symbolic shape patterns produced by our dynamic setup.
    - force_nn_module_property_static_shapes=False: allow nn.Module tensor
      properties (e.g. registered buffers) to keep dynamic shapes.
    - enable_aot_compile=True: so that torch.compile produces an
      .aot_compile entry-point (harmless for JIT path).

    All dynamo config is restored on exit via ``_isolated_dynamo_config``
    (a full snapshot-restore), which also catches any implicit config
    mutations made by Dynamo internals during compilation.

    Float specializations: ``TensorifyState`` starts from the floats the last
    compile under this model's cache directory restarted for, so a cached graph
    traces once, and is emptied on exit. A ``TensorifyScalarRestartAnalysis``
    records the float inputs to specialize by symbol name ("zf0", ...) and
    Dynamo leaves them set once that compile succeeds; every later frame names
    its floats from "zf0" again, so another compile's entry would specialize
    them on the first attempt and skip the restart. Ranks whose compile
    histories differ would then take different compile paths
    (one trace vs a restart and retrace) and pair the collectives inside
    compilation across those paths. ``remove_frozen_float_inputs`` specializes
    the floats the trace itself fixed, so those never restart a trace.

    Tracing hooks:
    - _hijack_inline_call: collect traced Python source files for
      compilation cache invalidation.

    Inductor env: ``_compile_cache_env``.
    - explain_compilation: capture compilation debug artifacts, unless ``enable_magi_depyf`` is off.
    """
    from .magi_depyf.inspect import explain_compilation

    _magi_depyf_dump_path = magi_depyf_dump_path(state.compile_config.cache_root_dir, state.model_tag)

    with (
        _isolated_dynamo_config(),
        patch.object(torch._dynamo.config, "assume_static_by_default", False),
        patch.object(torch._dynamo.config, "enable_cpp_symbolic_shape_guards", False),
        patch.object(torch._dynamo.config, "force_nn_module_property_static_shapes", False),
        patch.object(torch._dynamo.config, "enable_aot_compile", True),
        patch.object(OutputGraph, "remove_tensorify_specialized_graphargs", remove_frozen_float_inputs),
        patch.object(GuardsStatePickler, "reducer_override", guards_reducer_override(GuardsStatePickler.reducer_override)),
        _hijack_inline_call_to_collect_traced_files(state),
        _compile_cache_env(state.compile_config.cache_root_dir),
        explain_compilation(_magi_depyf_dump_path.as_posix()) if state.compile_config.enable_magi_depyf else nullcontext(),
    ):
        TensorifyState.clear()
        state.float_specializations.seed()
        try:
            yield
        finally:
            TensorifyState.clear()


# Collect all relevant files traced by Dynamo, re-compile the model when any of these files change.
# 1. the file containing the top-level forward function
# 2. hijack function to know all the functions called during Dynamo tracing, every time Dynamo sees a function call, it will inline
# the function by calling InliningInstructionTranslator.inline_call_
def _hijack_inline_call_to_collect_traced_files(state: MagiCompileState):
    state.traced_files.add(state.original_code_for_hook.co_filename)
    inline_call = InliningInstructionTranslator.inline_call_

    def patched(self_):
        state.traced_files.add(self_.f_code.co_filename)
        return inline_call(self_)

    return patch.object(InliningInstructionTranslator, "inline_call_", patched)


def _infer_dynamic_arg_dims(fn: Callable, context_name: str) -> dict[str, int | list[int]]:
    sig = inspect.signature(fn)
    dims = {}
    for k, v in sig.parameters.items():
        if k == "self":
            continue
        if v.annotation in [torch.Tensor, torch.Tensor | None]:
            dims[k] = 0
    magi_logger.info(f"Inferred dynamic dims for {context_name}: {list(dims.keys())}")
    return dims


def _check_dynamic_arg_dims(inferred_dims: dict[str, int | list[int]], target_func: Callable):
    for k in inferred_dims:
        base_k = k.split(".")[0]
        # Skip "self" parameter check for bound methods
        if base_k == "self" and inspect.ismethod(target_func):
            continue
        # Also need to consider that `target_func` might be an unbound method (e.g. MyModel.forward)
        # However, for signature, `self` is typically included.
        assert base_k in inspect.signature(target_func).parameters, f"Argument {base_k} (from {k}) not found in {target_func}"
