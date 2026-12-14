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
import gc
import inspect
import os
import shutil
import socket
import time
import weakref
from collections.abc import Collection, Sequence
from contextlib import contextmanager, nullcontext
from typing import Callable
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch import nn
from torch._dynamo.exc import TensorifyScalarRestartAnalysis
from torch._dynamo.guards import GuardsStatePickler
from torch._dynamo.output_graph import OutputGraph
from torch._dynamo.symbolic_convert import InliningInstructionTranslator, TensorifyState

from magi_compiler.config import inductor_cache_dump_path, magi_depyf_dump_path, triton_cache_dump_path
from magi_compiler.cuda.cudart import pin_memory_in_place
from magi_compiler.magi_backend.compile_artifacts import guards_reducer_override
from magi_compiler.magi_backend.float_specializations import remove_frozen_float_inputs
from magi_compiler.magi_backend.magi_compiler_base import MagiCompileState
from magi_compiler.utils import compilation_counter, envs, magi_logger
from magi_compiler.utils.compile_time_monitor import CompileMonitor
from magi_compiler.utils.hash import as_flat_bytes, compute_tensor_fingerprint
from magi_compiler.utils.host_memory import fmt_host_mem
from magi_compiler.utils.torch_threads import intra_op_threads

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
                    # SimpleFSDP/DTensor aot_compile_fullgraph is unsupported; VAE still uses MAGI_COMPILE_AOT=1.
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

    if issubclass(cls, nn.Module) and conf.offload_config.model_cpu_offload:
        _patch_cpu_offload_apply(cls, conf)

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

        if state.compile_config.offload_config.model_cpu_offload and state.jit_compiled_code is None:
            args = offload(args)
            kwargs = offload(kwargs)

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


def _shm_path(cls_name: str, dtype: torch.dtype, rank: int | None = None) -> str:
    """Build the /dev/shm path for a shared weight file."""
    dtype_str = str(dtype).split(".")[-1]
    suffix = f"_rank{rank}" if rank is not None else ""
    return f"{envs.MAGI_SHARED_BIN_PATH}/magi_model_shared_{dtype_str}_{cls_name}{suffix}.bin"


def _pack_params_flat(flat: torch.Tensor, param_list: list[tuple[str, torch.Tensor]]) -> None:
    """Copy a list of named tensors into a contiguous flat buffer."""
    offset = 0
    for _, tensor in param_list:
        numel = tensor.numel()
        flat[offset : offset + numel].copy_(tensor.view(-1))
        offset += numel


def _split_flat_to_params(flat: torch.Tensor, param_list: list[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Return views into *flat* shaped like the original parameters."""
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for name, orig in param_list:
        numel = orig.numel()
        view = flat[offset : offset + numel].view(orig.shape)
        if orig.requires_grad:
            view.requires_grad_(True)
        out[name] = view
        offset += numel
    return out


def _assign_param(module: nn.Module, dotted_name: str, new_tensor: torch.Tensor) -> None:
    """Replace a single parameter/buffer in *module* by its dotted path."""
    parts = dotted_name.rsplit(".", 1)
    parent = module.get_submodule(parts[0]) if len(parts) == 2 else module
    attr = parts[-1]
    old = getattr(parent, attr)
    if isinstance(old, nn.Parameter):
        parent.register_parameter(attr, nn.Parameter(new_tensor, requires_grad=new_tensor.requires_grad))
    else:
        setattr(parent, attr, new_tensor)


def _stream_copy_and_replace(module: nn.Module, giant: torch.Tensor, param_list: list[tuple[str, torch.Tensor]]) -> None:
    """Copy each param into *giant*, replace in module immediately.

    By replacing before moving to the next param, only one param's worth
    of duplication exists at any moment (peak ≈ 1× instead of 2×).
    """
    offset = 0
    for i, (name, tensor) in enumerate(param_list):
        numel = tensor.numel()
        giant[offset : offset + numel].copy_(tensor.view(-1))
        view = giant[offset : offset + numel].view(tensor.shape)
        if tensor.requires_grad:
            view.requires_grad_(True)
        _assign_param(module, name, view)
        param_list[i] = (name, view)
        offset += numel


def _create_empty_shm(shm_path: str, total_numel: int, dtype: torch.dtype) -> torch.Tensor:
    """Create an empty mmap file and return the mapped tensor."""
    elem_size = torch.empty(0, dtype=dtype).element_size()
    with open(shm_path, "wb") as f:
        f.truncate(total_numel * elem_size)
    return torch.from_file(shm_path, shared=True, size=total_numel, dtype=dtype, device="cpu")


#: Free space a host's shared-memory directory must keep on top of the weights it shares.
_SHM_HEADROOM_BYTES = 256 << 20


def _rank_identical_params(
    grouped_params: dict[torch.dtype, list[tuple[str, torch.Tensor]]]
) -> tuple[set[str], list[torch.dtype]]:
    """Params every rank on this host holds identically (by fingerprint), and the dtypes any host shares.

    Every rank must call this together. The dtype list is the same on every rank, so all of them run the same
    barriers in :func:`_materialize_shm_weights`. Nothing is shared without a gloo group, on a host with one rank,
    or on a host whose shared-memory directory cannot hold the shared weights: writing past a full tmpfs is SIGBUS.
    """
    from magi_compiler.utils.dist_utils import get_cpu_gloo_group

    group = get_cpu_gloo_group()
    if group is None:
        magi_logger.warning('[offload] gloo group unavailable, keeping every weight per rank (safe default)')
        return set(), []

    local = {
        name: (t.dtype, compute_tensor_fingerprint(t), t.numel() * t.element_size())
        for params in grouped_params.values()
        for name, t in params
    }
    free = shutil.disk_usage(envs.MAGI_SHARED_BIN_PATH).free
    gathered: list = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (socket.gethostname(), free, local), group=group)
    hosts: dict[str, list[dict]] = {}
    host_free: dict[str, int] = {}
    for host, rank_free, prints in gathered:
        hosts.setdefault(host, []).append(prints)
        host_free[host] = min(rank_free, host_free.get(host, rank_free))
    shared = {
        host: {name for name, fp in peers[0].items() if all(p.get(name) == fp for p in peers[1:])} if len(peers) > 1 else set()
        for host, peers in hosts.items()
    }
    me = socket.gethostname()
    for host, names in shared.items():
        need = sum(hosts[host][0][name][2] for name in names)
        if names and need + _SHM_HEADROOM_BYTES > host_free[host]:
            if host == me:
                magi_logger.warning(
                    '[offload] %s has %.1f GiB free, sharing needs %.1f GiB: keeping every weight per rank',
                    envs.MAGI_SHARED_BIN_PATH,
                    host_free[host] / 2**30,
                    need / 2**30,
                )
            shared[host] = set()
    dtypes = {hosts[host][0][name][0] for host, names in shared.items() for name in names}
    return shared[me], sorted(dtypes, key=str)


def _pin_per_rank(
    module: nn.Module, grouped_params: dict[torch.dtype, list[tuple[str, torch.Tensor]]], buffers: list[torch.Tensor]
) -> None:
    """Move each dtype of *grouped_params* into one plain pinned buffer of this rank's own."""
    for dtype, param_list in grouped_params.items():
        giant = torch.empty(sum(t.numel() for _, t in param_list), dtype=dtype, device="cpu")
        _stream_copy_and_replace(module, giant, param_list)
        pin_memory_in_place(giant)
        buffers.append(giant)


def _split_shared(
    grouped_params: dict[torch.dtype, list[tuple[str, torch.Tensor]]], shared: Collection[str]
) -> tuple[dict[torch.dtype, list[tuple[str, torch.Tensor]]], dict[torch.dtype, list[tuple[str, torch.Tensor]]]]:
    """*grouped_params* split by dtype into the params this rank keeps (own) and those named in *shared* (common)."""
    own: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    common: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    for dtype, param_list in grouped_params.items():
        for name, tensor in param_list:
            (common if name in shared else own).setdefault(dtype, []).append((name, tensor))
    return own, common


def _materialize_shm_weights(
    module: nn.Module,
    grouped_params: dict[torch.dtype, list[tuple[str, torch.Tensor]]],
    local_rank: int,
    shared: Collection[str] = (),
    shared_dtypes: Sequence[torch.dtype] = (),
) -> None:
    """Replace module params with pinned CPU tensors; consumes *grouped_params*.

    Uses streaming copy-and-replace so only one parameter is duplicated
    at a time, keeping peak RSS near 1× model size instead of 2×.

    Params named in *shared* are identical on every rank of this host (e.g. the dense weights under expert
    parallelism): local rank 0 writes them into one mmap per dtype and every rank maps it. The rest (e.g. each EP
    rank's experts) get a plain pinned tensor per dtype on each rank. Every rank must pass the same *shared_dtypes*.
    The other ranks compare the mapped weights byte for byte with their own and keep their own copy of any that
    differ, so a fingerprint collision never swaps a rank's weights for local rank 0's.
    """
    cls_name = module.__class__.__name__
    buffers: list[torch.Tensor] = []
    # Only ``own``/``common`` may still reference the old tensors, or replacing them would not free them. A loop
    # here instead of _split_shared would leave its ``param_list`` holding the last dtype's old tensors.
    own, common = _split_shared(grouped_params, shared)
    grouped_params.clear()
    if missing := set(common) - set(shared_dtypes):
        raise ValueError(f"[offload] shared weights of dtypes {sorted(map(str, missing))} are not in shared_dtypes")

    _pin_per_rank(module, own, buffers)
    dist.barrier()
    differing: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    compare_threads = max(1, len(os.sched_getaffinity(0)) // int(os.environ.get("LOCAL_WORLD_SIZE", 1)))
    compared_bytes, compare_seconds = 0, 0.0
    for dtype in shared_dtypes:
        # Sorted by name, so every rank lays the file out the same way.
        param_list = sorted(common.pop(dtype, []), key=lambda item: item[0])
        path = _shm_path(cls_name, dtype)
        total_numel = sum(t.numel() for _, t in param_list)
        if local_rank == 0 and param_list:
            giant = _create_empty_shm(path, total_numel, dtype)
            _stream_copy_and_replace(module, giant, param_list)
        dist.barrier()
        if local_rank != 0 and param_list:
            giant = torch.from_file(path, shared=True, size=total_numel, dtype=dtype, device="cpu")
            start = time.perf_counter()
            with intra_op_threads(compare_threads):
                for (name, tensor), view in zip(param_list, _split_flat_to_params(giant, param_list).values()):
                    if torch.equal(as_flat_bytes(view), as_flat_bytes(tensor)):
                        _assign_param(module, name, view)
                    else:
                        differing.setdefault(dtype, []).append((name, tensor))
            compare_seconds += time.perf_counter() - start
            compared_bytes += giant.numel() * giant.element_size()
            param_list.clear()
        if total_numel:
            pin_memory_in_place(giant)
            buffers.append(giant)
        dist.barrier()
        if local_rank == 0 and os.path.exists(path):
            os.remove(path)

    if compared_bytes:
        magi_logger.info(
            '[offload] compared %.1f GiB of shared weights with local rank 0 in %.1f s',
            compared_bytes / 2**30,
            compare_seconds,
            rank="all",
        )
    if differing:
        names = [name for params in differing.values() for name, _ in params]
        magi_logger.warning(
            '[offload] %d weights differ from local rank 0\'s, keeping them per rank: %s', len(names), names[:5]
        )
        _pin_per_rank(module, differing, buffers)

    module._magi_giant_buffers = buffers
    gc.collect()


def _patch_cpu_offload_apply(cls: type[nn.Module], conf: CompileConfig):
    magi_logger.info(f"Enabling CPU offload for {cls}")
    _orig_apply = cls._apply

    def _cpu_apply(self, fn):
        is_cuda_lambda = getattr(fn, "__qualname__", "") == "Module.cuda.<locals>.<lambda>"
        id_cpu_lambda = getattr(fn, "__qualname__", "") == "Module.cpu.<locals>.<lambda>"
        is_to_lambda = getattr(fn, "__qualname__", "") == "Module.to.<locals>.convert"

        # Detect .to("cuda:X") by probing the lambda on a small CPU tensor.
        # .to("cpu") also produces is_to_lambda=True but should not trigger offload.
        is_to_cuda = False
        if is_to_lambda and not getattr(self, "_magi_offloaded_once", False):
            try:
                is_to_cuda = fn(torch.empty(0, device="cpu")).is_cuda
            except Exception:
                pass

        is_moving_to_gpu = is_cuda_lambda or is_to_cuda

        # after first time to call _apply(cuda), skip "Module.to" and "Module.cpu" and "Module.cuda"
        if getattr(self, "_magi_offloaded_once", False):
            if is_cuda_lambda or id_cpu_lambda or is_to_lambda:
                return self
            else:
                return _orig_apply(self, fn)
        else:
            # first time to call _apply(cuda) or _apply(to_cuda), move all parameters/buffers to CPU
            if not is_moving_to_gpu:
                return _orig_apply(self, fn)

        # move all parameters/buffers to CPU
        # Optimized: skip GPU roundtrip when tensor is already on CPU and fn
        # only changes device (not dtype). The roundtrip was originally needed
        # for cases where fn includes dtype conversion (e.g. model.to(dtype=fp16)),
        # but the common offload path is just model.cuda() with no dtype change.
        _dtype_target_cache: dict = {}

        def _force_cpu(t):
            if t.device.type == "cpu":
                dt = t.dtype
                if dt not in _dtype_target_cache:
                    probe = torch.empty(0, dtype=dt, device="cpu")
                    _dtype_target_cache[dt] = fn(probe).dtype
                target_dt = _dtype_target_cache[dt]
                if target_dt == dt:
                    return t
                return t.to(dtype=target_dt)
            return fn(t).cpu()

        _orig_apply(self, _force_cpu)
        magi_logger.info('[offload] after _force_cpu: %s', fmt_host_mem())

        # create shared memory tensors for all parameters/buffers on CPU
        if dist.is_initialized():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            full_state_dict = self.state_dict()

            grouped_params: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
            for name, tensor in full_state_dict.items():
                if tensor.device.type == "cpu":
                    dt = tensor.dtype
                    if dt not in grouped_params:
                        grouped_params[dt] = []
                    grouped_params[dt].append((name, tensor))

            full_state_dict = None

            # Which weights all ranks of a host share: config override > per-weight fingerprints
            force = conf.offload_config.force_per_rank_weights
            if force is not None:
                shared = set() if force else {name for params in grouped_params.values() for name, _ in params}
                shared_dtypes = [] if force else sorted(grouped_params, key=str)
                magi_logger.info('[offload] per_rank=%s (config force_per_rank_weights)', force)
            else:
                shared, shared_dtypes = _rank_identical_params(grouped_params)
            sizes = [
                (name in shared, t.numel() * t.element_size()) for params in grouped_params.values() for name, t in params
            ]
            magi_logger.info(
                '[offload] %d/%d weights (%.1f/%.1f GiB) are shared by the ranks of this host, the rest stay per rank',
                sum(s for s, _ in sizes),
                len(sizes),
                sum(n for s, n in sizes if s) / 2**30,
                sum(n for _, n in sizes) / 2**30,
            )

            _materialize_shm_weights(self, grouped_params, local_rank, shared, shared_dtypes)
            magi_logger.info('[offload] after SHM materialize: %s', fmt_host_mem())

            del full_state_dict, grouped_params
            gc.collect()
            magi_logger.info('[offload] after gc.collect: %s', fmt_host_mem())

        else:

            def _pinner(t):
                return t.pin_memory()

            _orig_apply(self, _pinner)

        self._magi_offloaded_once = True
        return self

    cls._apply = _cpu_apply


def offload(obj):
    if isinstance(obj, torch.Tensor):
        if obj.is_meta:
            return obj
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: offload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(offload(i) for i in obj)
    if isinstance(obj, nn.Module):
        return obj
    if hasattr(obj, '__dict__') and not isinstance(obj, (str, int, float, bool, type)):
        for k, v in vars(obj).items():
            offloaded = offload(v)
            if offloaded is not v:
                if isinstance(v, torch.Tensor):
                    magi_logger.info('[offload] %s.%s: %s -> cpu', type(obj).__name__, k, v.device)
                setattr(obj, k, offloaded)
    return obj
