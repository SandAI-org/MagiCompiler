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

import copy
import functools
import inspect
from typing import Callable, TypeVar

from ._api import (
    _check_dynamic_arg_dims,
    _infer_dynamic_arg_dims,
    _magi_compile_bound_method,
    _magi_compile_class,
    _magi_compile_function,
)
from ._magi_register_custom_op import _magi_register_custom_op_impl
from .config import CompileConfig, CompileMode, get_compile_config

_T = TypeVar("_T", bound=type)
_F = TypeVar("_F", bound=Callable)
_O = TypeVar("_O", bound=object)


def magi_compile(
    obj: _T | _O | _F | None = None,
    *,
    model_tag: str | Callable[[object], str | None] | None = None,
    dynamic_arg_dims: dict[str, int | list[int]] | None = None,
    enable_if: Callable[[], bool] | None = None,
    config_patch: Callable[[CompileConfig], CompileConfig] | None = None,
    method_name: str | None = None,
) -> _T | _O | _F | Callable[[_T | _O | _F], _T | _O | _F]:
    """
    Compile classes, instances, standalone functions, or bound methods.

    Default compile target when no explicit method is passed:
    - ``nn.Module``: compile ``forward``.
    - Non-module callable class/instance: compile ``forward`` by default;
      if missing, users must pass ``method_name`` explicitly.

    Supported target types
    ----------------------
    1) Class:
        - Hooks ``__init__`` so every new instance gets the default method compiled (same mechanism for
          ``nn.Module`` and non-module callable classes).
        - Example:
            @magi_compile
            class MyModel(nn.Module):
                def forward(self, x): return x

    2) Function (Standalone):
        - Wraps a callable with MagiCompiler's dispatch logic.
        - Useful for non-member functions or general callables.
        - Example:
            @magi_compile
            def my_func(x): return x

    3) Instance:
        - Compiles only that object’s default method (``forward`` by default, or
          explicit ``method_name`` for non-module targets).
        - Example:
            model = MyModel()
            model = magi_compile(model)

    4) Bound method:
        - Compiles that method on its ``__self__`` (works for ``nn.Module`` and plain objects).
        - Example:
            model = MyModel()
            model.forward = magi_compile(model.forward)

    Usage Styles
    ------------
    The compiler supports both declarative (decorator) and imperative (function call) styles.

    A) Decorator Style:
        - Example:
            @magi_compile(dynamic_arg_dims={"x": 0})
            class MyModel(nn.Module): ...

            class MyModel(nn.Module):
                @magi_compile
                def forward(self, x): ...

    B) Imperative Style:
        - Apply directly to an existing object:
            model = magi_compile(model, dynamic_arg_dims={"x": 0})

    C) Factory Style:
        - Configure a compiler first, then apply to multiple objects:
            compiler = magi_compile(dynamic_arg_dims={"x": 0})
            model = compiler(model)
            cls = compiler(MyModel)

    Arguments
    ---------
    - dynamic_arg_dims: Dictionary mapping argument names to dynamic dimensions (int or list[int]).
    - model_tag: Names the object's cache dir, or a callable mapping the compiled object to that name (or to
      None) at its first call; a second live object with the same tag raises ValueError. Defaults to
      ``{call order}_{class/function name}``, which depends on the order objects are first called.
    - enable_if: Callable returning bool; compilation happens only if this returns True.
    - method_name: Optional explicit method for class/instance targets. If omitted,
      ``forward`` is used by default; for non-module targets without ``forward``,
      this argument is required.

    Notes
    -----
    - If `dynamic_arg_dims` is omitted, it is inferred from type annotations:
      `torch.Tensor` arguments default to dynamic dimension 0.
    - Consistency: For graph stability, maintain consistent input types (e.g., avoid switching between Tensor and None).
    """
    if obj is None:
        return functools.partial(
            magi_compile,
            model_tag=model_tag,
            dynamic_arg_dims=dynamic_arg_dims,
            enable_if=enable_if,
            config_patch=config_patch,
            method_name=method_name,
        )

    config_patch = config_patch or (lambda x: x)
    conf = config_patch(copy.deepcopy(get_compile_config()))
    enable = enable_if is None or enable_if()
    if not enable or conf.compile_mode == CompileMode.NONE:
        return obj

    is_bound_method = inspect.ismethod(obj)
    is_function = inspect.isfunction(obj)
    is_class = inspect.isclass(obj)
    is_instance = callable(obj) and not any((is_class, is_function, is_bound_method))
    if not any((is_class, is_instance, is_bound_method, is_function)):
        raise TypeError(f"Unsupported type for magi_compile: {type(obj)}")

    if method_name is not None and (is_bound_method or is_function):
        entry_name = "bound method" if is_bound_method else "function"
        raise ValueError(f"method_name cannot be used when compiling a {entry_name} directly")

    # 1. Determine target function for dynamic dim inference
    owner_instance = obj.__self__ if is_bound_method else obj if is_instance else None
    owner_class = obj if is_class else owner_instance.__class__ if is_bound_method else obj.__class__ if is_instance else None

    if is_class or is_instance:
        method_name = method_name or "forward"
        target_func = getattr(owner_class, method_name, None)
        context_name = f"{'class' if is_class else 'instance'} {owner_class.__name__}.{method_name}"
    elif is_bound_method:
        method_name = method_name or obj.__name__
        target_func = obj
        context_name = f"bound method {method_name}"
    else:
        method_name = None
        target_func = obj
        context_name = f"function {obj.__name__}"

    if not callable(target_func):
        if is_class and not method_name:
            raise AssertionError(f"Class '{owner_class.__name__}' must have forward method or pass method_name explicitly.")
        if is_instance and not method_name:
            raise AssertionError(f"Instance '{owner_class.__name__}' must have forward method or pass method_name explicitly.")
        raise TypeError(f"Target '{target_func.__name__}' is not callable for {type(obj)}")

    # 2. Infer dynamic dims
    inferred_dims = dynamic_arg_dims or _infer_dynamic_arg_dims(target_func, context_name)
    assert (
        len(inferred_dims) > 0
    ), f"No dynamic dimensions found in {context_name}. Please provide dynamic_arg_dims explicitly."

    _check_dynamic_arg_dims(inferred_dims, target_func)

    # 3. Dispatch by entry kind (class / instance / bound method / bare function)

    if is_class:
        return _magi_compile_class(obj, inferred_dims, conf, model_tag, method_name)
    elif is_instance:
        return _magi_compile_bound_method(obj, inferred_dims, conf, model_tag, method_name)
    elif is_bound_method:
        _magi_compile_bound_method(owner_instance, inferred_dims, conf, model_tag, method_name)
        return getattr(owner_instance, method_name)
    elif is_function:
        return _magi_compile_function(obj, inferred_dims, conf, model_tag)

    raise TypeError(f"Unsupported type for magi_compile: {type(obj)}")


def magi_register_custom_op(
    name: str | None = None,
    mutates_args: tuple[str, ...] = (),
    infer_output_meta_fn: Callable | list[str] | None = None,
    setup_context_fn: Callable | None = None,
    backward_fn: Callable | None = None,
    is_compute_sensitive: bool = False,
    is_subgraph_boundary: bool = False,
    issues_collective: bool = False,
    materialize_inputs: Callable | None = None,
):
    """
    A unified decorator to register a custom operator with PyTorch's library.

    It supports advanced features like frozen-dataclass param and combines the
    functionality of:
    - @torch.library.custom_op
    - @torch.library.register_fake
    - @torch.library.register_autograd
    and extends it to support nested dataclass parameters.

    Arguments:
        name: Fully qualified op name (e.g. ``"namespace::op_name"``). If
            ``None``, auto-generated from the function's source file and name.
        mutates_args: Argument names that the op mutates.
        infer_output_meta_fn: How to propagate output metadata at trace time.
            - ``None`` (default): output ``i`` copies the ``i``-th tensor input.
            - ``list[str]``: parameter names whose metadata to copy. E.g.
              ``["weight", "bias"]`` makes ``output[0]`` shape-match ``weight``
              and ``output[1]`` shape-match ``bias``.
            - ``Callable``: a function with the same signature as the op that
              returns ``torch.empty_like(...)`` tensors of the expected shapes.
        setup_context_fn: Function to save tensors/values for backward.
            Signature: setup_context_fn(ctx, inputs, output)
        backward_fn: Gradient computation; signature
            ``backward_fn(ctx, *grad_outputs) -> tuple of grads``.
        is_compute_sensitive: marks this operator as compute-intensive (e.g.,
            MatMul, Attention). During training, outputs of compute-sensitive
            ops are prioritised for saving rather than recomputing.
        is_subgraph_boundary: Split the FX graph at this op during compilation.
            Each sub-graph between boundary ops is compiled independently.
        issues_collective: marks this operator as talking to peer GPUs inside
            its own body (an all-to-all, a gather). The scheduler sees only a
            fallback kernel, so on a platform that cannot keep two collectives
            in flight this is what makes it drain the ones still in the air.
        materialize_inputs: Optional hook with the **same signature as the op**.
            MagiCompiler generic-realizes every argument, then calls
            ``fn(*args, **kwargs)``. Use this to rebuild value-dependent metadata
            (``cp_split_sizes``, ``cu_seqlens``, ...) from the tensors the
            op actually receives.

    Returns:
        A callable with the user's original signature.

    Examples:
        1. Basic usage (forward only, auto-generated name and meta function):

        >>> @magi_register_custom_op()
        ... def my_relu(x: torch.Tensor) -> torch.Tensor:
        ...     return torch.maximum(x, torch.zeros_like(x))

        2. Multiple outputs with explicit output metadata via parameter names:

        >>> @magi_register_custom_op(infer_output_meta_fn=["weight", "bias"])
        ... def compute_gradients(
        ...     grad_output: torch.Tensor,
        ...     weight: torch.Tensor,
        ...     bias: torch.Tensor,
        ... ) -> tuple[torch.Tensor, torch.Tensor]:
        ...     grad_weight = grad_output.sum(dim=0).view_as(weight)
        ...     grad_bias = grad_output.sum(dim=0).view_as(bias)
        ...     return grad_weight, grad_bias

        3. Frozen-dataclass parameter (grouped config):

        ... @dataclasses.dataclass(frozen=True)
        ... class AttnCfg:
        ...     scale: float
        ...     causal: bool = False
        ...
        >>> @magi_register_custom_op()
        ... def attn(q: torch.Tensor, k: torch.Tensor, cfg: AttnCfg) -> torch.Tensor:
        ...     pass

        4. Backward with a nested-dataclass input (per-field grads by field name):

        For a dataclass input slot, the easiest way to express per-field
        grads is to return a ``dict`` keyed by field name (nested for
        nested dataclasses). Tensor fields carry their grads; non-
        differentiable fields (or absent keys) use ``None``. The bridge
        matches by field **name** (not by type), so any object exposing
        the same names works; ``dict`` is just the most convenient.

        ... @dataclasses.dataclass(frozen=True)
        ... class Inner:
        ...     w: torch.Tensor
        ...     b: torch.Tensor
        ...
        ... @dataclasses.dataclass(frozen=True)
        ... class WeightCfg:
        ...     inner: Inner
        ...     scale: float
        ...
        ... def setup(ctx, inputs, output):
        ...     x, cfg = inputs
        ...     ctx.save_for_backward(x, cfg.inner.w)
        ...     ctx.scale = cfg.scale
        ...
        ... def bwd(ctx, gy):
        ...     x, w = ctx.saved_tensors
        ...     s = ctx.scale
        ...     # Slot order matches the ORIGINAL signature of ``op`` below.
        ...     return (
        ...         gy * w * s,                                         # grad for x   (Tensor)
        ...         {"inner": {"w": gy * x * s, "b": None}, "scale": None},  # grad for cfg (nested dict)
        ...         # equivalently: WeightCfg(inner=Inner(w=gy * x * s, b=None), scale=None)
        ...     )
        ...
        >>> @magi_register_custom_op(setup_context_fn=setup, backward_fn=bwd)
        ... def op(x: torch.Tensor, cfg: WeightCfg) -> torch.Tensor:
        ...     return (x * cfg.inner.w + cfg.inner.b) * cfg.scale
    """
    return _magi_register_custom_op_impl(
        name=name,
        mutates_args=mutates_args,
        infer_output_meta_fn=infer_output_meta_fn,
        setup_context_fn=setup_context_fn,
        backward_fn=backward_fn,
        is_compute_sensitive=is_compute_sensitive,
        is_subgraph_boundary=is_subgraph_boundary,
        issues_collective=issues_collective,
        materialize_inputs=materialize_inputs,
    )
