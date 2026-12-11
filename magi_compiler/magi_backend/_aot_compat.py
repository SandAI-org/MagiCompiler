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

"""AOT compilation compatibility shim for PyTorch 2.9 and 2.12.

PyTorch 2.12 introduced AOTCompiledFunction with a new deserialize/save API,
replacing the older CompileArtifacts class from 2.9.  This module provides
a unified interface that works across both versions.
"""

from __future__ import annotations

import dataclasses
import inspect
from typing import Callable

from magi_compiler.utils.envs import IS_PT_212


def _closure_functions(closure) -> dict[str, Callable]:
    """The functions an entry closes over, e.g. the forward a ``functools.wraps`` entry wraps, keyed by cell index.

    PyTorch >= 2.12 pickles a function by its qualname, which for a wrapped forward names the wrapper instead;
    passing them as external data stores a reference that loading resolves against the entry's own cells.
    """
    return {
        f"closure_{i}": cell.cell_contents for i, cell in enumerate(closure or ()) if inspect.isfunction(cell.cell_contents)
    }


def load_aot_artifacts(aot_path: str, entry: Callable | None = None):
    """Load AOT-compiled artifacts from disk, bound to *entry*: the compiled entry function in this process.

    PyTorch >= 2.12: uses AOTCompiledFunction.deserialize(data, f_globals=entry's globals)
    PyTorch < 2.12:  uses CompileArtifacts.deserialize(data).compiled_function(), its bytecode closed over
    entry's cells, which :func:`save_aot_artifacts` cannot pickle.
    """
    with open(aot_path, "rb") as f:
        data = f.read()

    if IS_PT_212:
        from torch._dynamo.aot_compile import AOTCompiledFunction

        return AOTCompiledFunction.deserialize(
            data,
            f_globals=getattr(entry, "__globals__", None),
            external_closure_data=_closure_functions(getattr(entry, "__closure__", None)),
        )

    from torch._dynamo.aot_compile import CompileArtifacts

    artifacts = CompileArtifacts.deserialize(data)
    artifacts.closure = getattr(entry, "__closure__", None)
    return artifacts.compiled_function()


def save_aot_artifacts(aot_compiled_fn, aot_path: str, aot_compile_artifacts=None) -> None:
    """Save AOT-compiled artifacts to disk.

    PyTorch >= 2.12: calls aot_compiled_fn.save_compiled_function(path)
    PyTorch < 2.12:  serializes CompileArtifacts via CompileArtifacts.serialize()
    """
    if IS_PT_212:
        aot_compiled_fn.save_compiled_function(
            aot_path, external_data=_closure_functions(aot_compiled_fn._artifacts.runtime_env.closure)
        )
        return

    from torch._dynamo.aot_compile import CompileArtifacts

    assert aot_compile_artifacts is not None, "CompileArtifacts required for saving on PyTorch < 2.12"
    with open(aot_path, "wb") as f:
        f.write(CompileArtifacts.serialize(dataclasses.replace(aot_compile_artifacts, closure=None)))


def extract_aot_artifacts_from_fn(aot_compiled_fn):
    """Extract CompileArtifacts from the compiled function (PyTorch < 2.12 only).

    In PyTorch 2.12+, artifacts are managed internally by AOTCompiledFunction
    and this function returns None.
    """
    if IS_PT_212:
        return None

    save_fn = aot_compiled_fn.save_compiled_function
    idx = save_fn.__code__.co_freevars.index("self")
    return save_fn.__closure__[idx].cell_contents
