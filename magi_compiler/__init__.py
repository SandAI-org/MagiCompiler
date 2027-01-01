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

"""Public MagiCompiler API and accelerator bootstrap."""

import torch


def _bootstrap_torchada() -> None:
    """Enable torchada before importing modules that capture CUDA symbols.

    MagiCompiler's runtime is written against CUDA APIs.  torchada redirects
    those APIs to MUSA while retaining CUDA-compatible device strings.  The
    TorchDynamo's opt-in ``Tensor.is_cuda`` gate is enabled only for a MUSA
    build because the compiler uses that property inside compiled graphs.
    ``TORCHADA_FORCE_CUDA_AVAILABLE`` is intentionally left to the caller.
    Newer PyTorch builds expose both ``torch.cuda`` and ``torch.musa`` to
    Inductor, and forcing both availability probes to true makes its GPU
    benchmark-device assertion ambiguous.
    """
    if not (hasattr(torch.version, "musa") and torch.version.musa is not None):
        return

    import os

    os.environ.setdefault("TORCHADA_DYNAMO_TENSOR_IS_CUDA", "1")
    try:
        import torchada  # noqa: F401
    except ImportError as exc:
        raise ImportError("MagiCompiler on MUSA requires torchada>=0.1.125") from exc


_bootstrap_torchada()

from .api import magi_compile, magi_register_custom_op

try:
    from ._version import __version__
except ModuleNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["magi_compile", "magi_register_custom_op", "__version__"]
