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

import os
import shutil

import pytest
import torch


def _is_musa_build() -> bool:
    return bool(hasattr(torch.version, "musa") and torch.version.musa is not None)


if _is_musa_build():
    # torchada deliberately preserves torch.cuda.is_available() == False by
    # default. Enable only the Dynamo gate. Generic CUDA skip markers are
    # removed below for MUSA, while torch.cuda availability stays unambiguous
    # for Inductor's benchmark-device selection.
    os.environ.setdefault("TORCHADA_DYNAMO_TENSOR_IS_CUDA", "1")
    import torchada  # noqa: F401

from magi_compiler.config import get_compile_config

from .model_definition import MLPConfig, RMSNormConfig


def _generic_gpu_skip(mark: pytest.Mark) -> bool:
    if mark.name != "skipif" or not mark.args or mark.args[0] is not True:
        return False
    reason = str(mark.kwargs.get("reason", "")).lower()
    if "cuda" not in reason:
        return False
    return not any(token in reason for token in (">=2", "two ", "2 gpu", "sm80", "sm90", "hopper"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:  # noqa: ARG001
    """Run generic CUDA tests on MUSA while retaining hardware-specific skips."""
    if not (_is_musa_build() and torch.musa.is_available()):
        return
    for item in items:
        node: pytest.Node | None = item
        while node is not None:
            node.own_markers = [mark for mark in node.own_markers if not _generic_gpu_skip(mark)]
            node = node.parent


@pytest.fixture(scope="function")
def device():
    """Device fixture"""
    if _is_musa_build():
        return torch.device("musa")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="function")
def mlp_config():
    """MLP configuration fixture"""
    return MLPConfig(hidden_size=8, intermediate_size=32, params_dtype=torch.bfloat16)


@pytest.fixture(scope="function")
def rms_norm_config():
    """RMSNorm configuration fixture"""
    return RMSNormConfig(hidden_size=8, eps=1e-6)


@pytest.fixture(scope="function", autouse=True)
def cleanup_cache():
    """Auto cleanup cache fixture, executed before and after each test"""
    shutil.rmtree(get_compile_config().cache_root_dir, ignore_errors=True)
    yield
    shutil.rmtree(get_compile_config().cache_root_dir, ignore_errors=True)
