# Copyright (c) 2027 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Import-order and device-contract tests for the optional torchada bridge."""

import os
import subprocess
import sys

import pytest
import torch

from magi_compiler.utils.device import is_cuda_alike_device, is_gpu_available, is_musa


def test_device_helpers_keep_cpu_behavior() -> None:
    if is_musa():
        pytest.skip("CPU-only import contract is not applicable to a MUSA build")
    assert not is_cuda_alike_device(torch.device("cpu"))
    assert is_cuda_alike_device(torch.device("cuda"))


@pytest.mark.skipif(is_musa(), reason="requires a non-MUSA PyTorch build")
def test_non_musa_bootstrap_does_not_import_torchada() -> None:
    code = "import sys; import magi_compiler; assert 'torchada' not in sys.modules"
    env = os.environ.copy()
    env.pop("TORCHADA_FORCE_CUDA_AVAILABLE", None)
    env.pop("TORCHADA_DYNAMO_TENSOR_IS_CUDA", None)
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not is_musa(), reason="requires a MUSA PyTorch build")
def test_musa_device_helpers_use_musa_runtime() -> None:
    assert is_gpu_available()
    assert is_cuda_alike_device(torch.device("musa"))
    assert is_cuda_alike_device(torch.device("cuda"))


@pytest.mark.skipif(not is_musa(), reason="requires a MUSA PyTorch build")
def test_musa_bootstrap_enables_torchada_before_compiler_modules() -> None:
    code = """
import os
import sys
import torch
import magi_compiler

assert hasattr(torch.version, 'musa') and torch.version.musa is not None
assert 'torchada' in sys.modules
assert os.environ.get('TORCHADA_FORCE_CUDA_AVAILABLE') is None
assert os.environ.get('TORCHADA_DYNAMO_TENSOR_IS_CUDA') == '1'
assert torch.musa.is_available()
assert not torch.cuda.is_available()
assert torch.device('cuda').type == 'musa'
"""
    env = os.environ.copy()
    env.pop("TORCHADA_FORCE_CUDA_AVAILABLE", None)
    env.pop("TORCHADA_DYNAMO_TENSOR_IS_CUDA", None)
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert is_gpu_available()


@pytest.mark.skipif(not is_musa(), reason="requires a MUSA PyTorch build")
def test_musa_cudart_loads_the_musa_runtime_library() -> None:
    from magi_compiler.cuda.cudart import init_cudart

    cudart = init_cudart()
    assert cudart is not None
    assert cudart.cudaHostRegister is not None
