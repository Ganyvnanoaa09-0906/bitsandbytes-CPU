# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import importlib
import sys

import torch

# Torch floor, aligned with upstream bitsandbytes main (2026-12-03, PR #2171: torch>=2.6).
# 2.4/2.5 still import and run, but they are not tested here and upstream removed its own
# <2.6 compatibility shims, so a warning is emitted instead of a hard failure: a pinned
# environment keeps working, while nobody is left guessing why an old torch misbehaves.
_TORCH_MIN = (2, 6)


def _torch_major_minor(version):
    import re

    m = re.match(r"(\d+)\.(\d+)", version)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


if _torch_major_minor(torch.__version__) < _TORCH_MIN:
    import warnings

    warnings.warn(
        "bitsandbytes CPU fork: PyTorch %s is below the supported floor 2.6 "
        "(upstream raised its own floor to 2.6 on 2026-12-03 and dropped the <2.6 "
        "compatibility paths). 2.4/2.5 still run but are untested; upgrade with: "
        "pip install -U torch --index-url https://download.pytorch.org/whl/cpu"
        % torch.__version__,
        RuntimeWarning,
        stacklevel=2,
    )

from . import _ops, utils
from .autograd._functions import (
    MatmulLtState,
    matmul,
    matmul_4bit,
)
from .backends.cpu import ops as cpu_ops
from .backends.default import ops as default_ops
from .nn import modules
from .optim import adam

# This is a signal for integrations with transformers/diffusers.
# Eventually we may remove this but it is currently required for compatibility.
features = {"multi_backend"}
supported_torch_devices = {
    "cpu",
    "cuda",  # NVIDIA/AMD GPU
    "xpu",  # Intel GPU
    "hpu",  # Intel Gaudi
    "npu",  # Ascend NPU
    "mps",  # Apple Silicon
}

if torch.cuda.is_available():
    from .backends.cuda import ops as cuda_ops

if hasattr(torch, "xpu") and torch.xpu.is_available():
    from .backends.xpu import ops as xpu_ops

if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    from .backends.mps import ops as mps_ops

if importlib.util.find_spec("habana_frameworks") and importlib.util.find_spec("habana_frameworks.torch"):
    # In case not automatically imported
    import habana_frameworks.torch

    if hasattr(torch, "hpu") and torch.hpu.is_available():
        from .backends.hpu import ops as hpu_ops


def _import_backends():
    """
    Discover and autoload all available backends installed as separate packages.
    Packages with an entrypoint for "bitsandbytes.backends" will be loaded.
    Inspired by PyTorch implementation: https://pytorch.org/tutorials/prototype/python_extension_autoload.html
    """
    from importlib.metadata import entry_points

    extensions = entry_points(group="bitsandbytes.backends")

    for ext in extensions:
        try:
            entry = ext.load()
            entry()
        except Exception as e:
            raise RuntimeError(f"bitsandbytes: failed to load backend {ext.name}: {e}") from e


_import_backends()

__pdoc__ = {
    "libbitsandbytes": False,
    "optim.optimizer.Optimizer8bit": False,
    "optim.optimizer.MockArgs": False,
}

__version__ = "0.50.2.dev15"

# 挂载 gdn_cpu（GDN 融合内核 / patch_transformers 入口），让 bnb.gdn_cpu 可直接访问
from . import gdn_cpu  # noqa: E402,F401

# 挂载 q3bit（实验性 2/3-bit 量化 / 冻结 3-bit base + LoRA），让 bnb.q3bit 可直接访问
from . import q3bit  # noqa: E402,F401
