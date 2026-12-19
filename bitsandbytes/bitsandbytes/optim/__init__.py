# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from .adagrad import Adagrad, Adagrad8bit, Adagrad32bit
from .adam import Adam, Adam8bit, Adam32bit, PagedAdam, PagedAdam8bit, PagedAdam32bit
from .adamw import (
    AdamW,
    AdamW8bit,
    AdamW32bit,
    PagedAdamW,
    PagedAdamW8bit,
    PagedAdamW32bit,
)
from .ademamix import AdEMAMix, AdEMAMix8bit, AdEMAMix32bit, PagedAdEMAMix, PagedAdEMAMix8bit, PagedAdEMAMix32bit
from .lamb import LAMB, LAMB8bit, LAMB32bit
from .lars import LARS, LARS8bit, LARS32bit, PytorchLARS
from .lion import Lion, Lion8bit, Lion32bit, PagedLion, PagedLion8bit, PagedLion32bit
from .optimizer import GlobalOptimManager
from .rmsprop import RMSprop, RMSprop8bit, RMSprop32bit
from .sgd import SGD, SGD8bit, SGD32bit

# 4-bit blockwise AdamW for CPU (this fork kernel; restored in 0.50.2.dev8).
# State is ~1.03 bytes/param against 8 for fp32; scalar C kernel with torch fallback.
from .adamw4bit import AdamW4bit  # noqa: F401

# 4-bit blockwise optimizer families beyond AdamW (same generic kernel, optimizer_id dispatch).
from .blockwise4bit import Lion4bit, SGD4bit, RMSprop4bit, Adagrad4bit, AdEMAMix4bit  # noqa: F401

# Muon with a 4-bit blockwise momentum buffer (pure torch; Newton-Schulz on 2-D weights).
from .muon4bit import Muon4bit  # noqa: F401
