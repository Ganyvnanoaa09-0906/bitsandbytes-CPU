# -*- coding: utf-8 -*-
"""probe_fp16_speed.py — fp16 真实 UNet 的 fwd+bwd 一步有多快（对照 fp32）。

用户目标是**速度**：只要训练能收敛，fp16 的 dX 0.64 不该是拦路虎（那是推理口径）。
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_unet import SDUNet

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
H = int(sys.argv[2]) if len(sys.argv) > 2 else 8
Tk = 77
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3400, name="f16spd").activate()
net = SDUNet(dev, sd, N, H, H)
rng = np.random.default_rng(0)
x = dev.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float16))
ctx = dev.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float16).reshape(N * Tk, 768)))
dy = dev.up((rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float16))
t_np = np.repeat(np.array([500.0], np.float32), N)
best = 1e9
for _ in range(3):
    dev.begin_session()
    t0 = time.perf_counter()
    net.forward(x, ctx, t_np)
    net.backward(dy)
    dev.q.finish()
    best = min(best, time.perf_counter() - t0)
    dev.end_session()
    dev.q.finish()
print("  fp16 N=%d H=%d：fwd+bwd %.2f s · 峰值 %.0f MB" % (N, H, best, dev._peak / 1e6))
