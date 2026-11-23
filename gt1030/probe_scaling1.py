# -*- coding: utf-8 -*-
"""probe_scaling1.py — 单个 (N, H) 配置的一步耗时/GFLOPS/峰值内存（每进程一个配置，避免多 ctx 冲突）。

用法：python probe_scaling1.py <N> <H>
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32

N = int(sys.argv[1])
H = int(sys.argv[2])
Tk = 77
PARAMS = 323e6
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=4600, name="sc").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
dy = env.up((rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float32))
t_np = np.repeat(np.array([500.0], np.float32), N)
best = 1e9
for _ in range(3):
    dev.begin_session()
    t0 = time.perf_counter()
    net.forward(x, ctx, t_np)
    net.backward(dy, ctx)
    dev.q.finish()
    best = min(best, time.perf_counter() - t0)
    dev.end_session()
    dev.q.finish()
flop = 6.0 * PARAMS * H * H * N
print("  N=%d H=%2d  %6.2f s  %7.1f GFLOPS  峰值 %5.0f MB"
      % (N, H, best, flop / best / 1e9, dev._peak / 1e6))
