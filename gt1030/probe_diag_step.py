# -*- coding: utf-8 -*-
"""probe_diag_step.py — 3 步逐阶段计时 + 输出统计，查清 0.87 vs 3.27 s/步 的差异。

同时回答：网络输出是不是恒等于 0（A.17.59 里 loss 起始正好 = 目标方差 1.0 的嫌疑）。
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
from gt1030.sd_fp32_adam2 import AdamF32MfullVhalf as Adam

N, H, Tk, STEPS = 1, 32, 77, 3
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3600, name="diag").activate()
env = F32(dev)
t0 = time.perf_counter()
net = SDUNetF32(env, sd, N, H, H)
opt = Adam(dev, net.param_list(), lr=3e-4)
print("  组装 %.1f s" % (time.perf_counter() - t0), flush=True)

rng = np.random.default_rng(1)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
tgt = rng.standard_normal((N, 4, H, H)).astype(np.float32)
t_np = np.repeat(np.array([500.0], np.float32), N)

for it in range(STEPS + 1):
    dev.begin_session()
    t1 = time.perf_counter()
    y = net.forward(x, ctx, t_np)
    dev.q.finish()
    t2 = time.perf_counter()
    y_np = dev.down(y, (N, 4, H, H), np.float32)
    d = y_np - tgt
    loss = float((d ** 2).mean())
    dy = env.up((2.0 * d / d.size).astype(np.float32))
    t3 = time.perf_counter()
    net.backward(dy, ctx)
    dev.q.finish()
    t4 = time.perf_counter()
    if it < STEPS:
        opt.step(net.grads)
    dev.q.finish()
    t5 = time.perf_counter()
    dev.end_session()
    dev.q.finish()
    t6 = time.perf_counter()
    print("  step %d · loss %.6f · 输出 std %.5f mean %+.5f · 前向 %.2f 读回+构造 %.2f 反向 %.2f adam %.2f 回收 %.2f"
          % (it, loss, y_np.std(), y_np.mean(), t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5), flush=True)
print("  峰值 %.0f MB" % (dev._peak / 1e6))
