# -*- coding: utf-8 -*-
"""probe_f32_train.py — 真实 SD UNet 在核显上的 **fp32 常驻训练**：loss 下降 + 每步耗时 + 驻留量。

一步：forward → MSE loss/梯度（host 算 dy）→ backward → device Adam → end_session 回收临时缓冲。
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
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32
from gt1030.sd_fp32_adam2 import AdamF32HalfMV as AdamF32

CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2
H = int(sys.argv[3]) if len(sys.argv) > 3 else 8
W, Tk = H, 77
CKPT = (len(sys.argv) > 4 and sys.argv[4] == 'ckpt')

dev = C.DevCtx(arena_mb=3600, name="f32train").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, W, ckpt=CKPT)
if CKPT: print('  激活检查点：开')
params = net.param_list()
opt = AdamF32(dev, params, lr=3e-4)
print("  参数张量 %d 个 · %.1f M 个参数 · Adam 状态 %.1f MB"
      % (len(params), sum(n for _a, _b, n in params) / 1e6, opt.state_bytes() / 1e6))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
y_star = rng.standard_normal((N, 4, H, W)).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)

x_dev = env.up(x_np)
ctx_dev = env.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768)))

losses, times, marks = [], [], []
t_all0 = time.perf_counter()
for it in range(STEPS + 1):
    dev.begin_session()
    t0 = time.perf_counter()
    y = net.forward(x_dev, ctx_dev, t_np)
    dev.q.finish()
    y_np = env.down(y, (N, 4, H, W))
    diff = y_np - y_star
    loss = float((diff ** 2).mean())
    dy = env.up((2.0 * diff / diff.size).astype(np.float32))
    dx = net.backward(dy, ctx_dev)
    dev.q.finish()
    t1 = time.perf_counter()
    if it < STEPS:
        used = opt.step(net.grads)
    dev.q.finish()
    t2 = time.perf_counter()
    dev.end_session()          # 一步一回收
    dev.q.finish()
    losses.append(loss)
    times.append((t1 - t0, t2 - t1, used if it < STEPS else 0))
    if it % max(1, STEPS // 8) == 0 or it == STEPS:
        print("  step %3d  loss %.6f  (fwd+bwd %.2f s · adam %.2f s · 更新 %d 张量)"
              % (it, loss, t1 - t0, t2 - t1, used if it < STEPS else 0))
    if it % max(1, STEPS // 4) == 0:
        marks.append((it, dev._off / 1e6))

avg = np.mean(times[1:], axis=0) if len(times) > 1 else (0, 0, 0)
print("  平均：fwd+bwd %.2f s + adam %.2f s = %.2f s/步" % (avg[0], avg[1], avg[0] + avg[1]))
print("  loss %.6f → %.6f（下降 %.1f%%）"
      % (losses[0], losses[-1], 100 * (1 - losses[-1] / losses[0])))
print("  驻留量：" + "  ".join("step%d %.0fMB" % (i, mb) for i, mb in marks))
print("  峰值 %.0f MB · 权重 %.0f MB · Adam 状态 %.0f MB"
      % (dev._peak / 1e6, sum(n for _a, _b, n in params) * 4 / 1e6, opt.state_bytes() / 1e6))
