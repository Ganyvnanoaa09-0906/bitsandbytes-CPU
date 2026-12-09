# -*- coding: utf-8 -*-
"""probe_task2.py — 结构化图案族学习测试（**内联写法**，不用闭包；读回显式 fp32）。

A.17.60：闭包版的探针给出恒 1.0 的 loss 与 0.88 s/步，与内联版（0.65 std / 3.1 s/步）不一致，
所以这里完全照 probe_diag_step.py 的结构写，只把目标换成结构化图案族 + 每 10 步做一次 held-out 验证。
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

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1
H = int(sys.argv[3]) if len(sys.argv) > 3 else 32
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
Tk = 77


def pattern(rng, C_, H_, W_):
    ys, xs = np.mgrid[0:H_, 0:W_].astype(np.float32)
    out = np.zeros((C_, H_, W_), np.float32)
    for _ in range(3):
        fx, fy = rng.uniform(-0.35, 0.35, 2)
        out += rng.uniform(0.5, 1.5) * np.sin(
            2 * np.pi * (fx * xs + fy * ys) + rng.uniform(0, 2 * np.pi))
    for _ in range(2):
        cy, cx = rng.uniform(0, H_), rng.uniform(0, W_)
        sg = rng.uniform(H_ * 0.08, H_ * 0.25)
        out += rng.uniform(0.8, 1.6) * np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * sg ** 2))
    out -= out.mean(axis=(1, 2), keepdims=True)
    return out / (out.std(axis=(1, 2), keepdims=True) + 1e-6)


prng = np.random.default_rng(7)
train_set = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
val_set = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]

sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3600, name="task2").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
opt = Adam(dev, net.param_list(), lr=LR)
print("  结构化图案族 · N=%d H=%d · lr=%g · %d 步" % (N, H, LR, STEPS), flush=True)

rng = np.random.default_rng(1)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
t_np = np.repeat(np.array([500.0], np.float32), N)

tr0 = va0 = None
t0 = time.perf_counter()
for it in range(STEPS + 1):
    tgt = train_set[it % len(train_set)]
    dev.begin_session()
    y = net.forward(x, ctx, t_np)
    dev.q.finish()
    y_np = dev.down(y, (N, 4, H, H), np.float32)
    d = y_np - tgt
    loss = float((d ** 2).mean())
    dy = env.up((2.0 * d / d.size).astype(np.float32))
    net.backward(dy, ctx)
    dev.q.finish()
    if it < STEPS:
        opt.step(net.grads)
    dev.q.finish()
    dev.end_session()
    dev.q.finish()
    if tr0 is None:
        tr0 = loss
    if it % 10 == 0 or it == STEPS:
        vs = []
        for v in val_set:
            dev.begin_session()
            yv = net.forward(x, ctx, t_np)
            dev.q.finish()
            yv_np = dev.down(yv, (N, 4, H, H), np.float32)
            vs.append(float(((yv_np - v) ** 2).mean()))
            dev.end_session()
            dev.q.finish()
        if va0 is None:
            va0 = float(np.mean(vs))
        print("  step %3d  训练 %.5f  验证 %.5f · 输出 std %.4f · %.0f s"
              % (it, loss, np.mean(vs), y_np.std(), time.perf_counter() - t0), flush=True)

print("  ── 结果 ──")
print("  训练 %.5f → %.5f（−%.1f%%）· 验证 %.5f → %.5f（−%.1f%%）· 峰值 %.0f MB"
      % (tr0, loss, 100 * (1 - loss / tr0), va0, np.mean(vs), 100 * (1 - np.mean(vs) / va0),
         dev._peak / 1e6))
