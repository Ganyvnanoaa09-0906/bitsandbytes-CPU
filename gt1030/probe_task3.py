# -*- coding: utf-8 -*-
"""probe_task3.py — 真正的 denoising 任务（输入带噪、目标=噪声 ε）。

验收线：**验证 loss < 1.0**（预测零的基线是 var(ε)=1）。
之前的任务退化在"输入恒定"上（A.17.61），这里输入每步都是新的 x_t。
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

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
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


def abar(t):
    return float(np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2)   # cosine 调度


sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3600, name="task3").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
opt = Adam(dev, net.param_list(), lr=LR)
print("  denoising 任务 · N=%d H=%d · lr=%g · %d 步 · 验收线 验证<1.0" % (N, H, LR, STEPS), flush=True)

prng = np.random.default_rng(7)
train_x0 = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
val_x0 = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
rng = np.random.default_rng(11)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
ctx = env.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768)))
x_buf = dev.buf(N * 4 * H * H * 4)

tr0 = va0 = None
t0 = time.perf_counter()
for it in range(STEPS + 1):
    x0 = train_x0[it % len(train_x0)]
    t_frac = rng.uniform(0.05, 0.95)
    eps = rng.standard_normal(x0.shape).astype(np.float32)
    ab = abar(t_frac)
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
    dev.up_into(x_buf, xt.astype(np.float32))
    t_np = np.repeat(np.array([t_frac * 999.0], np.float32), N)

    dev.begin_session()
    y = net.forward(x_buf, ctx, t_np)
    dev.q.finish()
    y_np = dev.down(y, (N, 4, H, H), np.float32)
    d = y_np - eps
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
        for k, v0 in enumerate(val_x0):
            vr = np.random.default_rng(100 + k)
            tf = vr.uniform(0.05, 0.95)
            e = vr.standard_normal(v0.shape).astype(np.float32)
            ab2 = abar(tf)
            vxt = np.sqrt(ab2) * v0 + np.sqrt(1 - ab2) * e
            dev.up_into(x_buf, vxt.astype(np.float32))
            tv = np.repeat(np.array([tf * 999.0], np.float32), N)
            dev.begin_session()
            yv = net.forward(x_buf, ctx, tv)
            dev.q.finish()
            yvn = dev.down(yv, (N, 4, H, H), np.float32)
            vs.append(float(((yvn - e) ** 2).mean()))
            dev.end_session()
            dev.q.finish()
        if va0 is None:
            va0 = float(np.mean(vs))
        print("  step %3d  训练 %.5f  验证 %.5f  输出 std %.4f · %.0f s"
              % (it, loss, np.mean(vs), y_np.std(), time.perf_counter() - t0), flush=True)

print("  ── 结果 ──")
print("  训练 %.5f → %.5f · **验证 %.5f → %.5f**（验收线 1.0）· 峰值 %.0f MB"
      % (tr0, loss, va0, np.mean(vs), dev._peak / 1e6))
