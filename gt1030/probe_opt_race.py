# -*- coding: utf-8 -*-
"""probe_opt_race.py — 优化器竞赛：**到目标验证 loss 的墙钟时间**。

用法：python probe_opt_race.py <opt> [steps] [lr]
  opt: adamw（现有 halfv Adam）| adamw_cos（带 cosine 衰减）| lion
输出 JSON：每 10 步的 (step, 训练, 验证, 累计秒)，便于算 steps-to-target / seconds-to-target。
"""
from __future__ import annotations

import io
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
from gt1030.sd_fp32_adam2 import AdamF32MfullVhalf as Adam
from gt1030.sd_fp32_lion import LionF32

OPT = sys.argv[1] if len(sys.argv) > 1 else 'adamw'
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 150
N, H, Tk = 1, 32, 77
TARGET = 0.13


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


sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3600, name="race").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)

lr0 = float(sys.argv[3]) if len(sys.argv) > 3 else (1e-5 if OPT.startswith('adam') else 3e-6)
if OPT.startswith('adam'):
    opt = Adam(dev, net.param_list(), lr=lr0)
else:
    opt = LionF32(dev, net.param_list(), lr=lr0)
print("  %s · lr=%g · %d 步 · 目标验证 %.3f" % (OPT, lr0, STEPS, TARGET), flush=True)

prng = np.random.default_rng(7)
train_x0 = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
val_x0 = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
rng = np.random.default_rng(11)
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
x_buf = dev.buf(N * 4 * H * H * 4)


def abar(t):
    return float(np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2)


rec = []
t0 = time.perf_counter()
reached = None
for it in range(STEPS + 1):
    if OPT == 'adamw_cos':
        frac = 0.5 * (1 + np.cos(np.pi * min(it / max(STEPS, 1), 1.0)))
        opt.lr = lr0 * (0.05 + 0.95 * frac)
    x0 = train_x0[it % len(train_x0)]
    tf = rng.uniform(0.05, 0.95)
    eps = rng.standard_normal(x0.shape).astype(np.float32)
    ab = abar(tf)
    dev.up_into(x_buf, (np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps).astype(np.float32))
    t_np = np.repeat(np.array([tf * 999.0], np.float32), N)
    dev.begin_session()
    y = net.forward(x_buf, ctx, t_np)
    dev.q.finish()
    y_np = dev.down(y, (N, 4, H, H), np.float32)
    d = y_np - eps
    loss = float((d ** 2).mean())
    net.backward(env.up((2.0 * d / d.size).astype(np.float32)), ctx)
    dev.q.finish()
    if it < STEPS:
        opt.step(net.grads)
    dev.end_session()
    dev.q.finish()

    if it % 10 == 0 or it == STEPS:
        vs = []
        for kk, v0 in enumerate(val_x0):
            vr = np.random.default_rng(100 + kk)
            tv = vr.uniform(0.05, 0.95)
            e = vr.standard_normal(v0.shape).astype(np.float32)
            ab2 = abar(tv)
            dev.up_into(x_buf, (np.sqrt(ab2) * v0 + np.sqrt(1 - ab2) * e).astype(np.float32))
            dev.begin_session()
            yv = net.forward(x_buf, ctx, np.repeat(np.array([tv * 999.0], np.float32), N))
            dev.q.finish()
            vs.append(float(((dev.down(yv, (N, 4, H, H), np.float32) - e) ** 2).mean()))
            dev.end_session()
            dev.q.finish()
        vm = float(np.mean(vs))
        el = time.perf_counter() - t0
        rec.append((it, loss, vm, el))
        print("  step %3d  训练 %.5f  验证 %.5f  %.0f s" % (it, loss, vm, el), flush=True)
        if reached is None and vm <= TARGET:
            reached = (it, el)
            print("  >>> 到达验证 %.3f：**%d 步 / %.0f 秒**" % (TARGET, it, el), flush=True)

out = r"D:\work\research\race_%s.json" % OPT
io.open(out, "w", encoding="utf-8").write(json.dumps(
    dict(opt=OPT, lr=lr0, steps=STEPS, rec=rec, reached=reached), ensure_ascii=False, indent=1))
print("  结果 → %s" % out)
print("  到达 %.3f 的墙钟：%s" % (TARGET, "未达到" if reached is None else "%.0f s / %d 步" % (reached[1], reached[0])))
