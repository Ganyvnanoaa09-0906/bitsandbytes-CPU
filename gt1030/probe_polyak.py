# -*- coding: utf-8 -*-
"""probe_polyak.py — Polyak-Ruppert 权重平均 + 学习率衰减的实测（理论加速）。

  * Polyak–Ruppert：末迭代 O(1/√k)、**平均迭代 O(1/k)**，代价只是一份 fp16 影子权重（643 MB）。
  * Robbins–Monro：lr_k ∝ 1/√k 渐近最优；常数 lr 会停在噪声球里震荡。
  * Nesterov/重球：改善病态振荡，对噪声主导问题无效（本实验顺带给反例）。

用法：python probe_polyak.py <const|ema|isqrt|cos|dummy> [steps] [lr]
  dummy：只分配影子缓冲、但**不更新**（分离"分配顺序"与"ema 内核"两个变量）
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
from gt1030.sd_fp32_convh import kernels as convh_kernels

MODE = sys.argv[1] if len(sys.argv) > 1 else 'const'
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 150
LR0 = float(sys.argv[3]) if len(sys.argv) > 3 else 3e-5
N, H, Tk, BETA, TARGET = 1, 32, 77, 0.9, 0.13

SRC = r"""
__kernel void ema_upd(__global const float* w, __global half* e, int n, float b) {
    int i = get_global_id(0);
    if (i < n) e[i] = (half)(b * (float)e[i] + (1.f - b) * w[i]);
}
__kernel void ema_to_w(__global const half* e, __global float* w, int n) {
    int i = get_global_id(0);
    if (i < n) w[i] = (float)e[i];
}
"""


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
    return float(np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2)


sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3600, name="pk").activate()
env = F32(dev)
import pyopencl as cl
prog = cl.Program(dev.ctx, SRC).build()
ema_upd, ema_to_w = prog.ema_upd, prog.ema_to_w

net = SDUNetF32(env, sd, N, H, H)
params = [(nm, wb, int(n)) for nm, wb, n in net.param_list()]
opt = Adam(dev, [(nm, wb, n) for nm, wb, n in params], lr=LR0)

shadow = {}
if MODE != 'const':
    ck = convh_kernels(dev)
    for nm, wb, n in params:
        shadow[nm] = dev.buf(n * 2)
        ck['f32_to_h'](dev.q, ((n + 127) // 128 * 128,), None, wb, shadow[nm], np.int32(n))
    dev.q.finish()

print("  %s · lr=%g · %d 步 · 目标 %.3f · 平均=%s"
      % (MODE, LR0, STEPS, TARGET, MODE != 'const'), flush=True)

prng = np.random.default_rng(7)
train_x0 = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
val_x0 = [np.stack([pattern(prng, 4, H, H) for _ in range(N)]) for _ in range(4)]
rng = np.random.default_rng(11)
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
x_buf = dev.buf(N * 4 * H * H * 4)


def val_loss():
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
    return float(np.mean(vs))


rec, reached, t0 = [], None, time.perf_counter()
for it in range(STEPS + 1):
    if MODE == 'isqrt':
        opt.lr = LR0 / np.sqrt(1.0 + it / 20.0)
    elif MODE == 'cos':
        opt.lr = LR0 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(it / STEPS, 1.0))))
    x0 = train_x0[it % len(train_x0)]
    tf = rng.uniform(0.05, 0.95)
    eps = rng.standard_normal(x0.shape).astype(np.float32)
    ab = abar(tf)
    dev.up_into(x_buf, (np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps).astype(np.float32))
    dev.begin_session()
    y = net.forward(x_buf, ctx, np.repeat(np.array([tf * 999.0], np.float32), N))
    dev.q.finish()
    d = dev.down(y, (N, 4, H, H), np.float32) - eps
    loss = float((d ** 2).mean())
    net.backward(env.up((2.0 * d / d.size).astype(np.float32)), ctx)
    dev.q.finish()
    if it < STEPS:
        opt.step(net.grads)
        if MODE in ('ema', 'isqrt', 'cos'):
            for nm, wb, n in params:
                ema_upd(dev.q, ((n + 127) // 128 * 128,), None, wb, shadow[nm],
                        np.int32(n), np.float32(BETA))
    dev.end_session()
    dev.q.finish()
    if it % 10 == 0 or it == STEPS:
        vm = val_loss()
        el = time.perf_counter() - t0
        rec.append((it, loss, vm, el))
        print("  step %3d  训练 %.5f  验证 %.5f  %.0f s" % (it, loss, vm, el), flush=True)
        if reached is None and vm <= TARGET:
            reached = (it, el)
            print("  >>> 到达 %.3f：%d 步 / %.0f 秒" % (TARGET, it, el), flush=True)

last_val = val_loss()
ema_val = None
if MODE in ('ema', 'isqrt', 'cos'):
    orig = {nm: dev.down(wb, (n,), np.float32).copy() for nm, wb, n in params}
    for nm, wb, n in params:
        ema_to_w(dev.q, ((n + 127) // 128 * 128,), None, shadow[nm], wb, np.int32(n))
    dev.q.finish()
    ema_val = val_loss()
    for nm, wb, n in params:
        dev.up_into(wb, orig[nm])
    dev.q.finish()
    print("  >>> 末迭代 %.5f · **平均迭代 %.5f**（%+.1f%%）"
          % (last_val, ema_val, 100 * (ema_val / last_val - 1)), flush=True)

out = r"D:\work\research\polyak_%s.json" % MODE
io.open(out, "w", encoding="utf-8").write(json.dumps(
    dict(mode=MODE, lr=LR0, steps=STEPS, rec=rec, reached=reached,
         last_val=last_val, ema_val=ema_val), ensure_ascii=False, indent=1))
print("  → %s" % out)
