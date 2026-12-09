# -*- coding: utf-8 -*-
"""probe_pool_bug.py — 验证"步内缓冲池"（A.17.51 加的 tmp/pool_flush）是否跨 session 交出已回收的缓冲。

做法：同一配置跑两次，唯一区别是 `dev.tmp` 是否被替换成 `dev.buf`（即禁用池）。
若结果不同 ⇒ 池在跨 session 时发生别名，训练数值依赖分配历史。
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

POOL = sys.argv[1] if len(sys.argv) > 1 else 'on'      # on | off
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
LR0 = 3e-5
N, H, Tk = 1, 32, 77

from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32
from gt1030.sd_fp32_adam2 import AdamF32MfullVhalf as Adam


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
dev = C.DevCtx(arena_mb=3600, name="pbug").activate()
if POOL == 'off':
    dev.tmp = dev.buf                      # ★ 禁用步内池
    print("  [池已禁用] tmp → buf")
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
opt = Adam(dev, net.param_list(), lr=LR0)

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


t0 = time.perf_counter()
for it in range(STEPS + 1):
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
    dev.end_session()
    dev.q.finish()
    if it % 10 == 0 or it == STEPS:
        vm = val_loss()
        print("  step %3d  训练 %.5f  验证 %.5f  %.0f s" % (it, loss, vm, time.perf_counter() - t0), flush=True)

print("  池=%s · %d 步末验证 **%.5f**" % (POOL, STEPS, vm))
io.open(r"D:\work\research\poolbug_%s.json" % POOL, "w", encoding="utf-8").write(
    json.dumps(dict(pool=POOL, steps=STEPS, val=vm), ensure_ascii=False))
