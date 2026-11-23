# -*- coding: utf-8 -*-
"""probe_f32_task.py — 把训练任务从"随机噪声"换成**有结构的图案族**，并做 held-out 验证。

为什么换：之前 target 是 `rng.standard_normal`，loss 到 1.0 就是噪声地板，看不出"学到了没有"。
现在 target 是若干条随机正弦光栅 + 高斯斑的叠加（确定性、可复现），
训练用 4 个图案、验证用**另外 4 个从没训过的**图案 ⇒ 验证集 loss 下降才说明模型学到了"族"，而不是背下来。

用法：python probe_f32_task.py [steps] [N] [H]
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

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2
H = int(sys.argv[3]) if len(sys.argv) > 3 else 32
Tk = 77


def pattern(rng, C_, H_, W_):
    """一条结构化图案：3 组正弦光栅 + 2 个高斯斑，归一化到 std≈1。"""
    ys, xs = np.mgrid[0:H_, 0:W_].astype(np.float32)
    out = np.zeros((C_, H_, W_), np.float32)
    for _ in range(3):
        fx, fy = rng.uniform(-0.35, 0.35, 2)
        ph = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.5, 1.5)
        out += amp * np.sin(2 * np.pi * (fx * xs + fy * ys) + ph)
    for _ in range(2):
        cy, cx = rng.uniform(0, H_), rng.uniform(0, W_)
        sg = rng.uniform(H_ * 0.08, H_ * 0.25)
        out += rng.uniform(0.8, 1.6) * np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * sg ** 2))
    out -= out.mean(axis=(1, 2), keepdims=True)
    out /= (out.std(axis=(1, 2), keepdims=True) + 1e-6)
    return out


rng = np.random.default_rng(7)
train_set = [np.stack([pattern(rng, 4, H, H) for _ in range(N)]) for _ in range(4)]
val_set = [np.stack([pattern(rng, 4, H, H) for _ in range(N)]) for _ in range(4)]

sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=7000, name="task").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
opt = Adam(dev, net.param_list(), lr=3e-4)
print("  任务：结构化图案族（4 训 / 4 验证）· N=%d H=%d · %d 步" % (N, H, STEPS), flush=True)

e_rng = np.random.default_rng(1)
x = env.up((e_rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (e_rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
t_np = np.repeat(np.array([500.0], np.float32), N)


def loss_of(target_np):
    y = net.forward(x, ctx, t_np)
    dev.q.finish()
    y_np = dev.down(y, (N, 4, H, H), np.float32)
    d = y_np - target_np
    return float((d ** 2).mean()), d


tr_loss, va_loss = [], []
t0 = time.time()
for it in range(STEPS + 1):
    tgt = train_set[it % len(train_set)]
    dev.begin_session()
    loss, d = loss_of(tgt)
    dy = env.up((2.0 * d / d.size).astype(np.float32))
    net.backward(dy, ctx)
    dev.q.finish()
    if it < STEPS:
        opt.step(net.grads)
    dev.end_session()
    dev.q.finish()
    tr_loss.append(loss)
    if it % 10 == 0:
        vs = []
        for v in val_set:
            dev.begin_session()
            lv, _ = loss_of(v)
            dev.end_session()
            dev.q.finish()
            vs.append(lv)
        va_loss.append(float(np.mean(vs)))
        print("  step %3d  训练 %.5f  验证 %.5f  （%.0f s）" % (it, loss, va_loss[-1], time.time() - t0),
              flush=True)

print("  ── 结果 ──")
print("  训练 loss %.5f → %.5f（−%.1f%%）" % (tr_loss[0], tr_loss[-1], 100 * (1 - tr_loss[-1] / tr_loss[0])))
print("  验证 loss %.5f → %.5f（−%.1f%%）" % (va_loss[0], va_loss[-1], 100 * (1 - va_loss[-1] / va_loss[0])))
print("  峰值 %.0f MB · 驻留 %.0f MB" % (dev._peak / 1e6, dev._off / 1e6))
