# -*- coding: utf-8 -*-
"""probe_unet_train_adam.py — 用 device Adam 训练整网 UNet：200 步，看 loss 曲线与每步耗时。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.unet_train_net import UNetTrain
from gt1030.unet_trainer import UNetTrainer

dev = C.DevCtx(arena_mb=3000, name="adam").activate()

N, cin, Cc, H, W, G, ck, tk = 2, 4, 32, 8, 8, 8, 64, 5
net = UNetTrain(dev, N, cin, Cc, H, W, G, ck, tk, seed=0)
opt = UNetTrainer(net, lr=3e-3)

rng = np.random.default_rng(1)
x_np = rng.standard_normal((N, cin, H, W)).astype(np.float32)
kv_np = (rng.standard_normal((N * tk, ck)) * 0.5).astype(np.float32)
y_star = rng.standard_normal((N, cin, H, W)).astype(np.float32)
x_dev = dev.up(x_np.astype(np.float16))
kv_dev = dev.up(kv_np.astype(np.float16))

print("  device Adam 张量 %d 个（fp16 梯度）· host Adam 张量 %d 个（fp32 梯度）"
      % (len(opt.dev_tensors), len(opt.host_tensors)))

losses = []
t_compute = 0.0
t_opt = 0.0
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
arena_marks = []
for it in range(STEPS + 1):
    t0 = time.perf_counter()
    dev.begin_session()          # 一步一回收：否则每步几十个临时缓冲永不释放
    y = net.forward(x_dev, kv_dev)
    dev.q.finish()
    y_np = dev.down(y, (N, cin, H, W)).astype(np.float32)
    diff = y_np - y_star
    loss = float((diff ** 2).mean())
    dy = dev.up((2.0 * diff / diff.size).astype(np.float16))
    net.backward(dy)
    dev.q.finish()
    t1 = time.perf_counter()
    t_compute += t1 - t0
    losses.append(loss)
    if it % (STEPS // 10) == 0 or it == STEPS:
        print("  step %3d  loss %.6f" % (it, loss))
    if it < STEPS:
        t2 = time.perf_counter()
        opt.step()
        dev.q.finish()
        t_opt += time.perf_counter() - t2
    dev.end_session()            # 释放本步所有临时缓冲（权重在 session 外，安全）
    dev.q.finish()
    if it % 50 == 0:
        arena_marks.append((it, dev._off / 1e6, len(dev._map) if hasattr(dev, '_map') else 0))

n = STEPS + 1
print("  每步：计算 %.1f ms + Adam %.1f ms = %.1f ms"
      % (t_compute / n * 1e3, t_opt / n * 1e3, (t_compute + t_opt) / n * 1e3))
print("  loss %.6f → %.6f（下降 %.1f%%）"
      % (losses[0], losses[-1], 100 * (1 - losses[-1] / losses[0])))
best = min(losses)
print("  最低 loss %.6f（第 %d 步）" % (best, losses.index(best)))
print("  驻留量：", " ".join("step%d %.1fMB" % (i, mb) for i, mb, _ in arena_marks))
