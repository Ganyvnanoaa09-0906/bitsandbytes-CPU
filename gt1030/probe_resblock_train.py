# -*- coding: utf-8 -*-
"""probe_resblock_train.py — ResBlock 训练步（fwd+bwd）对拍 torch + 计时。

UNet 的原子单元：h=GN1(x)→SiLU→Conv1→GN2→SiLU→Conv2，y=x+h。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.unet_resblock_train import ResBlockTrain

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=3000, name="resblk").activate()

B, Cc, H, W, G = 2, 320, 32, 32, 32


def bench(fn, reps=3):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


blk = ResBlockTrain(dev, Cc, H, W, G, seed=0)

# ---- torch 参考（fp32）----
torch.manual_seed(0)
xt = torch.randn(B, Cc, H, W, requires_grad=True)
gn1 = torch.nn.GroupNorm(G, Cc)
gn2 = torch.nn.GroupNorm(G, Cc)
conv1 = torch.nn.Conv2d(Cc, Cc, 3, 1, 1)
conv2 = torch.nn.Conv2d(Cc, Cc, 3, 1, 1)
with torch.no_grad():
    conv1.weight.copy_(torch.from_numpy(blk.w1_np))
    conv2.weight.copy_(torch.from_numpy(blk.w2_np))
    gn1.weight.fill_(1.0); gn1.bias.fill_(0.0)
    gn2.weight.fill_(1.0); gn2.bias.fill_(0.0)


def torch_fwd(z):
    return z + conv2(torch.nn.functional.silu(gn2(conv1(torch.nn.functional.silu(gn1(z))))))


out_t = torch_fwd(xt)
dyt = torch.randn_like(out_t)
out_t.backward(dyt)
ref_dx = xt.grad.numpy()

# ---- 核显 ----
x = dev.up(xt.detach().numpy().astype(np.float16))
dy = dev.up(np.ascontiguousarray(dyt.numpy().astype(np.float16)))

y = blk.forward(x, B)
dev.q.finish()
got = dev.down(y, (B, Cc, H, W)).astype(np.float32)
rel_fwd = np.linalg.norm(got - out_t.detach().numpy()) / np.linalg.norm(out_t.detach().numpy())

dx = blk.backward(dy, B)
dev.q.finish()
gdx = dev.down(dx, (B, Cc, H, W)).astype(np.float32)
rel_bwd = np.linalg.norm(gdx - ref_dx) / np.linalg.norm(ref_dx)

flops = 2 * (2 * B * H * W * Cc * Cc * 9) * 3      # 两个卷积 × (fwd+bwd)
t_step = bench(lambda: (blk.forward(x, B), blk.backward(dy, B)))
print("  ResBlock 训练步 B=%d C=%d %dx%d: %.1f ms · %.0f GFLOPS"
      % (B, Cc, H, W, t_step, flops / (t_step / 1e3) / 1e9))
print("  对拍 torch：fwd rel %.2e · dx rel %.2e" % (rel_fwd, rel_bwd))

# ---- CPU 参考时间 ----
xt2 = torch.from_numpy(xt.detach().numpy()).requires_grad_(True)


def cpu_step():
    y2 = torch_fwd(xt2)
    y2.backward(torch.ones_like(y2), retain_graph=False)
    xt2.grad = None


cpu_ms = bench(cpu_step, 2)
print("  CPU 同结构同形状：%.1f ms · 核显/CPU = %.2fx" % (cpu_ms, t_step / cpu_ms))
