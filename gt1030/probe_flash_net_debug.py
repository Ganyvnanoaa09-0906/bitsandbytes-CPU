# -*- coding: utf-8 -*-
"""probe_flash_net_debug.py — 用"装几个块"的梯度来定位整网全零。

python probe_flash_net_debug.py <H> <模式>   # 模式：none / down0 / up_only / all
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32
from gt1030.sd_fp32_flash import install

H = int(sys.argv[1]) if len(sys.argv) > 1 else 64
MODE = sys.argv[2] if len(sys.argv) > 2 else 'none'
N, Tk = 1, 77
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=8500, name="fnd").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)

n = 0
if MODE in ('down0', 'all'):
    at = net.down[0].get('at')
    if at is not None:
        install(at, tile=128)
        n += 1
if MODE in ('up_only', 'all'):
    for blk in net.up_blocks:
        for at in blk.get('attns', []):
            if at is not None and at.T >= 2048:
                install(at, tile=128)
                n += 1
if MODE == 'all':
    for blk in net.down[1:]:
        at = blk.get('at')
        if at is not None and at.T >= 2048:
            install(at, tile=128)
            n += 1

rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
t_np = np.repeat(np.array([500.0], np.float32), N)
y = net.forward(x, ctx, t_np)
dev.q.finish()
y_np = dev.down(y, (N, 4, H, H), np.float32)
print("  H=%d 模式=%-8s 装了 %d 块 · out std %.5f mean %+.5f"
      % (H, MODE, n, y_np.std(), y_np.mean()), flush=True)
