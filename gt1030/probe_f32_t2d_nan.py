# -*- coding: utf-8 -*-
"""probe_f32_t2d_nan.py — 定位 fp32 注意力反向里 NaN 的出现位置（按反向顺序逐块查）。"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_attn import Transformer2DF32

CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3000, name="nan").activate()
env = F32(dev)
N, H, W, Tk = 2, 8, 8, 77
blk = Transformer2DF32(env, sd, 'down_blocks.0.attentions.0.', N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, blk.C, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, blk.ck)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, blk.C, H, W)) * 0.1).astype(np.float32)

x_dev = env.up(x_np)
ctx_dev = env.up(ctx_np.reshape(N * Tk, blk.ck).copy())
y = blk.forward(x_dev, ctx_dev)
dev.q.finish()
print("  forward 输出 NaN 数: %d" % int(np.isnan(env.down(y, (N, blk.C, H, W))).sum()))

# 中间量检查
S = blk.saved
for name in ('gn_out', 't0', 'h', 'a1', 'q1', 'k1', 'v1', 'o1', 'h1', 'a2', 'q2', 'o2', 'h2',
             'a3', 'proj', 'g2', 'h3'):
    if name not in S:
        continue
    buf = S[name]
    n = buf.size // 4
    arr = env.down(buf, (n,))
    print("    S[%-6s] NaN %d · 有限值 std %.4f" % (name, int(np.isnan(arr).sum()),
                                                float(np.nanstd(arr))))

dx = blk.backward(env.up(dy_np), ctx_dev)
dev.q.finish()
gdx = env.down(dx, (N, blk.C, H, W))
print("  dX: NaN %d · std %.4f" % (int(np.isnan(gdx).sum()), float(np.nanstd(gdx))))
print("  各权重梯度：")
for key in sorted(blk.grads):
    g = env.down(blk.grads[key], (blk.grad_n[key],))
    print("    %-12s NaN %5d · std %.4e" % (key, int(np.isnan(g).sum()), float(np.nanstd(g))))
