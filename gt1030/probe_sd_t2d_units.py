# -*- coding: utf-8 -*-
"""probe_sd_t2d_units.py — 单独验 _linear_bwd / _ln_bwd / _attn_bwd（真实权重，torch 对照）。"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_transformer_t2d import Transformer2D

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=2500, name="units").activate()
N, H, W, Cc, Tk = 2, 8, 8, 320, 77
blk = Transformer2D(dev, sd, 'down_blocks.0.attentions.0.', N, H, W)
blk.grads = {}
rows, T = N * H * W, H * W
rng = np.random.default_rng(0)

# ---- 1. linear ----
X = (rng.standard_normal((rows, Cc)) * 0.5).astype(np.float32)
dY = (rng.standard_normal((rows, Cc)) * 0.1).astype(np.float32)
x_dev = dev.up(X.astype(np.float16))
dy_dev = dev.up(dY.astype(np.float16))
dx = blk._linear_bwd(dy_dev, x_dev, blk.wp_in, 'test', rows, Cc, Cc)
dev.q.finish()
gdx = dev.down(dx, (rows, Cc)).astype(np.float32)
W = sd['down_blocks.0.attentions.0.proj_in.weight'].astype(np.float32).reshape(Cc, Cc)
rdx = dY @ W
rdw = dY.T @ X
rdb = dY.sum(0)
gdw = dev.down(blk.grads['test.w'], (Cc, Cc)).astype(np.float32)
gdb = dev.down(blk.grads['test.b'], (Cc,)).astype(np.float32)
print("  linear: dX %.2e · dW %.2e · db %.2e"
      % (np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx),
         np.linalg.norm(gdw - rdw) / np.linalg.norm(rdw),
         np.linalg.norm(gdb - rdb) / np.linalg.norm(rdb)))

# ---- 2. LayerNorm ----
from gt1030.sd_transformer import kernels
k = kernels(dev)
mean = dev.buf(rows * 4)
inv = dev.buf(rows * 4)
k['ln_stats'](dev.q, (rows * 64,), (64,), x_dev, mean, inv, np.int32(rows), np.int32(Cc),
              np.float32(1e-5))
dln = blk._ln_bwd(dy_dev, x_dev, 0, mean, inv, rows)
dev.q.finish()
gdln = dev.down(dln, (rows, Cc)).astype(np.float32)
w_ln = sd['down_blocks.0.attentions.0.transformer_blocks.0.norm1.weight'].astype(np.float32)
b_ln = sd['down_blocks.0.attentions.0.transformer_blocks.0.norm1.bias'].astype(np.float32)
xt = torch.from_numpy(X).requires_grad_(True)
dyt = torch.from_numpy(dY)
n_out = torch.nn.functional.layer_norm(xt, (Cc,), torch.from_numpy(w_ln), torch.from_numpy(b_ln), 1e-5)
(n_out * dyt).sum().backward()
rdln = xt.grad.numpy()
print("  ln: dX %.2e · dw %.2e"
      % (np.linalg.norm(gdln - rdln) / np.linalg.norm(rdln),
         np.linalg.norm(dev.down(blk.grads['ln1.w'], (Cc,)).astype(np.float32)
                        - torch.autograd.grad((n_out * dyt).sum(), [], retain_graph=False)[0]
                        if False else
                        dev.down(blk.grads['ln1.w'], (Cc,)).astype(np.float32)
                        - ((dY * ((X - X.mean(1, keepdims=True)) /
                                  (X.std(1, keepdims=True) + 0))).sum(0)))
         / np.linalg.norm((dY * ((X - X.mean(1, keepdims=True)) /
                                 (X.std(1, keepdims=True) + 0))).sum(0))))
