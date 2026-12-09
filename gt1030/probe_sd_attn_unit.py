# -*- coding: utf-8 -*-
"""probe_sd_attn_unit.py — 单独验多头注意力与其反向（用随机 q/k/v，torch 对照）。"""
from __future__ import annotations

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
dev = C.DevCtx(arena_mb=2500, name="attnunit").activate()
N, H, W = 2, 8, 8
blk = Transformer2D(dev, sd, 'down_blocks.0.attentions.0.', N, H, W)
blk.grads = {}
T, dh, heads, Cc = H * W, blk.dh, blk.heads, blk.C
Tk = int(sys.argv[1]) if len(sys.argv) > 1 else 77
rows_q, rows_k = N * T, N * Tk
rng = np.random.default_rng(0)

q_np = (rng.standard_normal((rows_q, Cc)) * 0.5).astype(np.float32)
k_np = (rng.standard_normal((rows_k, Cc)) * 0.5).astype(np.float32)
v_np = (rng.standard_normal((rows_k, Cc)) * 0.5).astype(np.float32)
do_np = (rng.standard_normal((rows_q, Cc)) * 0.05).astype(np.float32)

q = dev.up(q_np.astype(np.float16))
kk = dev.up(k_np.astype(np.float16))
vv = dev.up(v_np.astype(np.float16))
do = dev.up(do_np.astype(np.float16))

out = blk._attn(q, kk, vv, Tk, rows_q, rows_k)
dev.q.finish()
got = dev.down(out, (rows_q, Cc)).astype(np.float32)
dq, dk, dv = blk._attn_bwd(do, q, kk, vv, Tk, rows_q, rows_k)
dev.q.finish()
gdq = dev.down(dq, (rows_q, Cc)).astype(np.float32)
gdk = dev.down(dk, (rows_k, Cc)).astype(np.float32)
gdv = dev.down(dv, (rows_k, Cc)).astype(np.float32)

qt = torch.from_numpy(q_np).requires_grad_(True)
kt = torch.from_numpy(k_np).requires_grad_(True)
vt = torch.from_numpy(v_np).requires_grad_(True)
q3 = qt.reshape(N, T, heads, dh).permute(0, 2, 1, 3)
k3 = kt.reshape(N, Tk, heads, dh).permute(0, 2, 1, 3)
v3 = vt.reshape(N, Tk, heads, dh).permute(0, 2, 1, 3)
s = torch.einsum('nhqd,nhkd->nhqk', q3, k3) * (dh ** -0.5)
p = torch.softmax(s, -1)
o = torch.einsum('nhqk,nhkd->nhqd', p, v3).permute(0, 2, 1, 3).reshape(N * T, Cc)
rel_o = np.linalg.norm(got - o.detach().numpy()) / np.linalg.norm(o.detach().numpy())
(o * torch.from_numpy(do_np)).sum().backward()
rel_dq = np.linalg.norm(gdq - qt.grad.numpy()) / np.linalg.norm(qt.grad.numpy())
rel_dk = np.linalg.norm(gdk - kt.grad.numpy()) / np.linalg.norm(kt.grad.numpy())
rel_dv = np.linalg.norm(gdv - vt.grad.numpy()) / np.linalg.norm(vt.grad.numpy())
print("  attn: out %.2e · dq %.2e · dk %.2e · dv %.2e" % (rel_o, rel_dq, rel_dk, rel_dv))
