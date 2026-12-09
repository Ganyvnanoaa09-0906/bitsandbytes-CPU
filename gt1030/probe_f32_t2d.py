# -*- coding: utf-8 -*-
"""probe_f32_t2d.py — fp32 Transformer2D 与 diffusers 对拍（真实权重）：fwd / dX / 权重梯度。"""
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

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'down_blocks.0.attentions.0.'
ref = unet.get_submodule(PREFIX.rstrip('.')).eval()
print("  prefix =", PREFIX)

dev = C.DevCtx(arena_mb=3000, name="f32t2d").activate()
env = F32(dev)
N, H, W, Tk = 2, 8, 8, 77
blk = Transformer2DF32(env, sd, PREFIX, N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, blk.C, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, blk.ck)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, blk.C, H, W)) * 0.1).astype(np.float32)

x_dev = env.up(x_np)
ctx_dev = env.up(ctx_np.reshape(N * Tk, blk.ck).copy())
y = blk.forward(x_dev, ctx_dev)
dev.q.finish()
got = env.down(y, (N, blk.C, H, W))

xt = torch.from_numpy(x_np).requires_grad_(True)
ctx_t = torch.from_numpy(ctx_np)
ro = ref(xt, encoder_hidden_states=ctx_t).sample
rel_f = np.linalg.norm(got - ro.detach().numpy()) / np.linalg.norm(ro.detach().numpy())

dx = blk.backward(env.up(dy_np), ctx_dev)
dev.q.finish()
gdx = env.down(dx, (N, blk.C, H, W))
(ro * torch.from_numpy(dy_np)).sum().backward()
rdx = xt.grad.numpy()
rel_d = np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx)
print("  fp32 Transformer2D: fwd %.2e · dX %.2e  （fp16 版 5.1e-03 / 7.7e-03）"
      % (rel_f, rel_d))

tb = ref.transformer_blocks[0]
G = blk.grads


def wrel(key, tp, shape):
    r = tp.grad.detach().numpy().reshape(shape)
    g = env.down(G[key], (blk.grad_n[key],))
    if len(shape) > 1:
        # 我们存的是 (cin,cout)，torch 是 (cout,cin)
        cout, cin = shape[0], int(np.prod(shape)) // shape[0]
        g = g.reshape(cin, cout).T
    return float(np.linalg.norm(g.reshape(shape) - r) / (np.linalg.norm(r) + 1e-12))


print("  proj_in %.2e · attn1.q %.2e · attn2.k %.2e · ff0 %.2e · ln1.w %.2e"
      % (wrel('p_in.w', ref.proj_in.weight, (blk.C, blk.C)),
         wrel('a1.q.w', tb.attn1.to_q.weight, (blk.C, blk.C)),
         wrel('a2.k.w', tb.attn2.to_k.weight, (blk.C, blk.ck)),
         wrel('ff0.w', tb.ff.net[0].proj.weight, (2 * blk.inner, blk.C)),
         wrel('ln1.w', tb.norm1.weight, (blk.C,))))
