# -*- coding: utf-8 -*-
"""probe_sd_t2d_bwd.py — Transformer2D 反向与 diffusers 对拍（真实权重）：dX + 若干权重梯度。"""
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
PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'down_blocks.0.attentions.0.'
print('  prefix =', PREFIX)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
ref = unet.get_submodule(PREFIX.rstrip('.')).eval()
tb = ref.transformer_blocks[0]

dev = C.DevCtx(arena_mb=2500, name="t2dbw").activate()
N, H, W, Cc, Tk = 2, 8, 8, 320, 77
blk = Transformer2D(dev, sd, PREFIX, N, H, W)

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, Cc, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, blk.ck)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, Cc, H, W)) * 0.1).astype(np.float32)

x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, blk.ck).astype(np.float16)))
dy_dev = dev.up(dy_np.astype(np.float16))

y = blk.forward(x_dev, ctx_dev)
dx_dev = blk.backward(dy_dev, ctx_dev)
dev.q.finish()
gdx = dev.down(dx_dev, (N, Cc, H, W)).astype(np.float32)

# 参考：loss = (out * dy).sum() ⇒ dx 与权重梯度都可比
xt = torch.from_numpy(x_np).requires_grad_(True)
out = ref(xt, encoder_hidden_states=torch.from_numpy(ctx_np)).sample
(out * torch.from_numpy(dy_np)).sum().backward()
rdx = xt.grad.numpy()

rel_dx = np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx)
print("  Transformer2D 反向: dX rel %.3e · std got %.4f / ref %.4f" % (rel_dx, gdx.std(), rdx.std()))


def wrel(dev_buf, n, torch_grad, shape):
    g = dev.down(dev_buf, (n,)).astype(np.float32).reshape(shape)
    r = torch_grad.detach().numpy().reshape(shape)
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


G = blk.grads
print("  权重梯度：")
print("    proj_in  %.2e   proj_out %.2e"
      % (wrel(G['p_in.w'], Cc * Cc, ref.proj_in.weight.grad, (Cc, Cc)),
         wrel(G['p_out.w'], Cc * Cc, ref.proj_out.weight.grad, (Cc, Cc))))
print("    attn1.q  %.2e   attn1.o  %.2e"
      % (wrel(G['a1.q.w'], Cc * Cc, tb.attn1.to_q.weight.grad, (Cc, Cc)),
         wrel(G['a1.o.w'], Cc * Cc, tb.attn1.to_out[0].weight.grad, (Cc, Cc))))
print("    attn2.k  %.2e   attn2.v  %.2e"
      % (wrel(G['a2.k.w'], Cc * blk.ck, tb.attn2.to_k.weight.grad, (Cc, blk.ck)),
         wrel(G['a2.v.w'], Cc * blk.ck, tb.attn2.to_v.weight.grad, (Cc, blk.ck))))
print("    ff0      %.2e   ff2      %.2e"
      % (wrel(G['ff0.w'], Cc * 2 * blk.inner, tb.ff.net[0].proj.weight.grad, (2 * blk.inner, Cc)),
         wrel(G['ff2.w'], blk.inner * Cc, tb.ff.net[2].weight.grad, (Cc, blk.inner))))
print("    ln1.w    %.2e   ln3.b    %.2e"
      % (wrel(G['ln1.w'], Cc, tb.norm1.weight.grad, (Cc,)),
         wrel(G['ln3.b'], Cc, tb.norm3.bias.grad, (Cc,))))
