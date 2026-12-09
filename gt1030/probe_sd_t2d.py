# -*- coding: utf-8 -*-
"""probe_sd_t2d.py — Transformer2D 前向与 diffusers 对拍（真实权重）。"""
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
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
ref = unet.down_blocks[0].attentions[0].eval()

dev = C.DevCtx(arena_mb=2500, name="t2d").activate()
N, H, W, Cc, Tk = 2, 8, 8, 320, 77
blk = Transformer2D(dev, sd, 'down_blocks.0.attentions.0.', N, H, W)
print("  C=%d heads=%d dh=%d ck=%d T=%d" % (blk.C, blk.heads, blk.dh, blk.ck, blk.T))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, Cc, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, blk.ck)) * 0.5).astype(np.float32)

x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, blk.ck).astype(np.float16)))

y = blk.forward(x_dev, ctx_dev)
dev.q.finish()
got = dev.down(y, (N, Cc, H, W)).astype(np.float32)

with torch.no_grad():
    r = ref(torch.from_numpy(x_np), encoder_hidden_states=torch.from_numpy(ctx_np)).sample
r_np = r.numpy()
rel = np.linalg.norm(got - r_np) / np.linalg.norm(r_np)
print("  Transformer2D 前向 rel %.3e · std got %.3f / ref %.3f" % (rel, got.std(), r_np.std()))
