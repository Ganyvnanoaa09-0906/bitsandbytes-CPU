# -*- coding: utf-8 -*-
"""probe_sd_timeembed.py — 用真实 checkpoint 的 time_embedding 权重，与 diffusers 对拍。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import TimeEmbed, load_tensors

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors"
sd = load_tensors(CKPT)

dev = C.DevCtx(arena_mb=1200, name="temb-sd").activate()
te = TimeEmbed(dev, sd)

# diffusers 参考：直接用其 get_timestep_embedding + 两层线性
from diffusers.models.embeddings import get_timestep_embedding

t_np = np.array([1.0, 500.0, 999.0], dtype=np.float32)
emb = get_timestep_embedding(torch.from_numpy(t_np), 320, flip_sin_to_cos=True, downscale_freq_shift=0)
w1 = torch.from_numpy(sd['time_embedding.linear_1.weight'].astype(np.float32))
b1 = torch.from_numpy(sd['time_embedding.linear_1.bias'].astype(np.float32))
w2 = torch.from_numpy(sd['time_embedding.linear_2.weight'].astype(np.float32))
b2 = torch.from_numpy(sd['time_embedding.linear_2.bias'].astype(np.float32))
ref = torch.nn.functional.linear(
    torch.nn.functional.silu(torch.nn.functional.linear(emb, w1, b1)), w2, b2)

out = te.forward(t_np)
dev.q.finish()
got = dev.down(out, (3, te.dim_out)).astype(np.float32)
rel = np.linalg.norm(got - ref.numpy()) / np.linalg.norm(ref.numpy())
print("  TimeEmbed(SD 真实权重)  rel %.3e · dim_in %d · dim_out %d"
      % (rel, te.dim_in, te.dim_out))
print("  got[0,:3] %s · ref[0,:3] %s" % (np.round(got[0, :3], 4), np.round(ref.numpy()[0, :3], 4)))
