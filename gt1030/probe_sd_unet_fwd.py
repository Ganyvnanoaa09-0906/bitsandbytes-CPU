# -*- coding: utf-8 -*-
"""probe_sd_unet_fwd.py — 完整 SD UNet（真实权重）前向与 diffusers 对拍。"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_unet import SDUNet

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
unet.eval()

N, H, W, Tk = 2, 16, 16, 77
dev = C.DevCtx(arena_mb=3500, name="sdunet").activate()
t0 = time.time()
net = SDUNet(dev, sd, N, H, W)
dev.q.finish()
print("  组装耗时 %.1f s · conv_in %d→%d · 参数约 %.0f M"
      % (time.time() - t0, net.Cin, net.C0,
         sum(int(np.prod(v.shape)) for v in sd.values()) / 1e6))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)

x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768).astype(np.float16)))
t1 = time.time()
y = net.forward(x_dev, ctx_dev, t_np)
dev.q.finish()
dt = time.time() - t1
got = dev.down(y, (N, 4, H, W)).astype(np.float32)

with torch.no_grad():
    ref = unet(torch.from_numpy(x_np), torch.from_numpy(t_np),
               encoder_hidden_states=torch.from_numpy(ctx_np)).sample.numpy()
rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
print("  整网前向 rel %.3e · std got %.4f / ref %.4f · %.0f ms"
      % (rel, got.std(), ref.std(), dt * 1e3))
print("  trace 级数 %d（down %d + up %d）" % (len(net.trace), 2 * len(net.down), len(net.up_blocks)))
