# -*- coding: utf-8 -*-
"""probe_fp16_stride_check.py — 确认 fp16 下采样反向是否真的走到 stride=2，并给出 dX。"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
import gt1030.conv_t as CT
from gt1030.sd_blocks import load_tensors
from gt1030.sd_unet import SDUNet

torch.set_num_threads(4)
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(r"D:\models\models\bk-sdm-tiny\unet\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
unet.eval()

calls = []
orig = CT.backward_t


def spy(dev, dy, dx, dw, wT, cols, shape, N, Cc, H, W, Co, K=3, stride=1, pad=1):
    calls.append((H, W, K, stride, pad))
    return orig(dev, dy, dx, dw, wT, cols, shape, N, Cc, H, W, Co, K, stride, pad)


CT.backward_t = spy

N, H, W, Tk = 2, 8, 8, 77
dev = C.DevCtx(arena_mb=3400, name="chk").activate()
net = SDUNet(dev, sd, N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)
x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768).astype(np.float16)))
net.forward(x_dev, ctx_dev, t_np)
dx = net.backward(dev.up(dy_np.astype(np.float16)))
dev.q.finish()
gdx = dev.down(dx, (N, 4, H, W)).astype(np.float32)
print("  backward_t 调用（H,W,K,stride,pad）:")
for c in calls:
    print("   ", c)

xt = torch.from_numpy(x_np).requires_grad_(True)
out = unet(xt, torch.from_numpy(t_np), encoder_hidden_states=torch.from_numpy(ctx_np)).sample
(out * torch.from_numpy(dy_np)).sum().backward()
rdx = xt.grad.numpy()
print("  fp16 整网 dX rel %.3e （std %.5f vs %.5f）"
      % (np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx), gdx.std(), rdx.std()))
