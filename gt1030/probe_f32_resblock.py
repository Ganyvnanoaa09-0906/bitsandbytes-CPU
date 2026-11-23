# -*- coding: utf-8 -*-
"""probe_f32_resblock.py — fp32 ResBlock（真实 SD 权重）与 torch 对拍：目标 ~1e-05。"""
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
from gt1030.sd_fp32_resblock import ResBlockF32

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
ref = unet.down_blocks[1].resnets[0].eval()          # 320→640，带 shortcut
te_ref = unet.time_embedding

dev = C.DevCtx(arena_mb=2500, name="f32rb").activate()
env = F32(dev)
N, H, W = 2, 4, 4
blk = ResBlockF32(env, sd, 'down_blocks.1.resnets.0.', N, H, W)
print("  fp32 ResBlock: Cin=%d → C=%d · shortcut=%s" % (blk.Cin, blk.C, blk.wsc is not None))

# time embedding（fp32，host 计算即可，量很小）
from diffusers.models.embeddings import get_timestep_embedding
t_np = np.array([10.0, 700.0], np.float32)
emb = get_timestep_embedding(torch.from_numpy(t_np), 320, flip_sin_to_cos=True, downscale_freq_shift=0)
temb_ref = te_ref(emb).detach()
temb_dev = env.up(temb_ref.numpy().astype(np.float32))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, blk.Cin, H, W)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, blk.C, H, W)) * 0.1).astype(np.float32)
x_dev = env.up(x_np)

y = blk.forward(x_dev, temb_dev)
dev.q.finish()
M = N * H * W
got = env.down(y, (M, blk.C)).reshape(N, H, W, blk.C).transpose(0, 3, 1, 2)

xt = torch.from_numpy(x_np).requires_grad_(True)
ro = ref(xt, temb_ref)
rel_f = np.linalg.norm(got - ro.detach().numpy()) / np.linalg.norm(ro.detach().numpy())

dx, _dst = blk.backward(env.up(dy_np), temb_dev)
dev.q.finish()
gdx = env.down(dx, (N, blk.Cin, H, W))
(ro * torch.from_numpy(dy_np)).sum().backward()
rdx = xt.grad.numpy()
rel_d = np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx)

# 权重梯度：dw1T 是 (KK, Cout)，torch 是 (Cout,Cin,3,3)
gdw = env.down(blk.dw1T, (blk.Cin * 9, blk.C)).T.reshape(blk.C, blk.Cin, 3, 3)
rdw = ref.conv1.weight.grad.numpy()
rel_w = np.linalg.norm(gdw - rdw) / np.linalg.norm(rdw)
print("  fp32 ResBlock: fwd %.2e · dx %.2e · dW1 %.2e" % (rel_f, rel_d, rel_w))
print("  （fp16 版同块是 9.5e-03 / 5.2e-03 / —）")
