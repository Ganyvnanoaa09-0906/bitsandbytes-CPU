# -*- coding: utf-8 -*-
"""probe_sd_resblock_up.py — 通道变化版 ResBlock（320→640, conv_shortcut）与 diffusers 对拍。"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import TimeEmbed, load_tensors
from gt1030.sd_resblock import ResBlockT

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
ref = unet.down_blocks[1].resnets[0].eval()
te_ref = unet.time_embedding

dev = C.DevCtx(arena_mb=2500, name="rbup").activate()
N, H, W = 2, 4, 4
blk = ResBlockT(dev, sd, 'down_blocks.1.resnets.0.', N, H, W)
te = TimeEmbed(dev, sd)
print("  Cin=%d → C=%d · shortcut=%s" % (blk.Cin, blk.C, blk.wsc is not None))

t_np = np.array([10.0, 700.0], np.float32)
temb_dev = te.forward(t_np)
from diffusers.models.embeddings import get_timestep_embedding
temb_ref = te_ref(get_timestep_embedding(torch.from_numpy(t_np), 320,
                                         flip_sin_to_cos=True, downscale_freq_shift=0)).detach()

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, blk.Cin, H, W)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, blk.C, H, W)) * 0.1).astype(np.float32)
x_dev = dev.up(x_np.astype(np.float16))

y = blk.forward(x_dev, temb_dev)
dev.q.finish()
got = dev.down(y, (N, blk.C, H, W)).astype(np.float32)

xt = torch.from_numpy(x_np).requires_grad_(True)
ro = ref(xt, temb_ref)
rel_f = np.linalg.norm(got - ro.detach().numpy()) / np.linalg.norm(ro.detach().numpy())

dx, _dst = blk.backward(dev.up(dy_np.astype(np.float16)), temb_dev)
dev.q.finish()
gdx = dev.down(dx, (N, blk.Cin, H, W)).astype(np.float32)
(ro * torch.from_numpy(dy_np)).sum().backward()
rdx = xt.grad.numpy()
rel_d = np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx)

gdsc = dev.down(blk.dsc, (blk.C, blk.Cin)).astype(np.float32)
rdsc = ref.conv_shortcut.weight.grad.numpy().reshape(blk.C, blk.Cin)
rel_sc = np.linalg.norm(gdsc - rdsc) / np.linalg.norm(rdsc)
print("  ResBlock 320→640: fwd %.2e · dx %.2e · dWsc %.2e" % (rel_f, rel_d, rel_sc))
