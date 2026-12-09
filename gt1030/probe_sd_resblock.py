# -*- coding: utf-8 -*-
"""probe_sd_resblock.py — 真实 SD 权重的 ResBlock：与 diffusers 同权重对拍 fwd/dx/dW。

参考侧直接实例化 diffusers 的 UNet2DConditionModel（从 checkpoint 的 config + 权重，fp16），
取其 down_blocks[0].resnets[0] 作为参考 —— 保证算子顺序与真实管线完全一致。
"""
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
CKPT_DIR = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT_DIR + r"\diffusion_pytorch_model.fp16.safetensors")

from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT_DIR + r"\config.json", encoding="utf-8"))
# CPU 上的 group_norm 不支持 fp16，参考侧用 fp32（fp16 侧是待测对象）
unet = UNet2DConditionModel.from_config(cfg).float()
missing, unexpected = unet.load_state_dict(
    {k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()}, strict=False)
print("  加载权重：missing %d · unexpected %d" % (len(missing), len(unexpected)))
blk_ref = unet.down_blocks[0].resnets[0].eval()

dev = C.DevCtx(arena_mb=2000, name="sdres").activate()
N, H, W = 2, 8, 8
C0 = 320
blk = ResBlockT(dev, sd, 'down_blocks.0.resnets.0.', N, H, W, groups=32)
te = TimeEmbed(dev, sd)

t_np = np.array([10.0, 700.0], dtype=np.float32)
temb_dev = te.forward(t_np)
dev.q.finish()
from diffusers.models.embeddings import get_timestep_embedding
_emb = get_timestep_embedding(torch.from_numpy(t_np), 320,
                              flip_sin_to_cos=True, downscale_freq_shift=0)
temb_ref = unet.time_embedding(_emb).detach()
temb_np = dev.down(temb_dev, (N, 1280)).astype(np.float32)
print("  temb rel %.2e" % (np.linalg.norm(temb_np - temb_ref.numpy())
                           / np.linalg.norm(temb_ref.numpy())))

rng = np.random.default_rng(0)
x_np = rng.standard_normal((N, C0, H, W)).astype(np.float32) * 0.5
x_dev = dev.up(x_np.astype(np.float16))

xt = torch.from_numpy(x_np).requires_grad_(True)
ref_out = blk_ref(xt, temb_ref)
ref_out.sum().backward()
ref_dx = xt.grad.numpy()

y = blk.forward(x_dev, temb_dev)
dev.q.finish()
got = dev.down(y, (N, C0, H, W)).astype(np.float32)
rel_fwd = np.linalg.norm(got - ref_out.detach().numpy()) / np.linalg.norm(ref_out.detach().numpy())

dy_np = np.ones((N, C0, H, W), np.float32)
dy = dev.up(dy_np.astype(np.float16))
dx, dst = blk.backward(dy, temb_dev)
dev.q.finish()
gdx = dev.down(dx, (N, C0, H, W)).astype(np.float32)
rel_dx = np.linalg.norm(gdx - ref_dx) / np.linalg.norm(ref_dx)

# 权重梯度
# dw1 的布局是 (Co, KK) = (320, 2880)，直接读就行（之前先读成 (KK,Co) 再转置，读错了）
gdw1 = dev.down(blk.dw1, (C0, C0 * 9)).astype(np.float32).reshape(C0, C0, 3, 3)
rdw1 = blk_ref.conv1.weight.grad.numpy()
gdb1 = dev.down(blk.db1, (C0,)).astype(np.float32)
rdb1 = blk_ref.conv1.bias.grad.numpy()
gdwt = dev.down(blk.dwt, (C0, 1280)).astype(np.float32)
rdwt = blk_ref.time_emb_proj.weight.grad.numpy()

print("  ResBlock(真实权重): fwd %.2e · dx %.2e" % (rel_fwd, rel_dx))
print("  权重梯度: dW1 %.2e · db1 %.2e · dWt %.2e"
      % (np.linalg.norm(gdw1 - rdw1) / np.linalg.norm(rdw1),
         np.linalg.norm(gdb1 - rdb1) / np.linalg.norm(rdb1),
         np.linalg.norm(gdwt - rdwt) / np.linalg.norm(rdwt)))
