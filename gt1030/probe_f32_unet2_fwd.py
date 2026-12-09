# -*- coding: utf-8 -*-
"""probe_f32_unet2_fwd.py — 配置驱动 fp32 UNet 的**前向**对拍（通道减半的 SD1.5 同构：4 级 + ResBlock×2 + mid）。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet2 import SDUNetF32b

torch.set_num_threads(4)
torch.manual_seed(0)
CFG = dict(
    sample_size=64, in_channels=4, out_channels=4, layers_per_block=2,
    block_out_channels=(160, 320, 640, 640),
    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D"),
    cross_attention_dim=768, attention_head_dim=8,
    mid_block_type='UNetMidBlock2DCrossAttn',
)
from diffusers import UNet2DConditionModel
unet = UNet2DConditionModel.from_config(CFG).float().eval()
n_par = sum(p.numel() for p in unet.parameters())
sd = {k: v.detach().numpy().astype(np.float32) for k, v in unet.state_dict().items()}
print("  参数 %.1f M · 通道 %s" % (n_par / 1e6, CFG['block_out_channels']))

N, H, W, Tk = 1, 8, 8, 77
dev = C.DevCtx(arena_mb=3600, name="u2fwd").activate()
env = F32(dev)
net = SDUNetF32b(env, sd, CFG, N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0], np.float32)

x_dev = env.up(x_np)
ctx_dev = env.up(ctx_np.reshape(N * Tk, 768).copy())
y = net.forward(x_dev, ctx_dev, t_np)
dev.q.finish()
got = env.down(y, (N, 4, H, W))
with torch.no_grad():
    ref = unet(torch.from_numpy(x_np), torch.from_numpy(t_np),
               encoder_hidden_states=torch.from_numpy(ctx_np)).sample.numpy()
print("  前向 rel %.3e · std %.5f / %.5f"
      % (np.linalg.norm(got - ref) / np.linalg.norm(ref), got.std(), ref.std()))
