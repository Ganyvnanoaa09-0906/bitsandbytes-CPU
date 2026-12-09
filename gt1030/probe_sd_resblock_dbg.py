# -*- coding: utf-8 -*-
"""probe_sd_resblock_dbg.py — 真实权重 ResBlock 逐级定位（含 tp 单独对比）。"""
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
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
blk_ref = unet.down_blocks[0].resnets[0].eval()

dev = C.DevCtx(arena_mb=2000, name="dbg3").activate()
N, H, W, C0 = 2, 8, 8, 320
blk = ResBlockT(dev, sd, 'down_blocks.0.resnets.0.', N, H, W, groups=32)
te = TimeEmbed(dev, sd)

t_np = np.array([10.0, 700.0], np.float32)
temb_dev = te.forward(t_np)
from diffusers.models.embeddings import get_timestep_embedding
temb_ref = unet.time_embedding(
    get_timestep_embedding(torch.from_numpy(t_np), 320, flip_sin_to_cos=True,
                           downscale_freq_shift=0)).detach()

rng = np.random.default_rng(0)
x_np = rng.standard_normal((N, C0, H, W)).astype(np.float32) * 0.5
x_dev = dev.up(x_np.astype(np.float16))
y = blk.forward(x_dev, temb_dev)
dev.q.finish()
S = blk.saved


def rel(buf, shape, ref):
    g = dev.down(buf, shape).astype(np.float32)
    r = ref.detach().numpy()
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


xt = torch.from_numpy(x_np)
tref = temb_ref
h = blk_ref.norm1(xt)
r1 = rel(S['h1'], (N, C0, H, W), h)
h2 = torch.nn.functional.silu(h)
r2 = rel(S['a1'], (N, C0, H, W), h2)
h3 = blk_ref.conv1(h2)
r3 = rel(S['c1'], (N, C0, H, W), h3)
tp_ref = blk_ref.time_emb_proj(torch.nn.functional.silu(tref))
h4 = h3 + tp_ref[:, :, None, None]
r4 = rel(S['hh'], (N, C0, H, W), h4)
h5 = blk_ref.norm2(h4)
r5 = rel(S['h2'], (N, C0, H, W), h5)
h6 = torch.nn.functional.silu(h5)
r6 = rel(S['a2'], (N, C0, H, W), h6)
h7 = blk_ref.conv2(h6)
r7 = rel(S['c2'], (N, C0, H, W), h7)
h8 = xt + h7
r8 = rel(y, (N, C0, H, W), h8)

c1_np = dev.down(S['c1'], (N, C0, H, W)).astype(np.float32)
hh_np = dev.down(S['hh'], (N, C0, H, W)).astype(np.float32)
tp_dev = (hh_np - c1_np)[:, :, 0, 0]
tp_ref_np = tp_ref.detach().numpy()
print("  [tp] device vs torch rel %.2e" % (
    np.linalg.norm(tp_dev - tp_ref_np) / np.linalg.norm(tp_ref_np)))
print("  [tp] device[0,:3] %s · torch[0,:3] %s"
      % (np.round(tp_dev[0, :3], 4), np.round(tp_ref_np[0, :3], 4)))
print("  [tp] |device| %.4f · |torch| %.4f" % (np.abs(tp_dev).mean(), np.abs(tp_ref_np).mean()))

print("  GN1     %.2e" % r1)
print("  silu1   %.2e" % r2)
print("  conv1   %.2e" % r3)
print("  add tp  %.2e" % r4)
print("  GN2     %.2e" % r5)
print("  silu2   %.2e" % r6)
print("  conv2   %.2e" % r7)
print("  out     %.2e" % r8)
