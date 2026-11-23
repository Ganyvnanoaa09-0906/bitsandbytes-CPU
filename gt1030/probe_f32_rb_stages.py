# -*- coding: utf-8 -*-
"""probe_f32_rb_stages.py — fp32 ResBlock 逐级定位（GN1/silu/conv1/tp/加/GN2/silu/conv2/out）。"""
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
ref = unet.down_blocks[1].resnets[0].eval()
te_ref = unet.time_embedding

dev = C.DevCtx(arena_mb=2500, name="f32rbs").activate()
env = F32(dev)
N, H, W = 2, 4, 4
blk = ResBlockF32(env, sd, 'down_blocks.1.resnets.0.', N, H, W)

from diffusers.models.embeddings import get_timestep_embedding
t_np = np.array([10.0, 700.0], np.float32)
emb = get_timestep_embedding(torch.from_numpy(t_np), 320, flip_sin_to_cos=True, downscale_freq_shift=0)
temb_ref = te_ref(emb).detach()
temb_dev = env.up(temb_ref.numpy().astype(np.float32))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, blk.Cin, H, W)) * 0.5).astype(np.float32)
x_dev = env.up(x_np)
out = blk.forward(x_dev, temb_dev)
dev.q.finish()
S = blk.saved
M = N * H * W


def rel_img(buf, c, ref_t):
    g = env.down(buf, (N, c, H, W))
    r = ref_t.detach().numpy()
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


def rel_tok(buf, c, ref_t):
    g = env.down(buf, (M, c)).reshape(N, H, W, c).transpose(0, 3, 1, 2)
    r = ref_t.detach().numpy()
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


with torch.no_grad():
    xt = torch.from_numpy(x_np)
    h1 = ref.norm1(xt)
    a1 = torch.nn.functional.silu(h1)
    y1 = ref.conv1(a1)
    tp = ref.time_emb_proj(torch.nn.functional.silu(temb_ref))
    hh = y1 + tp[:, :, None, None]
    h2 = ref.norm2(hh)
    a2 = torch.nn.functional.silu(h2)
    y2 = ref.conv2(a2)
    rs = ref.conv_shortcut(xt)
    out_ref = y2 + rs
    # 复核：再用同一 a1 算一遍 conv1（不带 bias），与 torch 的 conv1(a1) 比
    y_again, _c, _s = env.conv_fwd(S['a1'], blk.w1T, None, N, blk.Cin, H, W, blk.C)
    dev.q.finish()
    _g = env.down(y_again, (M, blk.C)).reshape(N, H, W, blk.C).transpose(0, 3, 1, 2)
    _r = ref.conv1(torch.nn.functional.silu(h1)).numpy()
    print("  [复核] 单独 conv1(a1) %.2e" % (np.linalg.norm(_g - _r) / np.linalg.norm(_r)))
    print("  GN1    %.2e" % rel_img(S['h1'], blk.Cin, h1))
    print("  silu1  %.2e" % rel_img(S['a1'], blk.Cin, a1))
    print("  conv1(+tp，y1 被原地累加) %.2e" % rel_img(S['y1'], blk.C, hh))
    _st = env.down(S['st'], (N, blk.temb_dim))
    _ref_st = torch.nn.functional.silu(temb_ref).numpy()
    print("  silu(temb) %.2e" % (np.linalg.norm(_st - _ref_st) / np.linalg.norm(_ref_st)))
    print("  GN2    %.2e" % rel_img(S['h2'], blk.C, h2))
    print("  silu2  %.2e" % rel_img(S['a2'], blk.C, a2))
    print("  conv2  %.2e" % rel_tok(S['y2'], blk.C, y2))
    print("  shortcut %.2e" % rel_img(S['res'], blk.C, rs))
    print("  out    %.2e" % rel_img(out, blk.C, out_ref))
