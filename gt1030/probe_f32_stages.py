# -*- coding: utf-8 -*-
"""probe_f32_stages.py — fp32 逐级定位：im2col/conv → GN → SiLU → time 投影 → shortcut。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32, _grid
from gt1030.sd_fp32_modules import GroupNormF32

CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=2000, name="f32st").activate()
env = F32(dev)
d, k = dev, env.k

N, Cin, H, W, Cout = 2, 320, 4, 4, 640
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, Cin, H, W)) * 0.5).astype(np.float32)
w = sd['down_blocks.1.resnets.0.conv1.weight'].astype(np.float32)
b = sd['down_blocks.1.resnets.0.conv1.bias'].astype(np.float32)
wT = np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(Cin * 9, Cout))

x_dev = env.up(x_np)
wT_dev = env.up(wT)
b_dev = env.up(b)
y, cols, sh = env.conv_fwd(x_dev, wT_dev, b_dev, N, Cin, H, W, Cout)
dev.q.finish()
M = N * H * W
got_tok = env.down(y, (M, Cout))
got = got_tok.reshape(N, H, W, Cout).transpose(0, 3, 1, 2)
ref = torch.nn.functional.conv2d(torch.from_numpy(x_np), torch.from_numpy(w),
                                 torch.from_numpy(b), padding=1).numpy()
print("  conv  exp：%.2e" % (np.linalg.norm(got - ref) / np.linalg.norm(ref)))

# GN
gn = GroupNormF32(env, N, Cin, H, W, 32)
dev.up_into(gn.gamma, sd['down_blocks.1.resnets.0.norm1.weight'].astype(np.float32))
dev.up_into(gn.beta, sd['down_blocks.1.resnets.0.norm1.bias'].astype(np.float32))
out = d.buf(N * Cin * H * W * 4)
gn.forward(x_dev, out)
dev.q.finish()
got_gn = env.down(out, (N, Cin, H, W))
ref_gn = torch.nn.functional.group_norm(
    torch.from_numpy(x_np), 32,
    torch.from_numpy(sd['down_blocks.1.resnets.0.norm1.weight'].astype(np.float32)),
    torch.from_numpy(sd['down_blocks.1.resnets.0.norm1.bias'].astype(np.float32)), 1e-5).numpy()
print("  GroupNorm：%.2e" % (np.linalg.norm(got_gn - ref_gn) / np.linalg.norm(ref_gn)))

# SiLU
a = d.buf(N * Cin * H * W * 4)
k['f32_silu'](d.q, _grid(N * Cin * H * W), None, out, a, np.int32(N * Cin * H * W))
dev.q.finish()
got_a = env.down(a, (N, Cin, H, W))
ref_a = torch.nn.functional.silu(torch.from_numpy(ref_gn)).numpy()
print("  SiLU：     %.2e" % (np.linalg.norm(got_a - ref_a) / np.linalg.norm(ref_a)))

# 1×1 shortcut
ws = sd['down_blocks.1.resnets.0.conv_shortcut.weight'].astype(np.float32)
bs = sd['down_blocks.1.resnets.0.conv_shortcut.bias'].astype(np.float32)
wsT = np.ascontiguousarray(ws.transpose(1, 2, 3, 0).reshape(Cin, Cout))
ys, _c, _s = env.conv_fwd(x_dev, env.up(wsT), env.up(bs), N, Cin, H, W, Cout, K=1, stride=1, pad=0)
dev.q.finish()
got_s = env.down(ys, (M, Cout)).reshape(N, H, W, Cout).transpose(0, 3, 1, 2)
ref_s = torch.nn.functional.conv2d(torch.from_numpy(x_np), torch.from_numpy(ws),
                                   torch.from_numpy(bs)).numpy()
print("  shortcut:  %.2e" % (np.linalg.norm(got_s - ref_s) / np.linalg.norm(ref_s)))

# time 投影
temb_np = (rng.standard_normal((N, 1280)) * 0.5).astype(np.float32)
wt = sd['down_blocks.1.resnets.0.time_emb_proj.weight'].astype(np.float32)
bt = sd['down_blocks.1.resnets.0.time_emb_proj.bias'].astype(np.float32)
temb_dev = env.up(temb_np)
st = d.buf(N * 1280 * 4)
k['f32_silu'](d.q, _grid(N * 1280), None, temb_dev, st, np.int32(N * 1280))
tp = d.buf(N * Cout * 4)
env.gemm_nt(st, env.up(wt), tp, N, Cout, 1280)
k['f32_add_row'](d.q, _grid(N * Cout), None, tp, env.up(bt), np.int32(N), np.int32(Cout))
dev.q.finish()
got_t = env.down(tp, (N, Cout))
ref_t = (torch.nn.functional.silu(torch.from_numpy(temb_np)) @ torch.from_numpy(wt).T
         + torch.from_numpy(bt)).numpy()
print("  time proj: %.2e" % (np.linalg.norm(got_t - ref_t) / np.linalg.norm(ref_t)))
