# -*- coding: utf-8 -*-
"""probe_f32_dxbisect.py — fp32 整网逐级 dX 对拍（找第一处发散）。"""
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
from gt1030.sd_fp32_unet import SDUNetF32

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
unet.eval()

N, H, W, Tk = 2, 8, 8, 77
dev = C.DevCtx(arena_mb=3600, name="f32bis").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, W)
snaps = {}


def cb(name, buf, c, h, w):
    snaps[name] = env.down(buf, (N, c, h, w))


net.snap_cb = cb
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)
x_dev = env.up(x_np)
ctx_dev = env.up(ctx_np.reshape(N * Tk, 768).copy())
net.forward(x_dev, ctx_dev, t_np)
dx = net.backward(env.up(dy_np), ctx_dev)
dev.q.finish()
gdx = env.down(dx, (N, 4, H, W))

captured, hooks = {}, []


def add_hook(name, mod):
    def fwd(m, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        if torch.is_tensor(t) and t.requires_grad:
            t.retain_grad()
            captured[name] = t
    hooks.append(mod.register_forward_hook(fwd))


add_hook('conv_in', unet.conv_in)
for i, blk in enumerate(unet.down_blocks):
    add_hook('down_blocks.%d.resnets.0' % i, blk.resnets[0])
    add_hook('down_blocks.%d.attentions.0' % i, blk.attentions[0])
    if getattr(blk, 'downsamplers', None) is not None:
        add_hook('down_blocks.%d.downsamplers.0' % i, blk.downsamplers[0])
for j, blk in enumerate(unet.up_blocks):
    for k in (0, 1):
        add_hook('up_blocks.%d.resnets.%d' % (j, k), blk.resnets[k])
        add_hook('up_blocks.%d.attentions.%d' % (j, k), blk.attentions[k])
    if getattr(blk, 'upsamplers', None) is not None:
        add_hook('up_blocks.%d.upsamplers.0' % j, blk.upsamplers[0])
add_hook('conv_norm_out', unet.conv_norm_out)
add_hook('conv_out', unet.conv_out)

xt = torch.from_numpy(x_np).requires_grad_(True)
out = unet(xt, torch.from_numpy(t_np), encoder_hidden_states=torch.from_numpy(ctx_np)).sample
(out * torch.from_numpy(dy_np)).sum().backward()
for h in hooks:
    h.remove()

print("  dX rel %.3e" % (np.linalg.norm(gdx - xt.grad.numpy()) / np.linalg.norm(xt.grad.numpy())))
order = ['conv_out', 'conv_norm_out']
for j in reversed(range(3)):
    order.append('up_blocks.%d.upsamplers.0' % j)
    for k in (1, 0):
        order.append('up_blocks.%d.attentions.%d' % (j, k))
        order.append('up_blocks.%d.resnets.%d' % (j, k))
for i in reversed(range(3)):
    order.append('down_blocks.%d.downsamplers.0' % i)
    order.append('down_blocks.%d.ds_after' % i)
    order.append('down_blocks.%d.attentions.0' % i)
    order.append('down_blocks.%d.resnets.0' % i)
order.append('conv_in')
first = None
for name in order:
    if name not in snaps or name not in captured or captured[name].grad is None:
        continue
    r = captured[name].grad.detach().numpy()
    g = snaps[name]
    if g.shape != r.shape:
        print("  %-30s 形状不符 %s vs %s" % (name, g.shape, r.shape))
        continue
    rel = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))
    flag = ''
    if rel > 5e-2 and first is None:
        first = name
        flag = '   <== 第一处发散'
    print("  %-30s %10.2e  %.5f/%.5f%s" % (name, rel, g.std(), r.std(), flag))
print("  第一处发散：", first)
