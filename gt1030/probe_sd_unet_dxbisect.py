# -*- coding: utf-8 -*-
"""probe_sd_unet_dxbisect.py — 整网反向逐级 dX 对拍：找出第一级开始发散的位置。

torch 侧给每个模块挂 forward hook，把输入张量 retain_grad()，反向读 .grad；
device 侧在每次模块 backward 之前打点（SDUNet.snap_cb）。两边按模块名对齐。
"""
from __future__ import annotations

import json
import sys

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
cfgj = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfgj).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
unet.eval()

N, H, W, Tk = 2, 8, 8, 77
dev = C.DevCtx(arena_mb=3500, name="dxb").activate()
net = SDUNet(dev, sd, N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)

# ---- device 侧打点 ----
snaps = {}


def cb(name, buf, c, h, w):
    snaps[name] = dev.down(buf, (N, c, h, w)).astype(np.float32)


net.snap_cb = cb
x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768).astype(np.float16)))
net.forward(x_dev, ctx_dev, t_np)
dx_dev = net.backward(dev.up(dy_np.astype(np.float16)))
dev.q.finish()
gdx = dev.down(dx_dev, (N, 4, H, W)).astype(np.float32)

# ---- torch 侧 hook ----
captured, hooks = {}, []


def add_hook(name, mod):
    def fwd(m, inp, out):
        # 抓**输出**梯度，与 device 侧"进模块 backward 之前的 dh"同义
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
    order.append('down_blocks.%d.attentions.0' % i)
    order.append('down_blocks.%d.resnets.0' % i)
order.append('conv_in')

print("  %-30s %10s  %s" % ("模块（反向顺序）", "rel", "device std / torch std"))
first_bad = None
for name in order:
    if name not in snaps or name not in captured or captured[name].grad is None:
        continue
    r = captured[name].grad.detach().numpy()
    g = snaps[name]
    rel = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))
    flag = ''
    if rel > 5e-2 and first_bad is None:
        first_bad = name
        flag = '   <== 第一处发散'
    print("  %-30s %10.2e  %.5f / %.5f%s" % (name, rel, g.std(), r.std(), flag))
print("  第一处发散：", first_bad)
