# -*- coding: utf-8 -*-
"""probe_sd_unet_grads.py — 整网反向逐组定位：每个权重梯度都与 torch 的 .grad 比一遍。

先看哪一组开始崩：up 全对而 conv_in 错 ⇒ 问题在下行路径；反之在上行路径。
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
dev = C.DevCtx(arena_mb=3500, name="grads").activate()
net = SDUNet(dev, sd, N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)

x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768).astype(np.float16)))
y = net.forward(x_dev, ctx_dev, t_np)
dx = net.backward(dev.up(dy_np.astype(np.float16)))
dev.q.finish()
gdx = dev.down(dx, (N, 4, H, W)).astype(np.float32)

xt = torch.from_numpy(x_np).requires_grad_(True)
out = unet(xt, torch.from_numpy(t_np), encoder_hidden_states=torch.from_numpy(ctx_np)).sample
(out * torch.from_numpy(dy_np)).sum().backward()
print("  dX rel %.3e (std %.5f vs %.5f)"
      % (np.linalg.norm(gdx - xt.grad.numpy()) / np.linalg.norm(xt.grad.numpy()),
         gdx.std(), xt.grad.std()))


def torch_param(name):
    parts = name.split('.')
    head = parts[0]
    if head == 'conv_in':
        return unet.conv_in.weight
    if head == 'conv_out':
        return unet.conv_out.weight
    if head == 'gn_out':
        return unet.conv_norm_out.weight
    if head.startswith('down'):
        i = int(head[4:])
        blk = unet.down_blocks[i]
        sub = parts[1]
        if sub == 'w1':
            return blk.resnets[0].conv1.weight
        if sub == 'w2':
            return blk.resnets[0].conv2.weight
        if sub == 'wt':
            return blk.resnets[0].time_emb_proj.weight
        if sub == 'wsc':
            return blk.resnets[0].conv_shortcut.weight
        return None
    if head.startswith('up'):
        seg = head.split('_')
        j = int(seg[0][2:])
        blk = unet.up_blocks[j]
        if len(seg) == 1:
            return blk.upsamplers[0].conv.weight
        k = int(seg[1])
        sub = parts[1]
        if sub == 'w1':
            return blk.resnets[k].conv1.weight
        if sub == 'w2':
            return blk.resnets[k].conv2.weight
        if sub == 'wt':
            return blk.resnets[k].time_emb_proj.weight
        if sub == 'wsc':
            return blk.resnets[k].conv_shortcut.weight
        return None
    return None


rows = []
for name, (buf, n) in net.grads.items():
    tp = torch_param(name)
    if tp is None or tp.grad is None:
        continue
    g = dev.down(buf, (n,)).astype(np.float32)
    r = tp.grad.detach().numpy().reshape(-1)
    if g.size != r.size:
        rows.append((name, float('nan'), g.size, r.size))
        continue
    rows.append((name, float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12)), g.size, r.size))

groups = {}
for name, rel, _a, _b in rows:
    groups.setdefault(name.split('.')[0].split('_')[0], []).append(rel)
print("  按组（max / median）：")
for key in sorted(groups):
    vals = [v for v in groups[key] if v == v]
    print("    %-8s n=%2d  max %.2e  median %.2e"
          % (key, len(vals), max(vals) if vals else float('nan'),
             float(np.median(vals)) if vals else float('nan')))
bad = [(n, v) for n, v, _a, _b in rows if (v != v or v > 5e-2)]
bad.sort(key=lambda t: -(t[1] if t[1] == t[1] else 9))
print("  最差 8 项：", [(n, "%.1e" % v) for n, v in bad[:8]])
