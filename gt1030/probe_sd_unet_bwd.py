# -*- coding: utf-8 -*-
"""probe_sd_unet_bwd.py — 完整 SD UNet（真实权重）反向与 diffusers 对拍：dX + 若干权重梯度。"""
from __future__ import annotations

import json
import sys
import time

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
dev = C.DevCtx(arena_mb=3500, name="unetbw").activate()
net = SDUNet(dev, sd, N, H, W)
print("  组装完成 · conv_in %d→%d · H=%d" % (net.Cin, net.C0, H))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)

x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768).astype(np.float16)))
t0 = time.time()
y = net.forward(x_dev, ctx_dev, t_np)
dev.q.finish()
got = dev.down(y, (N, 4, H, W)).astype(np.float32)
dx = net.backward(dev.up(dy_np.astype(np.float16)))
dev.q.finish()
dt = time.time() - t0
gdx = dev.down(dx, (N, 4, H, W)).astype(np.float32)

xt = torch.from_numpy(x_np).requires_grad_(True)
out = unet(xt, torch.from_numpy(t_np), encoder_hidden_states=torch.from_numpy(ctx_np)).sample
(out * torch.from_numpy(dy_np)).sum().backward()
ref = out.detach().numpy()
rel_f = np.linalg.norm(got - ref) / np.linalg.norm(ref)
rdx = xt.grad.numpy()
rel_d = np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx)
print("  整网：前向 %.3e · dX %.3e（%.1f s, fwd+bwd）" % (rel_f, rel_d, dt))
print("  std: out %.4f/%.4f · dX %.5f/%.5f" % (got.std(), ref.std(), gdx.std(), rdx.std()))


def wrel(buf, n, grad, shape):
    g = dev.down(buf, (n,)).astype(np.float32).reshape(shape)
    r = grad.detach().numpy().reshape(shape)
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


G = net.grads
print("  conv_in %.2e · conv_out %.2e"
      % (wrel(net.dw_in, net.Cin * 9 * net.C0, unet.conv_in.weight.grad, (net.C0, net.Cin, 3, 3)),
         wrel(net.dw_out, net.C0 * 9 * net.Cout, unet.conv_out.weight.grad,
              (net.Cout, net.C0, 3, 3))))
b0 = net.down[0]['rb']
print("  down0.resnet.w1 %.2e · down2.resnet.w1 %.2e"
      % (wrel(b0.dw1, b0.Cin * 9 * b0.C, unet.down_blocks[0].resnets[0].conv1.weight.grad,
              (b0.C, b0.Cin, 3, 3)),
         wrel(net.down[2]['rb'].dw1, net.down[2]['rb'].Cin * 9 * net.down[2]['rb'].C,
              unet.down_blocks[2].resnets[0].conv1.weight.grad,
              (net.down[2]['rb'].C, net.down[2]['rb'].Cin, 3, 3))))
u = net.up_blocks[0]['resnets'][0]
print("  up0.resnet0.w1 %.2e · up0.attn0.q %.2e"
      % (wrel(u.dw1, u.Cin * 9 * u.C, unet.up_blocks[0].resnets[0].conv1.weight.grad,
              (u.C, u.Cin, 3, 3)),
         wrel(net.up_blocks[0]['attns'][0].grads['a1.q.w'], net.C0 * net.C0,
              unet.up_blocks[0].attentions[0].transformer_blocks[0].attn1.to_q.weight.grad,
              (net.C0, net.C0))))
