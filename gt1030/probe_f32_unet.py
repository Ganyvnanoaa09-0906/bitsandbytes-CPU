# -*- coding: utf-8 -*-
"""probe_f32_unet.py — fp32 整网（真实 SD 权重）与 diffusers 对拍：前向 / dX / 若干权重梯度。"""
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

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
H = int(sys.argv[2]) if len(sys.argv) > 2 else 8
W, Tk = H, 77
dev = C.DevCtx(arena_mb=3600, name="f32unet").activate()
env = F32(dev)
t0 = time.time()
net = SDUNetF32(env, sd, N, H, W)
dev.q.finish()
print("  组装 %.1f s · conv_in %d→%d" % (time.time() - t0, net.Cin, net.C0))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.linspace(10.0, 700.0, N).astype(np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)

x_dev = env.up(x_np)
ctx_dev = env.up(ctx_np.reshape(N * Tk, 768).copy())
t1 = time.time()
y = net.forward(x_dev, ctx_dev, t_np)
dev.q.finish()
got = env.down(y, (N, 4, H, W))
dt_f = time.time() - t1

xt = torch.from_numpy(x_np).requires_grad_(True)
out = unet(xt, torch.from_numpy(t_np), encoder_hidden_states=torch.from_numpy(ctx_np)).sample
rel_f = np.linalg.norm(got - out.detach().numpy()) / np.linalg.norm(out.detach().numpy())

t2 = time.time()
dx = net.backward(env.up(dy_np), ctx_dev)
dev.q.finish()
gdx = env.down(dx, (N, 4, H, W))
dt_b = time.time() - t2
(out * torch.from_numpy(dy_np)).sum().backward()
rdx = xt.grad.numpy()
rel_d = np.linalg.norm(gdx - rdx) / np.linalg.norm(rdx)
print("  fp32 整网：前向 %.3e（%.1f s）· dX %.3e（%.1f s）" % (rel_f, dt_f, rel_d, dt_b))
print("  std: out %.5f/%.5f · dX %.6f/%.6f" % (got.std(), out.std(), gdx.std(), rdx.std()))


def wrel(key, tp, shape, stored='cin_cout'):
    buf, n = net.grads[key]
    g = env.down(buf, (n,))
    r = tp.grad.detach().numpy().reshape(shape)
    if stored == 'cout_cin':          # shortcut 存的是 (cout,cin)
        return float(np.linalg.norm(g.reshape(shape) - r) / (np.linalg.norm(r) + 1e-12))
    if len(shape) == 4:                       # conv 权重，存的是 (Cin*9, Cout)
        K = shape[2]
        cin, cout = shape[1], shape[0]
        g = g.reshape(cin, K, K, cout).transpose(3, 0, 1, 2)
    elif len(shape) > 1:                      # linear 权重，存的是 (cin, cout)
        cout, cin = shape[0], int(np.prod(shape)) // shape[0]
        g = g.reshape(cin, cout).T
    return float(np.linalg.norm(g.reshape(shape) - r) / (np.linalg.norm(r) + 1e-12))


print("  conv_in %.2e · conv_out %.2e"
      % (wrel('conv_in.w', unet.conv_in.weight, (net.C0, net.Cin, 3, 3)),
         wrel('conv_out.w', unet.conv_out.weight, (net.Cout, net.C0, 3, 3))))
rb0 = net.down[0]['rb']
print("  down0.w1 %.2e · down2.w1 %.2e"
      % (wrel('down0.w1', unet.down_blocks[0].resnets[0].conv1.weight,
              (rb0.C, rb0.Cin, 3, 3)),
         wrel('down2.w1', unet.down_blocks[2].resnets[0].conv1.weight,
              (net.down[2]['rb'].C, net.down[2]['rb'].Cin, 3, 3))))
u = net.up_blocks[0]['resnets'][0]
print("  up0_0.w1 %.2e · up0_0.wsc %.2e"
      % (wrel('up0_0.w1', unet.up_blocks[0].resnets[0].conv1.weight, (u.C, u.Cin, 3, 3)),
         wrel('up0_0.wsc', unet.up_blocks[0].resnets[0].conv_shortcut.weight,
              (u.C, u.Cin), 'cout_cin')))
