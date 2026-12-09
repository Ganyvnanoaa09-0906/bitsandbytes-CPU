# -*- coding: utf-8 -*-
"""probe_bias_cover.py — 验证"参数表里的每一项都有梯度"（审计 bug 1 的回归测试）。

跑一步反向，检查 set(param_list 名字) - set(grads 名字) 是否为空。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32

N, H, Tk = 1, 32, 77
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3600, name="biascover").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
t_np = np.repeat(np.array([500.0], np.float32), N)
net.forward(x, ctx, t_np)
net.backward(env.up((rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float32)), ctx)
dev.q.finish()

params = [nm for nm, _b, _n in net.param_list()]
missing = sorted(set(params) - set(net.grads))
print("  参数 %d 项 · 梯度 %d 项 · **缺梯度 %d 项**" % (len(params), len(net.grads), len(missing)))
for nm in missing[:12]:
    print("    缺: " + nm)
print("  shortcut bias 是否已覆盖：",
      sum(1 for nm in params if nm.endswith('.bsc') and nm in net.grads),
      "/", sum(1 for nm in params if nm.endswith('.bsc')))
