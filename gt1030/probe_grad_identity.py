# -*- coding: utf-8 -*-
"""probe_grad_identity.py — 证明每条反向都重新分配了梯度缓冲（审计 bug 3 的回归测试）。

判据：同一 block 的同一个梯度键，在相邻两步里的**对象身份必须不同**；
若相同，就说明 setdefault 把上一轮已被 end_session 回收的句柄又返回了。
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
dev = C.DevCtx(arena_mb=3600, name="gid").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
t_np = np.repeat(np.array([500.0], np.float32), N)

rb = net.up_blocks[0]['resnets'][0]
ids = []
for it in range(2):
    dev.begin_session()
    net.forward(x, ctx, t_np)
    net.backward(env.up((rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float32)), ctx)
    dev.q.finish()
    ids.append((id(rb.dw1T), id(rb.dbt)))
    dev.end_session()
    dev.q.finish()
print("  step0 句柄 %s" % (ids[0],))
print("  step1 句柄 %s" % (ids[1],))
print("  => %s" % ("PASS：每步都重新分配" if ids[0] != ids[1] else "FAIL：句柄没变，仍是悬垂的"))
