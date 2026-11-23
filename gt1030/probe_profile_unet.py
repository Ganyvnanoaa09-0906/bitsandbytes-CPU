# -*- coding: utf-8 -*-
"""probe_profile_unet.py — 真实 SD UNet（fp32）一步 fwd+bwd 到底花在哪：内核数 + 分阶段耗时。

用途：合并算子之前先有数。分两类信息：
  1) 每次 env.k[...] 调用计数（看"内核太碎"到什么程度）；
  2) 阶段耗时（conv / im2col / GEMM / 逐元素 / 归一化 / 注意力），用 finish() 切段。
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32

CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
N, H, W, Tk = 2, 8, 8, 77
dev = C.DevCtx(arena_mb=3600, name="prof").activate()
env = F32(dev)

counts = {}
for nm in list(env.k):
    fn = env.k[nm]

    def wrap(fn=fn, nm=nm):
        def g(*a, **kw):
            counts[nm] = counts.get(nm, 0) + 1
            return fn(*a, **kw)
        return g
    env.k[nm] = wrap()

gemm_n, gemm_t = [0], [0.0]
for meth in ('gemm_nn', 'gemm_nt', 'gemm_tn'):
    orig = getattr(env, meth)

    def wrap_g(orig=orig):
        def g(*a, **kw):
            t = time.perf_counter()
            r = orig(*a, **kw)
            gemm_t[0] += time.perf_counter() - t
            gemm_n[0] += 1
            return r
        return g
    setattr(env, meth, wrap_g())

net = SDUNetF32(env, sd, N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
t_np = np.array([10.0, 700.0], np.float32)
dy_np = (rng.standard_normal((N, 4, H, W)) * 0.1).astype(np.float32)
x_dev, ctx_dev = env.up(x_np), env.up(ctx_np.reshape(N * Tk, 768).copy())
counts.clear()
gemm_n[0] = 0
gemm_t[0] = 0.0

t0 = time.perf_counter()
y = net.forward(x_dev, ctx_dev, t_np)
dev.q.finish()
t_fwd = time.perf_counter() - t0
fwd_counts = dict(counts)
t1 = time.perf_counter()
net.backward(env.up(dy_np), ctx_dev)
dev.q.finish()
t_bwd = time.perf_counter() - t1

total_k = sum(counts.values())
print("  一 步 fwd+bwd：前向 %.2f s · 反向 %.2f s（合计 %.2f s）"
      % (t_fwd, t_bwd, t_fwd + t_bwd))
print("  内核调用总数 %d（前向 %d）· GEMM 调用 %d，GEMM 累计 %.3f s"
      % (total_k, sum(fwd_counts.values()), gemm_n[0], gemm_t[0]))
print("  —— 按内核名排序（调用数）——")
for nm, c in sorted(counts.items(), key=lambda kv: -kv[1])[:18]:
    print("    %-22s %5d" % (nm, c))
print("  —— 逐元素/归一化类合计 %d 次，GEMM 类 %d 次 ——"
      % (sum(c for nm, c in counts.items() if not nm.startswith('f32_im2col')
             and not nm.startswith('f32_col2im') and not nm.startswith('f32_nhwc')
             and not nm.startswith('f32_nchw')), gemm_n[0]))
