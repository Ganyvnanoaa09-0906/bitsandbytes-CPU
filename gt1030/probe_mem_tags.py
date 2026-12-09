# -*- coding: utf-8 -*-
"""probe_mem_tags.py — 一个训练步里显存都被谁占了（按 tag 聚合），为"放大 latent"找可省的部分。

用法：python probe_mem_tags.py <N> <H>
"""
from __future__ import annotations

import sys
from collections import defaultdict

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32

N, H = int(sys.argv[1]), int(sys.argv[2])
Tk = 77
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3200, name="tags").activate()
env = F32(dev)
net = SDUNetF32(env, sd, N, H, H)
base = dev._off
rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
dy = env.up((rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float32))
t_np = np.repeat(np.array([500.0], np.float32), N)
dev.begin_session()
net.forward(x, ctx, t_np)
net.backward(dy, ctx)
dev.q.finish()

# 按 tag 聚合活跃缓冲
agg = defaultdict(lambda: [0, 0])
for b, (chunk, off, size, tag) in dev._map.items():
    key = tag or '(无 tag)'
    agg[key][0] += size
    agg[key][1] += 1
print("  N=%d H=%d：整步新增 %.0f MB（峰值 %.0f MB）" % (N, H, (dev._off - base) / 1e6,
                                                     (dev._peak - base) / 1e6))
tot = sum(v[0] for v in agg.values())
for tag, (size, cnt) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:14]:
    print("    %-28s %7.1f MB  %5d 块  %4.1f%%" % (tag, size / 1e6, cnt, 100 * size / max(tot, 1)))
