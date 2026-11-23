# -*- coding: utf-8 -*-
"""probe_profile2.py — 在当前最优配置（N=6 H=16）下重跑内核级 profile。

用法：python probe_profile2.py [N] [H]
要点：统计每类内核的调用数与耗时占比（GEMM 单独计），并给出"注意力 / 卷积 / 归一化 / 逐元素"分组。
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
H = int(sys.argv[2]) if len(sys.argv) > 2 else 16
Tk = 77
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=3400, name="prof2").activate()
env = F32(dev)

counts = defaultdict(int)
for nm in list(env.k):
    fn = env.k[nm]

    def wrap(fn=fn, nm=nm):
        def g(*a, **kw):
            counts[nm] += 1
            return fn(*a, **kw)
        return g
    env.k[nm] = wrap()

gemm = {'n': 0, 't': 0.0}
for meth in ('gemm_nn', 'gemm_nt', 'gemm_tn', 'gemm_batched'):
    orig = getattr(env, meth)

    def wg(orig=orig):
        def g(*a, **kw):
            t = time.perf_counter()
            r = orig(*a, **kw)
            gemm['t'] += time.perf_counter() - t
            gemm['n'] += 1
            return r
        return g
    setattr(env, meth, wg())

net = SDUNetF32(env, sd, N, H, H)
rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
dy = env.up((rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float32))
t_np = np.repeat(np.array([500.0], np.float32), N)
net.forward(x, ctx, t_np)
dev.q.finish()
counts.clear()
gemm['n'], gemm['t'] = 0, 0.0
t0 = time.perf_counter()
net.forward(x, ctx, t_np)
net.backward(dy, ctx)
dev.q.finish()
total = time.perf_counter() - t0

AT = ('f32_softmax', 'f32_softmax_bwd_s', 'f32_split_heads', 'f32_merge_heads')
CV = ('f32_im2col', 'f32_col2im')
NM = ('f32_gn_stats', 'f32_gn_apply', 'f32_gn_bwd', 'f32_ln_stats', 'f32_ln_apply', 'f32_ln_bwd',
      'f32_silu', 'f32_silu_bwd', 'f32_geglu', 'f32_geglu_bwd')
grp = defaultdict(int)
for nm, c in counts.items():
    grp['注意力' if nm in AT else '卷积io' if nm in CV else '归一化/激活' if nm in NM else '逐元素/搬运'] += c
print("  N=%d H=%d：一步 %.2f s · 内核 %d 次 · GEMM %d 次 累计 %.2f s（%.0f%%）"
      % (N, H, total, sum(counts.values()), gemm['n'], gemm['t'], 100 * gemm['t'] / total))
print("  分组调用数：" + " · ".join("%s %d" % kv for kv in sorted(grp.items(), key=lambda kv: -kv[1])))
print("  按内核名 top10：")
for nm, c in sorted(counts.items(), key=lambda kv: -kv[1])[:10]:
    print("    %-22s %5d" % (nm, c))
