# -*- coding: utf-8 -*-
"""probe_profile3.py — **逐调用同步**的真实耗时归因（finish 保底，GEMM 也能测）。

之前的 profile 只量到入队时间（异步），GEMM 只报出 0.08 s ⇒ 结论不可信。
这里每次调用后 finish 一次，代价是多了同步开销（会被均摊进每个内核），但归因是真实的。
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
dev = C.DevCtx(arena_mb=3400, name="prof3").activate()
env = F32(dev)
acc = defaultdict(float)
cnt = defaultdict(int)

for nm in list(env.k):
    fn = env.k[nm]

    def wrap(fn=fn, nm=nm):
        def g(*a, **kw):
            r = fn(*a, **kw)
            dev.q.finish()
            acc[nm] += 0.0
            cnt[nm] += 1
            return r
        return g
    env.k[nm] = wrap()

# 真实计时：包一层"调用 + finish"，用 perf_counter 前后差
timed = defaultdict(float)
for nm in list(env.k):
    inner = env.k[nm]

    def w2(inner=inner, nm=nm):
        def g(*a, **kw):
            t0 = time.perf_counter()
            r = inner(*a, **kw)
            dev.q.finish()
            timed[nm] += time.perf_counter() - t0
            return r
        return g
    env.k[nm] = w2()

gt = {'nn': 0.0, 'nt': 0.0, 'tn': 0.0, 'nb': 0.0, 'n': 0}
for meth in ('gemm_nn', 'gemm_nt', 'gemm_tn', 'gemm_batched'):
    orig = getattr(env, meth)

    def wg(orig=orig, meth=meth):
        def g(*a, **kw):
            t0 = time.perf_counter()
            r = orig(*a, **kw)
            dev.q.finish()
            gt[meth[5:] if meth != 'gemm_batched' else 'nb'] += time.perf_counter() - t0
            gt['n'] += 1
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
timed.clear(); gt.update({'nn': 0.0, 'nt': 0.0, 'tn': 0.0, 'nb': 0.0, 'n': 0})
t0 = time.perf_counter()
net.forward(x, ctx, t_np)
net.backward(dy, ctx)
dev.q.finish()
total = time.perf_counter() - t0

gsum = gt['nn'] + gt['nt'] + gt['tn'] + gt['nb']
print("  N=%d H=%d 一步（逐调用同步）%.2f s · GEMM %d 次 **%.2f s（%.0f%%）**"
      % (N, H, total, gt['n'], gsum, 100 * gsum / total))
print("    GEMM 细分：nn %.2f · nt %.2f · tn %.2f · batched %.2f s"
      % (gt['nn'], gt['nt'], gt['tn'], gt['nb']))
kern = sum(timed.values())
print("  自有内核 %d 次 合计 %.2f s（%.0f%%）" % (sum(cnt.values()), kern, 100 * kern / total))
print("  按 kernel 名的耗时 top12：")
for nm, t in sorted(timed.items(), key=lambda kv: -kv[1])[:12]:
    print("    %-22s %5d 次  %6.3f s  %4.1f%%" % (nm, cnt[nm], t, 100 * t / total))
