# -*- coding: utf-8 -*-
"""probe_conv_gemm_forms.py — 卷积的 GEMM 用哪种形式最快？（当前用 tn）

同等算力下比 tn / nn / nt 三种排布，形状取真实卷积（N=6, H=16）：
  level0: M=1536, KK=2880, Cout=320
  level1: M=384,  KK=5760, Cout=640
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=2400, name="forms").activate()
env = F32(dev)
rng = np.random.default_rng(0)


def t_of(fn, reps=5):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best


print("  M     KK    Cout    tn       nn       nt     （GFLOPS）")
for (M, KK, Cout) in ((1536, 2880, 320), (384, 5760, 640), (96, 11520, 1280),
                      (1536, 2880, 640), (1536, 11520, 1280)):
    cols = dev.buf(KK * M * 4)        # A(k,m)
    wT = dev.buf(KK * Cout * 4)       # B(k,n)
    wT_T = dev.buf(Cout * KK * 4)     # (n,k) 供 nt
    y = dev.buf(M * Cout * 4)
    y2 = dev.buf(Cout * M * 4)
    f = 2.0 * M * KK * Cout
    t_tn = t_of(lambda: env.gemm_tn(cols, wT, y, M, Cout, KK))
    t_nn = t_of(lambda: env.gemm_nn(cols, wT, y, M, Cout, KK))     # 同样缓冲，语义不同，只比速度
    t_nt = t_of(lambda: env.gemm_nt(cols, wT, y, M, Cout, KK))
    print("  %5d %5d %5d  %6.0f   %6.0f   %6.0f"
          % (M, KK, Cout, f / t_tn / 1e9, f / t_nn / 1e9, f / t_nt / 1e9))
    for b in (cols, wT, wT_T, y, y2):
        dev.release(b)
