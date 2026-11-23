# -*- coding: utf-8 -*-
"""probe_fp16_vs_fp32_shapes.py — 在**我们真实用到的 GEMM 形状**上比 fp16 与 fp32 峰值。

用途：判断"把批量化/融合移植到 fp16 计算路径"到底能换回多少 —— 若在这些 m 上 fp16 只有 1.2×，
那移植不值得；若有 2×，才值得动大工程。
真实形状（N=6, latent 16×16，tiny 网络 3 级）：
  level0: m = 6*256 = 1536, k = 320*9 = 2880, n = 320
  level1: m = 6*64  = 384,  k = 640*9 = 5760, n = 640
  level2: m = 6*16  = 96,   k = 1280*9=11520, n = 1280
"""
from __future__ import annotations

import ctypes
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import A

dev = C.DevCtx(arena_mb=1200, name="cmp").activate()
ha = list(A.bl.CLBlastHgemm.argtypes)
hb = list(ha)
hb[6] = ctypes.c_float
hb[13] = ctypes.c_float
A.bl.CLBlastSgemm.argtypes = hb


def bench(nbytes_elem, bytes_per, fn, reps=5):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best


def cv(b):
    return ctypes.c_void_p(int(b.int_ptr))


print("  形状(m,n,k)               fp16 GFLOPS   fp32 GFLOPS   fp16/fp32")
for (m, n, k) in ((1536, 320, 2880), (384, 640, 5760), (96, 1280, 11520),
                  (1536, 1280, 1280), (3072, 320, 2880)):
    a16 = dev.buf(m * k * 2); b16 = dev.buf(k * n * 2); c16 = dev.buf(m * n * 2)
    a32 = dev.buf(m * k * 4); b32 = dev.buf(k * n * 4); c32 = dev.buf(m * n * 4)
    args16 = (A.ROW, A.NO, A.NO, m, n, k, A.ONE, cv(a16), 0, k, cv(b16), 0, n, A.ZERO,
              cv(c16), 0, n, A.QP, None)
    args32 = (A.ROW, A.NO, A.NO, m, n, k, 1.0, cv(a32), 0, k, cv(b32), 0, n, 0.0,
              cv(c32), 0, n, A.QP, None)
    t16 = bench(0, 2, lambda: A.bl.CLBlastHgemm(*args16))
    t32 = bench(0, 4, lambda: A.bl.CLBlastSgemm(*args32))
    f = 2.0 * m * n * k
    g16, g32 = f / t16 / 1e9, f / t32 / 1e9
    print("  %5d×%5d×%5d   %8.1f     %8.1f      %.2f×" % (m, n, k, g16, g32, g16 / g32))
    for b in (a16, b16, c16, a32, b32, c32):
        dev.release(b)
