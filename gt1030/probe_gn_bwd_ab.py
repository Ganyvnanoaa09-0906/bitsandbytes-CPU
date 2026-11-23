# -*- coding: utf-8 -*-
"""probe_gn_bwd_ab.py — gn_bwd（两遍）vs gn_bwd_loc（单遍 + 本地存储）的单内核 A/B。

整步噪声 ±10%，1.5% 的改动在里面看不出来；所以直接在目标形状上量这两个内核。
形状取 N=6, H=16 的真实分组尺寸：cols = (C/G)*HW
  C=320,G=32,HW=256 → 2560 ；C=640,G=32,HW=64 → 1280 ；C=1280,G=32,HW=16 → 640
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

N, G = 6, 32
dev = C.DevCtx(arena_mb=1200, name="gnab").activate()
env = F32(dev)
k = env.k
print("  C     cols   两遍(ms)   单遍(ms)   提速")
for (C_, HW) in ((320, 256), (640, 64), (1280, 16), (320, 64)):
    cols = (C_ // G) * HW
    rows = N * G
    dy = dev.buf(N * C_ * HW * 4)
    x = dev.buf(N * C_ * HW * 4)
    mean = dev.buf(rows * 4)
    rstd = dev.buf(rows * 4)
    gam = dev.buf(C_ * 4)
    dx = dev.buf(N * C_ * HW * 4)

    def two():
        k['f32_gn_bwd'](dev.q, (rows * 256,), (256,), dy, x, mean, rstd, gam, dx,
                        np.int32(N), np.int32(C_), np.int32(HW), np.int32(G), np.int32(cols))

    def one():
        k['f32_gn_bwd_loc'](dev.q, (rows * 256,), (256,), dy, x, mean, rstd, gam, dx,
                            np.int32(N), np.int32(C_), np.int32(HW), np.int32(G), np.int32(cols))

    def t_of(fn, reps=5):
        fn()
        dev.q.finish()
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            dev.q.finish()
            best = min(best, time.perf_counter() - t0)
        return best * 1e3

    if cols > 3072:
        print("  %4d  %5d    %.2f      —（超本地存储）" % (C_, cols, t_of(two)))
    else:
        a, b = t_of(two), t_of(one)
        print("  %4d  %5d    %.2f       %.2f      %.2f×" % (C_, cols, a, b, a / b))
    for buf in (dy, x, mean, rstd, gam, dx):
        dev.release(buf)
