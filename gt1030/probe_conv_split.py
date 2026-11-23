# -*- coding: utf-8 -*-
"""probe_conv_split.py — im2col 卷积的时间到底花在 GEMM 还是 cols 物化上。

若是物化占大头 ⇒ implicit GEMM（分块、不物化）能直接把它换掉，且对任何形状都通用。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import L as GEMM
import gt1030.igpu_conv as IC

dev = C.DevCtx(arena_mb=3000, name="convs").activate()
K = IC.K(dev)

CASES = [
    ("320->320 @32x32 B2", 2, 320, 32, 32, 320),
    ("128->128 @64x64 B4", 4, 128, 64, 64, 128),
    ("64->3   @64x64 B4",  4, 64, 64, 64, 3),
]


def bench(fn, reps=3):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


print("  %-22s %9s %9s %9s %8s" % ("形状", "im2col", "GEMM", "col2im", "物化占比"))
for label, B, Ci, H, W, Co in CASES:
    OH = H
    OW = W
    M = B * OH * OW
    KK = Ci * 9
    x = dev.buf(B * Ci * H * W * 2)
    cols = dev.buf(M * KK * 2)
    w = dev.buf(Co * KK * 2)
    y = dev.buf(M * Co * 2)
    dy = dev.buf(M * Co * 2)
    dcols = dev.buf(M * KK * 2)
    dx = dev.buf(B * Ci * H * W * 2)

    t_im2col = bench(lambda: K['im2col'](
        dev.q, (M, KK), None, x, cols, np.int32(B), np.int32(Ci),
        np.int32(H), np.int32(W), np.int32(3), np.int32(3),
        np.int32(OH), np.int32(OW), np.int32(1), np.int32(1), np.int32(1), np.int32(1)))
    t_gemm = bench(lambda: GEMM.hgemm_nt(cols, w, y, M, Co, KK))
    t_col2im = bench(lambda: K['col2im'](
        dev.q, (B * Ci * H * W,), None, dcols, dx, np.int32(B), np.int32(Ci),
        np.int32(H), np.int32(W), np.int32(3), np.int32(3),
        np.int32(OH), np.int32(OW), np.int32(1), np.int32(1), np.int32(1), np.int32(1)))

    total = t_im2col + t_gemm
    print("  %-22s %8.2fms %8.2fms %8.2fms %7.0f%%"
          % (label, t_im2col, t_gemm, t_col2im, 100 * t_im2col / total))
    print("       物化缓冲 %.1f MB · cols 流量 %.1f MB/次 · GEMM %.0f GFLOPS"
          % (M * KK * 2 / 1e6, M * KK * 2 / 1e6 * 2,
             2 * M * Co * KK / (t_gemm / 1e3) / 1e9))
    for b in (x, cols, w, y, dy, dcols, dx):
        dev.release(b)
