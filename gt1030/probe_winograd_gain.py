# -*- coding: utf-8 -*-
"""probe_winograd_gain.py — Winograd F(2x2,3x3) 值不值得做：用实测 GEMM 效率算清收益。

思路：Winograd 把 3x3 卷积变成 16 个「(tiles, Cout, Cin)」的小 GEMM（乘加量降 2.25×），
代价是要做输入/输出/核变换（访存）。所以收益 = 16 个真实形状 GEMM 的实测时间 + 变换开销，
与 im2col 实测时间对比 —— 不是拿理论 FLOPs 比。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import L as GEMM

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=2500, name="wino").activate()

CASES = [
    ("320->320 @32x32 B2", 2, 320, 32, 32, 320),
    ("320->320 @32x32 B8", 8, 320, 32, 32, 320),
    ("128->128 @64x64 B4", 4, 128, 64, 64, 128),
    ("64->64  @64x64 B4",  4, 64, 64, 64, 64),
    ("64->3   @64x64 B4",  4, 64, 64, 64, 3),
]

print("  %-22s %8s %8s %9s %9s %9s" % ("形状", "im2col", "16×GEMM", "变换估计", "Winograd", "预计收益"))
for label, B, Ci, H, W, Co in CASES:
    tiles = B * (H // 2) * (W // 2)          # 每个 2x2 输出块一个 tile
    # 16 个 GEMM：(M=tiles, N=Co, K=Ci) —— 每个位置一次
    A = dev.buf(max(1, tiles * Ci) * 2)
    Bm = dev.buf(max(1, Co * Ci) * 2)
    Cm = dev.buf(max(1, tiles * Co) * 2)

    def one_gemm():
        GEMM.hgemm_nt(A, Bm, Cm, tiles, Co, Ci)

    one_gemm()
    dev.q.finish()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        one_gemm()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    gemm16 = best * 16 * 1e3

    # 变换开销估算：输入 4x4 tile 变换 ~ 32 次加减/元素，输出变换 ~ 24 次，
    # 按读写 16 个 float 元素 / tile / 通道计访存；用本机实测 ~20 GB/s 估时。
    in_bytes = tiles * Ci * 16 * 2 * 2          # V 写 + 读
    out_bytes = tiles * Co * 16 * 2 * 2         # M 写 + 读
    xform_ms = (in_bytes + out_bytes) / 20e9 * 1e3

    # im2col 实测（之前 bench_conv_train 里 fwd+bwd 的值，fwd 约 1/3）
    conv_flops = 2 * B * H * W * Co * Ci * 9
    im2col_fwd_ms = {"320->320 @32x32 B2": 13.37, "320->320 @32x32 B8": None,
                     "128->128 @64x64 B4": None, "64->64  @64x64 B4": None,
                     "64->3   @64x64 B4": None}[label]

    wino_ms = gemm16 + xform_ms
    if im2col_fwd_ms:
        gain = im2col_fwd_ms / wino_ms
        print("  %-22s %7.1fms %7.1fms %8.1fms %8.1fms %8.2fx"
              % (label, im2col_fwd_ms, gemm16, xform_ms, wino_ms, gain))
    else:
        print("  %-22s %8s %7.1fms %8.1fms %8.1fms %8s"
              % (label, "-", gemm16, xform_ms, wino_ms, "-"))
    print("       tile=%d · 单 GEMM %.2f ms（%.0f GFLOPS）· im2col 前向理论 %.0f GFLOPS"
          % (tiles, best * 1e3, 2 * tiles * Co * Ci / best / 1e9, conv_flops / 13.37e-3 / 1e9))
    dev.release(A); dev.release(Bm); dev.release(Cm)

print("\n  注：Winograd F(2x2,3x3) 的乘加量 = 直卷积的 1/2.25，但多了 16 个 GEMM 的 launch 与两次变换。")
print("  判断口径：只有当 (16×GEMM + 变换) 明显小于 im2col 实测时，才值得写这套 kernel。")
