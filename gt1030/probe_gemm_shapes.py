# -*- coding: utf-8 -*-
"""probe_gemm_shapes.py — 训练步里的真实 GEMM 形状效率，以及批大小（M）对效率的影响。

目的：判断"追 1030"该走"更大批"还是"更好内核"。
模型 d=512, kv=256, mlp 2736/1368，T=1024，B=2 → M=2048。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import L as GEMM

T = 1024
shapes = [
    ("qkv  (512  <- 512)", 512, 512),
    ("k/v  (256  <- 512)", 256, 512),
    ("o    (512  <- 512)", 512, 512),
    ("w12  (2736 <- 512)", 2736, 512),
    ("w3   (512  <- 1368)", 512, 1368),
    ("w12ᵀ (512  <- 2736)", 512, 2736),
    ("w3ᵀ  (1368 <- 512)", 1368, 512),
]
batches = [2, 4, 8, 16]

dev = C.DevCtx(arena_mb=3900, name="shapes").activate()
print("  %-20s %s" % ("形状 (N,K)", "  ".join("M=%-5d" % (T * b) for b in batches)))
for label, N, K in shapes:
    row = []
    for b in batches:
        M = T * b
        need = (M * K + N * K + M * N) * 2
        if need > 3.2 * 2 ** 30:
            row.append("   --  ")
            continue
        A = dev.buf(M * K * 2)
        B = dev.buf(N * K * 2)
        Cb = dev.buf(M * N * 2)
        GEMM.hgemm_nt(A, B, Cb, M, N, K)
        dev.q.finish()
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            GEMM.hgemm_nt(A, B, Cb, M, N, K)
            dev.q.finish()
            best = min(best, time.perf_counter() - t0)
        row.append("%5.0f" % (2 * M * N * K / best / 1e9))
        dev.release(A); dev.release(B); dev.release(Cb)
    print("  %-20s %s" % (label, "  ".join(row)))
