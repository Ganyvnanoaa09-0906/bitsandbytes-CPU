# -*- coding: utf-8 -*-
"""probe_fp32_gemm.py — 测 CLBlast 的 fp32 GEMM 是否可用、多快。

动机：真实 SD UNet 的 dX 误差 0.64，来源是 fp16 前向误差（5.6e-02）经 20 级放大。
要压到目标线 1e-1 以下，最直接的路子是把整网换成 fp32（323M 参数 fp32 ≈ 1.3 GB，放得下）。
先确认 fp32 GEMM 能不能用、速度如何，再决定是否值得整体迁移。
"""
from __future__ import annotations

import ctypes
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import A, L as GEMM

dev = C.DevCtx(arena_mb=1500, name="fp32gemm").activate()
# CLBlastSgemm 没有预置 argtypes；按 Hgemm 的参数表逐位复制，只把 alpha/beta 改成 c_float
_ha = list(A.bl.CLBlastHgemm.argtypes)
_ha[6] = ctypes.c_float          # alpha
_ha[13] = ctypes.c_float         # beta（位序：13 而不是 12）
A.bl.CLBlastSgemm.argtypes = _ha
print("  CLBlastSgemm 存在:", hasattr(A.bl, 'CLBlastSgemm'))
print("  CLBlastHgemm 存在:", hasattr(A.bl, 'CLBlastHgemm'))


def run_fp32(m, n, k, reps=5):
    a = dev.buf(m * k * 4)
    b = dev.buf(k * n * 4)
    c = dev.buf(m * n * 4)
    cv = lambda buf: ctypes.c_void_p(int(buf.int_ptr))       # noqa: E731
    # 19 个参数：3 个布局 + m,n,k + alpha + a,a_off,a_ld + b,b_off,b_ld + beta + c,c_off,c_ld
    #            + queue + event
    args = (A.ROW, A.NO, A.NO, m, n, k, 1.0,
            cv(a), 0, k,
            cv(b), 0, n,
            0.0,
            cv(c), 0, n,
            A.QP, None)
    rc = A.bl.CLBlastSgemm(*args)
    dev.q.finish()
    t0 = time.perf_counter()
    for _ in range(reps):
        A.bl.CLBlastSgemm(*args)
    dev.q.finish()
    dt = (time.perf_counter() - t0) / reps
    gflops = 2.0 * m * n * k / dt / 1e9
    print("  fp32 %5d×%5d×%5d : %7.2f ms  %6.1f GFLOPS  (rc=%d)" % (m, n, k, dt * 1e3, gflops, rc))
    return gflops


def run_fp16(m, n, k, reps=5):
    a = dev.buf(m * k * 2)
    b = dev.buf(k * n * 2)
    c = dev.buf(m * n * 2)
    cv = lambda buf: ctypes.c_void_p(int(buf.int_ptr))       # noqa: E731
    args = (A.ROW, A.NO, A.NO, m, n, k, A.ONE,
            cv(a), 0, k,
            cv(b), 0, n,
            A.ZERO,
            cv(c), 0, n,
            A.QP, None)
    rc = A.bl.CLBlastHgemm(*args)
    dev.q.finish()
    t0 = time.perf_counter()
    for _ in range(reps):
        A.bl.CLBlastHgemm(*args)
    dev.q.finish()
    dt = (time.perf_counter() - t0) / reps
    gflops = 2.0 * m * n * k / dt / 1e9
    print("  fp16 %5d×%5d×%5d : %7.2f ms  %6.1f GFLOPS  (rc=%d)" % (m, n, k, dt * 1e3, gflops, rc))
    return gflops


try:
    for (m, n, k) in ((128, 320, 2880), (128, 1280, 11520), (256, 320, 320)):
        g32 = run_fp32(m, n, k)
        g16 = run_fp16(m, n, k)
        print("    → fp32/fp16 = %.2f" % (g32 / g16 if g16 else float('nan')))
except Exception as exc:                                     # noqa: BLE001
    print("  fp32 GEMM 不可用：", repr(exc))
