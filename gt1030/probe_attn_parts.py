# -*- coding: utf-8 -*-
"""probe_attn_parts.py — 把一层注意力的 fwd/bwd 拆成子步骤计时，确认 57 GFLOPS 卡在哪。

形状：B=2, NH=8, T=1024, HD=64（BH=16），与训练步完全一致。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.ar_v2_multi as MM

B, T, HD, NH = 2, 1024, 64, 8
BH = B * NH
scale = 1.0 / np.sqrt(HD)

d = MM.Dev(arena_mb=3000)
d.activate()
K = d.K

Qn = d.buf(BH * T * HD * 2)
Kn = d.buf(BH * T * HD * 2)
Vb = d.buf(BH * T * HD * 2)
S = d.buf(BH * T * T * 2)
P = d.buf(BH * T * T * 2)
O = d.buf(BH * T * HD * 2)
dO = d.buf(BH * T * HD * 2)
dP = d.buf(BH * T * T * 2)
dS = d.buf(BH * T * T * 2)
dQ = d.buf(BH * T * HD * 2)
dK = d.buf(BH * T * HD * 2)
dV = d.buf(BH * T * HD * 2)


def bench(name, fn, flops=0.0, traffic=0.0, reps=3):
    fn()
    d.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        d.q.finish()
        best = min(best, time.perf_counter() - t0)
    extra = ""
    if flops:
        extra += " · %.0f GFLOPS" % (flops / best / 1e9)
    if traffic:
        extra += " · %.0f GB/s" % (traffic / best / 1e9)
    print("  %-22s %7.1f ms%s" % (name, best * 1e3, extra))


causal = 0.5
f_scores = 2 * BH * T * T * HD * causal
f_av = 2 * BH * T * T * HD * causal

print("  ---- 前向 ----")
bench("S = Qn·Knᵀ", lambda: K['sgemm_nt64'](
    d.q, ((T + 127) // 128 * 16, (T + 63) // 64 * 16, BH), (16, 16, 1),
    Qn, Kn, S, np.int32(T), np.float32(1.0)), f_scores)
bench("softmax_causal_v", lambda: K['softmax_causal_v'](
    d.q, (T * 256, BH), (256, 1), S, P, np.int32(T), np.float32(scale)),
    traffic=BH * T * T * 2 * 2)
bench("O = P·V", lambda: K['sgemm_nn_bt'](
    d.q, ((T + 127) // 128 * 16, 16, BH), (16, 16, 1),
    P, Vb, O, np.int32(T), np.float32(1.0)), f_av)

print("  ---- 反向 ----")
bench("dP = dO·Vᵀ", lambda: K['sgemm_nt64'](
    d.q, ((T + 127) // 128 * 16, (T + 63) // 64 * 16, BH), (16, 16, 1),
    dO, Vb, dP, np.int32(T), np.float32(1.0)), f_scores)
bench("softmax_bwd_causal_v", lambda: K['softmax_bwd_causal_v'](
    d.q, (T * 256, BH), (256, 1), P, dP, dS, np.int32(T), np.float32(scale)),
    traffic=BH * T * T * 2 * 3)
bench("dV = Pᵀ·dO (batched)", lambda: MM.A.hgemm_batched(
    P, dO, dV, T, HD, T, MM.A.YES, MM.A.NO, T, HD, HD, T * T, T * HD, T * HD), f_av)
bench("dQ = dS·Kn", lambda: K['sgemm_nn_bt'](
    d.q, ((T + 127) // 128 * 16, 16, BH), (16, 16, 1),
    dS, Kn, dQ, np.int32(T), np.float32(1.0)), f_av)
bench("dK = dSᵀ·Qn (batched)", lambda: MM.A.hgemm_batched(
    dS, Qn, dK, T, HD, T, MM.A.YES, MM.A.NO, T, HD, HD, T * T, T * HD, T * HD), f_av)
