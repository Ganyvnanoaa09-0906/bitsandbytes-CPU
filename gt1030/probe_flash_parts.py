# -*- coding: utf-8 -*-
"""probe_flash_parts.py — flash 上线后，一层注意力里 fwd/bwd 各 kernel 的耗时与效率。

用来回答"attn_bwd 还是最大头，里面还剩什么"。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.ar_v2_multi as MM
import gt1030.attn_flash as FA

B, T, HD, NH = 2, 1024, 64, 8
BH = B * NH
scale = 1.0 / np.sqrt(HD)

d = MM.Dev(arena_mb=2500)
d.activate()
fa = FA.FlashAttn(d)

Qn = d.buf(BH * T * HD * 2)
Kn = d.buf(BH * T * HD * 2)
Vb = d.buf(BH * T * HD * 2)
O = d.buf(BH * T * HD * 2)
P = d.buf(BH * T * T * 2)
dO = d.buf(BH * T * HD * 2)
dS = d.buf(BH * T * T * 2)
dQ = d.buf(BH * T * HD * 2)
dK = d.buf(BH * T * HD * 2)
dV = d.buf(BH * T * HD * 2)
rinv = d.buf(BH * T * 4)
mk = d.buf(BH * T * (T // 64) * 4)


def bench(name, fn, flops=0.0, reps=3):
    fn()
    d.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        d.q.finish()
        best = min(best, time.perf_counter() - t0)
    extra = (" · %5.0f GFLOPS" % (flops / best / 1e9)) if flops else ""
    print("  %-26s %6.2f ms%s" % (name, best * 1e3, extra))
    return best


causal = 0.5
f_scores = 2 * BH * T * T * HD * causal

print("  ---- 分块前向 ----")
fwd = bench("flash_fwd (S+softmax+PV)", lambda: fa.fwd(
    d.q, Qn, Kn, Vb, O, P, rinv, mk, T, BH, np.float32(scale)), f_scores * 2)
print("  ---- 分块反向 ----")
b1 = bench("dpds_dq (dP+softmax+dQ)", lambda: fa.dpds_dq(
    d.q, dO, Vb, Kn, P, O, rinv, mk, dS, dQ, T, BH, np.float32(scale)), f_scores * 2)
b2 = bench("dkdv  (dV = PᵀdO)", lambda: fa.dkdv(
    d.q, P, dO, rinv, mk, dV, T, BH, 1, np.float32(1.0)), f_scores)
b3 = bench("dkdv  (dK = dSᵀQ)", lambda: fa.dkdv(
    d.q, dS, Qn, None, None, dK, T, BH, 0, np.float32(1.0 / 1024.0)), f_scores)

old_fwd = 4.9 + 3.58 + 4.5          # 旧：S + softmax(64) + PV
old_bwd = 4.9 + 3.74 + 7.7 + 4.5 + 7.8
print("  ---- 对照（旧 8-kernel 路径，逐 kernel 实测之和）----")
print("  旧前向 %.2f ms · 新前向 %.2f ms（%.2fx）" % (old_fwd, fwd * 1e3, old_fwd / (fwd * 1e3)))
print("  旧反向 %.2f ms · 新反向 %.2f ms（%.2fx）"
      % (old_bwd, (b1 + b2 + b3) * 1e3, old_bwd / ((b1 + b2 + b3) * 1e3)))
