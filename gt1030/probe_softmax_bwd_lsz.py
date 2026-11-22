# -*- coding: utf-8 -*-
"""probe_softmax_bwd_lsz.py — softmax_bwd_causal_v 的 local size 扫描。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.ar_v2_multi as MM

BH, T, HD = 16, 1024, 64
scale = 1.0 / np.sqrt(HD)
rng = np.random.default_rng(0)
lo = np.tril(np.ones((T, T), bool))
P = np.where(lo, rng.random((BH, T, T)), 0.0).astype(np.float32)
dP = np.where(lo, rng.standard_normal((BH, T, T)) * 0.1, 0.0).astype(np.float32)

d = MM.Dev(arena_mb=2500)
d.activate()
Pb = d.up(P.astype(np.float16))
Db = d.up(dP.astype(np.float16))
out = d.buf(BH * T * T * 2)

for lsz in (256, 128, 64):
    out2 = out if lsz == 256 else d.buf(BH * T * T * 2)
    d.K['softmax_bwd_causal_v'](d.q, (T * lsz, BH), (lsz, 1), Pb, Db, out2,
                                np.int32(T), np.float32(scale))
    d.q.finish()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        d.K['softmax_bwd_causal_v'](d.q, (T * lsz, BH), (lsz, 1), Pb, Db, out2,
                                    np.int32(T), np.float32(scale))
        d.q.finish()
        best = min(best, time.perf_counter() - t0)
    print("  bwd lsz=%-4d %6.2f ms" % (lsz, best * 1e3))
