# -*- coding: utf-8 -*-
"""probe_softmax_lsz.py — softmax_causal_v 的 local size 扫描（256 是现状）+ 正确性。

一个 workgroup 一行，256 线程时每线程 <1 次迭代就闲置，且 8 次 barrier；
缩小 lsz 会提高占用率、减少 barrier。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.ar_v2_multi as MM

BH, T = 16, 1024
scale = 1.0 / np.sqrt(64)
rng = np.random.default_rng(0)
S = (rng.standard_normal((BH, T, T)) * 0.5).astype(np.float32)
S = np.where(np.tril(np.ones((T, T), bool)), S, 0.0).astype(np.float32)

# 参考：因果 softmax（只算下三角）
ref = np.zeros_like(S)
for b in range(BH):
    for r in range(T):
        n = r + 1
        v = S[b, r, :n] * scale
        v = v - v.max()
        e = np.exp(v)
        ref[b, r, :n] = e / e.sum()

d = MM.Dev(arena_mb=2500)
d.activate()
Sb = d.up(S.astype(np.float16))
Pb = d.buf(BH * T * T * 2)
K = d.K
for lsz in (256, 128, 64):
    Pb2 = d.buf(BH * T * T * 2) if lsz != 256 else Pb
    K['softmax_causal_v'](d.q, (T * lsz, BH), (lsz, 1), Sb, Pb2, np.int32(T), np.float32(scale))
    d.q.finish()
    got = d.down(Pb2, (BH, T, T)).astype(np.float32)
    mask = np.tril(np.ones((T, T), bool))[None, :, :]
    m3 = np.broadcast_to(mask, got.shape)
    rel = np.linalg.norm(np.where(m3, got - ref, 0.0)) / (np.linalg.norm(np.where(m3, ref, 0.0)) + 1e-12)
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        K['softmax_causal_v'](d.q, (T * lsz, BH), (lsz, 1), Sb, Pb2, np.int32(T), np.float32(scale))
        d.q.finish()
        best = min(best, time.perf_counter() - t0)
    print("  lsz=%-4d %6.2f ms · rel(下三角) %.2e" % (lsz, best * 1e3, rel))
