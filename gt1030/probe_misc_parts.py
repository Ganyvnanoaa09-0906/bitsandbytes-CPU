# -*- coding: utf-8 -*-
"""probe_misc_parts.py — attn_bwd 里那些"碎片" kernel 逐个计时。

背景：分块注意力上线后，attn_bwd 段 0.437 s 里只有 ~0.194 s 是注意力本身，
剩下 ~0.18 s（10 层合计）分散在 qk-norm 反向 / merge_dqkv / rms_bwd / add_vec 等小 kernel 上。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.ar_v2_multi as MM

M, MD = MM.M, MM.MD                    # 2048, 512
T, HD, NH, NKV, B = MM.T, MM.HD, MM.NH, MM.NKV, MM.B
BH = B * NH
d = MM.Dev(arena_mb=2500)
d.activate()
K = d.K

xin = d.buf(M * MD * 2)
dh1 = d.buf(M * MD * 2)
dattn = d.buf(M * MD * 2)
din = d.buf(M * MD * 2)
dx = d.buf(M * MD * 2)
dx1mlp = d.buf(M * MD * 2)
ss = d.buf(M * 4)
sc = d.buf(M * 4)
ln1 = d.buf(MD * 2)
attn = d.buf(M * MD * 2)
Qraw = d.buf(BH * T * HD * 2)
Kraw = d.buf(BH * T * HD * 2)
qw = d.buf(HD * 2)
dQ = d.buf(BH * T * HD * 2)
dK = d.buf(BH * T * HD * 2)
dV = d.buf(BH * T * HD * 2)
dQraw = d.buf(BH * T * HD * 2)
dKraw = d.buf(BH * T * HD * 2)
dO_tok = d.buf(BH * T * HD * 2)
dO = d.buf(BH * T * HD * 2)
dqkv = d.buf(M * MM.WROW * 2)
ls1 = d.buf(4)
dw = d.buf(MD * 4)

rows = []


def bench(name, fn, reps=3):
    fn()
    d.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        d.q.finish()
        best = min(best, time.perf_counter() - t0)
    rows.append((name, best * 1e3))
    return best


bench("split_dout_v", lambda: K['split_dout_v'](
    d.q, (BH * T * HD // 8,), (128,), dO_tok, dO, np.int32(T), np.int32(HD),
    np.int32(NH), np.int32(B)))
bench("qk_norm_dx_v ×2", lambda: [K['qk_norm_dx_v'](
    d.q, (BH * T * 8,), (8,), Qraw, qw, dQ, dQraw, np.int32(BH * T), np.int32(HD)),
    K['qk_norm_dx_v'](d.q, (BH * T * 8,), (8,), Kraw, qw, dK, dKraw,
                      np.int32(BH * T), np.int32(HD))])
bench("merge_dqkv_v", lambda: K['merge_dqkv_v'](
    d.q, (BH * T * HD // 8,), (128,), dQraw, dKraw, dV, dqkv,
    np.int32(T), np.int32(HD), np.int32(NH), np.int32(NKV), np.int32(B)))
bench("merge_dkv_v", lambda: K['merge_dkv_v'](
    d.q, (B * 2 * NKV * T * HD // 8,), (128,), dKraw, dV, dqkv,
    np.int32(T), np.int32(HD), np.int32(NH), np.int32(NKV), np.int32(B)))
bench("scale_v ×2", lambda: [K['scale_v'](d.q, (M * MD // 8,), (128,), din, ls1, dattn,
                                         np.int32(M), np.int32(MD)),
                             K['scale_v'](d.q, (M * MD // 8,), (128,), din, ls1, dx1mlp,
                                          np.int32(M), np.int32(MD))])
bench("add_vec ×2", lambda: [K['add_vec'](d.q, (M * MD,), (256,), din, dx1mlp, dx,
                                          np.int32(M * MD)),
                             K['add_vec'](d.q, (M * MD,), (256,), dx, dattn, dx,
                                          np.int32(M * MD))])
bench("rms_bwd_stats", lambda: K['rms_bwd_stats'](
    d.q, (M,), (64,), xin, dh1, ln1, ss, sc, np.int32(M), np.int32(MD)))
bench("rms_bwd_apply", lambda: K['rms_bwd_apply'](
    d.q, (M * MD,), (256,), xin, dh1, ln1, ss, sc, dx, np.int32(M), np.int32(MD)))
bench("rms_dw_part", lambda: K['rms_dw_part'](
    d.q, (MD, 32), None, xin, dh1, ss, dw, np.int32(M), np.int32(MD)))
bench("col_sum_prod", lambda: K['col_sum_prod'](
    d.q, (MD,), None, attn, din, dw, np.int32(M), np.int32(MD)))

rows.sort(key=lambda r: -r[1])
print("  %-22s %8s  （×10 层）" % ("kernel", "ms"))
tot = 0.0
for name, ms in rows:
    tot += ms
    print("  %-22s %8.3f  %8.1f ms" % (name, ms, ms * 10))
print("  %-22s %8.3f  %8.1f ms" % ("合计", tot, tot * 10))
print("  —— 对照：attn_bwd 段实测 437 ms，其中注意力本身 194 ms")
