# -*- coding: utf-8 -*-
"""probe_batched_speed.py — 批量 vs 逐头：在这个尺寸下到底哪个快。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=800, name="bps").activate()
env = F32(dev)
rng = np.random.default_rng(0)
B, T, Tk, dh = 16, 64, 77, 40
q = env.up(rng.standard_normal((B, T, dh)).astype(np.float32).reshape(-1))
k = env.up(rng.standard_normal((B, Tk, dh)).astype(np.float32).reshape(-1))
S = dev.buf(B * T * Tk * 4)
O = dev.buf(B * T * dh * 4)
P = env.up(rng.standard_normal((B, T, Tk)).astype(np.float32).reshape(-1))
v = k
REPS = 10


def timeit(fn):
    fn()
    dev.q.finish()
    t0 = time.perf_counter()
    for _ in range(REPS):
        fn()
    dev.q.finish()
    return (time.perf_counter() - t0) / REPS * 1e3


t_b = timeit(lambda: env.gemm_batched('no', 'yes', q, k, S, T, Tk, dh, B))
print("  nt 批量（B=%d, T=%d, Tk=%d, dh=%d）: %.3f ms" % (B, T, Tk, dh, t_b))

sb = dev.buf(T * Tk * 4)
qb = dev.buf(T * dh * 4)
kb = dev.buf(Tk * dh * 4)


def per_head():
    import pyopencl as cl
    for b in range(B):
        cl.enqueue_copy(dev.q, qb, q, src_offset=b * T * dh * 4, byte_count=T * dh * 4)
        cl.enqueue_copy(dev.q, kb, k, src_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
        env.gemm_nt(qb, kb, sb, T, Tk, dh)
        cl.enqueue_copy(dev.q, S, sb, dst_offset=b * T * Tk * 4, byte_count=T * Tk * 4)


t_h = timeit(per_head)
print("  nt 逐头（含拷贝）:                    %.3f ms" % t_h)

t_b2 = timeit(lambda: env.gemm_batched('no', 'no', P, v, O, T, dh, Tk, B))
print("  nn 批量:                              %.3f ms" % t_b2)
ob = dev.buf(T * dh * 4)
vb = dev.buf(Tk * dh * 4)
pb = dev.buf(T * Tk * 4)


def per_head_nn():
    import pyopencl as cl
    for b in range(B):
        cl.enqueue_copy(dev.q, pb, P, src_offset=b * T * Tk * 4, byte_count=T * Tk * 4)
        cl.enqueue_copy(dev.q, vb, v, src_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
        env.gemm_nn(pb, vb, ob, T, dh, Tk)
        cl.enqueue_copy(dev.q, O, ob, dst_offset=b * T * dh * 4, byte_count=T * dh * 4)


t_h2 = timeit(per_head_nn)
print("  nn 逐头（含拷贝）:                    %.3f ms" % t_h2)
print("  → nt 批量/逐头 = %.2f× · nn 批量/逐头 = %.2f×" % (t_h / t_b, t_h2 / t_b2))

# softmax 一次 vs 16 次
sm = env.k['f32_softmax']
t_sb = timeit(lambda: sm(dev.q, (B * T * 256,), (256,), S, S, np.int32(B * T), np.int32(Tk),
                         np.float32(0.158)))
print("  softmax 全批（%d 行）: %.3f ms" % (B * T, t_sb))
t_sh = timeit(lambda: [sm(dev.q, (T * 256,), (256,), S, S, np.int32(T), np.int32(Tk),
                         np.float32(0.158)) for _ in range(B)])
print("  softmax 逐头（16 次 %d 行）: %.3f ms" % (T, t_sh))
