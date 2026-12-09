# -*- coding: utf-8 -*-
"""probe_cast_cost.py — "fp16 存储 + fp32 计算"的代价：每步把 1285 MB 权重解成 fp32 要多久？

方案：主权重与 Adam 状态存 fp16（省一半固定开销），每步先 cast 成 fp32 供 GEMM 用。
这一步的关键未知就是 cast 开销，本探针直接量它。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C

SRC = r"""
__kernel void h2f(__global const half* src, __global float* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (float)src[i];
}
__kernel void f2h(__global const float* src, __global half* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (half)src[i];
}
"""

dev = C.DevCtx(arena_mb=3200, name="cast").activate()
import pyopencl as cl
prog = cl.Program(dev.ctx, SRC).build()
h2f, f2h = prog.h2f, prog.f2h

for mb in (321, 643, 1285):
    n = int(mb * 1024 * 1024 / 4)          # fp32 元素数
    src = dev.buf(n * 2)                    # fp16 源
    dst = dev.buf(n * 4)                    # fp32 目标
    grid = ((n + 255) // 256 * 256,)
    h2f(dev.q, grid, None, src, dst, np.int32(n))
    dev.q.finish()
    t0 = time.perf_counter()
    h2f(dev.q, grid, None, src, dst, np.int32(n))
    dev.q.finish()
    t_h2f = time.perf_counter() - t0
    f2h(dev.q, grid, None, dst, src, np.int32(n))
    dev.q.finish()
    t0 = time.perf_counter()
    f2h(dev.q, grid, None, dst, src, np.int32(n))
    dev.q.finish()
    t_f2h = time.perf_counter() - t0
    bw = (n * 6) / t_h2f / 1e9             # 读 2B + 写 4B
    print("  %4d MB  fp16→fp32 %.3f s（%.1f GB/s）· fp32→fp16 %.3f s · 往返合计 %.3f s"
          % (mb, t_h2f, bw, t_f2h, t_h2f + t_f2h))
    dev.release(src)
    dev.release(dst)
print("  参照：一步训练 fwd+bwd ≈ 2.29 s（N=8）· Adam 0.44 s")
