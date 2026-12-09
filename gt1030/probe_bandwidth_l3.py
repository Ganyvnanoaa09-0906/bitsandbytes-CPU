# -*- coding: utf-8 -*-
"""probe_bandwidth_l3.py — 核显的内存带宽与 L3 边界（为 UNet 训练找瓶颈所在）。

做法：
  1) STREAM 三件套（copy / scale / triad）在不同工作集下测有效带宽；
  2) 按工作集尺寸扫一遍：一旦超过 LLC（Renoir 8 MB，iGPU 与 CPU 共享），带宽会明显下降 —— 那个拐点就是 L3 边界；
  3) 同时给一个纯计算参照（fp32 GEMM 的 GFLOPS），判断 UNet 训练是"算不动"还是"搬不动"。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

SRC = r"""
__kernel void bw_copy(__global const float* a, __global float* b, int n) {
    int i = get_global_id(0);
    if (i < n) b[i] = a[i];
}
__kernel void bw_scale(__global const float* a, __global float* b, float s, int n) {
    int i = get_global_id(0);
    if (i < n) b[i] = s * a[i];
}
__kernel void bw_triad(__global const float* a, __global const float* b,
                       __global float* c, float s, int n) {
    int i = get_global_id(0);
    if (i < n) c[i] = a[i] + s * b[i];
}
__kernel void bw_add(__global float* a, __global const float* b, int n) {
    int i = get_global_id(0);
    if (i < n) a[i] += b[i];
}
"""


def main():
    dev = C.DevCtx(arena_mb=3000, name="bw").activate()
    env = F32(dev)
    import pyopencl as cl
    prog = cl.Program(dev.ctx, SRC).build()
    kcopy, kscale, ktriad, kadd = prog.bw_copy, prog.bw_scale, prog.bw_triad, prog.bw_add

    def grid(n):
        return ((n + 255) // 256 * 256,)

    print("  工作集      copy      scale     triad     add       （GB/s，含读+写）")
    sizes_mb = [0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256]
    for mb in sizes_mb:
        n = int(mb * 1024 * 1024 / 4)
        a = dev.buf(n * 4)
        b = dev.buf(n * 4)
        c = dev.buf(n * 4)
        reps = max(3, min(40, int(256 / mb)))

        def bench(fn, nbytes_moved):
            fn()
            dev.q.finish()
            best = 1e9
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                dev.q.finish()
                best = min(best, time.perf_counter() - t0)
            return nbytes_moved / best / 1e9

        gcopy = bench(lambda: kcopy(dev.q, grid(n), None, a, b, np.int32(n)), n * 8)
        gscale = bench(lambda: kscale(dev.q, grid(n), None, a, b, np.float32(2.0), np.int32(n)),
                       n * 8)
        gtriad = bench(lambda: ktriad(dev.q, grid(n), None, a, b, c, np.float32(2.0),
                                      np.int32(n)), n * 12)
        gadd = bench(lambda: kadd(dev.q, grid(n), None, a, b, np.int32(n)), n * 12)
        print("  %6.2f MB  %7.1f   %7.1f   %7.1f   %7.1f" % (mb, gcopy, gscale, gtriad, gadd))
        dev.release(a)
        dev.release(b)
        dev.release(c)


if __name__ == '__main__':
    main()
