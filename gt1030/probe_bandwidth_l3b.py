# -*- coding: utf-8 -*-
"""probe_bandwidth_l3b.py — 用**内核内重复读**消除启动开销，从而看清 LLC 边界与真实带宽。

上一版在小尺寸上被每次 launch 的开销淹没（0.25 MB 只有 2.9 GB/s）。
这版让一个 kernel 把整块缓冲读 reps 遍（reps 由尺寸决定），GB/s = 字节数 × reps / 时间。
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
// 读 a 的 reps 遍（每遍都跨整块），返回累加和写进 out[0]，避免被编译器优化掉
__kernel void bw_read(__global const float* a, __global float* out, int n, int reps) {
    int gid = get_global_id(0);
    int stride = get_global_size(0);
    float acc = 0.f;
    for (int r = 0; r < reps; ++r)
        for (int i = gid; i < n; i += stride)
            acc += a[i];
    if (acc == 12345.678f) out[0] = acc;
}
// 读 a、写 b，都在内核里重复
__kernel void bw_copy_rep(__global const float* a, __global float* b, int n, int reps) {
    int gid = get_global_id(0);
    int stride = get_global_size(0);
    for (int r = 0; r < reps; ++r)
        for (int i = gid; i < n; i += stride)
            b[i] = a[i];
}
"""


def main():
    dev = C.DevCtx(arena_mb=3000, name="bw2").activate()
    import pyopencl as cl
    prog = cl.Program(dev.ctx, SRC).build()
    kread, kcopy = prog.bw_read, prog.bw_copy_rep
    out = dev.buf(4)

    print("  工作集    读带宽(GB/s)   拷贝带宽(GB/s)   （内核内重复，已消除启动开销）")
    for mb in (0.125, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 64, 128, 256):
        n = int(mb * 1024 * 1024 / 4)
        a = dev.buf(n * 4)
        b = dev.buf(n * 4) if mb <= 128 else None
        # 目标：每次测量至少搬 ~64 MB
        reps = max(1, int(64 / mb))
        # 网格取 6 CU × 256 的整数倍，并别超过元素数太多
        gsz = min(6 * 256 * 8, max(256, n))
        t0 = time.perf_counter()
        kread(dev.q, (gsz,), None, a, out, np.int32(n), np.int32(reps))
        dev.q.finish()
        dt = time.perf_counter() - t0
        g_read = n * 4 * reps / dt / 1e9
        if b is not None:
            t0 = time.perf_counter()
            kcopy(dev.q, (gsz,), None, a, b, np.int32(n), np.int32(reps))
            dev.q.finish()
            dt = time.perf_counter() - t0
            g_copy = n * 8 * reps / dt / 1e9
            print("  %6.3f MB  %10.1f    %10.1f" % (mb, g_read, g_copy))
        else:
            print("  %6.3f MB  %10.1f    %10s" % (mb, g_read, "—"))
        dev.release(a)
        if b is not None:
            dev.release(b)


if __name__ == '__main__':
    main()
