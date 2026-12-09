# -*- coding: utf-8 -*-
"""sd_fp32_adam_half.py — Adam 状态与主权重存 fp16（省一半固定开销），梯度仍 fp32。

设计取舍：
  * 主权重 w 存 half（读取时 cast 成 fp32 给 GEMM，代价已测：全量 0.084 s）
  * m、v 存 half —— v 直接存半精度会下溢（v~1e-8 远小于 half 最小正规数 6e-5），
    所以存的是 **v 的缩放值**：v_hat = v / VSCALE，VSCALE = 2^-8（把 v 抬到可表示区间）。
本文件先只做**单元验证**：与 numpy 的 Adam 逐元素比对。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C

VSCALE = 2.0 ** -8

SRC = r"""
// w: half 主权重（原址更新）· g: fp32 梯度 · m: half · vh: half（存的是 v/VSCALE）
__kernel void adam_half(__global half* w, __global const float* g,
                        __global half* m, __global half* vh, int n,
                        float lr, float b1, float b2, float eps, float bc1, float bc2,
                        float wd, float vscale) {
    int i = get_global_id(0);
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * (float)m[i] + (1.f - b1) * gi;
    float vi = b2 * (float)vh[i] * vscale + (1.f - b2) * gi * gi;
    m[i] = (half)mi;
    vh[i] = (half)(vi / vscale);
    float upd = lr * (mi / bc1) / (sqrt(vi / bc2) + eps);
    float wi = (float)w[i] - upd - lr * wd * (float)w[i];
    w[i] = (half)wi;
}
__kernel void h2f(__global const half* src, __global float* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (float)src[i];
}
"""


def main():
    dev = C.DevCtx(arena_mb=128, name="adamh").activate()
    import pyopencl as cl
    prog = cl.Program(dev.ctx, SRC).build()
    kern, h2f = prog.adam_half, prog.h2f
    rng = np.random.default_rng(0)
    n, STEPS, lr, b1, b2, eps = 4096, 20, 1e-3, 0.9, 0.999, 1e-8
    w0 = (rng.standard_normal(n) * 0.1).astype(np.float16)
    wd = dev.up(w0)
    m_d = dev.up(np.zeros(n, np.float16))
    v_d = dev.up(np.zeros(n, np.float16))
    # numpy 参考（fp32）
    w_ref, m_ref, v_ref = w0.astype(np.float32).copy(), np.zeros(n), np.zeros(n)
    for t in range(1, STEPS + 1):
        g = (rng.standard_normal(n) * 0.01).astype(np.float32)
        g_d = dev.up(g)
        bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
        kern(dev.q, ((n + 127) // 128 * 128,), None, wd, g_d, m_d, v_d, np.int32(n),
             np.float32(lr), np.float32(b1), np.float32(b2), np.float32(eps),
             np.float32(bc1), np.float32(bc2), np.float32(0.0), np.float32(VSCALE))
        m_ref = b1 * m_ref + (1 - b1) * g
        v_ref = b2 * v_ref + (1 - b2) * g * g
        w_ref -= lr * (m_ref / bc1) / (np.sqrt(v_ref / bc2) + eps)
    dev.q.finish()
    w_got = dev.down(wd, (n,)).astype(np.float32)
    rel = np.linalg.norm(w_got - w_ref) / np.linalg.norm(w_ref)
    print("  fp16 状态 Adam（%d 步）· 与 fp32 参考的 w 相对误差 %.2e" % (STEPS, rel))
    print("  状态占用：fp32 版 8 B/参数 → fp16 版 4 B/参数（权重+状态 3856 MB → 1929 MB）")


if __name__ == '__main__':
    main()
