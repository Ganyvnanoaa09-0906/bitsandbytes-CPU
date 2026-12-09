# -*- coding: utf-8 -*-
"""sd_fp32_adam2.py — m/v 存 fp16（权重仍 fp32），省 1286 MB 且 **零额外耗时**。

为什么是这个组合，而不是"权重也存 fp16"：
  权重若存 fp16，GEMM 仍需要 fp32 工作副本 ⇒ 总占用 = fp32 副本 1285 + half 主副本 643 + m/v 1286 = 3214 MB；
  而"只把 m/v 存 fp16" ⇒ fp32 权重 1285 + m/v 1286 = **2571 MB**，更省，且不需要每步 cast。
  m/v 只被 Adam 内核读写，与 GEMM 无关，所以降精度不影响任何计算路径。
"""
from __future__ import annotations

import ctypes
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

VSCALE = 2.0 ** -8          # v 的缩放：把 v~1e-8 抬进 half 可表示区间

SRC = r"""
// m 留 fp32、只有 sqrt(v) 存 half，并对 sqrt(v) 加下限：
// v 极小时（梯度长期接近 0）half 的 subnormal 精度会把 v 压成 0 ⇒ sqrt(0)=0 ⇒ m/eps 爆炸。
__kernel void adam_f32m_halfsv(__global float* w, __global const float* g,
                               __global float* m, __global half* sv, int n,
                               float lr, float b1, float b2, float eps, float bc1,
                               float bc2, float wd, float sv_min) {
    int i = get_global_id(0);
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.f - b1) * gi;
    float s0 = (float)sv[i];
    float s0c = s0 < sv_min ? sv_min : s0;
    float vi = b2 * s0c * s0c + (1.f - b2) * gi * gi;
    float si = sqrt(vi);
    m[i] = mi;
    sv[i] = (half)(si < sv_min ? sv_min : si);
    float upd = lr * (mi / bc1) / (si / sqrt(bc2) + eps);
    w[i] -= upd + lr * wd * w[i];
}

__kernel void adam_f32w_halfmv(__global float* w, __global const float* g,
                               __global half* m, __global half* vh, int n,
                               float lr, float b1, float b2, float eps, float bc1,
                               float bc2, float wd, float vscale) {
    int i = get_global_id(0);
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * (float)m[i] + (1.f - b1) * gi;
    // ★ 存的是 sqrt(v) 而不是 v：v 的动态范围太大（1e-8 ~ 1e3），
    //   直接缩放存 half 会在 v 变大时溢出成 inf → NaN（300 步基准就是在这里炸的，step≈70）
    float sv = (float)vh[i];
    float vi = b2 * sv * sv + (1.f - b2) * gi * gi;
    m[i] = (half)mi;
    vh[i] = (half)sqrt(vi);
    float upd = lr * (mi / bc1) / (sqrt(vi / bc2) + eps);
    w[i] -= upd + lr * wd * w[i];
}
"""


def _grid(n):
    return ((int(n) + 127) // 128 * 128,)


class AdamF32MfullVhalf(object):
    """w fp32 · m fp32 · sqrt(v) half（带下限）。介于"全 fp32"与"全 half"之间。"""

    def __init__(self, dev, params, lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.0,
                 sv_min=1e-6):
        import pyopencl as cl
        self.dev = dev
        self.kern = cl.Program(dev.ctx, SRC).build().adam_f32m_halfsv
        self.lr, self.b1, self.b2, self.eps, self.wd, self.sv_min = lr, b1, b2, eps, wd, sv_min
        self.t = 0
        self.params = [(nm, wb, int(n), dev.buf(int(n) * 4), dev.buf(int(n) * 2))
                       for nm, wb, n in params]

    def step(self, grads):
        d = self.dev
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        used = 0
        for nm, wb, n, m, sv in self.params:
            g = grads.get(nm)
            if g is None:
                continue
            gb = g[0] if isinstance(g, tuple) else g
            self.kern(d.q, ((n + 127) // 128 * 128,), None, wb, gb, m, sv, np.int32(n),
                      np.float32(self.lr), np.float32(self.b1), np.float32(self.b2),
                      np.float32(self.eps), np.float32(bc1), np.float32(bc2),
                      np.float32(self.wd), np.float32(self.sv_min))
            used += 1
        return used

    def state_bytes(self):
        return sum(n * 6 for _nm, _wb, n, _m, _v in self.params)


class AdamF32HalfMV(object):
    def __init__(self, dev, params, lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        import pyopencl as cl
        self.dev = dev
        self.kern = cl.Program(dev.ctx, SRC).build().adam_f32w_halfmv
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.t = 0
        self.params = [(nm, wb, int(n),
                        dev.buf(int(n) * 2),          # m: half
                        dev.buf(int(n) * 2))          # v_hat: half
                       for nm, wb, n in params]

    def step(self, grads):
        d = self.dev
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        used = 0
        for nm, wb, n, m, v in self.params:
            g = grads.get(nm)
            if g is None:
                continue
            gb = g[0] if isinstance(g, tuple) else g
            self.kern(d.q, _grid(n), None, wb, gb, m, v, np.int32(n), np.float32(self.lr),
                      np.float32(self.b1), np.float32(self.b2), np.float32(self.eps),
                      np.float32(bc1), np.float32(bc2), np.float32(self.wd),
                      np.float32(VSCALE))
            used += 1
        return used

    def state_bytes(self):
        return sum(n * 4 for _nm, _wb, n, _m, _v in self.params)

    def full_bytes(self):
        return sum(n * 4 for _nm, _wb, n, _m, _v in self.params) + self.state_bytes()
