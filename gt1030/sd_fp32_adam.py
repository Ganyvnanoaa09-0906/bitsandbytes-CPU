# -*- coding: utf-8 -*-
"""sd_fp32_adam.py — fp32 的 device Adam（权重/master 都是 fp32，不需要额外主副本）。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

SRC = r"""
// fp32 AdamW：w 与 master 是同一块（fp32 本身就是主副本）
__kernel void f32_adamw(__global float* w, __global const float* g,
                        __global float* m, __global float* v, int n,
                        float lr, float b1, float b2, float eps, float bc1, float bc2,
                        float wd) {
    int i = get_global_id(0);
    if (i >= n) return;
    float gi = g[i];
    m[i] = b1 * m[i] + (1.f - b1) * gi;
    v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    float upd = lr * (m[i] / bc1) / (sqrt(v[i] / bc2) + eps);
    w[i] -= upd + lr * wd * w[i];
}
"""


def _grid(n):
    return ((int(n) + 127) // 128 * 128,)


class AdamF32(object):
    def __init__(self, dev, params, lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        """params: [(name, wbuf, n)]"""
        import pyopencl as cl
        self.dev = dev
        self.kern = cl.Program(dev.ctx, SRC).build().f32_adamw
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.t = 0
        self.params = [(nm, wb, int(n),
                        dev.up(np.zeros(int(n), np.float32)),
                        dev.up(np.zeros(int(n), np.float32))) for nm, wb, n in params]

    def step(self, grads):
        """grads: {name: (buffer, n)}"""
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
                      np.float32(bc1), np.float32(bc2), np.float32(self.wd))
            used += 1
        return used

    def state_bytes(self):
        return sum(n * 8 for _nm, _wb, n, _m, _v in self.params)
