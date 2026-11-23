# -*- coding: utf-8 -*-
"""sd_fp32_lion.py — Lion 优化器（EvoLved Sign Momentum），w/m 全 fp32，每步只需一个动量缓冲。

为什么试它：AdamW 要 100 步的任务，换优化器若能 75 步到达同一验证 loss，就是 1.33x 的
"等效训练加速"（A.17.65 的 denoising 任务作试验台，按**墙钟时间**比，不比步数）。

Lion 更新（Chen et al. 2023）：c = sign(β1·m + (1-β1)·g)；
w -= lr·(c + λ·w)；m = β2·m + (1-β2)·g。典型 β1=0.9, β2=0.99，lr 约为 AdamW 的 1/3~1/5。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

SRC = r"""
__kernel void lion(__global float* w, __global const float* g, __global float* m, int n,
                   float lr, float b1, float b2, float wd) {
    int i = get_global_id(0);
    if (i >= n) return;
    float gi = g[i];
    float mi = m[i];
    float c = (b1 * mi + (1.f - b1) * gi);
    float upd = (c > 0.f) ? lr : ((c < 0.f) ? -lr : 0.f);
    w[i] -= upd + lr * wd * w[i];
    m[i] = b2 * mi + (1.f - b2) * gi;
}
"""


class LionF32(object):
    def __init__(self, dev, params, lr=3e-6, b1=0.9, b2=0.99, wd=0.0):
        import pyopencl as cl
        self.dev = dev
        self.kern = cl.Program(dev.ctx, SRC).build().lion
        self.lr, self.b1, self.b2, self.wd = lr, b1, b2, wd
        self.t = 0
        self.params = [(nm, wb, int(n), dev.buf(int(n) * 4)) for nm, wb, n in params]

    def step(self, grads):
        d = self.dev
        self.t += 1
        for nm, wb, n, m in self.params:
            g = grads.get(nm)
            if g is None:
                continue
            gb = g[0] if isinstance(g, tuple) else g
            self.kern(d.q, ((n + 127) // 128 * 128,), None, wb, gb, m, np.int32(n),
                      np.float32(self.lr), np.float32(self.b1), np.float32(self.b2),
                      np.float32(self.wd))
        return len(self.params)

    def state_bytes(self):
        return sum(n * 4 for _nm, _wb, n, _m in self.params)
