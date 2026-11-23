# -*- coding: utf-8 -*-
"""unet_resblock_train.py — UNet 的原子单元（ResBlock）在核显上的**训练**步（fwd+bwd）。

结构（与 SD 的 ResnetBlock2D 同形）：
    h = GN1(x) → SiLU → Conv1 → GN2 → SiLU → Conv2 → y = x + h
这是 UNet 训练里重复出现的单元；它跑通并算对，剩下的就是组装（down/up/cross-attn）。

复用：`conv_t`（k-major im2col 卷积，已对拍）、`igpu_gn`（GN fwd/bwd/param grads）、
本文件自带的 SiLU fwd/bwd 与残差加。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

SRC = r"""
__kernel void silu_fwd(__global const half* x, __global half* y, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = (float)x[i];
    y[i] = (half)(v / (1.f + exp(-v)));
}
// dy 已知，x 是 silu 的输入：dx = dy * (s + x*s*(1-s))，s = sigmoid(x)
__kernel void silu_bwd(__global const half* dy, __global const half* x,
                       __global half* dx, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = (float)x[i];
    float s = 1.f / (1.f + exp(-v));
    float d = (float)dy[i];
    dx[i] = (half)(d * (s + v * s * (1.f - s)));
}
__kernel void add_half(__global const half* a, __global const half* b,
                       __global half* c, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    c[i] = (half)((float)a[i] + (float)b[i]);
}
"""


def kernels(dev):
    if getattr(dev, "_rb_k", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, SRC).build()
        dev._rb_k = {'silu_fwd': prog.silu_fwd, 'silu_bwd': prog.silu_bwd, 'add_half': prog.add_half}
    return dev._rb_k


def _grid(n, lsz=128):
    return ((n + lsz - 1) // lsz * lsz,)


class ResBlockTrain(object):
    """GN→SiLU→Conv→GN→SiLU→Conv→（+x）。权重按 (Co, Ci, 3, 3) 的 torch 布局给出。"""

    def __init__(self, dev, C, H, W, groups, seed=0):
        import gt1030.igpu_gn as GN
        rng = np.random.default_rng(seed)
        self.dev = dev
        self.C, self.H, self.W, self.groups = C, H, W, groups
        self.n = None
        self.gn1 = GN.GroupNorm(dev, 1, C, H, W, groups)
        self.gn2 = GN.GroupNorm(dev, 1, C, H, W, groups)
        # GN 的 gamma/beta 是裸 buf（未初始化），必须显式置 1/0，否则输出恒为 0；
        # 另外 rows=N*G 在构造时定死，换 batch 必须同时改 rows，否则网格只覆盖一半。
        for g in (self.gn1, self.gn2):
            dev.up_into(g.gamma, np.ones(C, np.float16))
            dev.up_into(g.beta, np.zeros(C, np.float16))
        # 权重（已转置成 (KK, Co) 供 conv_t 使用）
        w1 = rng.standard_normal((C, C, 3, 3)).astype(np.float32) * 0.05
        w2 = rng.standard_normal((C, C, 3, 3)).astype(np.float32) * 0.05
        self.w1_np, self.w2_np = w1, w2
        self.wT1 = dev.up(np.ascontiguousarray(
            w1.transpose(1, 2, 3, 0).reshape(C * 9, C).astype(np.float16)))
        self.wT2 = dev.up(np.ascontiguousarray(
            w2.transpose(1, 2, 3, 0).reshape(C * 9, C).astype(np.float16)))
        self.dw1 = dev.buf(C * 9 * C * 2)
        self.dw2 = dev.buf(C * 9 * C * 2)

    def forward(self, x, N):
        import gt1030.conv_t as CT
        import gt1030.igpu_conv as IC
        k = kernels(self.dev)
        d = self.dev
        self.N = N
        n_el = N * self.C * self.H * self.W
        # h1 = GN1(x)
        h1 = d.buf(n_el * 2)
        for g in (self.gn1, self.gn2):
            g.N = N
            g.rows = N * g.G
        self.gn1.forward(x, h1)
        # a1 = SiLU(h1)
        a1 = d.buf(n_el * 2)
        k['silu_fwd'](d.q, _grid(n_el), None, h1, a1, np.int32(n_el))
        # c1 = Conv(a1)   (输出是 NHWC (M,C))
        y1, cols1, sh1 = CT.forward_t(d, a1, self.wT1, N, self.C, self.H, self.W, self.C)
        # 转回 NCHW
        c1 = d.buf(n_el * 2)
        IC.K(d)['nhwc2nchw'](d.q, _grid(n_el), None, y1, c1,
                             np.int32(N), np.int32(self.C), np.int32(self.H), np.int32(self.W))
        d.release(y1)
        # h2 = GN2(c1)；a2 = SiLU(h2)；c2 = Conv2(a2)
        h2 = d.buf(n_el * 2)
        self.gn2.forward(c1, h2)
        a2 = d.buf(n_el * 2)
        k['silu_fwd'](d.q, _grid(n_el), None, h2, a2, np.int32(n_el))
        y2, cols2, sh2 = CT.forward_t(d, a2, self.wT2, N, self.C, self.H, self.W, self.C)
        c2 = d.buf(n_el * 2)
        IC.K(d)['nhwc2nchw'](d.q, _grid(n_el), None, y2, c2,
                             np.int32(N), np.int32(self.C), np.int32(self.H), np.int32(self.W))
        d.release(y2)
        # y = x + c2
        y = d.buf(n_el * 2)
        k['add_half'](d.q, _grid(n_el), None, x, c2, y, np.int32(n_el))
        self.saved = dict(x=x, h1=h1, a1=a1, c1=c1, h2=h2, a2=a2, c2=c2,
                          cols1=cols1, cols2=cols2, sh1=sh1, sh2=sh2)
        return y

    def backward(self, dy, N):
        import gt1030.conv_t as CT
        import gt1030.igpu_conv as IC
        k = kernels(self.dev)
        d, S = self.dev, self.saved
        n_el = N * self.C * self.H * self.W
        KK = self.C * 9
        # d(c2) = dy（残差直通）；dx += dy
        dc2 = dy
        # Conv2 反向：(M,C) 的 dy 需要 NHWC
        dy2 = d.buf(N * self.H * self.W * self.C * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(n_el), None, dc2, dy2,
                             np.int32(N), np.int32(self.C), np.int32(self.H), np.int32(self.W))
        da2 = d.buf(n_el * 2)
        CT.backward_t(d, dy2, da2, self.dw2, self.wT2, S['cols2'], S['sh2'],
                      N, self.C, self.H, self.W, self.C)
        d.release(dy2)
        # SiLU2 反向
        dh2 = d.buf(n_el * 2)
        k['silu_bwd'](d.q, _grid(n_el), None, da2, S['h2'], dh2, np.int32(n_el))
        d.release(da2)
        # GN2 反向
        dc1 = d.buf(n_el * 2)
        self.gn2.backward(dh2, S['c1'], dc1)
        d.release(dh2)
        # Conv1 反向
        dy1 = d.buf(N * self.H * self.W * self.C * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(n_el), None, dc1, dy1,
                             np.int32(N), np.int32(self.C), np.int32(self.H), np.int32(self.W))
        da1 = d.buf(n_el * 2)
        CT.backward_t(d, dy1, da1, self.dw1, self.wT1, S['cols1'], S['sh1'],
                      N, self.C, self.H, self.W, self.C)
        d.release(dy1)
        d.release(dc1)
        # SiLU1 反向
        dh1 = d.buf(n_el * 2)
        k['silu_bwd'](d.q, _grid(n_el), None, da1, S['h1'], dh1, np.int32(n_el))
        d.release(da1)
        # GN1 反向
        dxin = d.buf(n_el * 2)
        self.gn1.backward(dh1, S['x'], dxin)
        d.release(dh1)
        # 残差：dx = dxin + dy
        dx = d.buf(n_el * 2)
        k['add_half'](d.q, _grid(n_el), None, dxin, dy, dx, np.int32(n_el))
        d.release(dxin)
        return dx
