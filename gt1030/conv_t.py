# -*- coding: utf-8 -*-
"""conv_t.py — 转置布局的 im2col 卷积前向（k-major cols），专治物化写不合并。

为什么：`probe_conv_split.py` 实测现有 im2col 卷积 **52–93% 的时间花在 cols 物化**上，
而里面的 GEMM 有 597/399 GFLOPS（很好）。原因是 `cols[m*K + k]` 的写模式：
相邻 work-item 变 m、按 K 步长跳着写 ⇒ **写完全不合并**（128→128 @64² 只有 0.36 GB/s）。

本文件把 cols 存成 **k-major**：`cols[k*M + m]`。于是
  - 读 x：相邻 m ⇒ iw 连续 ⇒ 合并
  - 写 cols：相邻 m ⇒ 连续 ⇒ 合并
卷积变成 y = w·colsᵀ，用 hgemm_tn（A=colsT (KK,M)，B=wT (KK,Co)）；
权重只需在**上传时**转置一次成 (KK,Co)，不进入每步开销。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

SRC = r"""
// cols[k*M + m] = x[n, c, ih, iw]，m=(n*OH+oh)*OW+ow、k=(c*KH+kh)*KW+kw。
// 网格 (M, K)：dim0 变 m ⇒ 写连续、读连续。
__kernel void im2col_t(__global const half* x, __global half* cols,
                       int N, int C, int H, int W, int KH, int KW,
                       int OH, int OW, int SH, int SW, int PH, int PW) {
    int m = get_global_id(0);
    int k = get_global_id(1);
    int K = C * KH * KW;
    int M = N * OH * OW;
    if (m >= M || k >= K) return;
    int ow = m % OW, t = m / OW;
    int oh = t % OH, n = t / OH;
    int kw = k % KW, t2 = k / KW;
    int kh = t2 % KH, c = t2 / KH;
    int ih = oh * SH - PH + kh;
    int iw = ow * SW - PW + kw;
    float v = 0.f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        v = (float)x[((long)(n * C + c) * H + ih) * W + iw];
    cols[(long)k * M + m] = (half)v;
}
"""


def build(dev):
    if getattr(dev, "_conv_t_k", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, SRC).build()
        dev._conv_t_k = {'prog': prog, 'im2col_t': prog.im2col_t}
    return dev._conv_t_k


def im2col_t(dev, x, cols, N, C, H, W, KK, OH, OW, K=3, stride=1, pad=1):
    k = build(dev)
    M = N * OH * OW
    k['im2col_t'](dev.q, (M, KK), None, x, cols,
                  np.int32(N), np.int32(C), np.int32(H), np.int32(W),
                  np.int32(K), np.int32(K), np.int32(OH), np.int32(OW),
                  np.int32(stride), np.int32(stride), np.int32(pad), np.int32(pad))
    return cols


def forward_t(dev, x, wT, N, C, H, W, Co, K=3, stride=1, pad=1):
    """x: device half (N,C,H,W)；wT: device half (C*K*K, Co) 已转置。返回 y=(M,Co) 的 device buffer。"""
    from gt1030.ar_v2_multi import L as GEMM
    OH = (H + 2 * pad - K) // stride + 1
    OW = (W + 2 * pad - K) // stride + 1
    M = N * OH * OW
    KK = C * K * K
    cols = dev.buf(M * KK * 2)
    y = dev.buf(M * Co * 2)
    im2col_t(dev, x, cols, N, C, H, W, KK, OH, OW, K, stride, pad)
    GEMM.hgemm_tn(cols, wT, y, M, Co, KK)
    dev.release(cols)
    return y
