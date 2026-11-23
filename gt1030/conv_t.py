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


def forward_t(dev, x, wT, N, C, H, W, Co, K=3, stride=1, pad=1, keep_cols=True):
    """x: device half (N,C,H,W)；wT: device half (C*K*K, Co) 已转置。"""
    from gt1030.ar_v2_multi import L as GEMM
    OH = (H + 2 * pad - K) // stride + 1
    OW = (W + 2 * pad - K) // stride + 1
    M = N * OH * OW
    KK = C * K * K
    cols = dev.buf(M * KK * 2)
    y = dev.buf(M * Co * 2)
    im2col_t(dev, x, cols, N, C, H, W, KK, OH, OW, K, stride, pad)
    GEMM.hgemm_tn(cols, wT, y, M, Co, KK)
    if not keep_cols:
        dev.release(cols)
        cols = None
    return y, cols, (M, KK, OH, OW)


SRC_BWD = r"""
// 小矩阵转置：dst[c*KK + k] = src[k*Co + c]（(KK,Co) → (Co,KK)）
__kernel void tr_half(__global const half* src, __global half* dst, int rows, int cols) {
    int i = get_global_id(0);      // 行 (0..rows-1)
    int j = get_global_id(1);      // 列 (0..cols-1)
    if (i >= rows || j >= cols) return;
    dst[j * rows + i] = src[i * cols + j];
}
// dx[n,c,ih,iw] = sum_{kh,kw} dcols[((c*KH+kh)*KW+kw)*M + m]，m=((n*OH+oh)*OW+ow)
// 专用于 stride=1（我们的唯一用法）：省掉每个元素 9 次的整数取模/除法（实测很贵）。
__kernel void col2im_t(__global const half* dcols, __global half* dx,
                       int N, int C, int H, int W, int KH, int KW,
                       int OH, int OW, int SH, int SW, int PH, int PW) {
    long idx = get_global_id(0);
    long total = (long)N * C * H * W;
    if (idx >= total) return;
    int iw = idx % W, t = idx / W;
    int ih = t % H; t /= H;
    int c = t % C, n = t / C;
    int M = N * OH * OW;
    float acc = 0.f;
    __global const half* base = dcols + (long)(c * KH * KW) * M;
    for (int kh = 0; kh < KH; ++kh) {
        int nh = ih + PH - kh; if (nh < 0 || (nh % SH) != 0) continue; int oh = nh / SH;
        if (oh < 0 || oh >= OH) continue;
        for (int kw = 0; kw < KW; ++kw) {
            int nw = iw + PW - kw; if (nw < 0 || (nw % SW) != 0) continue; int ow = nw / SW;
            if (ow < 0 || ow >= OW) continue;
            int m = (n * OH + oh) * OW + ow;
            acc += (float)base[((long)(kh * KW + kw)) * M + m];
        }
    }
    dx[idx] = (half)acc;
}
"""


def _bwd_kernels(dev):
    if getattr(dev, "_conv_t_bwd", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, SRC_BWD).build()
        dev._conv_t_bwd = {'col2im_t': prog.col2im_t, 'tr_half': prog.tr_half}
    return dev._conv_t_bwd


def backward_t(dev, dy, dx, dw, wT, cols, shape, N, C, H, W, Co, K=3, stride=1, pad=1):
    """dy: (M,Co) device；dx: (N,C,H,W) 预分配；dw: (Co, C*K*K) 预分配（覆盖写）。

    需要 forward 时 keep_cols=True 的 cols(k-major, (KK,M))。
    """
    from gt1030.ar_v2_multi import L as GEMM
    M, KK, OH, OW = shape
    kb = _bwd_kernels(dev)
    # ① dcolsT[k,m] = sum_co wT[k,co]·dy[m,co]  =>  C = A·Bᵀ, A=wT(KK,Co), B=dy(M,Co)
    dcols = dev.buf(M * KK * 2)
    GEMM.hgemm_nt(wT, dy, dcols, KK, M, Co)
    # ② dwT[k,co] = sum_m colsT[k,m]·dy[m,co]   =>  C = A·B, A=colsT(KK,M), B=dy(M,Co)
    #    结果先落 (KK,Co)，再转置成 (Co,KK)（权重梯度要与权重同布局）
    dwt = dev.buf(KK * Co * 2)
    GEMM.hgemm_nn(cols, dy, dwt, KK, Co, M)
    kb['tr_half'](dev.q, (KK, Co), None, dwt, dw, np.int32(KK), np.int32(Co))
    dev.release(dwt)
    kb['col2im_t'](dev.q, (N * C * H * W,), None, dcols, dx,
                   np.int32(N), np.int32(C), np.int32(H), np.int32(W),
                   np.int32(K), np.int32(K), np.int32(OH), np.int32(OW),
                   np.int32(stride), np.int32(stride), np.int32(pad), np.int32(pad))
    dev.q.finish()          # ★ 同上：col2im_t 还在读 dcols
    dev.release(dcols)
    return dx, dw
