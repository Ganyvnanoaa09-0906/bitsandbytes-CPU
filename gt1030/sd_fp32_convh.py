# -*- coding: utf-8 -*-
"""sd_fp32_convh.py — 卷积走 fp16 GEMM（激活/权重 cast 成 half），其余路径仍 fp32。

motivation（A.17.47）：真实形状上 fp16 GEMM 是 fp32 的 1.6~2.1×，而整步里 GEMM 占 ~57%
⇒ 整体移植不划算（上限 1.35×），但**只把卷积换 fp16** 能吃掉其中大头，且改动局部、易对拍。

精度预期：卷积对精度的敏感度低于注意力；逐级对拍应落在 1e-2 量级（对比 fp16 全路径的 0.64）。

本文件只提供"能跑的零件"，接线与对拍在下一步：
  * `im2col_h`：把 NCHW-fp32 激活做 im2col 并直接写 half 的 k-major cols
  * `conv_fwd_h`：half cols @ half 权重 → fp32 输出（+ fp32 bias）
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

from gt1030.sd_fp32 import _grid

SRC = r"""
// fp32 的 NCHW 激活 → half 的 k-major im2col（cols[k*M + m]）
__kernel void im2col_h(__global const float* x, __global half* cols,
                       int N, int C, int H, int W, int K, int OH, int OW,
                       int stride, int pad, int KK) {
    long idx = get_global_id(0);
    if (idx >= (long)N * OH * OW * KK) return;
    int k = (int)(idx % KK);
    long m = idx / KK;
    int w2 = (int)(m % OW); long t = m / OW;
    int h2 = (int)(t % OH), n = (int)(t / OH);
    int kw = k % K, kh = (k / K) % K, cc = k / (K * K);
    int ih = h2 * stride - pad + kh, iw = w2 * stride - pad + kw;
    float v = 0.f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        v = x[((long)n * C + cc) * H * W + (long)ih * W + iw];
    cols[k * (long)(N * OH * OW) + m] = (half)v;
}
// fp32 → half
__kernel void f32_to_h(__global const float* src, __global half* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (half)src[i];
}
// half → fp32
__kernel void h_to_f32(__global const half* src, __global float* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (float)src[i];
}
// fp32 token 输出 + bias（GEMM 后处理）
__kernel void tokn_add_row_f32(__global const half* ytok, __global const float* b,
                               __global float* out, int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    out[i] = (float)ytok[i] + b[i % cols];
}
"""

_K = {}


def _hgemm_tn(dev, a, b, c, m, n, k):
    # C(m,n) = A(k,m)^T · B(k,n)，A/B/C 都是 half 缓冲
    import ctypes
    from gt1030.ar_v2_multi import A
    cv = lambda x: ctypes.c_void_p(int(x.int_ptr))          # noqa: E731
    rc = A.bl.CLBlastHgemm(A.ROW, A.YES, A.NO, m, n, k, A.ONE,
                           cv(a), 0, m, cv(b), 0, n, A.ZERO, cv(c), 0, n, A.QP, None)
    if rc != 0:
        raise RuntimeError('hgemm_tn rc=%d %dx%dx%d' % (rc, m, n, k))


def kernels(dev, tag="convh"):
    """编译（每个 DevCtx 缓存一份）。"""
    key = id(dev) * 7919 + hash(tag)
    if key not in _K:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, SRC).build()
        _K[key] = {n: getattr(prog, n) for n in
                   ('im2col_h', 'f32_to_h', 'h_to_f32', 'tokn_add_row_f32')}
        _K[key]['dev'] = dev
    return _K[key]


def conv_fwd_h(env, x_nchw, wT_f32, b_f32, N, Cin, H, W, Cout, K=3, stride=1, pad=1):
    """返回 (fp32 token 输出 (M,Cout), half cols, shape)。cols 留给反向的 dW。"""
    d = env.dev
    kk = kernels(d)
    OH = (H + 2 * pad - K) // stride + 1
    OW = (W + 2 * pad - K) // stride + 1
    M = N * OH * OW
    KK = Cin * K * K
    cols_h = d.buf(M * KK * 2)
    kk['im2col_h'](d.q, (M * KK,), None, x_nchw, cols_h, np.int32(N), np.int32(Cin),
                   np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                   np.int32(stride), np.int32(pad), np.int32(KK))
    wT_h = d.buf(KK * Cout * 2)
    kk['f32_to_h'](d.q, _grid(KK * Cout), None, wT_f32, wT_h, np.int32(KK * Cout))
    y_h = d.buf(M * Cout * 2)
    _hgemm_tn(d, cols_h, wT_h, y_h, M, Cout, KK)
    out = d.buf(M * Cout * 4)
    if b_f32 is not None:
        kk['tokn_add_row_f32'](d.q, _grid(M * Cout), None, y_h, b_f32, out,
                               np.int32(M), np.int32(Cout))
    else:
        kk['h_to_f32'](d.q, _grid(M * Cout), None, y_h, out, np.int32(M * Cout))
    return out, cols_h, (M, KK, OH, OW), wT_h
