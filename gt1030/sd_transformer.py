# -*- coding: utf-8 -*-
"""sd_transformer.py — 真实 SD 权重的 Transformer2D（self-attn + cross-attn + GEGLU），fwd + bwd。

严格对齐 diffusers `Transformer2DModel`(use_linear_projection=False) + `BasicTransformerBlock`：

    g  = GroupNorm(x)                      # NCHW
    t0 = tokens(g)                         # (N*T, C)
    h  = t0 @ proj_inᵀ + b                 # 1×1 conv
    h += attn1(LN1(h))                     # self-attn: to_q/k/v 无 bias, to_out 有 bias
    h += attn2(LN2(h), ctx)                # cross-attn: k/v 吃 context
    h += ff(LN3(h))                        # GEGLU: 2C → (x * gelu(gate)) → C
    o  = tokens_to_nchw(h) @ proj_outᵀ + b # 1×1 conv
    y  = x + o

注意力按 SD1.5 的真实参数：heads=8、head_dim=C/8、scale=head_dim^-0.5。
为可读性/可对拍，先做"逐 head + 物化 S"的朴素实现；分块优化留到正确性通过之后。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_conv as IC
import gt1030.igpu_gn as GNMOD
from gt1030.ar_v2_multi import L as GEMM
from gt1030.sd_attn import k2 as attn_kernels
from gt1030.sd_blocks import _grid

EXTRA = r"""
// (N*T, C) → (N*heads, T, dh)：head 切分
__kernel void split_heads(__global const half* x, __global half* y,
                          int N, int T, int heads, int dh) {
    long i = get_global_id(0);
    long total = (long)N * heads * T * dh;
    if (i >= total) return;
    int d = (int)(i % dh);
    long t = i / dh;
    int ti = (int)(t % T);
    long nh = t / T;
    int n = (int)(nh / heads), hh = (int)(nh % heads);
    y[i] = x[((long)n * T + ti) * (heads * dh) + hh * dh + d];
}
// (N*heads, T, dh) → (N*T, C)
__kernel void merge_heads(__global const half* x, __global half* y,
                          int N, int T, int heads, int dh) {
    long i = get_global_id(0);
    long total = (long)N * heads * T * dh;
    if (i >= total) return;
    int d = (int)(i % dh);
    long t = i / dh;
    int ti = (int)(t % T);
    long nh = t / T;
    int n = (int)(nh / heads), hh = (int)(nh % heads);
    y[((long)n * T + ti) * (heads * dh) + hh * dh + d] = x[i];
}
// 行 softmax（每行一个 workgroup），带 scale
__kernel void softmax_rows(__global const half* s, __global half* p,
                           int rows, int cols, float scale) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float buf[256];
    float mx = -1e30f;
    for (int i = lid; i < cols; i += lsz)
        mx = fmax(mx, (float)s[(long)r * cols + i] * scale);
    buf[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] = fmax(buf[lid], buf[lid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float m = buf[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float ssum = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float e = exp((float)s[(long)r * cols + i] * scale - m);
        p[(long)r * cols + i] = (half)e;
        ssum += e;
    }
    buf[lid] = ssum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] += buf[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.f / buf[0];
    for (int i = lid; i < cols; i += lsz)
        p[(long)r * cols + i] = (half)((float)p[(long)r * cols + i] * inv);
}
// y = x * s（原地）
__kernel void scale_v_half(__global half* x, float s, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    x[i] = (half)((float)x[i] * s);
}
// softmax 反向：ds = p * (dp - sum(dp*p))
__kernel void softmax_rows_bwd(__global const half* p, __global const half* dp,
                               __global half* ds, int rows, int cols) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float buf[256];
    float acc = 0.f;
    for (int i = lid; i < cols; i += lsz)
        acc += (float)dp[(long)r * cols + i] * (float)p[(long)r * cols + i];
    buf[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] += buf[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float s = buf[0];
    for (int i = lid; i < cols; i += lsz) {
        float pv = (float)p[(long)r * cols + i];
        ds[(long)r * cols + i] = (half)(pv * ((float)dp[(long)r * cols + i] - s));
    }
}
"""


def kernels(dev):
    if getattr(dev, "_sd_tf_k", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, EXTRA).build()
        d = attn_kernels(dev)
        for name in ('split_heads', 'merge_heads', 'softmax_rows', 'softmax_rows_bwd',
                     'scale_v_half'):
            d[name] = getattr(prog, name)
        dev._sd_tf_k = d
    return dev._sd_tf_k


def tokenize(dev, x_nchw, N, C, H, W):
    """NCHW → (N*H*W, C) token 行（NHWC 展平）。"""
    t = dev.buf(N * H * W * C * 2)
    IC.K(dev)['nchw2nhwc'](dev.q, _grid(N * C * H * W), None, x_nchw, t,
                           np.int32(N), np.int32(C), np.int32(H), np.int32(W))
    return t


def untokenize(dev, t, N, C, H, W):
    y = dev.buf(N * C * H * W * 2)
    IC.K(dev)['nhwc2nchw'](dev.q, _grid(N * C * H * W), None, t, y,
                           np.int32(N), np.int32(C), np.int32(H), np.int32(W))
    return y


def linear(dev, t, w, b, rows, cin, cout):
    """t(rows,cin) @ w(cout,cin)ᵀ + b → (rows,cout)。b 可为 None。"""
    k = kernels(dev)
    y = dev.buf(rows * cout * 2)
    if rows >= 8:
        GEMM.hgemm_nt(t, w, y, rows, cout, cin)
    else:
        t_np = dev.down(t, (rows, cin)).astype(np.float32)
        w_np = dev.down(w, (cout, cin)).astype(np.float32)
        y = dev.up(np.ascontiguousarray((t_np @ w_np.T).astype(np.float16)))
    if b is not None:
        k['add_row_vec'](dev.q, _grid(rows * cout), None, y, b, np.int32(rows), np.int32(cout))
    return y
