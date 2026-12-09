# -*- coding: utf-8 -*-
"""sd_attn.py — 真实 SD 权重的 Transformer2D（self-attn + cross-attn + GEGLU FFN），fwd + bwd。

语义严格对齐 diffusers 的 `Transformer2DModel`（use_linear_projection=False）+ `BasicTransformerBlock`：

    h = norm(x)                      # GroupNorm，NCHW
    h = proj_in(h)                   # 1x1 conv + bias
    t = h.flatten(2).transpose(1,2)  # (B, H*W, C)
    t = t + attn1(ln1(t))                          # self-attn，to_q/k/v 无 bias，to_out 有 bias
    t = t + attn2(ln2(t), context)                 # cross-attn，to_k/v 吃 context
    t = t + ff(ln3(t))                             # GEGLU：(proj 2C -> split -> x*gelu(gate)) -> linear
    h = t.transpose(1,2).view(B,C,H,W)
    h = proj_out(h)                               # 1x1 conv + bias
    return x + h

为了先拿到**正确性**，注意力走"物化 S"的朴素实现（与 diffusers 一致、便于对拍）；
性能优化（分块/融合）留到正确性通过之后。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.conv_t as CT
import gt1030.igpu_conv as IC
import gt1030.igpu_gn as GNMOD
from gt1030.ar_v2_multi import L as GEMM
from gt1030.sd_blocks import kernels as sd_kernels, _grid


GN_SRC = r"""
// (rows, cols) 的 LayerNorm（diffusers 的 nn.LayerNorm，fp16 in/out，fp32 统计）
__kernel void ln_fwd(__global const half* x, __global const half* w, __global const half* b,
                     __global half* y, int rows, int cols, float eps) {
    int r = get_group_id(0);          // 一行一个 workgroup
    if (r >= rows) return;
    __local float buf[256];
    int lid = get_local_id(0), lsz = get_local_size(0);
    float s = 0.f, s2 = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float v = (float)x[(long)r * cols + i];
        s += v; s2 += v * v;
    }
    buf[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] += buf[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mean = buf[0] / cols;
    barrier(CLK_LOCAL_MEM_FENCE);
    buf[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] += buf[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float var = buf[0] / cols - mean * mean;
    float inv = rsqrt(var + eps);
    for (int i = lid; i < cols; i += lsz) {
        float v = ((float)x[(long)r * cols + i] - mean) * inv;
        y[(long)r * cols + i] = (half)(v * (float)w[i] + (float)b[i]);
    }
}
// forward 里保存 mean/inv 供反向用
__kernel void ln_stats(__global const half* x, __global float* mean, __global float* inv,
                       int rows, int cols, float eps) {
    int r = get_group_id(0);          // ★ 一行一个 workgroup（原先误用 global_id，local=64 时混行）
    if (r >= rows) return;
    __local float buf[256];
    int lid = get_local_id(0), lsz = get_local_size(0);
    float s = 0.f, s2 = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float v = (float)x[(long)r * cols + i];
        s += v; s2 += v * v;
    }
    buf[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] += buf[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float m = buf[0] / cols;
    barrier(CLK_LOCAL_MEM_FENCE);
    buf[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) buf[lid] += buf[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float var = buf[0] / cols - m * m;
    mean[r] = m;
    inv[r] = rsqrt(var + eps);
}
__kernel void ln_apply(__global const half* x, __global const half* w, __global const half* b,
                       __global const float* mean, __global const float* inv,
                       __global half* y, int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    float v = ((float)x[i] - mean[r]) * inv[r];
    y[i] = (half)(v * (float)w[c] + (float)b[c]);
}
// dx = inv * (dy*w - mean(dy*w) - norm*mean(dy*w*norm))
__kernel void ln_bwd(__global const half* dy, __global const half* x, __global const half* w,
                     __global const float* mean, __global const float* inv,
                     __global half* dx, int rows, int cols) {
    int r = get_group_id(0);          // 一行一个 workgroup
    if (r >= rows) return;
    __local float b1[256];
    __local float b2[256];
    int lid = get_local_id(0), lsz = get_local_size(0);
    float a = 0.f, bb = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float g = (float)dy[(long)r * cols + i] * (float)w[i];
        float nv = ((float)x[(long)r * cols + i] - mean[r]) * inv[r];
        a += g;
        bb += g * nv;
    }
    b1[lid] = a;
    b2[lid] = bb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) { b1[lid] += b1[lid + off]; b2[lid] += b2[lid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float ma = b1[0] / cols, mb = b2[0] / cols;
    for (int i = lid; i < cols; i += lsz) {
        float g = (float)dy[(long)r * cols + i] * (float)w[i];
        float nv = ((float)x[(long)r * cols + i] - mean[r]) * inv[r];
        dx[(long)r * cols + i] = (half)(inv[r] * (g - ma - nv * mb));
    }
}
// GELU（tanh 近似，与 diffusers 的 GELU 默认一致）
__kernel void gelu_fwd(__global const half* x, __global half* y, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = (float)x[i];
    float c = 0.7978845608f * (v + 0.044715f * v * v * v);
    y[i] = (half)(0.5f * v * (1.f + tanh(c)));
}
// GEGLU: proj 输出 (rows, 2C) -> y = x1 * gelu(gate)，x1 是前 C 列
__kernel void gegu(__global const half* p, __global half* y, int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    float x1 = (float)p[(long)r * 2 * cols + c];
    float g = (float)p[(long)r * 2 * cols + cols + c];
    float gc = 0.7978845608f * (g + 0.044715f * g * g * g);
    y[i] = (half)(x1 * 0.5f * g * (1.f + tanh(gc)));
}
// GEGLU 反向：已知 dy，p 的前 C/后 C 分别是 x1 与 gate
__kernel void gegu_bwd(__global const half* dy, __global const half* p, __global half* dp,
                       int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    float x1 = (float)p[(long)r * 2 * cols + c];
    float g = (float)p[(long)r * 2 * cols + cols + c];
    float gc = 0.7978845608f * (g + 0.044715f * g * g * g);
    float t = tanh(gc);
    float s = 0.5f * g * (1.f + t);
    float dg = 0.5f * (1.f + t) + 0.5f * g * (1.f - t * t) * 0.7978845608f * (1.f + 3.f * 0.044715f * g * g);
    float d = (float)dy[i];
    dp[(long)r * 2 * cols + c] = (half)(d * s);
    dp[(long)r * 2 * cols + cols + c] = (half)(d * x1 * dg);
}
// 残差加（逐元素）
__kernel void add_inplace(__global half* a, __global const half* b, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    a[i] = (half)((float)a[i] + (float)b[i]);
}
// 复制
__kernel void copy_h(__global const half* src, __global half* dst, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    dst[i] = src[i];
}
"""


def k2(dev):
    if getattr(dev, "_sd_attn_k", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, GN_SRC).build()
        base = sd_kernels(dev)
        d = dict(base)
        for name in ('ln_fwd', 'ln_stats', 'ln_apply', 'ln_bwd', 'gelu_fwd', 'gegu', 'gegu_bwd',
                     'add_inplace', 'copy_h'):
            d[name] = getattr(prog, name)
        dev._sd_attn_k = d
    return dev._sd_attn_k


def _conv1x1(dev, x_nchw, wT, bias, N, cin, cout, H, W, k):
    """1×1 卷积 = 逐像素线性层；直接用 im2col 的 k=1 情形太浪费，这里按 token 做 GEMM。"""
    return None
