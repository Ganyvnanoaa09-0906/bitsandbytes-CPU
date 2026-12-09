# -*- coding: utf-8 -*-
"""sd_fp32.py — 真实 SD UNet 的 **fp32** 内核与基础模块。

为什么要有这一套：A.17.34 定量证明 fp16 前向 5.6e-02 经 20 级放大后，整网 dX 落在 0.6 量级，
达不到目标线 1e-1；而 fp32 GEMM 只慢 0.5~1 倍（大 K 上正好 2×），323M 参数 fp32 = 1.29 GB 也放得下。

本文件提供 fp32 的：im2col/col2im 卷积、GroupNorm、LayerNorm、SiLU、GEGLU、softmax、
通道/逐元素运算，以及 Sgemm 包装。模块（ResBlock/Transformer2D/UNet）建在其上。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import A

KSRC = r"""
// ---- im2col：cols[k*M + m] = x[n, c, ih, iw]，k=(c*K+kh)*K+kw, m=(n*OH+oh)*OW+ow ----
__kernel void f32_im2col(__global const float* x, __global float* cols,
                         int N, int C, int H, int W, int K, int OH, int OW,
                         int stride, int pad, int KK) {
    long idx = get_global_id(0);
    long total = (long)N * OH * OW * KK;
    if (idx >= total) return;
    // ★ 让相邻 work-item 沿 m 走：写 cols[k*M+m] 连续（合并写），
    //   读 x 也沿 ow 连续（卷积 stride=1 时同样合并）。早先是沿 k 走 ⇒ 写跨度 M、读也散。
    long Mcnt = (long)N * OH * OW;
    int k = (int)(idx / Mcnt);
    long m = idx - (long)k * Mcnt;
    int w2 = (int)(m % OW); long t = m / OW;
    int h2 = (int)(t % OH), n = (int)(t / OH);
    // 通道来自 k（cc），样本来自 m；早先把 m 当成了 (n*C+c) 的展平，
    // 于是 n 永远算成 0（N=1 时恰好正确 —— 那次"精确通过"是假阳性）。
    int kw = k % K, kh = (k / K) % K, cc = k / (K * K);
    int ih = h2 * stride - pad + kh, iw = w2 * stride - pad + kw;
    float v = 0.f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        v = x[((long)n * C + cc) * H * W + (long)ih * W + iw];
    cols[k * (long)(N * OH * OW) + m] = v;   // k-major
}
// ---- col2im（im2col 的反向，累加）----
__kernel void f32_col2im(__global const float* cols, __global float* dx,
                         int N, int C, int H, int W, int K, int OH, int OW,
                         int stride, int pad, int KK) {
    long i = get_global_id(0);
    long total = (long)N * C * H * W;
    if (i >= total) return;
    int iw = (int)(i % W); long t = i / W;
    int ih = (int)(t % H); long nc = t / H;
    int n = (int)(nc / C), c = (int)(nc % C);
    float acc = 0.f;
    for (int kh = 0; kh < K; ++kh) {
        int num_h = ih + pad - kh;
        if (num_h < 0 || num_h % stride != 0) continue;
        int oh = num_h / stride;
        if (oh >= OH) continue;
        for (int kw = 0; kw < K; ++kw) {
            int num_w = iw + pad - kw;
            if (num_w < 0 || num_w % stride != 0) continue;
            int ow = num_w / stride;
            if (ow >= OW) continue;
            long m = ((long)n * OH + oh) * OW + ow;
            long k = ((long)c * K + kh) * K + kw;
            acc += cols[k * (long)(N * OH * OW) + m];
        }
    }
    dx[i] = acc;
}
// ---- 布局互转 ----
__kernel void f32_nhwc2nchw(__global const float* x, __global float* y, int N, int C, int H, int W) {
    long i = get_global_id(0);
    long total = (long)N * C * H * W;
    if (i >= total) return;
    int hw = (int)(i % (H * W)); long nc = i / (H * W);
    int c = (int)(nc % C), n = (int)(nc / C);
    y[i] = x[((long)n * H * W + hw) * C + c];
}
__kernel void f32_nchw2nhwc(__global const float* x, __global float* y, int N, int C, int H, int W) {
    long i = get_global_id(0);
    long total = (long)N * C * H * W;
    if (i >= total) return;
    int hw = (int)(i % (H * W)); long nc = i / (H * W);
    int c = (int)(nc % C), n = (int)(nc / C);
    y[((long)n * H * W + hw) * C + c] = x[i];
}
// ---- 逐元素 ----
__kernel void f32_add(__global const float* a, __global const float* b, __global float* y, int n) {
    int i = get_global_id(0);
    if (i < n) y[i] = a[i] + b[i];
}
__kernel void f32_add_inplace(__global float* a, __global const float* b, int n) {
    int i = get_global_id(0);
    if (i < n) a[i] = a[i] + b[i];
}
__kernel void f32_scale(__global float* x, float s, int n) {
    int i = get_global_id(0);
    if (i < n) x[i] = x[i] * s;
}
__kernel void f32_scale_add(__global float* dst, __global const float* src, float s, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] += src[i] * s;
}
__kernel void f32_add_row(__global float* y, __global const float* b, int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    y[i] += b[i % cols];
}
__kernel void f32_add_chan(__global float* x, __global const float* v, int N, int C, int HW) {
    long i = get_global_id(0);
    long total = (long)N * C * HW;
    if (i >= total) return;
    long nc = i / HW;
    int c = (int)(nc % C), n = (int)(nc / C);
    x[i] += v[n * C + c];
}
__kernel void f32_colsum_rows(__global const float* y, __global float* out, int rows, int cols) {
    int c = get_global_id(0);
    if (c >= cols) return;
    float acc = 0.f;
    for (int r = 0; r < rows; ++r) acc += y[(long)r * cols + c];
    out[c] = acc;
}
__kernel void f32_colsum_axis2(__global const float* y, __global float* out, int N, int C, int HW) {
    long i = get_global_id(0);
    if (i >= (long)N * C) return;
    long n = i / C, c = i % C;
    float acc = 0.f;
    for (int k = 0; k < HW; ++k) acc += y[(n * C + c) * HW + k];
    out[i] = acc;
}
// ---- SiLU ----
__kernel void f32_silu(__global const float* x, __global float* y, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = x[i];
    y[i] = v / (1.f + exp(-v));
}
__kernel void f32_silu_bwd(__global const float* dy, __global const float* x, __global float* dx, int n) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = x[i];
    float s = 1.f / (1.f + exp(-v));
    dx[i] = dy[i] * (s * (1.f + v * (1.f - s)));
}
// ---- GroupNorm（一行一个 workgroup，行长 = (C/G)*HW）----
__kernel void f32_gn_stats(__global const float* x, __global float* mean, __global float* rstd,
                           int rows, int cols, float eps) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    __local float b2[256];
    float s = 0.f, s2 = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float v = x[(long)r * cols + i];
        s += v; s2 += v * v;
    }
    b1[lid] = s; b2[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) { b1[lid] += b1[lid + off]; b2[lid] += b2[lid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float m = b1[0] / cols;
    float var = b2[0] / cols - m * m;
    mean[r] = m;
    rstd[r] = rsqrt(var + eps);
}
__kernel void f32_gn_apply(__global const float* x, __global const float* mean, __global const float* rstd,
                           __global const float* gamma, __global const float* beta,
                           __global float* y, int N, int C, int HW, int G) {
    long i = get_global_id(0);
    long total = (long)N * C * HW;
    if (i >= total) return;
    int cg = (int)((i / HW) % C);
    int g = cg / (C / G);
    long row = ((i / HW) / C) * G + g;
    y[i] = (x[i] - mean[row]) * rstd[row] * gamma[cg] + beta[cg];
}
__kernel void f32_gn_bwd(__global const float* dy, __global const float* x,
                         __global const float* mean, __global const float* rstd,
                         __global const float* gamma, __global float* dx,
                         int N, int C, int HW, int G, int cols) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    __local float b2[256];
    float a = 0.f, bb = 0.f;
    int cbase = (r % G) * (C / G);
    int cg = C / G;
    float m_r = mean[r], rs_r = rstd[r];
    // ★ 外层按通道、内层按像素：消掉每元素的 i/HW 与 i%HW（整数除法很贵）
    for (int cc = 0; cc < cg; ++cc) {
        long cbase_i = ((long)(r / G) * C + cbase + cc) * HW;
        float gm = gamma[cbase + cc];
        for (int j = lid; j < HW; j += lsz) {
            long idx = cbase_i + j;
            float g = dy[idx] * gm;
            float nv = (x[idx] - m_r) * rs_r;
            a += g; bb += g * nv;
        }
    }
    b1[lid] = a; b2[lid] = bb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) { b1[lid] += b1[lid + off]; b2[lid] += b2[lid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float ma = b1[0] / cols, mb = b2[0] / cols;
    for (int cc = 0; cc < cg; ++cc) {
        long cbase_i = ((long)(r / G) * C + cbase + cc) * HW;
        float gm = gamma[cbase + cc];
        for (int j = lid; j < HW; j += lsz) {
            long idx = cbase_i + j;
            float g = dy[idx] * gm;
            float nv = (x[idx] - m_r) * rs_r;
            dx[idx] = rs_r * (g - ma - nv * mb);
        }
    }
}
// GroupNorm 反向的 local-memory 版：把 g 与 nv 留在本地存储里，
// 省掉第二遍对 dy / x 的重读（cols 小到能装进 32 KB 时用；否则回落两遍版）
__kernel void f32_gn_bwd_loc(__global const float* dy, __global const float* x,
                             __global const float* mean, __global const float* rstd,
                             __global const float* gamma, __global float* dx,
                             int N, int C, int HW, int G, int cols) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float lg[3072];
    __local float lv[3072];
    __local float b1[256];
    __local float b2[256];
    int cbase = (r % G) * (C / G);
    int cg = C / G;
    float m_r = mean[r], rs_r = rstd[r];
    float a = 0.f, bb = 0.f;
    for (int cc = 0; cc < cg; ++cc) {
        long cbase_i = ((long)(r / G) * C + cbase + cc) * HW;
        float gm = gamma[cbase + cc];
        for (int j = lid; j < HW; j += lsz) {
            long idx = cbase_i + j;
            int t = cc * HW + j;
            float g = dy[idx] * gm;
            float nv = (x[idx] - m_r) * rs_r;
            lg[t] = g; lv[t] = nv;
            a += g; bb += g * nv;
        }
    }
    b1[lid] = a; b2[lid] = bb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) { b1[lid] += b1[lid + off]; b2[lid] += b2[lid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float ma = b1[0] / cols, mb = b2[0] / cols;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int cc = 0; cc < cg; ++cc) {
        long cbase_i = ((long)(r / G) * C + cbase + cc) * HW;
        for (int j = lid; j < HW; j += lsz) {
            int t = cc * HW + j;
            dx[cbase_i + j] = rs_r * (lg[t] - ma - lv[t] * mb);
        }
    }
}
// ---- LayerNorm ----
__kernel void f32_ln_stats(__global const float* x, __global float* mean, __global float* rstd,
                           int rows, int cols, float eps) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    __local float b2[256];
    float s = 0.f, s2 = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float v = x[(long)r * cols + i];
        s += v; s2 += v * v;
    }
    b1[lid] = s; b2[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) { b1[lid] += b1[lid + off]; b2[lid] += b2[lid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float m = b1[0] / cols;
    mean[r] = m;
    rstd[r] = rsqrt(b2[0] / cols - m * m + eps);
}
__kernel void f32_ln_apply(__global const float* x, __global const float* w, __global const float* b,
                           __global const float* mean, __global const float* rstd,
                           __global float* y, int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    y[i] = (x[i] - mean[r]) * rstd[r] * w[c] + b[c];
}
__kernel void f32_ln_bwd(__global const float* dy, __global const float* x,
                         __global const float* w, __global const float* mean, __global const float* rstd,
                         __global float* dx, int rows, int cols) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    __local float b2[256];
    float a = 0.f, bb = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float g = dy[(long)r * cols + i] * w[i];
        float nv = (x[(long)r * cols + i] - mean[r]) * rstd[r];
        a += g; bb += g * nv;
    }
    b1[lid] = a; b2[lid] = bb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) { b1[lid] += b1[lid + off]; b2[lid] += b2[lid + off]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float ma = b1[0] / cols, mb = b2[0] / cols;
    for (int i = lid; i < cols; i += lsz) {
        float g = dy[(long)r * cols + i] * w[i];
        float nv = (x[(long)r * cols + i] - mean[r]) * rstd[r];
        dx[(long)r * cols + i] = rstd[r] * (g - ma - nv * mb);
    }
}
// ---- GEGLU ----
__kernel void f32_geglu(__global const float* p, __global float* y, int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    float x1 = p[(long)r * 2 * cols + c];
    float g = p[(long)r * 2 * cols + cols + c];
    float gc = 0.7978845608f * (g + 0.044715f * g * g * g);
    y[i] = x1 * 0.5f * g * (1.f + tanh(gc));
}
__kernel void f32_geglu_bwd(__global const float* dy, __global const float* p, __global float* dp,
                            int rows, int cols) {
    long i = get_global_id(0);
    if (i >= (long)rows * cols) return;
    int r = (int)(i / cols), c = (int)(i % cols);
    float x1 = p[(long)r * 2 * cols + c];
    float g = p[(long)r * 2 * cols + cols + c];
    float gc = 0.7978845608f * (g + 0.044715f * g * g * g);
    float t = tanh(gc);
    float s = 0.5f * g * (1.f + t);
    float dg = 0.5f * (1.f + t) + 0.5f * g * (1.f - t * t) * 0.7978845608f * (1.f + 3.f * 0.044715f * g * g);
    float d = dy[i];
    dp[(long)r * 2 * cols + c] = d * s;
    dp[(long)r * 2 * cols + cols + c] = d * x1 * dg;
}
// ---- softmax（行）----
__kernel void f32_softmax(__global const float* s, __global float* p, int rows, int cols, float scale) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    float mx = -1e30f;
    for (int i = lid; i < cols; i += lsz) mx = fmax(mx, s[(long)r * cols + i] * scale);
    b1[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] = fmax(b1[lid], b1[lid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float m = b1[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float e = exp(s[(long)r * cols + i] * scale - m);
        p[(long)r * cols + i] = e;
        sum += e;
    }
    b1[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] += b1[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.f / b1[0];
    for (int i = lid; i < cols; i += lsz) p[(long)r * cols + i] *= inv;
}
__kernel void f32_softmax_bwd(__global const float* p, __global const float* dp,
                              __global float* ds, int rows, int cols) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    float acc = 0.f;
    for (int i = lid; i < cols; i += lsz) acc += dp[(long)r * cols + i] * p[(long)r * cols + i];
    b1[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] += b1[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float s = b1[0];
    for (int i = lid; i < cols; i += lsz) {
        float pv = p[(long)r * cols + i];
        ds[(long)r * cols + i] = pv * (dp[(long)r * cols + i] - s);
    }
}
__kernel void f32_softmax_bwd_s(__global const float* p, __global const float* dp,
                                __global float* ds, int rows, int cols, float scale) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    float acc = 0.f;
    for (int i = lid; i < cols; i += lsz) acc += dp[(long)r * cols + i] * p[(long)r * cols + i];
    b1[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] += b1[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float s = b1[0];
    for (int i = lid; i < cols; i += lsz) {
        float pv = p[(long)r * cols + i];
        ds[(long)r * cols + i] = scale * pv * (dp[(long)r * cols + i] - s);
    }
}
// softmax 反向的**就地**版：把 ds 写回 dp 的缓冲，省一块 T×T（T=4096 时那是 537 MB）
__kernel void f32_softmax_bwd_inplace(__global const float* p, __global float* dp,
                                      int rows, int cols, float scale) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    float acc = 0.f;
    for (int i = lid; i < cols; i += lsz) acc += (float)dp[(long)r * cols + i] * p[(long)r * cols + i];
    b1[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] += b1[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float s = b1[0];
    for (int i = lid; i < cols; i += lsz) {
        float pv = p[(long)r * cols + i];
        dp[(long)r * cols + i] = scale * pv * ((float)dp[(long)r * cols + i] - s);
    }
}
// ---- head 切分 ----
__kernel void f32_split_heads(__global const float* x, __global float* y,
                              int N, int T, int heads, int dh) {
    long i = get_global_id(0);
    if (i >= (long)N * heads * T * dh) return;
    int d = (int)(i % dh); long t = i / dh;
    int ti = (int)(t % T); long nh = t / T;
    int n = (int)(nh / heads), hh = (int)(nh % heads);
    y[i] = x[((long)n * T + ti) * (heads * dh) + hh * dh + d];
}
__kernel void f32_merge_heads(__global const float* x, __global float* y,
                              int N, int T, int heads, int dh) {
    long i = get_global_id(0);
    if (i >= (long)N * heads * T * dh) return;
    int d = (int)(i % dh); long t = i / dh;
    int ti = (int)(t % T); long nh = t / T;
    int n = (int)(nh / heads), hh = (int)(nh % heads);
    y[((long)n * T + ti) * (heads * dh) + hh * dh + d] = x[i];
}
// ---- 通道拼接/拆分 ----
__kernel void f32_cat2(__global const float* a, __global const float* b, __global float* y,
                       int N, int C1, int C2, int HW) {
    long i = get_global_id(0);
    if (i >= (long)N * (C1 + C2) * HW) return;
    int hw = (int)(i % HW); long t = i / HW;
    int c = (int)(t % (C1 + C2)); long n = t / (C1 + C2);
    if (c < C1) y[i] = a[(n * C1 + c) * (long)HW + hw];
    else        y[i] = b[(n * C2 + (c - C1)) * (long)HW + hw];
}
__kernel void f32_split2(__global const float* y, __global float* a, __global float* b,
                         int N, int C1, int C2, int HW) {
    long i = get_global_id(0);
    if (i >= (long)N * (C1 + C2) * HW) return;
    int hw = (int)(i % HW); long t = i / HW;
    int c = (int)(t % (C1 + C2)); long n = t / (C1 + C2);
    if (c < C1) a[(n * C1 + c) * (long)HW + hw] = y[i];
    else        b[(n * C2 + (c - C1)) * (long)HW + hw] = y[i];
}
// ---- 上/下采样 ----
__kernel void f32_upsample2(__global const float* src, __global float* dst, int N, int C, int H, int W) {
    long i = get_global_id(0);
    int H2 = H * 2, W2 = W * 2;
    if (i >= (long)N * C * H2 * W2) return;
    int w2 = (int)(i % W2); long t = i / W2;
    int h2 = (int)(t % H2); long nc = t / H2;
    dst[i] = src[nc * (long)H * W + (long)(h2 >> 1) * W + (w2 >> 1)];
}
__kernel void f32_downsample2(__global const float* src, __global float* dst, int N, int C, int H, int W) {
    long i = get_global_id(0);
    if (i >= (long)N * C * H * W) return;
    int w = (int)(i % W); long t = i / W;
    int h = (int)(t % H); long nc = t / H;
    long base = nc * (long)(H * 2) * (W * 2);
    int W2 = W * 2;
    float acc = 0.f;
    for (int dh = 0; dh < 2; ++dh)
        for (int dw = 0; dw < 2; ++dw)
            acc += src[base + (long)(h * 2 + dh) * W2 + (w * 2 + dw)];
    dst[i] = acc;
}
// ---- timestep ----
__kernel void f32_timestep(__global const float* t, __global float* out, int rows, int dim) {
    int r = get_global_id(0), i = get_global_id(1);
    int nh = dim / 2;
    if (r >= rows || i >= nh) return;
    float f = exp(-log(10000.0f) * (float)i / (float)nh);
    float a = t[r] * f;
    out[r * dim + i] = cos(a);
    out[r * dim + nh + i] = sin(a);
}
"""


def _grid(n, lsz=128):
    return ((int(n) + lsz - 1) // lsz * lsz,)


class F32(object):
    """fp32 计算环境：内核 + Sgemm 包装。"""

    def __init__(self, dev):
        self.dev = dev
        import pyopencl as cl
        prog = cl.Program(dev.ctx, KSRC).build()
        self.k = {n: getattr(prog, n) for n in KSRC and [
            'f32_im2col', 'f32_col2im', 'f32_nhwc2nchw', 'f32_nchw2nhwc', 'f32_add',
            'f32_add_inplace', 'f32_scale', 'f32_scale_add', 'f32_add_row', 'f32_add_chan',
            'f32_colsum_rows', 'f32_colsum_axis2', 'f32_silu', 'f32_silu_bwd',
            'f32_gn_stats', 'f32_gn_apply', 'f32_gn_bwd', 'f32_gn_bwd_loc', 'f32_ln_stats', 'f32_ln_apply',
            'f32_ln_bwd', 'f32_geglu', 'f32_geglu_bwd', 'f32_softmax', 'f32_softmax_bwd',
            'f32_softmax_bwd_s', 'f32_softmax_bwd_inplace', 'f32_split_heads', 'f32_merge_heads', 'f32_cat2', 'f32_split2', 'f32_upsample2',
            'f32_downsample2', 'f32_timestep']}
        # Sgemm 的 ctypes 签名（alpha 第 6、beta 第 13）
        ha = list(A.bl.CLBlastHgemm.argtypes)
        ha[6] = ctypes.c_float
        ha[13] = ctypes.c_float
        A.bl.CLBlastSgemm.argtypes = ha
        # batched 版 23 个参数，显式列出来（按位盲插会错位）
        u = ctypes.c_ulonglong
        vp = ha[17]        # 复用单发版里已验证的 queue/event 类型
        A.bl.CLBlastSgemmStridedBatched.argtypes = [
            ctypes.c_long, ctypes.c_long, ctypes.c_long,      # layout, transA, transB
            u, u, u,                                          # m, n, k
            ctypes.c_float,                                   # alpha
            ctypes.c_void_p, u, u, u,                         # a, a_off, a_ld, a_stride
            ctypes.c_void_p, u, u, u,                         # b, b_off, b_ld, b_stride
            ctypes.c_float,                                   # beta
            ctypes.c_void_p, u, u, u,                         # c, c_off, c_ld, c_stride
            u,                                                # batch_count
            vp, vp,                                           # queue, event
        ]

    # ---- GEMM ----
    def _gemm(self, ta, tb, a, b, c, m, n, k):
        cv = lambda buf: ctypes.c_void_p(int(buf.int_ptr))        # noqa: E731
        # 行主序 leading dim：A(m,k)->k / A(k,m)->m ；B(k,n)->n / B(n,k)->k
        a_ld = k if ta == 'no' else m
        b_ld = n if tb == 'no' else k
        args = (A.ROW, A.YES if ta == 'yes' else A.NO,
                A.YES if tb == 'yes' else A.NO, m, n, k, 1.0,
                cv(a), 0, a_ld,
                cv(b), 0, b_ld,
                0.0,
                cv(c), 0, n,
                A.QP, None)
        rc = A.bl.CLBlastSgemm(*args)
        if rc != 0:
            raise RuntimeError('sgemm rc=%d %dx%dx%d' % (rc, m, n, k))

    def gemm_batched(self, ta, tb, a, b, c, m, n, k, batch):
        """批量 GEMM：C[i] = op(A[i])·op(B[i])，A/B/C 各连续排布 batch 份。"""
        cv = lambda buf: ctypes.c_void_p(int(buf.int_ptr))          # noqa: E731
        a_ld = k if ta == 'no' else m
        b_ld = n if tb == 'no' else k
        a_st = (m * k if ta == 'no' else k * m)
        b_st = (k * n if tb == 'no' else n * k)
        c_st = m * n
        args = (A.ROW, A.YES if ta == 'yes' else A.NO, A.YES if tb == 'yes' else A.NO,
                m, n, k, 1.0,
                cv(a), 0, a_ld, a_st,
                cv(b), 0, b_ld, b_st,
                0.0,
                cv(c), 0, n, c_st,
                int(batch), A.QP, None)
        rc = A.bl.CLBlastSgemmStridedBatched(*args)
        if rc != 0:
            raise RuntimeError('sgemm_batched rc=%d %dx%dx%d x%d' % (rc, m, n, k, batch))

    def gemm_nn(self, a, b, c, m, n, k):
        """C(m,n) = A(m,k)·B(k,n)"""
        self._gemm('no', 'no', a, b, c, m, n, k)

    def gemm_nt(self, a, b, c, m, n, k):
        """C(m,n) = A(m,k)·B(n,k)ᵀ"""
        self._gemm('no', 'yes', a, b, c, m, n, k)

    def gemm_tn(self, a, b, c, m, n, k):
        """C(m,n) = A(k,m)ᵀ·B(k,n)"""
        self._gemm('yes', 'no', a, b, c, m, n, k)

    # ---- 便捷 ----
    def buf_half(self, n_half):
        return self.dev.buf(int(n_half) * 4)

    def up(self, arr):
        return self.dev.up(np.ascontiguousarray(arr, dtype=np.float32))

    def down(self, buf, shape):
        return self.dev.down(buf, shape, np.float32)

    def conv_fwd(self, x, wT, b, N, Cin, H, W, Cout, K=3, stride=1, pad=1,
                 keep_cols=True):
        """keep_cols=False 时省掉 cols（反向再重算），显著降低峰值。"""
        d, k = self.dev, self.k
        OH = (H + 2 * pad - K) // stride + 1
        OW = (W + 2 * pad - K) // stride + 1
        M = N * OH * OW
        KK = Cin * K * K
        cols = d.buf(M * KK * 4)
        k['f32_im2col'](d.q, (M * KK,), None, x, cols, np.int32(N), np.int32(Cin),
                        np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                        np.int32(stride), np.int32(pad), np.int32(KK))
        y = d.buf(M * Cout * 4)
        self.gemm_tn(cols, wT, y, M, Cout, KK)
        if not keep_cols:
            d.q.finish()          # col2im/im2col 是异步的，先等 GEMM 读完
            d.release(cols)
            cols = None
        if b is not None:
            k['f32_add_row'](d.q, _grid(M * Cout), None, y, b, np.int32(M), np.int32(Cout))
        return y, cols, (M, KK, OH, OW)
