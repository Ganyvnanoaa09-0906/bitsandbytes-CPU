# -*- coding: utf-8 -*-
"""sd_blocks.py — 按真实 SD 家族权重实现的基础块（时间步 embedding + ResBlock），带反向。

与之前 `unet_resblock_train.py` 的区别：那个是为了验证"能训练"用随机权重搭的；
这个**吃真实 checkpoint 的权重**，形状与 diffusers 完全一致，逐块与 diffusers 对拍。

包含：
  TimeEmbed    sinusoidal(320) → linear(320→1280) → SiLU → linear(1280→1280)
  ResBlockT    GN→SiLU→Conv1 →(+time_proj) → GN→SiLU→Conv2 → +x
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.conv_t as CT
import gt1030.igpu_gn as GNMOD
import gt1030.igpu_conv as IC
from gt1030.ar_v2_multi import L as GEMM
from gt1030.unet_resblock_train import kernels as rb_kernels

TIMESTEP_SRC = r"""
// diffusers get_timestep_embedding：flip_sin_to_cos=True, freq_shift=0
//   前半 cos(args)，后半 sin(args)，args = t * exp(-ln(10000) * i / (half - shift))
__kernel void timestep_embed(__global const float* t, __global float* out,
                             int rows, int dim) {
    int r = get_global_id(0), i = get_global_id(1);
    int n_half = dim / 2;   // 不能叫 half：那是 OpenCL 的 fp16 类型名
    if (r >= rows || i >= n_half) return;
    float f = exp(-log(10000.0f) * (float)i / (float)n_half);
    float a = t[r] * f;
    out[r * dim + i] = cos(a);
    out[r * dim + n_half + i] = sin(a);
}
// time_proj 结果加到 (rows, C) 上（每行广播）
__kernel void add_row_vec(__global half* hw, __global const half* vec, int rows, int cols) {
    int i = get_global_id(0);
    if (i >= rows * cols) return;
    hw[i] = (half)((float)hw[i] + (float)vec[i % cols]);
}
// (N,C,H,W) 上按 (N,C) 的向量做原地累加（每个样本用自己的那行）
// 注意：早期版本只取了 c、忽略了 n，N>1 时第二个样本会拿到第一个样本的向量。
__kernel void add_chan_vec(__global half* x, __global const half* vec, int N, int C, int HW) {
    long i = get_global_id(0);
    long total = (long)N * C * HW;
    if (i >= total) return;
    long nc = i / HW;
    int c = (int)(nc % C);
    int n = (int)(nc / C);
    x[i] = (half)((float)x[i] + (float)vec[n * C + c]);
}
"""


def kernels(dev):
    if getattr(dev, "_sd_k", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, TIMESTEP_SRC).build()
        base = rb_kernels(dev)
        dev._sd_k = {'timestep_embed': prog.timestep_embed,
                     'add_row_vec': prog.add_row_vec,
                     'add_chan_vec': prog.add_chan_vec,
                     'silu_fwd': base['silu_fwd'], 'silu_bwd': base['silu_bwd'],
                     'add_half': base['add_half']}
    return dev._sd_k


def _grid(n, lsz=128):
    return ((n + lsz - 1) // lsz * lsz,)


def load_tensors(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k).numpy().astype(np.float16) for k in f.keys()}


class TimeEmbed(object):
    """真实权重：linear_1 (1280,320)、linear_2 (1280,1280)。"""

    def __init__(self, dev, sd, prefix='time_embedding.'):
        self.dev = dev
        w1 = sd[prefix + 'linear_1.weight']          # (1280,320) => 输入 320
        self.dim_in = w1.shape[1]
        self.dim_out = sd[prefix + 'linear_2.weight'].shape[0]
        self.w1 = dev.up(w1)                          # (out,in) -> hgemm_nt 直接用
        self.b1 = dev.up(sd[prefix + 'linear_1.bias'])
        self.w2 = dev.up(sd[prefix + 'linear_2.weight'])
        self.b2 = dev.up(sd[prefix + 'linear_2.bias'])
        self.k = kernels(dev)

    def forward(self, t_np):
        """t_np: (N,) float32 timesteps → 返回 (N, dim_out) half buffer。"""
        d = self.dev
        N = t_np.shape[0]
        t = d.up(np.ascontiguousarray(t_np.astype(np.float32)))
        emb = d.buf(N * self.dim_in * 4)
        self.k['timestep_embed'](d.q, (N, self.dim_in // 2), None, t, emb,
                                np.int32(N), np.int32(self.dim_in))
        emb_h = d.buf(N * self.dim_in * 2)
        IC.K(d)['cast_to_half'](d.q, _grid(N * self.dim_in), None, emb, emb_h,
                                np.int32(N * self.dim_in)) \
            if 'cast_to_half' in IC.K(d) else _cast(d, emb, emb_h, N * self.dim_in)
        h1 = d.buf(N * self.dim_out * 2)
        GEMM.hgemm_nt(emb_h, self.w1, h1, N, self.dim_out, self.dim_in)
        self.k['add_row_vec'](d.q, _grid(N * self.dim_out), None, h1, self.b1,
                              np.int32(N), np.int32(self.dim_out))
        a1 = d.buf(N * self.dim_out * 2)
        self.k['silu_fwd'](d.q, _grid(N * self.dim_out), None, h1, a1, np.int32(N * self.dim_out))
        out = d.buf(N * self.dim_out * 2)
        GEMM.hgemm_nt(a1, self.w2, out, N, self.dim_out, self.dim_out)
        self.k['add_row_vec'](d.q, _grid(N * self.dim_out), None, out, self.b2,
                              np.int32(N), np.int32(self.dim_out))
        for b in (t, emb, emb_h, h1, a1):
            d.release(b)
        return out


CAST_SRC = r"""
__kernel void cast_f2h(__global const float* src, __global half* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (half)src[i];
}
"""


def _cast(dev, src_f32, dst_h, n):
    if getattr(dev, "_cast_k", None) is None:
        import pyopencl as cl
        dev._cast_k = cl.Program(dev.ctx, CAST_SRC).build().cast_f2h
    dev._cast_k(dev.q, _grid(n), None, src_f32, dst_h, np.int32(n))
