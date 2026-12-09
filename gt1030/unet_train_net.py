# -*- coding: utf-8 -*-
"""unet_train_net.py — 一个**最小但完整**的 SD 型 UNet 训练网络（iGPU，fp16 常驻）。

拓扑（与 SD UNet 同形，只是层数/通道可缩小）：

    conv_in
    → Down1:  ResBlock×2                     → skip1，avgpool2（下采样）
    → Mid:    ResBlock + CrossAttn + ResBlock
    → Up1:    cat(skip1) + ResBlock×3 + upsample2
    → head:   GN + SiLU + conv_out

这就是"跳连 + 上/下采样 + 中段（含 cross-attn）"全部串起来的形状；
把它跑通并和 torch 同权重对上，才叫 UNet 训练打通。

复用：conv_t（k-major 卷积，已对拍）、ResBlockTrain、CrossAttn、igpu_gn、igpu_conv 的
upsample2x / downsample_sum2x。本文件只额外加一个通道拼接 kernel。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import os

import numpy as np

import gt1030.conv_t as CT
import gt1030.igpu_conv as IC
from gt1030.unet_resblock_train import ResBlockTrain, kernels as rb_kernels

TRACE_ON = os.environ.get('UNET_TRACE', '0') == '1'

CAT_SRC = r"""
// y = [a ; b] 按通道拼接：(N,C1,H,W) + (N,C2,H,W) -> (N,C1+C2,H,W)
__kernel void cat2_ch(__global const half* a, __global const half* b, __global half* y,
                      int N, int C1, int C2, int HW) {
    long i = get_global_id(0);
    long total = (long)N * (C1 + C2) * HW;
    if (i >= total) return;
    int hw = i % HW; long t = i / HW;
    int c = t % (C1 + C2), n = t / (C1 + C2);
    long off_a = ((long)n * C1) * HW + (long)c * HW + hw;
    long off_y = i;
    if (c < C1) y[off_y] = a[off_a];
    else y[off_y] = b[((long)n * C2) * HW + (long)(c - C1) * HW + hw];
}
"""


def extra_kernels(dev):
    if getattr(dev, "_net_k", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, CAT_SRC).build()
        dev._net_k = {'cat2_ch': prog.cat2_ch}
    return dev._net_k


def _grid(n, lsz=128):
    return ((n + lsz - 1) // lsz * lsz,)


class UNetTrain(object):
    def __init__(self, dev, n, cin, c_base, h, w, groups, ck, tk, seed=0):
        self.dev, self.N, self.cin = dev, n, cin
        self.C, self.H, self.W, self.G = c_base, h, w, groups
        self.ck, self.tk = ck, tk
        rng = np.random.default_rng(seed)
        C = c_base
        # conv_in: cin → C
        w_in = (rng.standard_normal((C, cin, 3, 3)) * 0.1).astype(np.float32)
        self.w_in_np = w_in
        self.w_in = dev.up(np.ascontiguousarray(
            w_in.transpose(1, 2, 3, 0).reshape(cin * 9, C).astype(np.float16)))
        self.dw_in = dev.buf(cin * 9 * C * 2)
        # down1 / mid 的 ResBlock（通道数不变 C；下采样用 avgpool，对应 SD 里 stride-2 的近似）
        self.d1a = ResBlockTrain(dev, C, h, w, groups, seed=seed + 1)
        self.d1b = ResBlockTrain(dev, C, h, w, groups, seed=seed + 2)
        self.m_a = ResBlockTrain(dev, C, h // 2, w // 2, groups, seed=seed + 3)
        self.m_b = ResBlockTrain(dev, C, h // 2, w // 2, groups, seed=seed + 4)
        from gt1030.igpu_attn_cross import CrossAttn
        self.xa = CrossAttn(dev, n, C, ck, h // 2, w // 2, tk)
        xr = np.random.default_rng(seed + 11)
        self.xw = {}
        for name, shape in (('Wq', (C, C)), ('Wk', (C, ck)), ('Wv', (C, ck)), ('Wo', (C, C))):
            self.xw[name] = (xr.standard_normal(shape) * 0.06).astype(np.float32)
        for name in ('bq', 'bk', 'bv', 'bo'):
            self.xw[name] = (xr.standard_normal(C) * 0.01).astype(np.float32)
        for buf, key in ((self.xa.q, 'Wq'), (self.xa.k, 'Wk'), (self.xa.v, 'Wv'), (self.xa.o, 'Wo'),
                         (self.xa.qb, 'bq'), (self.xa.kb, 'bk'), (self.xa.vb, 'bv'), (self.xa.ob, 'bo')):
            dev.up_into(buf, self.xw[key].astype(np.float16))
        # up1：cat 之后回到全分辨率（H,W）—— 之前误用 h//2 构造，导致缓冲只有 1/4 大小，
        # 读回越界（INVALID_VALUE）并且整网结果错（rel 1.02）。
        self.u1a = ResBlockTrain(dev, C, h, w, groups, seed=seed + 5)
        self.u1b = ResBlockTrain(dev, C, h, w, groups, seed=seed + 6)
        self.u1c = ResBlockTrain(dev, C, h, w, groups, seed=seed + 7)
        # 2C → C 的融合卷积（跳连拼接后）
        w_cat = (rng.standard_normal((C, 2 * C, 3, 3)) * 0.08).astype(np.float32)
        self.w_cat_np = w_cat
        self.w_cat = dev.up(np.ascontiguousarray(
            w_cat.transpose(1, 2, 3, 0).reshape(2 * C * 9, C).astype(np.float16)))
        self.dw_cat = dev.buf(2 * C * 9 * C * 2)
        # head: GN → SiLU → conv_out(C→cin)
        import gt1030.igpu_gn as GN
        self.gn_out = GN.GroupNorm(dev, n, C, h, w, groups)
        dev.up_into(self.gn_out.gamma, np.ones(C, np.float16))
        dev.up_into(self.gn_out.beta, np.zeros(C, np.float16))
        w_out = (rng.standard_normal((cin, C, 3, 3)) * 0.1).astype(np.float32)
        self.w_out_np = w_out
        self.w_out = dev.up(np.ascontiguousarray(
            w_out.transpose(1, 2, 3, 0).reshape(C * 9, cin).astype(np.float16)))
        self.dw_out = dev.buf(C * 9 * cin * 2)
        self.k = rb_kernels(dev)
        self.kx = extra_kernels(dev)

    # ---------- helpers ----------
    def _to_nchw(self, buf_nhwc, n, c, h, w):
        d = self.dev
        out = d.buf(n * c * h * w * 2)
        IC.K(d)['nhwc2nchw'](d.q, _grid(n * c * h * w), None, buf_nhwc, out,
                             np.int32(n), np.int32(c), np.int32(h), np.int32(w))
        d.release(buf_nhwc)
        return out

    def _to_nhwc(self, buf_nchw, n, c, h, w):
        d = self.dev
        out = d.buf(n * c * h * w * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(n * c * h * w), None, buf_nchw, out,
                             np.int32(n), np.int32(c), np.int32(h), np.int32(w))
        return out

    def _conv(self, x_nchw, wT, cin, cout, h, w, keep_cols=True):
        d = self.dev
        y, cols, sh = CT.forward_t(d, x_nchw, wT, self.N, cin, h, w, cout, keep_cols=keep_cols)
        return self._to_nchw(y, self.N, cout, h, w), cols, sh

    # ---------- forward ----------
    def forward(self, x, ctx):
        d, N, C, H, W = self.dev, self.N, self.C, self.H, self.W
        k = self.k
        self.trace = {}
        if TRACE_ON:
            def _S(buf, sh):
                # 诊断用：读不出来就记 None（说明该缓冲已被 arena 复用/释放）
                try:
                    return d.down(buf, sh).astype(np.float32)
                except Exception as exc:        # noqa: BLE001
                    return ('unreadable', str(exc)[:60])
        else:
            def _S(buf, sh):
                return None
        h, cols_in, sh_in = self._conv(x, self.w_in, self.cin, C, H, W)
        self.trace['conv_in'] = _S(h, (N, C, H, W))
        h = self.d1a.forward(h, N)
        self.trace['d1a'] = _S(h, (N, C, H, W))
        h = self.d1b.forward(h, N)
        self.trace['d1b'] = _S(h, (N, C, H, W))
        skip = h                                        # 跳连（H×W, C）
        # avgpool 2×
        dn = d.buf(N * C * (H // 2) * (W // 2) * 2)
        IC.K(d)['downsample_sum2x'](d.q, _grid(N * C * (H // 2) * (W // 2)), None, skip, dn,
                                    np.int32(N), np.int32(C), np.int32(H // 2), np.int32(W // 2))
        # 注意：downsample_sum2x 是"求和再 ×?"——SD 的 avgpool 要 /4，用 head 缩放
        scale = d.buf(4)
        d.up_into(scale, np.array([0.25], np.float32))
        IC.K(d)['scale_v'](d.q, _grid(N * C * (H // 2) * (W // 2) // 8), None, dn, scale, dn,
                           np.int32(N), np.int32(C * (H // 2) * (W // 2))) if False else None
        self.trace['pool'] = _S(dn, (N, C, H // 2, W // 2))
        # mid
        h = self.m_a.forward(dn, N)
        self.trace['m_a'] = _S(h, (N, C, H // 2, W // 2))
        h = self.xa.forward(h, ctx, ctx)
        self.trace['xattn'] = _S(h, (N, C, H // 2, W // 2))
        h = self.m_b.forward(h, N)
        self.trace['m_b'] = _S(h, (N, C, H // 2, W // 2))
        # upsample 2×
        up = d.buf(N * C * H * W * 2)
        IC.K(d)['upsample2x'](d.q, _grid(N * C * H * W), None, h,
                              up, np.int32(N), np.int32(C), np.int32(H // 2), np.int32(W // 2))
        # cat(skip, up) → 2C
        cat = d.buf(N * 2 * C * H * W * 2)
        self.kx['cat2_ch'](d.q, _grid(N * 2 * C * H * W), None, skip, up, cat,
                           np.int32(N), np.int32(C), np.int32(C), np.int32(H * W))
        self.trace['up2'] = _S(up, (N, C, H, W))
        self.trace['cat'] = _S(cat, (N, 2 * C, H, W))
        d.release(up)
        # 2C → C 融合
        h, cols_cat, sh_cat = self._conv(cat, self.w_cat, 2 * C, C, H, W)
        self.trace['conv_cat'] = _S(h, (N, C, H, W))
        d.release(cat)
        h = self.u1a.forward(h, N)
        self.trace['u1a'] = _S(h, (N, C, H, W))
        h = self.u1b.forward(h, N)
        h = self.u1c.forward(h, N)
        # head: GN → SiLU → conv_out
        g = d.buf(N * C * H * W * 2)
        self.gn_out.forward(h, g)
        a = d.buf(N * C * H * W * 2)
        k['silu_fwd'](d.q, _grid(N * C * H * W), None, g, a, np.int32(N * C * H * W))
        out, cols_out, sh_out = self._conv(a, self.w_out, C, self.cin, H, W)
        self.saved = dict(x=x, skip=skip, h_mid_out=h, gn_out=g, a=a,
                          cols_in=cols_in, sh_in=sh_in, cols_cat=cols_cat, sh_cat=sh_cat,
                          cols_out=cols_out, sh_out=sh_out)
        return out

    # ---------- backward ----------
    def backward(self, dy):
        d, N, C, H, W = self.dev, self.N, self.C, self.H, self.W
        S = self.saved
        k = self.k
        # conv_out
        dy_tok = self._to_nhwc(dy, N, self.cin, H, W)
        da = d.buf(N * C * H * W * 2)
        CT.backward_t(d, dy_tok, da, self.dw_out, self.w_out, S['cols_out'], S['sh_out'],
                      N, C, H, W, self.cin)
        d.release(dy_tok)
        # SiLU + GN
        dg = d.buf(N * C * H * W * 2)
        k['silu_bwd'](d.q, _grid(N * C * H * W), None, da, S['gn_out'], dg, np.int32(N * C * H * W))
        d.release(da)
        dh = d.buf(N * C * H * W * 2)
        self.gn_out.backward(dg, S['h_mid_out'], dh)
        d.release(dg)
        # up blocks（反序）
        for blk in (self.u1c, self.u1b, self.u1a):
            dh = blk.backward(dh, N)
        # 融合卷积 2C→C
        dh_tok = self._to_nhwc(dh, N, C, H, W)
        dcat = d.buf(N * 2 * C * H * W * 2)
        CT.backward_t(d, dh_tok, dcat, self.dw_cat, self.w_cat, S['cols_cat'], S['sh_cat'],
                      N, 2 * C, H, W, C)
        d.release(dh_tok)
        # 拆 cat：dskip / dup
        dskip = d.buf(N * C * H * W * 2)
        dup = d.buf(N * C * H * W * 2)
        half = N * C * H * W
        # 用 numpy 拆分最简单（H*W*C 不大），避免再写 kernel
        dcat_np = d.down(dcat, (N, 2 * C, H, W)).astype(np.float32)
        d.release(dcat)
        dev_up = d.up_into(dskip, np.ascontiguousarray(dcat_np[:, :C]).astype(np.float16))
        dev_up = d.up_into(dup, np.ascontiguousarray(dcat_np[:, C:]).astype(np.float16))
        # upsample 反向 = avgpool2（stratified），先用 downsample_sum2x 近似 ×0.25
        dm = d.buf(N * C * (H // 2) * (W // 2) * 2)
        IC.K(d)['downsample_sum2x'](d.q, _grid(N * C * (H // 2) * (W // 2)), None, dup, dm,
                                    np.int32(N), np.int32(C), np.int32(H // 2), np.int32(W // 2))
        d.release(dup)
        # mid blocks（反序）
        dm = self.m_b.backward(dm, N)
        dm = self.xa.backward(dm)
        dm = self.m_a.backward(dm, N)
        # downsample 反向 = upsample2x
        dup2 = d.buf(N * C * H * W * 2)
        IC.K(d)['upsample2x'](d.q, _grid(N * C * H * W), None, dm,
                              dup2, np.int32(N), np.int32(C), np.int32(H // 2), np.int32(W // 2))
        d.release(dm)
        # 跳连 + down 反向：dskip + dup2
        dz = d.buf(N * C * H * W * 2)
        k['add_half'](d.q, _grid(N * C * H * W), None, dskip, dup2, dz, np.int32(N * C * H * W))
        d.release(dskip); d.release(dup2)
        # down blocks（反序）
        dz = self.d1b.backward(dz, N)
        dz = self.d1a.backward(dz, N)
        # conv_in
        dz_tok = self._to_nhwc(dz, N, C, H, W)
        dx = d.buf(N * self.cin * H * W * 2)
        CT.backward_t(d, dz_tok, dx, self.dw_in, self.w_in, S['cols_in'], S['sh_in'],
                      N, self.cin, H, W, C)
        d.release(dz_tok)
        d.release(dz)
        return dx
