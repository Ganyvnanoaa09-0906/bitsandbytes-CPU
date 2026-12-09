# -*- coding: utf-8 -*-
"""sd_fp32_modules.py — 建立在 sd_fp32 之上的 fp32 模块：conv 反向、GroupNorm、LayerNorm、ResBlock。

先用"真实 SD 权重的 ResBlock"验证 fp32 能不能把逐块误差从 6e-03 压到 ~1e-05。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

from gt1030.sd_fp32 import F32, _grid


def conv_bwd(env, dy, x, wT, cols, shape, N, Cin, H, W, Cout, K=3, stride=1, pad=1):
    """返回 (dx, dwT, db)。dy 是 (M,Cout) 的 token 行主序。

    cols 为 None 时**就地重算 im2col**（x 已经保存给 dW 用了）：
    这样前向不必全程保留 cols —— T=4096 时每块 47 MB，二十来块就是近 1 GB。
    """
    d, k = env.dev, env.k
    M, KK, OH, OW = shape
    if cols is None:
        cols = d.buf(M * KK * 4)
        k['f32_im2col'](d.q, (M * KK,), None, x, cols, np.int32(N), np.int32(Cin),
                        np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                        np.int32(stride), np.int32(pad), np.int32(KK))
    dwT = d.buf(KK * Cout * 4)
    env.gemm_nn(cols, dy, dwT, KK, Cout, M)                 # dW = cols·dy
    db = d.buf(Cout * 4)
    k['f32_colsum_rows'](d.q, (Cout,), None, dy, db, np.int32(M), np.int32(Cout))
    dcols = d.tmp(M * KK * 4)
    env.gemm_nt(wT, dy, dcols, KK, M, Cout)                 # dcols = wT·dyᵀ
    dx = d.buf(N * Cin * H * W * 4)
    k['f32_col2im'](d.q, (N * Cin * H * W,), None, dcols, dx, np.int32(N), np.int32(Cin),
                    np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                    np.int32(stride), np.int32(pad), np.int32(KK))
    d.pool_flush()
    return dx, dwT, db


class GroupNormF32(object):
    def __init__(self, env, N, C, H, W, G, eps=1e-5):
        self.env, self.N, self.C, self.H, self.W, self.G, self.eps = env, N, C, H, W, G, eps
        d = env.dev
        self.gamma = d.up(np.ones(C, np.float32))
        self.beta = d.up(np.zeros(C, np.float32))
        self.dgamma = d.buf(C * 4)
        self.dbeta = d.buf(C * 4)
        self.rows = N * G
        self.cols = (C // G) * H * W
        self.mean = d.buf(self.rows * 4)
        self.rstd = d.buf(self.rows * 4)

    def forward(self, x, out):
        d, k = self.env.dev, self.env.k
        k['f32_gn_stats'](d.q, (self.rows * 256,), (256,), x, self.mean, self.rstd,
                          np.int32(self.rows), np.int32(self.cols), np.float32(self.eps))
        k['f32_gn_apply'](d.q, _grid(self.N * self.C * self.H * self.W), None, x, self.mean,
                          self.rstd, self.gamma, self.beta, out, np.int32(self.N),
                          np.int32(self.C), np.int32(self.H * self.W), np.int32(self.G))
        return out

    def backward(self, dy, x):
        d, k = self.env.dev, self.env.k
        dx = d.buf(self.N * self.C * self.H * self.W * 4)
        # A/B 实测：cols=2560 时单遍版 1.23× 更快；但 cols=1280/640 时 0.72×/0.58×（本地存储吃占位率）
        if 2048 <= self.cols <= 3072:
            k['f32_gn_bwd_loc'](d.q, (self.rows * 256,), (256,), dy, x, self.mean, self.rstd,
                                self.gamma, dx, np.int32(self.N), np.int32(self.C),
                                np.int32(self.H * self.W), np.int32(self.G),
                                np.int32(self.cols))
        else:
            k['f32_gn_bwd'](d.q, (self.rows * 256,), (256,), dy, x, self.mean, self.rstd,
                            self.gamma, dx, np.int32(self.N), np.int32(self.C),
                            np.int32(self.H * self.W), np.int32(self.G), np.int32(self.cols))
        # gamma/beta 的梯度（host 计算，量很小）
        x_np = d.down(x, (self.N * self.C * self.H * self.W,), np.float32)
        dy_np = d.down(dy, (self.N * self.C * self.H * self.W,), np.float32)
        m = d.down(self.mean, (self.rows,), np.float32)
        r = d.down(self.rstd, (self.rows,), np.float32)
        xr = x_np.reshape(self.N, self.C, -1)
        dyr = dy_np.reshape(self.N, self.C, -1)
        m2 = m.reshape(self.N, self.G)
        r2 = r.reshape(self.N, self.G)
        cg = self.C // self.G
        nrm = np.empty_like(xr)
        for g in range(self.G):
            s = slice(g * cg, (g + 1) * cg)
            nrm[:, s, :] = (xr[:, s, :] - m2[:, g][:, None, None]) * r2[:, g][:, None, None]
        d.up_into(self.dgamma, (dyr * nrm).sum(axis=(0, 2)).astype(np.float32))
        d.up_into(self.dbeta, dyr.sum(axis=(0, 2)).astype(np.float32))
        return dx


class ResBlockF32(object):
    """真实 SD 权重的 ResBlock（fp32）：GN→SiLU→Conv→(+time)→GN→SiLU→Conv→+shortcut。"""

    def __init__(self, env, sd, prefix, N, H, W, groups=32, eps=1e-5):
        self.env, self.N, self.H, self.W, self.G, self.eps = env, N, H, W, groups, eps
        g = lambda n: sd[prefix + n].astype(np.float32)                    # noqa: E731
        w1, w2 = g('conv1.weight'), g('conv2.weight')
        self.C, self.Cin = int(w1.shape[0]), int(w1.shape[1])
        self.temb_dim = int(g('time_emb_proj.weight').shape[1])
        km = lambda w: np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(-1, w.shape[0]))  # noqa: E731
        self.w1T = env.up(km(w1))
        self.b1 = env.up(g('conv1.bias'))
        self.w2T = env.up(km(w2))
        self.b2 = env.up(g('conv2.bias'))
        self.wt = env.up(g('time_emb_proj.weight'))
        self.bt = env.up(g('time_emb_proj.bias'))
        self.gn1 = GroupNormF32(env, N, self.Cin, H, W, groups, eps)
        self.gn2 = GroupNormF32(env, N, self.C, H, W, groups, eps)
        env.dev.up_into(self.gn1.gamma, g('norm1.weight'))
        env.dev.up_into(self.gn1.beta, g('norm1.bias'))
        env.dev.up_into(self.gn2.gamma, g('norm2.weight'))
        env.dev.up_into(self.gn2.beta, g('norm2.bias'))
        self.wsc = self.wscT = None
        if self.Cin != self.C:
            w = g('conv_shortcut.weight')
            self.wsc = env.up(np.ascontiguousarray(w.reshape(self.C, self.Cin)))
            self.wscT = env.up(np.ascontiguousarray(
                w.transpose(1, 2, 3, 0).reshape(self.Cin, self.C)))
            self.bsc = env.up(g('conv_shortcut.bias'))

    def forward(self, x, temb):
        env, d, k = self.env, self.env.dev, self.env.k
        N, C, H, W = self.N, self.C, self.H, self.W
        n_in = N * self.Cin * H * W
        h1 = d.buf(n_in * 4)
        self.gn1.forward(x, h1)
        a1 = d.buf(n_in * 4)
        k['f32_silu'](d.q, _grid(n_in), None, h1, a1, np.int32(n_in))
        y1, cols1, sh1 = env.conv_fwd(a1, self.w1T, self.b1, N, self.Cin, H, W, C)
        # time projection
        st = d.buf(N * self.temb_dim * 4)
        k['f32_silu'](d.q, _grid(N * self.temb_dim), None, temb, st, np.int32(N * self.temb_dim))
        tp = d.buf(N * C * 4)
        env.gemm_nt(st, self.wt, tp, N, C, self.temb_dim)
        k['f32_add_row'](d.q, _grid(N * C), None, tp, self.bt, np.int32(N), np.int32(C))
        hh = d.buf(N * C * H * W * 4)
        import pyopencl as cl
        cl.enqueue_copy(d.q, hh, y1)
        k['f32_add_chan'](d.q, _grid(N * C * H * W), None, hh, tp, np.int32(N), np.int32(C),
                          np.int32(H * W))
        h2 = d.buf(N * C * H * W * 4)
        self.gn2.forward(hh, h2)
        a2 = d.buf(N * C * H * W * 4)
        k['f32_silu'](d.q, _grid(N * C * H * W), None, h2, a2, np.int32(N * C * H * W))
        y2, cols2, sh2 = env.conv_fwd(a2, self.w2T, self.b2, N, C, H, W, C)
        if self.Cin != C:
            res, _c, _s = env.conv_fwd(x, self.wscT, self.bsc, N, self.Cin, H, W, C,
                                       K=1, stride=1, pad=0)
        else:
            res = None
        out = d.buf(N * C * H * W * 4)
        if res is None:
            k['f32_add'](d.q, _grid(N * C * H * W), None, y2, x, out, np.int32(N * C * H * W))
        else:
            k['f32_add'](d.q, _grid(N * C * H * W), None, y2, res, out, np.int32(N * C * H * W))
        self.saved = dict(x=x, h1=h1, a1=a1, cols1=cols1, sh1=sh1, hh=hh, h2=h2, a2=a2,
                          cols2=cols2, sh2=sh2, res=res)
        return out

    def backward(self, dy, temb):
        env, d, k = self.env, self.env.dev, self.env.k
        N, C, H, W = self.N, self.C, self.H, self.W
        n_el = N * C * H * W
        S = self.saved
        # conv2 反向
        dy_tok = d.buf(N * H * W * C * 4)
        k['f32_nchw2nhwc'](d.q, _grid(n_el), None, dy, dy_tok, np.int32(N), np.int32(C),
                            np.int32(H), np.int32(W))
        da2, self.dw2T, self.db2 = conv_bwd(env, dy_tok, S['a2'], self.w2T, S['cols2'], S['sh2'],
                                            N, C, H, W, C)
        dh2 = d.buf(n_el * 4)
        k['f32_silu_bwd'](d.q, _grid(n_el), None, da2, S['h2'], dh2, np.int32(n_el))
        dhh = self.gn2.backward(dh2, S['hh'])
        dtp = d.buf(N * C * 4)
        k['f32_colsum_axis2'](d.q, (N * C,), None, dhh, dtp, np.int32(N), np.int32(C),
                              np.int32(H * W))
        # time proj 反向（N 很小，host 即可）
        dtp_np = d.down(dtp, (N, C), np.float32)
        wt_np = d.down(self.wt, (C, self.temb_dim), np.float32)
        st_buf = d.buf(N * self.temb_dim * 4)
        k['f32_silu'](d.q, _grid(N * self.temb_dim), None, temb, st_buf, np.int32(N * self.temb_dim))
        st_np2 = d.down(st_buf, (N, self.temb_dim), np.float32)
        self.dwt = env.up((dtp_np.T @ st_np2).astype(np.float32))
        dst = env.up((dtp_np @ wt_np).astype(np.float32))
        d.up_into(self.bt, dtp_np.sum(axis=0).astype(np.float32))
        self.dbt = self.bt
        # conv1 反向
        dc1_tok = d.buf(N * H * W * C * 4)
        k['f32_nchw2nhwc'](d.q, _grid(n_el), None, dhh, dc1_tok, np.int32(N), np.int32(C),
                            np.int32(H), np.int32(W))
        n_in = N * self.Cin * H * W
        da1, self.dw1T, self.db1 = conv_bwd(env, dc1_tok, S['a1'], self.w1T, S['cols1'], S['sh1'],
                                             N, self.Cin, H, W, C)
        dh1 = d.buf(n_in * 4)
        k['f32_silu_bwd'](d.q, _grid(n_in), None, da1, S['h1'], dh1, np.int32(n_in))
        dgn1 = self.gn1.backward(dh1, S['x'])
        if self.Cin == C:
            dx = d.buf(n_el * 4)
            k['f32_add'](d.q, _grid(n_el), None, dgn1, dy, dx, np.int32(n_el))
        else:
            dres_tok = d.buf(N * H * W * C * 4)
            k['f32_nchw2nhwc'](d.q, _grid(n_el), None, dy, dres_tok, np.int32(N), np.int32(C),
                                np.int32(H), np.int32(W))
            x_tok = d.buf(N * H * W * self.Cin * 4)
            k['f32_nchw2nhwc'](d.q, _grid(n_in), None, S['x'], x_tok, np.int32(N),
                                np.int32(self.Cin), np.int32(H), np.int32(W))
            self.dsc = d.buf(self.Cin * self.C * 4)
            env.gemm_tn(dres_tok, x_tok, self.dsc, C, self.Cin, N * H * W)
            dxsc_tok = d.buf(N * H * W * self.Cin * 4)
            env.gemm_nn(dres_tok, self.wsc, dxsc_tok, N * H * W, self.Cin, C)
            dxsc = d.buf(n_in * 4)
            k['f32_nhwc2nchw'](d.q, _grid(n_in), None, dxsc_tok, dxsc, np.int32(N),
                                np.int32(self.Cin), np.int32(H), np.int32(W))
            dx = d.buf(n_in * 4)
            k['f32_add'](d.q, _grid(n_in), None, dgn1, dxsc, dx, np.int32(n_in))
        return dx, dst
