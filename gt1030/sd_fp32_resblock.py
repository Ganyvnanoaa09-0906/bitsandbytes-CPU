# -*- coding: utf-8 -*-
"""sd_fp32_resblock.py — fp32 ResBlock（真实 SD 权重，NCHW 全程，只有 GEMM 用 token 视图）。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

from gt1030.sd_fp32 import _grid
from gt1030.sd_fp32_modules import GroupNormF32, conv_bwd


class ResBlockF32(object):
    def __init__(self, env, sd, prefix, N, H, W, groups=32, eps=1e-5):
        self.env, self.N, self.H, self.W, self.G, self.eps = env, N, H, W, groups, eps
        g = lambda n: sd[prefix + n].astype(np.float32)                       # noqa: E731
        w1, w2 = g('conv1.weight'), g('conv2.weight')
        self.C, self.Cin = int(w1.shape[0]), int(w1.shape[1])
        self.temb_dim = int(g('time_emb_proj.weight').shape[1])
        km = lambda w: np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(-1, w.shape[0]))  # noqa: E731
        self.w1T, self.b1 = env.up(km(w1)), env.up(g('conv1.bias'))
        self.w2T, self.b2 = env.up(km(w2)), env.up(g('conv2.bias'))
        self.wt, self.bt = env.up(g('time_emb_proj.weight')), env.up(g('time_emb_proj.bias'))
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

    def param_map(self):
        C, Cin = self.C, self.Cin
        m = {'w1': (self.w1T, Cin * 9 * C), 'b1': (self.b1, C),
             'w2': (self.w2T, C * 9 * C), 'b2': (self.b2, C),
             'wt': (self.wt, C * self.temb_dim), 'bt': (self.bt, C),
             'gn1.g': (self.gn1.gamma, Cin), 'gn1.b': (self.gn1.beta, Cin),
             'gn2.g': (self.gn2.gamma, C), 'gn2.b': (self.gn2.beta, C)}
        if self.wsc is not None:
            m['wsc'] = (self.wsc, C * Cin)
            m['bsc'] = (self.bsc, C)
        return m

    # ---------- 工具 ----------
    def _tok2nchw(self, tok, c):
        d, k = self.env.dev, self.env.k
        out = d.buf(self.N * c * self.H * self.W * 4)
        k['f32_nhwc2nchw'](d.q, _grid(self.N * c * self.H * self.W), None, tok, out,
                           np.int32(self.N), np.int32(c), np.int32(self.H), np.int32(self.W))
        return out

    def _nchw2tok(self, x, c):
        d, k = self.env.dev, self.env.k
        out = d.buf(self.N * c * self.H * self.W * 4)
        k['f32_nchw2nhwc'](d.q, _grid(self.N * c * self.H * self.W), None, x, out,
                           np.int32(self.N), np.int32(c), np.int32(self.H), np.int32(self.W))
        return out

    # ---------- 前向 ----------
    def forward(self, x, temb):
        env, d, k = self.env, self.env.dev, self.env.k
        N, C, H, W = self.N, self.C, self.H, self.W
        n_in = N * self.Cin * H * W
        n_el = N * C * H * W
        h1 = d.buf(n_in * 4)
        self.gn1.forward(x, h1)
        a1 = d.buf(n_in * 4)
        k['f32_silu'](d.q, _grid(n_in), None, h1, a1, np.int32(n_in))
        y1_tok, cols1, sh1 = env.conv_fwd(a1, self.w1T, self.b1, N, self.Cin, H, W, C)
        y1 = self._tok2nchw(y1_tok, C)
        st = d.buf(N * self.temb_dim * 4)
        k['f32_silu'](d.q, _grid(N * self.temb_dim), None, temb, st, np.int32(N * self.temb_dim))
        tp = d.buf(N * C * 4)
        env.gemm_nt(st, self.wt, tp, N, C, self.temb_dim)
        k['f32_add_row'](d.q, _grid(N * C), None, tp, self.bt, np.int32(N), np.int32(C))
        k['f32_add_chan'](d.q, _grid(n_el), None, y1, tp, np.int32(N), np.int32(C),
                          np.int32(H * W))
        h2 = d.buf(n_el * 4)
        self.gn2.forward(y1, h2)
        a2 = d.buf(n_el * 4)
        k['f32_silu'](d.q, _grid(n_el), None, h2, a2, np.int32(n_el))
        y2_tok, cols2, sh2 = env.conv_fwd(a2, self.w2T, self.b2, N, C, H, W, C)
        y2 = self._tok2nchw(y2_tok, C)
        if self.Cin != C:
            rs_tok, _c, _s = env.conv_fwd(x, self.wscT, self.bsc, N, self.Cin, H, W, C,
                                          K=1, stride=1, pad=0)
            res = self._tok2nchw(rs_tok, C)
        else:
            res = x
        out = d.buf(n_el * 4)
        k['f32_add'](d.q, _grid(n_el), None, y2, res, out, np.int32(n_el))
        self.saved = dict(x=x, h1=h1, a1=a1, st=st, y1=y1, h2=h2, a2=a2, y2=y2, res=res,
                          cols1=cols1, sh1=sh1, cols2=cols2, sh2=sh2)
        return out

    # ---------- 反向 ----------
    def backward(self, dy, temb):
        env, d, k = self.env, self.env.dev, self.env.k
        N, C, H, W = self.N, self.C, self.H, self.W
        n_el = N * C * H * W
        n_in = N * self.Cin * H * W
        S = self.saved
        dy_tok = self._nchw2tok(dy, C)
        da2, self.dw2T, self.db2 = conv_bwd(env, dy_tok, S['a2'], self.w2T, S['cols2'], S['sh2'],
                                            N, C, H, W, C)
        dh2 = d.buf(n_el * 4)
        k['f32_silu_bwd'](d.q, _grid(n_el), None, da2, S['h2'], dh2, np.int32(n_el))
        dh1_gn2 = self.gn2.backward(dh2, S['y1'])
        # y1 = conv1_out + tp ⇒ dconv1 = dh1_gn2, dtp = colsum 像素
        dtp = d.buf(N * C * 4)
        k['f32_colsum_axis2'](d.q, (N * C,), None, dh1_gn2, dtp, np.int32(N), np.int32(C),
                              np.int32(H * W))
        dtp_np = d.down(dtp, (N, C), np.float32)
        st_np = d.down(S['st'], (N, self.temb_dim), np.float32)
        self.dwt = env.up((dtp_np.T @ st_np).astype(np.float32))
        self.dbt = env.up(dtp_np.sum(axis=0).astype(np.float32))
        wt_np = d.down(self.wt, (C, self.temb_dim), np.float32)
        dst = env.up((dtp_np @ wt_np).astype(np.float32))
        # conv1 反向
        dc1_tok = self._nchw2tok(dh1_gn2, C)
        da1, self.dw1T, self.db1 = conv_bwd(env, dc1_tok, S['a1'], self.w1T, S['cols1'], S['sh1'],
                                            N, self.Cin, H, W, C)
        dh1 = d.buf(n_in * 4)
        k['f32_silu_bwd'](d.q, _grid(n_in), None, da1, S['h1'], dh1, np.int32(n_in))
        dgn1 = self.gn1.backward(dh1, S['x'])
        if self.Cin == C:
            dx = d.buf(n_el * 4)
            k['f32_add'](d.q, _grid(n_el), None, dgn1, dy, dx, np.int32(n_el))
        else:
            dres_tok = self._nchw2tok(dy, C)
            x_tok = self._nchw2tok(S['x'], self.Cin)
            self.dsc = d.buf(self.Cin * C * 4)
            env.gemm_tn(dres_tok, x_tok, self.dsc, C, self.Cin, N * H * W)
            dxsc_tok = d.buf(N * H * W * self.Cin * 4)
            env.gemm_nn(dres_tok, self.wsc, dxsc_tok, N * H * W, self.Cin, C)
            dxsc = self._tok2nchw(dxsc_tok, self.Cin)
            self.dbsc = env.up(d.down(dres_tok, (N * H * W, C), np.float32).sum(axis=0))
            # TODO(审计 bug 1)：dbsc 算完没进梯度表 ⇒ 8 个 shortcut bias 永不更新。
            #   本类没有 self.grads（梯度由 SDUNetF32 统一收集），接线要在 net 侧做。
            dx = d.buf(n_in * 4)
            k['f32_add'](d.q, _grid(n_in), None, dgn1, dxsc, dx, np.int32(n_in))
        return dx, dst
