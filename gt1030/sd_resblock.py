# -*- coding: utf-8 -*-
"""sd_resblock.py — 真实 SD 权重的 ResBlock（带时间步条件，支持 in≠out 的 shortcut），前向 + 反向。

对齐 diffusers `ResnetBlock2D`（默认配置、output_scale_factor=1、time_emb_scale_shift_norm=False）：

    h  = norm1(x); h = silu(h); h = conv1(h)
    tp = time_emb_proj(silu(temb))                # (N, C_out)
    h  = h + tp                                   # 每像素广播
    h  = norm2(h); h = silu(h); h = conv2(h)
    res = x 若 C_in==C_out，否则 conv_shortcut(x)  # 1×1 conv + bias
    y  = res + h

反向给出 dx、以及 conv1/conv2/time_emb_proj/shortcut 的权重梯度与 d(silu(temb))。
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


def conv_bias_nchw(dev, x_nchw, wT, bias, N, cin, cout, H, W, k, K=3, stride=1, pad=1):
    """conv + bias：conv_t 出 NHWC → 加 bias（按通道）→ 转 NCHW。返回 (y_nchw, cols, shape)。"""
    y, cols, sh = CT.forward_t(dev, x_nchw, wT, N, cin, H, W, cout, K=K, stride=stride,
                               pad=pad, keep_cols=True)
    OH, OW = sh[2], sh[3]
    M = N * OH * OW
    k['add_row_vec'](dev.q, _grid(M * cout), None, y, bias, np.int32(M), np.int32(cout))
    out = dev.buf(N * cout * OH * OW * 2)
    IC.K(dev)['nhwc2nchw'](dev.q, _grid(N * cout * OH * OW), None, y, out,
                           np.int32(N), np.int32(cout), np.int32(OH), np.int32(OW))
    dev.q.finish()          # ★ 先同步再归还：否则转置还在读，内存已被分发
    dev.release(y)
    return out, cols, sh


class ResBlockT(object):
    def __init__(self, dev, sd, prefix, N, H, W, groups=32, eps=1e-5):
        self.dev, self.N, self.H, self.W, self.G = dev, N, H, W, groups
        self.eps = eps
        g = lambda n: sd[prefix + n]                                   # noqa: E731
        self.C = int(g('conv1.weight').shape[0])
        self.Cin = int(g('conv1.weight').shape[1])
        self.temb_dim = int(g('time_emb_proj.weight').shape[1])
        self.k = sd_kernels(dev)
        km = lambda w, ci, co: np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(ci * 9, co))  # noqa: E731
        self.w1T = dev.up(km(g('conv1.weight'), self.Cin, self.C))
        self.b1 = dev.up(g('conv1.bias'))
        self.w2T = dev.up(km(g('conv2.weight'), self.C, self.C))
        self.b2 = dev.up(g('conv2.bias'))
        self.wt = dev.up(g('time_emb_proj.weight'))
        self.bt = dev.up(g('time_emb_proj.bias'))
        self.dw1 = dev.buf(self.Cin * 9 * self.C * 2)
        self.dw2 = dev.buf(self.C * 9 * self.C * 2)
        self.dwt = dev.buf(self.C * self.temb_dim * 2)
        self.db1 = dev.up(np.zeros(self.C, np.float16))
        self.db2 = dev.up(np.zeros(self.C, np.float16))
        self.dbt = dev.up(np.zeros(self.C, np.float16))
        self.gn1 = GNMOD.GroupNorm(dev, N, self.Cin, H, W, groups, eps=eps)
        self.gn2 = GNMOD.GroupNorm(dev, N, self.C, H, W, groups, eps=eps)
        dev.up_into(self.gn1.gamma, g('norm1.weight'))
        dev.up_into(self.gn1.beta, g('norm1.bias'))
        dev.up_into(self.gn2.gamma, g('norm2.weight'))
        dev.up_into(self.gn2.beta, g('norm2.bias'))
        # 通道变化时的 1×1 shortcut
        self.wsc = None
        if self.Cin != self.C:
            _wsc = g('conv_shortcut.weight')                      # (Cout, Cin, 1, 1)
            self.wsc = dev.up(np.ascontiguousarray(_wsc.reshape(self.C, self.Cin)))   # dx=dy·W 用
            self.wscT = dev.up(np.ascontiguousarray(
                _wsc.transpose(1, 2, 3, 0).reshape(self.Cin, self.C)))                # conv_t 用
            self.bsc = dev.up(g('conv_shortcut.bias'))
            self.dsc = dev.buf(self.Cin * self.C * 2)
            self.dbsc = dev.up(np.zeros(self.C, np.float16))

    def forward(self, x, temb):
        d, N, C, H, W, k = self.dev, self.N, self.C, self.H, self.W, self.k
        n_in = N * self.Cin * H * W
        h1 = d.buf(n_in * 2)
        self.gn1.forward(x, h1)
        a1 = d.buf(n_in * 2)
        k['silu_fwd'](d.q, _grid(n_in), None, h1, a1, np.int32(n_in))
        c1, cols1, sh1 = conv_bias_nchw(d, a1, self.w1T, self.b1, N, self.Cin, C, H, W, k)
        st = d.buf(N * self.temb_dim * 2)
        k['silu_fwd'](d.q, _grid(N * self.temb_dim), None, temb, st, np.int32(N * self.temb_dim))
        if N < 8:
            # m=N 很小时 CLBlast 会写越界，这个量级 host 算
            st_np = d.down(st, (N, self.temb_dim)).astype(np.float32)
            wt_np = d.down(self.wt, (C, self.temb_dim)).astype(np.float32)
            bt_np = d.down(self.bt, (C,)).astype(np.float32)
            tp = d.up(np.ascontiguousarray((st_np @ wt_np.T + bt_np).astype(np.float16)))
        else:
            tp = d.buf(N * C * 2)
            GEMM.hgemm_nt(st, self.wt, tp, N, C, self.temb_dim)
            k['add_row_vec'](d.q, _grid(N * C), None, tp, self.bt, np.int32(N), np.int32(C))
        hh = d.buf(N * C * H * W * 2)
        import pyopencl as _cl
        _cl.enqueue_copy(d.q, hh, c1)
        # add_chan_vec 是原地累加（且按样本取向量），所以先拷贝再在 hh 上累加
        k['add_chan_vec'](d.q, _grid(N * C * H * W), None, hh, tp, np.int32(N), np.int32(C),
                          np.int32(H * W))
        h2 = d.buf(N * C * H * W * 2)
        self.gn2.forward(hh, h2)
        a2 = d.buf(N * C * H * W * 2)
        k['silu_fwd'](d.q, _grid(N * C * H * W), None, h2, a2, np.int32(N * C * H * W))
        c2, cols2, sh2 = conv_bias_nchw(d, a2, self.w2T, self.b2, N, C, C, H, W, k)
        y = d.buf(N * C * H * W * 2)
        res = x
        if self.Cin != C:
            res, _cs, _ss = CT.forward_t(d, x, self.wscT, N, self.Cin, H, W, C,
                                         K=1, stride=1, pad=0, keep_cols=False)
            _M = N * H * W
            k['add_row_vec'](d.q, _grid(_M * C), None, res, self.bsc, np.int32(_M), np.int32(C))
            y_nchw = d.buf(N * C * H * W * 2)
            IC.K(d)['nhwc2nchw'](d.q, _grid(N * C * H * W), None, res, y_nchw,
                                 np.int32(N), np.int32(C), np.int32(H), np.int32(W))
            d.q.finish()
            d.release(res)
            res = y_nchw
        k['add_half'](d.q, _grid(N * C * H * W), None, res, c2, y, np.int32(N * C * H * W))
        self.saved = dict(x=x, h1=h1, a1=a1, c1=c1, st=st, hh=hh, h2=h2, a2=a2, c2=c2, res=res,
                          cols1=cols1, sh1=sh1, cols2=cols2, sh2=sh2)
        d.release(tp)
        return y

    def backward(self, dy, temb):
        d, N, C, H, W, k = self.dev, self.N, self.C, self.H, self.W, self.k
        S = self.saved
        n_el = N * C * H * W
        # d(c2) = dy
        dy_tok = d.buf(N * H * W * C * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(n_el), None, dy, dy_tok,
                             np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        da2 = d.buf(n_el * 2)
        CT.backward_t(d, dy_tok, da2, self.dw2, self.w2T, S['cols2'], S['sh2'], N, C, H, W, C)
        d.up_into(self.db2, d.down(dy_tok, (N * H * W, C)).astype(np.float32).sum(axis=0)
                  .astype(np.float16))
        d.release(dy_tok)
        dh2 = d.buf(n_el * 2)
        k['silu_bwd'](d.q, _grid(n_el), None, da2, S['h2'], dh2, np.int32(n_el))
        d.release(da2)
        dhh = d.buf(n_el * 2)
        self.gn2.backward(dh2, S['hh'], dhh)
        d.release(dh2)
        # hh = c1 + tp
        dtp = d.down(dhh, (N, C, H * W)).astype(np.float32).sum(axis=2)
        d.up_into(self.dbt, dtp.astype(np.float16))
        dtp_b = d.up(np.ascontiguousarray(dtp.astype(np.float16)))
        if N < 8:
            dst_np = dtp @ d.down(self.wt, (C, self.temb_dim)).astype(np.float32)
            dst = d.up(np.ascontiguousarray(dst_np.astype(np.float16)))
            st_np = d.down(S['st'], (N, self.temb_dim)).astype(np.float32)
            d.up_into(self.dwt, np.ascontiguousarray((dtp.T @ st_np).astype(np.float16)))
        else:
            dst = d.buf(N * self.temb_dim * 2)
            GEMM.hgemm_nn(dtp_b, self.wt, dst, N, self.temb_dim, C)
            GEMM.hgemm_tn(dtp_b, S['st'], self.dwt, self.temb_dim, C, N)
        d.release(dtp_b)
        # conv1 反向
        dc1_tok = d.buf(N * H * W * C * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(n_el), None, dhh, dc1_tok,
                             np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        n_in = N * self.Cin * H * W
        da1 = d.buf(n_in * 2)
        CT.backward_t(d, dc1_tok, da1, self.dw1, self.w1T, S['cols1'], S['sh1'],
                      N, self.Cin, H, W, C)
        d.up_into(self.db1, d.down(dc1_tok, (N * H * W, C)).astype(np.float32).sum(axis=0)
                  .astype(np.float16))
        d.release(dc1_tok)
        d.release(dhh)
        dh1 = d.buf(n_in * 2)
        k['silu_bwd'](d.q, _grid(n_in), None, da1, S['h1'], dh1, np.int32(n_in))
        d.release(da1)
        dgn1 = d.buf(n_in * 2)
        self.gn1.backward(dh1, S['x'], dgn1)
        d.release(dh1)
        if self.Cin == C:
            dx = d.buf(n_in * 2)
            k['add_half'](d.q, _grid(n_in), None, dgn1, dy, dx, np.int32(n_in))
            d.release(dgn1)
        else:
            # shortcut 反向：dres = dy → dx_short = dy·Wsc；dWsc = dyᵀ·x
            dres_tok = d.buf(N * H * W * C * 2)
            IC.K(d)['nchw2nhwc'](d.q, _grid(n_el), None, dy, dres_tok,
                                 np.int32(N), np.int32(C), np.int32(H), np.int32(W))
            x_tok = d.buf(N * H * W * self.Cin * 2)
            IC.K(d)['nchw2nhwc'](d.q, _grid(n_in), None, S['x'], x_tok,
                                 np.int32(N), np.int32(self.Cin), np.int32(H), np.int32(W))
            if N * H * W >= 8:
                GEMM.hgemm_tn(dres_tok, x_tok, self.dsc, C, self.Cin, N * H * W)
            else:
                a = d.down(dres_tok, (N * H * W, C)).astype(np.float32)
                b = d.down(x_tok, (N * H * W, self.Cin)).astype(np.float32)
                d.up_into(self.dsc, np.ascontiguousarray((a.T @ b).astype(np.float16)))
            d.up_into(self.dbsc, d.down(dres_tok, (N * H * W, C)).astype(np.float32).sum(axis=0)
                      .astype(np.float16))
            dxsc = d.buf(n_in * 2)
            if N * H * W >= 8:
                GEMM.hgemm_nn(dres_tok, self.wsc, dxsc, N * H * W, self.Cin, C)
            else:
                w_np = d.down(self.wsc, (C, self.Cin)).astype(np.float32)
                d.up_into(dxsc, np.ascontiguousarray(
                    (d.down(dres_tok, (N * H * W, C)).astype(np.float32) @ w_np).astype(np.float16)))
            d.release(dres_tok)
            d.release(x_tok)
            # dxsc 是 token(NHWC) 布局，dgn1 是 NCHW —— 必须先转置再相加
            dxsc_nchw = d.buf(n_in * 2)
            IC.K(d)['nhwc2nchw'](d.q, _grid(n_in), None, dxsc, dxsc_nchw,
                                 np.int32(N), np.int32(self.Cin), np.int32(H), np.int32(W))
            d.q.finish()
            d.release(dxsc)
            dx = d.buf(n_in * 2)
            k['add_half'](d.q, _grid(n_in), None, dgn1, dxsc_nchw, dx, np.int32(n_in))
            d.release(dgn1)
            d.release(dxsc)
        return dx, dst
