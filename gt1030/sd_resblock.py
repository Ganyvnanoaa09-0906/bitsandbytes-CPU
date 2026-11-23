# -*- coding: utf-8 -*-
"""sd_resblock.py — 真实 SD 权重的 ResBlock（带时间步条件），前向 + 反向。

与 diffusers 的 ResnetBlock2D（默认配置）语义一致：

    h  = norm1(x); h = silu(h); h = conv1(h)
    tp = time_emb_proj(silu(temb))                  # (N, C)
    h  = h + tp                                     # 每像素广播
    h  = norm2(h); h = silu(h); h = conv2(h)
    y  = x + h                                      # output_scale_factor = 1

反向里除了 dx，还给出 dW/db（conv1/conv2/time_emb_proj）与 d(temb 的 silu 输出)，
供整网把 temb 的梯度累加起来（UNet 里 temb 是所有 block 共享的）。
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


def _conv_bias_nchw(dev, x_nchw, wT, bias, N, cin, cout, H, W, k):
    """conv3x3+bias：conv_t 出 NHWC → 加 bias（按通道）→ 转 NCHW。返回 (y_nchw, cols, shape)。"""
    y, cols, sh = CT.forward_t(dev, x_nchw, wT, N, cin, H, W, cout, keep_cols=True)
    M = N * H * W
    k['add_row_vec'](dev.q, _grid(M * cout), None, y, bias, np.int32(M), np.int32(cout))
    out = dev.buf(N * cout * H * W * 2)
    IC.K(dev)['nhwc2nchw'](dev.q, _grid(N * cout * H * W), None, y, out,
                           np.int32(N), np.int32(cout), np.int32(H), np.int32(W))
    dev.q.finish()          # ★ 必须先同步：否则 y 被回收后立刻分给别的缓冲，转置读到脏数据
    dev.release(y)
    return out, cols, sh


class ResBlockT(object):
    def __init__(self, dev, sd, prefix, N, H, W, groups=32, temb_dim=1280, eps=1e-5):
        self.dev, self.N, self.H, self.W, self.G = dev, N, H, W, groups
        self.eps = eps
        g = lambda n: sd[prefix + n]                                   # noqa: E731
        self.C = int(g('conv1.weight').shape[0])
        self.Cin = int(g('conv1.weight').shape[1])
        self.temb_dim = int(g('time_emb_proj.weight').shape[1])
        self.k = sd_kernels(dev)
        # 权重（conv 用 k-major： (C*9, Co)）
        self.w1T = dev.up(np.ascontiguousarray(
            g('conv1.weight').transpose(1, 2, 3, 0).reshape(self.Cin * 9, self.C)))
        self.b1 = dev.up(g('conv1.bias'))
        self.w2T = dev.up(np.ascontiguousarray(
            g('conv2.weight').transpose(1, 2, 3, 0).reshape(self.C * 9, self.C)))
        self.b2 = dev.up(g('conv2.bias'))
        self.wt = dev.up(g('time_emb_proj.weight'))                     # (C, temb_dim)
        self.bt = dev.up(g('time_emb_proj.bias'))
        # 梯度缓冲
        self.dw1 = dev.buf(self.Cin * 9 * self.C * 2)
        self.dw2 = dev.buf(self.C * 9 * self.C * 2)
        self.dwt = dev.buf(self.C * self.temb_dim * 2)
        self.db1 = dev.up(np.zeros(self.C, np.float16))
        self.db2 = dev.up(np.zeros(self.C, np.float16))
        self.dbt = dev.up(np.zeros(self.C, np.float16))
        # GN
        self.gn1 = GNMOD.GroupNorm(dev, N, self.Cin, H, W, groups, eps=eps)
        self.gn2 = GNMOD.GroupNorm(dev, N, self.C, H, W, groups, eps=eps)
        dev.up_into(self.gn1.gamma, g('norm1.weight'))
        dev.up_into(self.gn1.beta, g('norm1.bias'))
        dev.up_into(self.gn2.gamma, g('norm2.weight'))
        dev.up_into(self.gn2.beta, g('norm2.bias'))

    # ---------------- 前向 ----------------
    def forward(self, x, temb):
        d, N, C, H, W, k = self.dev, self.N, self.C, self.H, self.W, self.k
        n_el = N * self.Cin * H * W
        h1 = d.buf(n_el * 2)
        self.gn1.forward(x, h1)
        a1 = d.buf(n_el * 2)
        k['silu_fwd'](d.q, _grid(n_el), None, h1, a1, np.int32(n_el))
        c1, cols1, sh1 = _conv_bias_nchw(d, a1, self.w1T, self.b1, N, self.Cin, self.C, H, W, k)
        if getattr(self, 'debug_conv', False):
            # 就地复核：把 a1 拉回 host 用 torch 算一遍 conv，与 device 的 c1 比
            import torch as _t
            d.q.finish()
            a1_np = d.down(a1, (N, self.Cin, H, W)).astype(np.float32)
            v1 = d.down(c1, (N, self.C, H, W)).astype(np.float32)
            w_h = (d.down(self.w1T, (self.Cin * 9, self.C)).astype(np.float32)
                   .T.reshape(self.C, self.Cin, 3, 3))
            b_h = d.down(self.b1, (self.C,)).astype(np.float32)
            ref = _t.nn.functional.conv2d(_t.from_numpy(a1_np), _t.from_numpy(w_h),
                                          _t.from_numpy(b_h), padding=1).numpy()
            print("  [block] a1 std %.4f · c1 std %.4f · ref std %.4f"
                  % (a1_np.std(), v1.std(), ref.std()))
            print("  [block] c1 vs 就地 torch rel %.3e"
                  % (np.linalg.norm(v1 - ref) / (np.linalg.norm(ref) + 1e-12)))
            print("  [block] 权重(device) vs sd 权重 rel %.3e"
                  % (np.linalg.norm(w_h - self.w_ref) / (np.linalg.norm(self.w_ref) + 1e-12)))
        # time projection: tp = silu(temb)·Wt + bt
        if getattr(self, 'debug_fine', False):
            d.q.finish()
            print("      [fine] 进时间投影前 c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        st = d.buf(N * self.temb_dim * 2)
        if getattr(self, 'debug_fine', False):
            d.q.finish()
            print("      [fine] st 分配后   c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        k['silu_fwd'](d.q, _grid(N * self.temb_dim), None, temb, st, np.int32(N * self.temb_dim))
        if getattr(self, 'debug_fine', False):
            d.q.finish()
            print("      [fine] silu 后     c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        if N < 8:
            # ★ 实测：m=N<8 的 CLBlast hgemm 会写越界（把相邻缓冲 c1 写坏，
            #   表现为 c1 std 从 0.58 变 1.05）。这个量级直接 host 算更快也更安全。
            st_np = d.down(st, (N, self.temb_dim)).astype(np.float32)
            wt_np = d.down(self.wt, (C, self.temb_dim)).astype(np.float32)
            bt_np = d.down(self.bt, (C,)).astype(np.float32)
            tp_np = st_np @ wt_np.T + bt_np
            tp = d.up(np.ascontiguousarray(tp_np.astype(np.float16)))
        else:
            tp = d.buf(N * C * 2)
            GEMM.hgemm_nt(st, self.wt, tp, N, C, self.temb_dim)
            k['add_row_vec'](d.q, _grid(N * C), None, tp, self.bt, np.int32(N), np.int32(C))
        if getattr(self, 'debug_stage', False):
            d.q.finish()
            print("    [stage] conv1 之后 c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        hh = d.buf(N * C * H * W * 2)
        # add_chan_vec 是原地累加，所以先把 c1 拷进 hh，再在 hh 上累加 tp
        import pyopencl as _cl
        _cl.enqueue_copy(d.q, hh, c1)
        k['add_chan_vec'](d.q, _grid(N * C * H * W), None, hh, tp, np.int32(N), np.int32(C),
                          np.int32(H * W))
        if getattr(self, 'debug_stage', False):
            d.q.finish()
            print("    [stage] add tp 后 c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
            print("      [map] c1=%s" % (d._map.get(c1),))
            print("      [map] tp=%s" % (d._map.get(tp),))
            print("      [map] st=%s" % (d._map.get(st),))
        h2 = d.buf(N * C * H * W * 2)
        self.gn2.forward(hh, h2)
        if getattr(self, 'debug_stage', False):
            d.q.finish()
            print("    [stage] gn2 后 c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        a2 = d.buf(N * C * H * W * 2)
        k['silu_fwd'](d.q, _grid(N * C * H * W), None, h2, a2, np.int32(N * C * H * W))
        c2, cols2, sh2 = _conv_bias_nchw(d, a2, self.w2T, self.b2, N, C, C, H, W, k)
        if getattr(self, 'debug_stage', False):
            d.q.finish()
            print("    [stage] conv2 后 c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        y = d.buf(N * C * H * W * 2)
        k['add_half'](d.q, _grid(N * C * H * W), None, x, c2, y, np.int32(N * C * H * W))
        if getattr(self, 'debug_stage', False):
            d.q.finish()
            print("    [stage] 末尾   c1 std %.4f" % d.down(c1, (1, C, 1, 1)).std())
        self.saved = dict(x=x, h1=h1, a1=a1, c1=c1, st=st, hh=hh, h2=h2, a2=a2, c2=c2,
                          cols1=cols1, sh1=sh1, cols2=cols2, sh2=sh2)
        # 注意：h1/a1/h2 在反向里还要用（silu_bwd/GN2），这里不能释放。
        # 早先版本在这里 release 了它们，导致反向与调试读回都是别名数据。
        d.release(tp)
        return y

    # ---------------- 反向 ----------------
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
        # conv2 bias 梯度 = 对像素求和
        g2 = d.down(dy_tok, (N * H * W, C)).astype(np.float32).sum(axis=0)
        d.up_into(self.db2, g2.astype(np.float16))
        d.release(dy_tok)
        dh2 = d.buf(n_el * 2)
        k['silu_bwd'](d.q, _grid(n_el), None, da2, S['h2'], dh2, np.int32(n_el))
        d.release(da2)
        dhh = d.buf(n_el * 2)
        self.gn2.backward(dh2, S['hh'], dhh)
        d.release(dh2)
        # hh = c1 + tp  ⇒  dc1 = dhh, dtp = colsum(dhh)
        dtp = d.down(dhh, (N, C, H * W)).astype(np.float32).sum(axis=2)     # (N,C)
        # tp = st·Wtᵀ + bt  ⇒ dst = dtp·Wt, dWt = dtpᵀ·st, dbt = colsum(dtp)
        dtp_b = d.up(np.ascontiguousarray(dtp.astype(np.float16)))
        if N < 8:
            dst_np = dtp @ d.down(self.wt, (C, self.temb_dim)).astype(np.float32)
            dst = d.up(np.ascontiguousarray(dst_np.astype(np.float16)))
        else:
            dst = d.buf(N * self.temb_dim * 2)
            GEMM.hgemm_nn(dtp_b, self.wt, dst, N, self.temb_dim, C)
        st = S['st']
        if N < 8:
            # k=N 太小时 CLBlast 会报 rc=-1011（k 有下限），这种量级直接 host 算
            dtp_np = dtp.astype(np.float32)                                  # (N,C)
            st_np = d.down(st, (N, self.temb_dim)).astype(np.float32)        # (N,temb)
            dwt_np = (dtp_np.T @ st_np).astype(np.float16)                   # (C,temb)
            d.up_into(self.dwt, np.ascontiguousarray(dwt_np))
        else:
            GEMM.hgemm_tn(dtp_b, st, self.dwt, self.temb_dim, C, N)
        d.up_into(self.dbt, dtp.astype(np.float16))
        d.release(dtp_b)
        # conv1 反���
        dc1_tok = d.buf(N * H * W * C * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(n_el), None, dhh, dc1_tok,
                             np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        da1 = d.buf(n_el * 2)
        CT.backward_t(d, dc1_tok, da1, self.dw1, self.w1T, S['cols1'], S['sh1'], N, self.Cin, H, W, C)
        g1 = d.down(dc1_tok, (N * H * W, C)).astype(np.float32).sum(axis=0)
        d.up_into(self.db1, g1.astype(np.float16))
        d.release(dc1_tok)
        d.release(dhh)
        dh1 = d.buf(n_el * 2)
        k['silu_bwd'](d.q, _grid(n_el), None, da1, S['h1'], dh1, np.int32(n_el))
        d.release(da1)
        dx1 = d.buf(n_el * 2)
        self.gn1.backward(dh1, S['x'], dx1)
        d.release(dh1)
        dx = d.buf(n_el * 2)
        k['add_half'](d.q, _grid(n_el), None, dx1, dy, dx, np.int32(n_el))
        d.release(dx1)
        # temb 的梯度（对 silu 输出的），交给调用方累加
        return dx, dst
