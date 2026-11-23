# -*- coding: utf-8 -*-
"""unet_train_seg.py — 把已验证的零件接成一段真正可训练的 UNet 片段（SD 的 MidBlock 同形）。

    x → conv_in → ResBlock → CrossAttn ← context
                → ResBlock → conv_out → y

这是 UNet 里的中段（down/up 只是把它与跳连串起来），也是三种零件唯一需要同时协作的地方：
k-major 卷积、ResBlock（GN+SiLU+Conv）、CrossAttn（Cq 通道、Ck 的文本条件）。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.conv_t as CT
import gt1030.igpu_conv as IC
from gt1030.unet_resblock_train import ResBlockTrain, kernels as rb_kernels


class UNetSegmentTrain(object):
    def __init__(self, dev, n, cin, C, H, W, groups, ck, tk, seed=0):
        self.dev, self.N, self.cin, self.C, self.H, self.W = dev, n, cin, C, H, W
        self.ck, self.tk = ck, tk
        rng = np.random.default_rng(seed)
        # conv_in: cin → C（k-major 权重 (KK,Co)）
        w_in = (rng.standard_normal((C, cin, 3, 3)) * 0.1).astype(np.float32)
        self.w_in_np = w_in
        self.w_in = dev.up(np.ascontiguousarray(
            w_in.transpose(1, 2, 3, 0).reshape(cin * 9, C).astype(np.float16)))
        # conv_out: C → cout(=cin，便于残差比较)
        w_out = (rng.standard_normal((cin, C, 3, 3)) * 0.1).astype(np.float32)
        self.w_out_np = w_out
        self.w_out = dev.up(np.ascontiguousarray(
            w_out.transpose(1, 2, 3, 0).reshape(C * 9, cin).astype(np.float16)))
        self.dw_in = dev.buf(cin * 9 * C * 2)
        self.dw_out = dev.buf(C * 9 * cin * 2)
        self.rb1 = ResBlockTrain(dev, C, H, W, groups, seed=seed + 1)
        self.rb2 = ResBlockTrain(dev, C, H, W, groups, seed=seed + 2)
        from gt1030.igpu_attn_cross import CrossAttn
        self.xa = CrossAttn(dev, n, C, ck, H, W, tk)   # 缓冲按真实 batch 分配（改 N 会让 CLBlast 越界）
        # CrossAttn 的 q/k/v/o 与四个 bias 也是裸 buf —— 不初始化就等于输出恒 0
        xr = np.random.default_rng(seed + 7)
        self.xw = {}
        for name, shape in (('Wq', (C, C)), ('Wk', (C, ck)), ('Wv', (C, ck)), ('Wo', (C, C))):
            self.xw[name] = xr.standard_normal(shape).astype(np.float32) * 0.06
        for i, name in enumerate(('bq', 'bk', 'bv', 'bo')):
            self.xw[name] = (xr.standard_normal(C) * 0.01).astype(np.float32)
        xa = self.xa
        dev.up_into(xa.q, self.xw['Wq'].astype(np.float16))
        dev.up_into(xa.k, self.xw['Wk'].astype(np.float16))
        dev.up_into(xa.v, self.xw['Wv'].astype(np.float16))
        dev.up_into(xa.o, self.xw['Wo'].astype(np.float16))
        dev.up_into(xa.qb, self.xw['bq'].astype(np.float16))
        dev.up_into(xa.kb, self.xw['bk'].astype(np.float16))
        dev.up_into(xa.vb, self.xw['bv'].astype(np.float16))
        dev.up_into(xa.ob, self.xw['bo'].astype(np.float16))
        for g in (self.rb1, self.rb2):
            pass

    # ---- 前向 ----
    def forward(self, x, N, ctx_kv):
        import gt1030.igpu_attn_cross as XA
        d = self.dev
        n_el = N * self.C * self.H * self.W
        # conv_in（输出 NHWC）
        y, cols, sh = CT.forward_t(d, x, self.w_in, N, self.cin, self.H, self.W, self.C)
        h = d.buf(n_el * 2)
        IC.K(d)['nhwc2nchw'](d.q, (N * self.C * self.H * self.W,), None, y, h,
                             np.int32(N), np.int32(self.C), np.int32(self.H), np.int32(self.W))
        d.release(y)
        # ResBlock1
        h = self.rb1.forward(h, N)
        # CrossAttn（需要 N 与 Rq/Rk 跟着变）
        h = self.xa.forward(h, ctx_kv, ctx_kv)
        # ResBlock2
        h = self.rb2.forward(h, N)
        # conv_out
        y2, cols2, sh2 = CT.forward_t(d, h, self.w_out, N, self.C, self.H, self.W, self.cin)
        out = d.buf(N * self.cin * self.H * self.W * 2)
        IC.K(d)['nhwc2nchw'](d.q, (N * self.cin * self.H * self.W,), None, y2, out,
                             np.int32(N), np.int32(self.cin), np.int32(self.H), np.int32(self.W))
        d.release(y2)
        self.saved = dict(h_in=h, cols=cols, sh=sh, cols2=cols2, sh2=sh2)
        return out

    # ---- 反向 ----
    def backward(self, dy, N):
        d = self.dev
        n_el = N * self.C * self.H * self.W
        # conv_out 反向
        dy_tok = d.buf(N * self.H * self.W * self.cin * 2)
        IC.K(d)['nchw2nhwc'](d.q, (N * self.cin * self.H * self.W,), None, dy, dy_tok,
                             np.int32(N), np.int32(self.cin), np.int32(self.H), np.int32(self.W))
        dh2 = d.buf(n_el * 2)
        CT.backward_t(d, dy_tok, dh2, self.dw_out, self.w_out, self.saved['cols2'],
                      self.saved['sh2'], N, self.C, self.H, self.W, self.cin)
        d.release(dy_tok)
        # ResBlock2 反向
        dh = self.rb2.backward(dh2, N)
        d.release(dh2)
        # CrossAttn 反向
        dh = self.xa.backward(dh)
        # ResBlock1 反向
        dh = self.rb1.backward(dh, N)
        # conv_in 反向
        dh_tok = d.buf(N * self.H * self.W * self.C * 2)
        IC.K(d)['nchw2nhwc'](d.q, (n_el,), None, dh, dh_tok,
                             np.int32(N), np.int32(self.C), np.int32(self.H), np.int32(self.W))
        dx = d.buf(N * self.cin * self.H * self.W * 2)
        CT.backward_t(d, dh_tok, dx, self.dw_in, self.w_in, self.saved['cols'],
                      self.saved['sh'], N, self.cin, self.H, self.W, self.C)
        d.release(dh_tok)
        return dx
