# -*- coding: utf-8 -*-
"""sd_unet.py — 用真实 checkpoint 权重组装完整的 SD UNet（前向），与 diffusers 对拍。

拓扑完全由 checkpoint 决定（bk-sdm-tiny：3 级 down/up、layers_per_block=1、无 mid block）：

    h = conv_in(x)                                 (4 → 320)
    res = [(h, 320)]                               ← diffusers 把 conv_in 输出也当一个 skip
    for i in 0..2:                                 CrossAttnDownBlock2D
        h = resnets[i](h, temb); h = attn[i](h, ctx)
        res.append((h, C))
        if i < 2: h = downsample(h); res.append((h, C))
    for j in 0..2:                                 CrossAttnUpBlock2D
        for k in 0,1:
            skip, skip_c = res.pop()
            h = cat(h, skip)                       ← 先 hidden、后 skip
            h = up.resnets[k](h, temb); h = up.attns[k](h, ctx)
        if j < 2: h = upsample(h)                  (nearest 2× + conv3×3)
    h = silu(norm_out(h)); y = conv_out(h)
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_conv as IC
import gt1030.igpu_gn as GNMOD
from gt1030.sd_blocks import TimeEmbed, kernels as sd_kernels, _grid
from gt1030.sd_resblock import ResBlockT, conv_bias_nchw
from gt1030.sd_transformer_t2d import Transformer2D
from gt1030.unet_train_net import extra_kernels as net_kernels


def _kmaj(w):
    """(Cout,Cin,K,K) → k-major (Cin*K*K, Cout)。"""
    return np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(w.shape[1] * w.shape[2] *
                                                                w.shape[3], w.shape[0]))


class SDUNet(object):
    def __init__(self, dev, sd, N, H, W, groups=32, eps=1e-5, n_down=3, n_up=3):
        self.dev, self.N, self.H, self.W = dev, N, H, W
        self.G, self.eps = groups, eps
        self.k = sd_kernels(dev)
        self.kk = net_kernels(dev)
        up = dev.up
        g = lambda n: sd[n]                                          # noqa: E731
        wi, wo = g('conv_in.weight'), g('conv_out.weight')
        self.C0, self.Cin = int(wi.shape[0]), int(wi.shape[1])
        self.Cout = int(wo.shape[0])
        self.w_in, self.b_in = up(_kmaj(wi)), up(g('conv_in.bias'))
        self.w_out, self.b_out = up(_kmaj(wo)), up(g('conv_out.bias'))
        self.te = TimeEmbed(dev, sd)

        def conv_pair(prefix):
            w = g(prefix + '.weight')
            return up(_kmaj(w)), up(g(prefix + '.bias'))

        self.down, self.up_blocks = [], []
        h, w = H, W
        for i in range(n_down):
            rb = ResBlockT(dev, sd, 'down_blocks.%d.resnets.0.' % i, N, h, w, groups, eps)
            at = Transformer2D(dev, sd, 'down_blocks.%d.attentions.0.' % i, N, h, w)
            dn = conv_pair('down_blocks.%d.downsamplers.0.conv' % i) if i < n_down - 1 else None
            self.down.append(dict(rb=rb, at=at, dn=dn, h=h, w=w))
            if dn is not None:
                h, w = h // 2, w // 2
        h, w = h * 2, w * 2                      # 进 up 时从倒数第二级的分辨率开始？见下
        h, w = H >> (n_down - 1), W >> (n_down - 1)
        for j in range(n_up):
            blk = dict(resnets=[], attns=[], up=None, h=h, w=w)
            for kk in (0, 1):
                blk['resnets'].append(ResBlockT(dev, sd, 'up_blocks.%d.resnets.%d.' % (j, kk),
                                                N, h, w, groups, eps))
                blk['attns'].append(Transformer2D(dev, sd, 'up_blocks.%d.attentions.%d.' % (j, kk),
                                                  N, h, w))
            if j < n_up - 1:
                blk['up'] = conv_pair('up_blocks.%d.upsamplers.0.conv' % j)
                h, w = h * 2, w * 2
            self.up_blocks.append(blk)
        self.gn_out = GNMOD.GroupNorm(dev, N, self.C0, H, W, groups, eps=eps)
        dev.up_into(self.gn_out.gamma, g('conv_norm_out.weight'))
        dev.up_into(self.gn_out.beta, g('conv_norm_out.bias'))

    # ---------- 前向 ----------
    def forward(self, x, ctx_tok, t_np):
        d, k, N = self.dev, self.k, self.N
        temb = self.te.forward(t_np)
        h, cols_in, sh_in = conv_bias_nchw(d, x, self.w_in, self.b_in, N, self.Cin, self.C0,
                                           self.H, self.W, k)
        cur_c = self.C0
        res = [(h, cur_c)]
        tr = [('conv_in', h, cur_c)]
        for i, blk in enumerate(self.down):
            h = blk['rb'].forward(h, temb)
            cur_c = blk['rb'].C
            h = blk['at'].forward(h, ctx_tok)
            res.append((h, cur_c))
            tr.append(('down%d' % i, h, cur_c))
            if blk['dn'] is not None:
                wT, b = blk['dn']
                h, _c, _s = conv_bias_nchw(d, h, wT, b, N, cur_c, cur_c,
                                           blk['h'], blk['w'], k, K=3, stride=2, pad=1)
                res.append((h, cur_c))
                tr.append(('ds%d' % i, h, cur_c))
        for j, blk in enumerate(self.up_blocks):
            for kk in (0, 1):
                skip, skip_c = res.pop()
                rb = blk['resnets'][kk]
                cat_c = rb.Cin
                assert cat_c == cur_c + skip_c, (cat_c, cur_c, skip_c)
                cat = d.buf(N * cat_c * blk['h'] * blk['w'] * 2)
                self.kk['cat2_ch'](d.q, _grid(N * cat_c * blk['h'] * blk['w']), None,
                                   h, skip, cat, np.int32(N), np.int32(cur_c),
                                   np.int32(skip_c), np.int32(blk['h'] * blk['w']))
                h = rb.forward(cat, temb)
                cur_c = rb.C
                d.release(cat)
                h = blk['attns'][kk].forward(h, ctx_tok)
                tr.append(('up%d_%d' % (j, kk), h, cur_c))
            if blk['up'] is not None:
                wT, b = blk['up']
                hh, ww = blk['h'] * 2, blk['w'] * 2
                up_buf = d.buf(N * cur_c * hh * ww * 2)
                IC.K(d)['upsample2x'](d.q, _grid(N * cur_c * hh * ww), None, h, up_buf,
                                      np.int32(N), np.int32(cur_c),
                                      np.int32(blk['h']), np.int32(blk['w']))
                h, _c, _s = conv_bias_nchw(d, up_buf, wT, b, N, cur_c, cur_c, hh, ww, k)
                d.release(up_buf)
                tr.append(('ups%d' % j, h, cur_c))
        g_out = d.buf(N * self.C0 * self.H * self.W * 2)
        self.gn_out.forward(h, g_out)
        a = d.buf(N * self.C0 * self.H * self.W * 2)
        k['silu_fwd'](d.q, _grid(N * self.C0 * self.H * self.W), None, g_out, a,
                      np.int32(N * self.C0 * self.H * self.W))
        y, _co, _so = conv_bias_nchw(d, a, self.w_out, self.b_out, N, self.C0, self.Cout,
                                     self.H, self.W, k)
        self.trace = tr
        self.saved = dict(temb=temb, cols_in=cols_in, sh_in=sh_in, gn_out=g_out, a=a)
        return y
