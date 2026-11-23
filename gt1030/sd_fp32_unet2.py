# -*- coding: utf-8 -*-
"""sd_fp32_unet2.py — **配置驱动**的 fp32 UNet（支持任意级数 / 每级 ResBlock 数 / mid block）。

与 SDUNetF32（3 级、每级 1 个 resnet、无 mid）的区别：这里按 diffusers 的 config 组装，
因此可以搭出与 SD1.5 **同构**的网络（4 级、每级 ResBlock×2、down 末级无 attention、带 mid block），
只是通道数可以按内存预算裁剪（见 A.17.39 的实测）。

结构（与 diffusers UNet2DConditionModel 对齐）：
    conv_in → down[i]: [resnet → attn] × layers_per_block (+downsample，最后一级不加)
    → res = 每个子块输出（含 conv_in 输出），共 len 个
    → mid: resnet → attn → resnet
    → up[j]（倒序取级）: [cat(res.pop()) → resnet → attn] × layers_per_block (+upsample，最后一级不加)
    → GroupNorm → SiLU → conv_out
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

from gt1030.sd_fp32 import _grid
from gt1030.sd_fp32_modules import GroupNormF32, conv_bwd
from gt1030.sd_fp32_resblock import ResBlockF32
from gt1030.sd_fp32_attn import Transformer2DF32
from gt1030.sd_fp32_unet import timestep_embedding_host, _kmaj


class SDUNetF32b(object):
    """配置驱动版。sd 里的键名与 diffusers state_dict 完全一致（不带前缀）。"""

    def __init__(self, env, sd, cfg, N, H, W, groups=32, eps=1e-5):
        self.env, self.sd, self.cfg = env, sd, cfg
        self.N, self.H, self.W, self.G, self.eps = N, H, W, groups, eps
        g = lambda n: sd[n].astype(np.float32)                            # noqa: E731
        self.lpb = int(cfg.get('layers_per_block', 2))
        self.chs = tuple(int(c) for c in cfg['block_out_channels'])
        self.nlev = len(self.chs)
        self.C0, self.Cin = self.chs[0], int(cfg['in_channels'])
        self.Cout = int(cfg['out_channels'])
        self.w_in, self.b_in = env.up(_kmaj(g('conv_in.weight'))), env.up(g('conv_in.bias'))
        self.w_out, self.b_out = env.up(_kmaj(g('conv_out.weight'))), env.up(g('conv_out.bias'))
        self.te_w1, self.te_b1 = g('time_embedding.linear_1.weight'), g('time_embedding.linear_1.bias')
        self.te_w2, self.te_b2 = g('time_embedding.linear_2.weight'), g('time_embedding.linear_2.bias')
        self.temb_dim = self.te_w2.shape[0]

        def conv_pair(p):
            return env.up(_kmaj(g(p + '.weight'))), env.up(g(p + '.bias'))

        self.down, self.up_blocks = [], []
        h, w = H, W
        for i in range(self.nlev):
            dtypes = cfg['down_block_types'][i]
            has_attn = dtypes.startswith('CrossAttn')
            blk = dict(h=h, w=w, resnets=[], attns=[],
                       dn=None, dn_in=None, has_attn=has_attn, level=i)
            for kk in range(self.lpb):
                blk['resnets'].append(ResBlockF32(env, sd, 'down_blocks.%d.resnets.%d.' % (i, kk),
                                                  N, h, w, groups, eps))
                if has_attn:
                    blk['attns'].append(Transformer2DF32(
                        env, sd, 'down_blocks.%d.attentions.%d.' % (i, kk), N, h, w))
            if i < self.nlev - 1:
                blk['dn'] = conv_pair('down_blocks.%d.downsamplers.0.conv' % i)
                h, w = h // 2, w // 2
            self.down.append(blk)
        # mid
        mid_has_attn = cfg.get('mid_block_type', 'UNetMidBlock2DCrossAttn') != None
        self.mid = [ResBlockF32(env, sd, 'mid_block.resnets.0.', N, h, w, groups, eps)]
        if mid_has_attn:
            self.mid.append(Transformer2DF32(env, sd, 'mid_block.attentions.0.', N, h, w))
        self.mid.append(ResBlockF32(env, sd, 'mid_block.resnets.1.', N, h, w, groups, eps))
        # up
        h, w = H >> (self.nlev - 1), W >> (self.nlev - 1)
        for j in range(self.nlev):
            lvl = self.nlev - 1 - j
            utypes = cfg['up_block_types'][j]
            has_attn = utypes.startswith('CrossAttn')
            blk = dict(h=h, w=w, resnets=[], attns=[], up=None, up_in=None, has_attn=has_attn,
                       level=lvl)
            for kk in range(self.lpb + 1):     # ★ diffusers 的 up block 是 lpb+1 个 resnet
                blk['resnets'].append(ResBlockF32(env, sd, 'up_blocks.%d.resnets.%d.' % (j, kk),
                                                  N, h, w, groups, eps))
                if has_attn:
                    blk['attns'].append(Transformer2DF32(
                        env, sd, 'up_blocks.%d.attentions.%d.' % (j, kk), N, h, w))
            if j < self.nlev - 1:
                blk['up'] = conv_pair('up_blocks.%d.upsamplers.0.conv' % j)
                h, w = h * 2, w * 2
            self.up_blocks.append(blk)
        self.gn_out = GroupNormF32(env, N, self.C0, H, W, groups, eps)
        env.dev.up_into(self.gn_out.gamma, g('conv_norm_out.weight'))
        env.dev.up_into(self.gn_out.beta, g('conv_norm_out.bias'))
        self.temb_np = None

    # ---------- 工具 ----------
    def _tok2nchw(self, tok, c, h, w):
        d, k = self.env.dev, self.env.k
        out = d.buf(self.N * c * h * w * 4)
        k['f32_nhwc2nchw'](d.q, _grid(self.N * c * h * w), None, tok, out,
                            np.int32(self.N), np.int32(c), np.int32(h), np.int32(w))
        return out

    def _nchw2tok(self, x, c, h, w):
        d, k = self.env.dev, self.env.k
        out = d.buf(self.N * c * h * w * 4)
        k['f32_nchw2nhwc'](d.q, _grid(self.N * c * h * w), None, x, out,
                            np.int32(self.N), np.int32(c), np.int32(h), np.int32(w))
        return out

    def _conv(self, x, wT, b, cin, cout, h, w, K=3, stride=1, pad=1):
        y_tok, cols, sh = self.env.conv_fwd(x, wT, b, self.N, cin, h, w, cout,
                                            K=K, stride=stride, pad=pad)
        return self._tok2nchw(y_tok, cout, sh[2], sh[3]), cols, sh

    def temb_host(self, t_np):
        emb = timestep_embedding_host(t_np, self.te_w1.shape[1])
        h1 = emb @ self.te_w1.T + self.te_b1
        a1 = h1 / (1.0 + np.exp(-h1))
        return (a1 @ self.te_w2.T + self.te_b2).astype(np.float32)

    def _add(self, a, b):
        assert a.size == b.size, ('_add 尺寸不符', a.size, b.size)
        d = self.env.dev
        out = d.buf(a.size)
        n = a.size // 4
        self.env.k['f32_add'](d.q, _grid(n), None, a, b, out, np.int32(n))
        return out

    # ---------- 前向 ----------
    def forward(self, x, ctx_tok, t_np):
        d, k = self.env.dev, self.env.k
        self.temb_np = self.temb_host(t_np)
        temb = self.env.up(self.temb_np)
        h, cols_in, sh_in = self._conv(x, self.w_in, self.b_in, self.Cin, self.C0, self.H, self.W)
        cur_c = self.C0
        res = [(h, cur_c, self.H, self.W)]
        self.down_meta = {}
        for i, blk in enumerate(self.down):
            for kk, rb in enumerate(blk['resnets']):
                h = rb.forward(h, temb)
                cur_c = rb.C
                if blk['has_attn']:
                    h = blk['attns'][kk].forward(h, ctx_tok)
                res.append((h, cur_c, blk['h'], blk['w']))
            if blk['dn'] is not None:
                blk['dn_in'] = h
                h, cols, sh = self._conv(h, blk['dn'][0], blk['dn'][1], cur_c, cur_c,
                                          blk['h'], blk['w'], K=3, stride=2, pad=1)
                self.down_meta[i] = (cols, sh)
                res.append((h, cur_c, sh[2], sh[3]))
        # mid
        h = self.mid[0].forward(h, temb)
        cur_c = self.mid[0].C
        if len(self.mid) == 3:
            h = self.mid[1].forward(h, ctx_tok)
            h = self.mid[2].forward(h, temb)
            cur_c = self.mid[2].C
        # up
        pop_order = []
        for j, blk in enumerate(self.up_blocks):
            for kk, rb in enumerate(blk['resnets']):
                ridx = len(res) - 1
                skip, skip_c, _sh, _sw = res.pop()
                pop_order.append((j, kk, ridx))
                assert rb.Cin == cur_c + skip_c, ('up 通道不符', j, kk, rb.Cin, cur_c,
                                                 skip_c)
                cat = d.buf(self.N * rb.Cin * blk['h'] * blk['w'] * 4)
                k['f32_cat2'](d.q, _grid(self.N * rb.Cin * blk['h'] * blk['w']), None,
                              h, skip, cat, np.int32(self.N), np.int32(cur_c),
                              np.int32(skip_c), np.int32(blk['h'] * blk['w']))
                h = rb.forward(cat, temb)
                cur_c = rb.C
                if blk['has_attn']:
                    h = blk['attns'][kk].forward(h, ctx_tok)
            if blk['up'] is not None:
                hh, ww = blk['h'] * 2, blk['w'] * 2
                up_buf = d.buf(self.N * cur_c * hh * ww * 4)
                k['f32_upsample2'](d.q, _grid(self.N * cur_c * hh * ww), None, h, up_buf,
                                   np.int32(self.N), np.int32(cur_c),
                                   np.int32(blk['h']), np.int32(blk['w']))
                blk['up_in'] = up_buf
                h, cols, sh = self._conv(up_buf, blk['up'][0], blk['up'][1], cur_c, cur_c, hh, ww)
                blk['up_meta'] = (cols, sh)
        self.saved = dict(temb=temb, x_in=x, cols_in=cols_in, sh_in=sh_in, up_last=h,
                          ctx=ctx_tok, pop_order=pop_order,
                          res_meta=[(c, hh, ww) for _a, c, hh, ww in
                                    [(None, r[1], r[2], r[3]) for r in res]])
        # res_meta 必须覆盖所有下标：重新按顺序记一遍
        meta = [(self.C0, self.H, self.W)]
        cur = self.C0
        for i, blk in enumerate(self.down):
            for rb in blk['resnets']:
                cur = rb.C
                meta.append((cur, blk['h'], blk['w']))
            if blk['dn'] is not None:
                meta.append((cur, blk['h'] // 2, blk['w'] // 2))
        self.saved['res_meta'] = meta
        g_out = d.buf(self.N * self.C0 * self.H * self.W * 4)
        self.gn_out.forward(h, g_out)
        a = d.buf(self.N * self.C0 * self.H * self.W * 4)
        k['f32_silu'](d.q, _grid(self.N * self.C0 * self.H * self.W), None, g_out, a,
                      np.int32(self.N * self.C0 * self.H * self.W))
        y, cols_out, sh_out = self._conv(a, self.w_out, self.b_out, self.C0, self.Cout,
                                         self.H, self.W)
        self.saved.update(gn_out=g_out, a=a, cols_out=cols_out, sh_out=sh_out)
        return y
