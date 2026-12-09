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

    def param_list(self):
        out = [('conv_in.w', self.w_in, self.Cin * 9 * self.C0),
               ('conv_in.b', self.b_in, self.Cin),
               ('conv_out.w', self.w_out, self.C0 * 9 * self.Cout),
               ('conv_out.b', self.b_out, self.Cout),
               ('gn_out.w', self.gn_out.gamma, self.C0),
               ('gn_out.b', self.gn_out.beta, self.C0)]
        for i, blk in enumerate(self.down):
            for kk, rb in enumerate(blk['resnets']):
                for nm, (buf, n) in rb.param_map().items():
                    out.append(('down%d_%d.%s' % (i, kk, nm), buf, n))
            if blk['has_attn']:
                for kk, at in enumerate(blk['attns']):
                    for nm, (buf, n) in at.param_map().items():
                        out.append(('down%d_%d.attn.%s' % (i, kk, nm), buf, n))
            if blk['dn'] is not None:
                c = blk['resnets'][-1].C
                out.append(('ds%d.w' % i, blk['dn'][0], c * 9 * c))
                out.append(('ds%d.b' % i, blk['dn'][1], c))
        for tag, rb in (('mid0', self.mid[0]), ('mid2', self.mid[-1])):
            for nm, (buf, n) in rb.param_map().items():
                out.append(('%s.%s' % (tag, nm), buf, n))
        if len(self.mid) == 3:
            for nm, (buf, n) in self.mid[1].param_map().items():
                out.append(('mid_attn.%s' % nm, buf, n))
        for j, blk in enumerate(self.up_blocks):
            for kk, rb in enumerate(blk['resnets']):
                for nm, (buf, n) in rb.param_map().items():
                    out.append(('up%d_%d.%s' % (j, kk, nm), buf, n))
            if blk['has_attn']:
                for kk, at in enumerate(blk['attns']):
                    for nm, (buf, n) in at.param_map().items():
                        out.append(('up%d_%d.attn.%s' % (j, kk, nm), buf, n))
            if blk['up'] is not None:
                c = blk['resnets'][-1].C
                out.append(('ups%d.w' % j, blk['up'][0], c * 9 * c))
                out.append(('ups%d.b' % j, blk['up'][1], c))
        return out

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
        self.down_idx = {}
        for i, blk in enumerate(self.down):
            for kk, rb in enumerate(blk['resnets']):
                h = rb.forward(h, temb)
                cur_c = rb.C
                if blk['has_attn']:
                    h = blk['attns'][kk].forward(h, ctx_tok)
                res.append((h, cur_c, blk['h'], blk['w']))
                self.down_idx.setdefault(i, {'res': [], 'dn': None})['res'].append(len(res) - 1)
            if blk['dn'] is not None:
                blk['dn_in'] = h
                h, cols, sh = self._conv(h, blk['dn'][0], blk['dn'][1], cur_c, cur_c,
                                          blk['h'], blk['w'], K=3, stride=2, pad=1)
                self.down_meta[i] = (cols, sh)
                res.append((h, cur_c, sh[2], sh[3]))
                self.down_idx[i]['dn'] = len(res) - 1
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

    # ---------- 反向 ----------
    def backward(self, dy, ctx_tok):
        env, d, k = self.env, self.env.dev, self.env.k
        S = self.saved
        C0, Cin, Cout = self.C0, self.Cin, self.Cout
        self._pop_index = {(a, b): c for a, b, c in S['pop_order']}
        grads = {}
        # conv_out
        dy_tok = self._nchw2tok(dy, Cout, self.H, self.W)
        da, dw_out, db_out = conv_bwd(env, dy_tok, S['a'], self.w_out, S['cols_out'],
                                      S['sh_out'], self.N, C0, self.H, self.W, Cout)
        grads['conv_out.w'] = (dw_out, C0 * 9 * Cout)
        grads['conv_out.b'] = (db_out, Cout)
        g_ = d.buf(self.N * C0 * self.H * self.W * 4)
        k['f32_silu_bwd'](d.q, _grid(self.N * C0 * self.H * self.W), None, da, S['gn_out'], g_,
                          np.int32(self.N * C0 * self.H * self.W))
        dh = self.gn_out.backward(g_, S['up_last'])
        grads['gn_out.w'] = (self.gn_out.dgamma, C0)
        grads['gn_out.b'] = (self.gn_out.dbeta, C0)
        temb_grad = None

        def take_rb(grads, rb, tag, temb_grad, dst):
            grads[tag + '.w1'] = (rb.dw1T, rb.Cin * 9 * rb.C)
            grads[tag + '.w2'] = (rb.dw2T, rb.C * 9 * rb.C)
            grads[tag + '.wt'] = (rb.dwt, rb.C * self.temb_dim)
            grads[tag + '.bt'] = (rb.dbt, rb.C)
            grads[tag + '.b1'] = (rb.db1, rb.C)
            grads[tag + '.b2'] = (rb.db2, rb.C)
            grads[tag + '.gn1.g'] = (rb.gn1.dgamma, rb.Cin)
            grads[tag + '.gn1.b'] = (rb.gn1.dbeta, rb.Cin)
            grads[tag + '.gn2.g'] = (rb.gn2.dgamma, rb.C)
            grads[tag + '.gn2.b'] = (rb.gn2.dbeta, rb.C)
            if rb.wsc is not None:
                grads[tag + '.wsc'] = (rb.dsc, rb.C * rb.Cin)
                grads[tag + '.bsc'] = (rb.dbsc, rb.C)
            return dst if temb_grad is None else self._add(temb_grad, dst)

        def take_at(grads, at, tag):
            for gk, gb in at.grads.items():
                grads[tag + '.' + gk] = (gb, at.grad_n[gk])

        # up（逆序）
        dskip = {}
        cur_c = self.mid[-1].C
        for j in reversed(range(len(self.up_blocks))):
            blk = self.up_blocks[j]
            if blk['up'] is not None:
                cols, sh = blk['up_meta']
                hh, ww = sh[2], sh[3]
                dh_tok = self._nchw2tok(dh, cur_c, hh, ww)
                dup, dwv, dbv = conv_bwd(env, dh_tok, blk['up_in'], blk['up'][0], cols, sh,
                                         self.N, cur_c, hh, ww, cur_c)
                grads['ups%d.w' % j] = (dwv, cur_c * 9 * cur_c)
                grads['ups%d.b' % j] = (dbv, cur_c)
                dh2 = d.buf(self.N * cur_c * blk['h'] * blk['w'] * 4)
                k['f32_downsample2'](d.q, _grid(self.N * cur_c * blk['h'] * blk['w']), None,
                                     dup, dh2, np.int32(self.N), np.int32(cur_c),
                                     np.int32(blk['h']), np.int32(blk['w']))
                dh = dh2
            for kk in reversed(range(len(blk['resnets']))):
                rb = blk['resnets'][kk]
                if blk['has_attn']:
                    dh = blk['attns'][kk].backward(dh, ctx_tok)
                    take_at(grads, blk['attns'][kk], 'up%d_%d.attn' % (j, kk))
                dh, dst = rb.backward(dh, S['temb'])
                temb_grad = take_rb(grads, rb, 'up%d_%d' % (j, kk), temb_grad, dst)
                ridx = self._pop_index[(j, kk)]
                skip_c = S['res_meta'][ridx][0]
                cur_c = rb.Cin - skip_c
                dc1 = d.buf(self.N * cur_c * blk['h'] * blk['w'] * 4)
                dc2 = d.buf(self.N * skip_c * blk['h'] * blk['w'] * 4)
                k['f32_split2'](d.q, _grid(self.N * rb.Cin * blk['h'] * blk['w']), None,
                                dh, dc1, dc2, np.int32(self.N), np.int32(cur_c),
                                np.int32(skip_c), np.int32(blk['h'] * blk['w']))
                dh = dc1
                dskip[ridx] = dc2
        # mid（逆序）
        if len(self.mid) == 3:
            dh, dst = self.mid[2].backward(dh, S['temb'])
            temb_grad = take_rb(grads, self.mid[2], 'mid2', temb_grad, dst)
            dh = self.mid[1].backward(dh, ctx_tok)
            take_at(grads, self.mid[1], 'mid_attn')
            dh, dst = self.mid[0].backward(dh, S['temb'])
            temb_grad = take_rb(grads, self.mid[0], 'mid0', temb_grad, dst)
        else:
            dh, dst = self.mid[0].backward(dh, S['temb'])
            temb_grad = take_rb(grads, self.mid[0], 'mid0', temb_grad, dst)
        # down（逆序）—— skip 下标全部来自前向实测
        for i in reversed(range(len(self.down))):
            blk = self.down[i]
            cur_c = blk['resnets'][-1].C
            if blk['dn'] is not None:
                ridx = self.down_idx[i]['dn']
                if ridx in dskip:
                    dh = self._add(dh, dskip.pop(ridx))
                cols_dn, sh_dn = self.down_meta[i]
                dh_tok = self._nchw2tok(dh, cur_c, sh_dn[2], sh_dn[3])
                dxn, dwv, dbv = conv_bwd(env, dh_tok, blk['dn_in'], blk['dn'][0], cols_dn,
                                         sh_dn, self.N, cur_c, blk['h'], blk['w'], cur_c,
                                         K=3, stride=2, pad=1)
                grads['ds%d.w' % i] = (dwv, cur_c * 9 * cur_c)
                grads['ds%d.b' % i] = (dbv, cur_c)
                dh = dxn
            for kk in reversed(range(len(blk['resnets']))):
                ridx = self.down_idx[i]['res'][kk]
                if ridx in dskip:
                    dh = self._add(dh, dskip.pop(ridx))
                rb = blk['resnets'][kk]
                if blk['has_attn']:
                    dh = blk['attns'][kk].backward(dh, ctx_tok)
                    take_at(grads, blk['attns'][kk], 'down%d_%d.attn' % (i, kk))
                dh, dst = rb.backward(dh, S['temb'])
                temb_grad = take_rb(grads, rb, 'down%d_%d' % (i, kk), temb_grad, dst)
        # 剩下的 skip（conv_in 及沿途未被消费的）
        for ridx in sorted(dskip):
            dh = self._add(dh, dskip[ridx])
        # conv_in
        dh_tok = self._nchw2tok(dh, C0, self.H, self.W)
        dx, dw_in, db_in = conv_bwd(env, dh_tok, S['x_in'], self.w_in, S['cols_in'], S['sh_in'],
                                    self.N, Cin, self.H, self.W, C0)
        grads['conv_in.w'] = (dw_in, Cin * 9 * C0)
        grads['conv_in.b'] = (db_in, Cin)
        self.grads = grads
        self.temb_grad = temb_grad
        return dx
