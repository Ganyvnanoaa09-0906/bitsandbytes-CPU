# -*- coding: utf-8 -*-
"""sd_unet.py — 用真实 checkpoint 权重组装完整 SD UNet（前向 + 反向），与 diffusers 对拍。

拓扑由 checkpoint 决定（bk-sdm-tiny：3 级 down/up、layers_per_block=1、无 mid block）：

    h = conv_in(x)                                (4 → 320)
    res = [(h, 320)]
    for i in 0..2:                                CrossAttnDownBlock2D
        h = resnets[i](h, temb); h = attn[i](h, ctx)
        res.append((h, C));  idx_res[i] = len(res)-1
        if i < 2: h = downsample(h); res.append((h, C)); idx_ds[i] = len(res)-1
    for j in 0..2:                                CrossAttnUpBlock2D
        for k in 0,1:
            (skip, skip_c), ridx = res.pop()      ← 先 hidden 后 skip 拼接
            h = cat(h, skip); h = resnets[k](h, temb); h = attns[k](h, ctx)
        if j < 2: h = upsample(h)                 (nearest 2× + conv3×3)
    h = silu(norm_out(h)); y = conv_out(h)

反向按同一顺序逆推；skip 的梯度用 res 下标记账，避免"栈序"搞混。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.conv_t as CT
import gt1030.igpu_conv as IC
import gt1030.igpu_gn as GNMOD
from gt1030.sd_blocks import TimeEmbed, kernels as sd_kernels, _grid
from gt1030.sd_resblock import ResBlockT, conv_bias_nchw
from gt1030.sd_transformer_t2d import Transformer2D
from gt1030.unet_train_net import extra_kernels as net_kernels

SPLIT_SRC = r"""
// cat2_ch 的逆：从 (N,C1+C2,HW) 拆出前 C1、后 C2 通道
__kernel void split2_ch(__global const half* y, __global half* a, __global half* b,
                        int N, int C1, int C2, int HW) {
    long i = get_global_id(0);
    long total = (long)N * (C1 + C2) * HW;
    if (i >= total) return;
    int hw = (int)(i % HW); long t = i / HW;
    int c = (int)(t % (C1 + C2)); long n = t / (C1 + C2);
    if (c < C1) a[n * (long)C1 * HW + (long)c * HW + hw] = y[i];
    else        b[n * (long)C2 * HW + (long)(c - C1) * HW + hw] = y[i];
}
"""


def _kmaj(w):
    return np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(w.shape[1] * w.shape[2] *
                                                                w.shape[3], w.shape[0]))


class SDUNet(object):
    def __init__(self, dev, sd, N, H, W, groups=32, eps=1e-5):
        self.dev, self.N, self.H, self.W = dev, N, H, W
        self.G, self.eps = groups, eps
        self.k = sd_kernels(dev)
        self.kk = net_kernels(dev)
        import pyopencl as cl
        self._split_k = cl.Program(dev.ctx, SPLIT_SRC).build().split2_ch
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
        for i in range(3):
            rb = ResBlockT(dev, sd, 'down_blocks.%d.resnets.0.' % i, N, h, w, groups, eps)
            at = Transformer2D(dev, sd, 'down_blocks.%d.attentions.0.' % i, N, h, w)
            dn = conv_pair('down_blocks.%d.downsamplers.0.conv' % i) if i < 2 else None
            self.down.append(dict(rb=rb, at=at, dn=dn, h=h, w=w))
            if dn is not None:
                h, w = h // 2, w // 2
        h, w = H >> 2, W >> 2
        for j in range(3):
            blk = dict(resnets=[], attns=[], up=None, h=h, w=w)
            for kk in (0, 1):
                blk['resnets'].append(ResBlockT(dev, sd, 'up_blocks.%d.resnets.%d.' % (j, kk),
                                                N, h, w, groups, eps))
                blk['attns'].append(Transformer2D(dev, sd, 'up_blocks.%d.attentions.%d.' % (j, kk),
                                                  N, h, w))
            if j < 2:
                blk['up'] = conv_pair('up_blocks.%d.upsamplers.0.conv' % j)
                h, w = h * 2, w * 2
            self.up_blocks.append(blk)
        self.gn_out = GNMOD.GroupNorm(dev, N, self.C0, H, W, groups, eps=eps)
        dev.up_into(self.gn_out.gamma, g('conv_norm_out.weight'))
        dev.up_into(self.gn_out.beta, g('conv_norm_out.bias'))
        # 梯度缓冲
        self._gw = {}
        self.dw_in = self._grad('conv_in', self.Cin * 9 * self.C0)
        self.db_in = self._grad('conv_in_b', self.Cin)
        self.dw_out = self._grad('conv_out', self.C0 * 9 * self.Cout)
        self.db_out = self._grad('conv_out_b', self.Cout)
        for i in range(3):
            if self.down[i]['dn'] is not None:
                wT = self.down[i]['dn'][0]
                self._grad('ds%d' % i, self.down[i]['rb'].C * 9 * self.down[i]['rb'].C)
                self._grad('ds%d_b' % i, self.down[i]['rb'].C)
            if self.up_blocks[i]['up'] is not None:
                c = self.up_blocks[i]['resnets'][-1].C
                self._grad('ups%d' % i, c * 9 * c)
                self._grad('ups%d_b' % i, c)

    def _bsnap(self, name, buf, c, h, w):
        cb = getattr(self, 'snap_cb', None)
        if cb is not None:
            cb(name, buf, c, h, w)

    def _grad(self, name, n):
        if name not in self._gw:
            self._gw[name] = self.dev.buf(int(n) * 2)
        return self._gw[name]

    # ---------------- 前向 ----------------
    def forward(self, x, ctx_tok, t_np):
        d, k, N = self.dev, self.k, self.N
        temb = self.te.forward(t_np)
        h, cols_in, sh_in = conv_bias_nchw(d, x, self.w_in, self.b_in, N, self.Cin, self.C0,
                                           self.H, self.W, k)
        cur_c = self.C0
        res = [(h, cur_c)]
        res_meta = [(cur_c, self.H, self.W)]
        idx_res, idx_ds = {}, {}
        self.down_cols = {}
        for i, blk in enumerate(self.down):
            h = blk['rb'].forward(h, temb)
            cur_c = blk['rb'].C
            h = blk['at'].forward(h, ctx_tok)
            res.append((h, cur_c))
            res_meta.append((cur_c, blk['h'], blk['w']))
            idx_res[i] = len(res) - 1
            if blk['dn'] is not None:
                wT, b = blk['dn']
                # 手写带 stride 的 conv，保留 cols 供反向
                y, cols, sh = CT.forward_t(d, h, wT, N, cur_c, blk['h'], blk['w'], cur_c,
                                           K=3, stride=2, pad=1, keep_cols=True)
                M = N * sh[2] * sh[3]
                k['add_row_vec'](d.q, _grid(M * cur_c), None, y, b, np.int32(M), np.int32(cur_c))
                hn = d.buf(N * cur_c * sh[2] * sh[3] * 2)
                IC.K(d)['nhwc2nchw'](d.q, _grid(N * cur_c * sh[2] * sh[3]), None, y, hn,
                                     np.int32(N), np.int32(cur_c), np.int32(sh[2]), np.int32(sh[3]))
                d.q.finish()
                self.down_cols[i] = (cols, sh)
                h = hn
                res.append((h, cur_c))
                res_meta.append((cur_c, blk['h'] // 2, blk['w'] // 2))
                idx_ds[i] = len(res) - 1
        pop_order = []
        for j, blk in enumerate(self.up_blocks):
            for kk in (0, 1):
                ridx = len(res) - 1
                skip, skip_c = res.pop()
                pop_order.append((j, kk, ridx))
                rb = blk['resnets'][kk]
                assert rb.Cin == cur_c + skip_c, (rb.Cin, cur_c, skip_c)
                cat = d.buf(N * rb.Cin * blk['h'] * blk['w'] * 2)
                self.kk['cat2_ch'](d.q, _grid(N * rb.Cin * blk['h'] * blk['w']), None,
                                   h, skip, cat, np.int32(N), np.int32(cur_c),
                                   np.int32(skip_c), np.int32(blk['h'] * blk['w']))
                h = rb.forward(cat, temb)
                cur_c = rb.C
                h = blk['attns'][kk].forward(h, ctx_tok)
            if blk['up'] is not None:
                wT, b = blk['up']
                hh, ww = blk['h'] * 2, blk['w'] * 2
                up_buf = d.buf(N * cur_c * hh * ww * 2)
                IC.K(d)['upsample2x'](d.q, _grid(N * cur_c * hh * ww), None, h, up_buf,
                                      np.int32(N), np.int32(cur_c),
                                      np.int32(blk['h']), np.int32(blk['w']))
                y, cols, sh = CT.forward_t(d, up_buf, wT, N, cur_c, hh, ww, cur_c,
                                           K=3, stride=1, pad=1, keep_cols=True)
                M = N * hh * ww
                k['add_row_vec'](d.q, _grid(M * cur_c), None, y, b, np.int32(M), np.int32(cur_c))
                hn = d.buf(N * cur_c * hh * ww * 2)
                IC.K(d)['nhwc2nchw'](d.q, _grid(N * cur_c * hh * ww), None, y, hn,
                                     np.int32(N), np.int32(cur_c), np.int32(hh), np.int32(ww))
                d.q.finish()
                blk['up_cols'] = (cols, sh)
                h = hn
        up_last = h
        g_out = d.buf(N * self.C0 * self.H * self.W * 2)
        self.gn_out.forward(h, g_out)
        a = d.buf(N * self.C0 * self.H * self.W * 2)
        k['silu_fwd'](d.q, _grid(N * self.C0 * self.H * self.W), None, g_out, a,
                      np.int32(N * self.C0 * self.H * self.W))
        y, cols_out, sh_out = conv_bias_nchw(d, a, self.w_out, self.b_out, N, self.C0, self.Cout,
                                             self.H, self.W, k)
        self.saved = dict(temb=temb, cols_in=cols_in, sh_in=sh_in, gn_out=g_out, a=a,
                          cols_out=cols_out, sh_out=sh_out, up_last=up_last, ctx=ctx_tok,
                          idx_res=idx_res, idx_ds=idx_ds, pop_order=pop_order,
                          res_meta=res_meta)
        return y

    # ---------------- 反向 ----------------
    def backward(self, dy):
        d, k, N, S = self.dev, self.k, self.N, self.saved
        C0, Cin, Cout = self.C0, self.Cin, self.Cout
        idx_res, idx_ds = S['idx_res'], S['idx_ds']
        self._pop_index = {(a, b): c for a, b, c in S['pop_order']}
        # 1) conv_out
        dy_tok = d.buf(N * Cout * self.H * self.W * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(N * Cout * self.H * self.W), None, dy, dy_tok,
                             np.int32(N), np.int32(Cout), np.int32(self.H), np.int32(self.W))
        da = d.buf(N * C0 * self.H * self.W * 2)
        CT.backward_t(d, dy_tok, da, self.dw_out, self.w_out, S['cols_out'], S['sh_out'],
                      N, C0, self.H, self.W, Cout)
        d.up_into(self.db_out, d.down(dy_tok, (N * self.H * self.W, Cout)).astype(np.float32)
                  .sum(axis=0).astype(np.float16))
        # 2) silu + norm_out
        self._bsnap('conv_out', dy, Cout, self.H, self.W)
        dg = d.buf(N * C0 * self.H * self.W * 2)
        k['silu_bwd'](d.q, _grid(N * C0 * self.H * self.W), None, da, S['gn_out'], dg,
                      np.int32(N * C0 * self.H * self.W))
        self._bsnap('conv_norm_out', dg, C0, self.H, self.W)
        dh = d.buf(N * C0 * self.H * self.W * 2)
        self.gn_out.backward(dg, S['up_last'], dh)
        # 3) up 块（逆序）：每一步的 skip 梯度用 res 下标记账
        dskip = {}
        cur_c = C0
        temb_grad = None
        for j in reversed(range(len(self.up_blocks))):
            blk = self.up_blocks[j]
            if blk['up'] is not None:
                wT, b = blk['up']
                hh, ww = blk['h'] * 2, blk['w'] * 2
                cols, sh = blk['up_cols']
                dwv = self._grad('ups%d' % j, cur_c * 9 * cur_c)
                dbv = self._grad('ups%d_b' % j, cur_c)
                self._bsnap('up_blocks.%d.upsamplers.0' % j, dh, cur_c, hh, ww)
                dup = d.buf(N * cur_c * hh * ww * 2)
                CT.backward_t(d, dh, dup, dwv, wT, cols, sh, N, cur_c, hh, ww, cur_c)
                d.up_into(dbv, d.down(dh, (N * hh * ww, cur_c)).astype(np.float32).sum(axis=0)
                          .astype(np.float16))
                dh2 = d.buf(N * cur_c * blk['h'] * blk['w'] * 2)
                IC.K(d)['downsample_sum2x'](d.q, _grid(N * cur_c * blk['h'] * blk['w']), None,
                                            dup, dh2, np.int32(N), np.int32(cur_c),
                                            np.int32(blk['h']), np.int32(blk['w']))
                dh = dh2
            for kk in (1, 0):
                rb = blk['resnets'][kk]
                at = blk['attns'][kk]
                self._bsnap('up_blocks.%d.attentions.%d' % (j, kk), dh, cur_c, blk['h'], blk['w'])
                dh = at.backward(dh, S['ctx'])
                self._bsnap('up_blocks.%d.resnets.%d' % (j, kk), dh, cur_c, blk['h'], blk['w'])
                dh, dst = rb.backward(dh, S['temb'])
                temb_grad = dst if temb_grad is None else self._add(temb_grad, dst)
                # 拆 cat → (hidden, skip)
                ridx0 = self._pop_index.get((j, kk))
                skip_c, skip_h, skip_w = S['res_meta'][ridx0]
                cur_c = rb.Cin - skip_c           # 进 cat 的 hidden 通道数
                dc1 = d.buf(N * cur_c * blk['h'] * blk['w'] * 2)
                dc2 = d.buf(N * skip_c * blk['h'] * blk['w'] * 2)
                self._split_k(d.q, _grid(N * rb.Cin * blk['h'] * blk['w']), None,
                              dh, dc1, dc2, np.int32(N), np.int32(cur_c), np.int32(skip_c),
                              np.int32(blk['h'] * blk['w']))
                dh = dc1
                dskip[ridx0] = dc2
        # 4) down 块（逆序）
        for i in reversed(range(len(self.down))):
            blk = self.down[i]
            cur_c = blk['rb'].C
            keys_ds = idx_ds.get(i)
            if keys_ds is not None and keys_ds in dskip:
                dh = self._add(dh, dskip.pop(keys_ds))
            if blk['dn'] is not None:
                wT, b = blk['dn']
                cols, sh = self.down_cols[i]
                dwv = self._grad('ds%d' % i, cur_c * 9 * cur_c)
                dbv = self._grad('ds%d_b' % i, cur_c)
                self._bsnap('down_blocks.%d.downsamplers.0' % i, dh, cur_c, blk['h'] // 2, blk['w'] // 2)
                dxn = d.buf(N * cur_c * blk['h'] * blk['w'] * 2)
                # 下采样是 stride-2 卷积：col2im 必须用同样的 stride（fp32 版就是这里漏了，
                # 表现为"形状对、值全错"；fp16 版同样漏了，所以之前的 dX 0.64 里混了这个 bug）
                CT.backward_t(d, dh, dxn, dwv, wT, cols, sh, N, cur_c, blk['h'], blk['w'],
                              cur_c, K=3, stride=2, pad=1)
                d.up_into(dbv, d.down(dh, (N * sh[2] * sh[3], cur_c)).astype(np.float32)
                          .sum(axis=0).astype(np.float16))
                dh = dxn
            ki = idx_res[i]
            if ki in dskip:
                dh = self._add(dh, dskip.pop(ki))
            self._bsnap('down_blocks.%d.attentions.0' % i, dh, cur_c, blk['h'], blk['w'])
            dh = blk['at'].backward(dh, S['ctx'])
            self._bsnap('down_blocks.%d.resnets.0' % i, dh, cur_c, blk['h'], blk['w'])
            dh, dst = blk['rb'].backward(dh, S['temb'])
            temb_grad = dst if temb_grad is None else self._add(temb_grad, dst)
        # 5) conv_in
        if 0 in dskip:
            dh = self._add(dh, dskip.pop(0))
        self._bsnap('conv_in', dh, C0, self.H, self.W)
        dx_tok = d.buf(N * C0 * self.H * self.W * 2)
        IC.K(d)['nchw2nhwc'](d.q, _grid(N * C0 * self.H * self.W), None, dh, dx_tok,
                             np.int32(N), np.int32(C0), np.int32(self.H), np.int32(self.W))
        dx = d.buf(N * Cin * self.H * self.W * 2)
        CT.backward_t(d, dx_tok, dx, self.dw_in, self.w_in, S['cols_in'], S['sh_in'],
                      N, Cin, self.H, self.W, C0)
        d.up_into(self.db_in, d.down(dx_tok, (N * self.H * self.W, C0)).astype(np.float32)
                  .sum(axis=0).astype(np.float16))
        self.temb_grad = temb_grad
        self.grads = self._collect_grads()
        return dx

    def _collect_grads(self):
        """把各模块自己的梯度缓冲汇总成 {名字: (buffer, 元素数)}。"""
        out = {
            'conv_in': (self.dw_in, self.Cin * 9 * self.C0),
            'conv_in.b': (self.db_in, self.Cin),
            'conv_out': (self.dw_out, self.C0 * 9 * self.Cout),
            'conv_out.b': (self.db_out, self.Cout),
            'gn_out.w': (self.gn_out.dgamma, self.C0),
            'gn_out.b': (self.gn_out.dbeta, self.C0),
        }
        for i, blk in enumerate(self.down):
            rb, at = blk['rb'], blk['at']
            p_ = 'down%d' % i
            out[p_ + '.w1'] = (rb.dw1, rb.Cin * 9 * rb.C)
            out[p_ + '.w2'] = (rb.dw2, rb.C * 9 * rb.C)
            out[p_ + '.wt'] = (rb.dwt, rb.C * rb.temb_dim)
            out[p_ + '.b1'] = (rb.db1, rb.C)
            out[p_ + '.b2'] = (rb.db2, rb.C)
            out[p_ + '.temb_b'] = (rb.dbt, rb.C)
            if rb.wsc is not None:
                out[p_ + '.wsc'] = (rb.dsc, rb.C * rb.Cin)
                out[p_ + '.bsc'] = (rb.dbsc, rb.C)
            gn_ = getattr(at, 'grad_n', {})
            for gk, gb in getattr(at, 'grads', {}).items():
                out[p_ + '.attn.' + gk] = (gb, gn_.get(gk, at.C))
            if blk['dn'] is not None:
                c = rb.C
                out[p_ + '.ds'] = (self._gw['ds%d' % i], c * 9 * c)
                out[p_ + '.ds_b'] = (self._gw['ds%d_b' % i], c)
        for j, blk in enumerate(self.up_blocks):
            for kk in (0, 1):
                rb, at = blk['resnets'][kk], blk['attns'][kk]
                p_ = 'up%d_%d' % (j, kk)
                out[p_ + '.w1'] = (rb.dw1, rb.Cin * 9 * rb.C)
                out[p_ + '.w2'] = (rb.dw2, rb.C * 9 * rb.C)
                out[p_ + '.wt'] = (rb.dwt, rb.C * rb.temb_dim)
                out[p_ + '.b1'] = (rb.db1, rb.C)
                out[p_ + '.b2'] = (rb.db2, rb.C)
                if rb.wsc is not None:
                    out[p_ + '.wsc'] = (rb.dsc, rb.C * rb.Cin)
                    out[p_ + '.bsc'] = (rb.dbsc, rb.C)
                gn_ = getattr(at, 'grad_n', {})
                for gk, gb in getattr(at, 'grads', {}).items():
                    out[p_ + '.attn.' + gk] = (gb, gn_.get(gk, at.C))
            if blk['up'] is not None:
                c = blk['resnets'][-1].C
                out['up%d.ups' % j] = (self._gw['ups%d' % j], c * 9 * c)
                out['up%d.ups_b' % j] = (self._gw['ups%d_b' % j], c)
        return out

    def _add(self, a, b):
        # 尺寸不符必须**大声失败**：静默跳过会得到"看起来很合理但全错"的梯度
        assert a.size == b.size, ('_add 尺寸不符（skip 下标映射错）', a.size, b.size)
        n_half = a.size // 2
        out = self.dev.buf(a.size)
        self.k['add_half'](self.dev.q, _grid(n_half), None, a, b, out, np.int32(n_half))
        return out
