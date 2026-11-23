# -*- coding: utf-8 -*-
"""sd_fp32_unet.py — 真实 SD UNet 的 fp32 整网（前向 + 反向）。

拓扑与已验证的 fp16 版一致（bk-sdm-tiny：3 级 down/up、每级 resnet+attention、up 每级 2 对、无 mid）：
    conv_in → [down: resnet → attn → (downsample)] ×3，每步产出 skip
    → [up: cat(skip) → resnet → attn] ×2 ×3，块尾 upsample（最近邻 2× + conv3×3）
    → GroupNorm → SiLU → conv_out
skip 的 pop 顺序与通道数在**前向时记录**，反向按实测下标取（fp16 版在这里栽过两次）。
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

TIMESTEP_MIN = 1e-5


def timestep_embedding_host(t_np, dim=320, flip_sin_to_cos=True):
    """diffusers 的 get_timestep_embedding（host，fp32）。"""
    half = dim // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    args = t_np.astype(np.float32)[:, None] * freqs[None, :]
    if flip_sin_to_cos:
        return np.concatenate([np.cos(args), np.sin(args)], axis=-1).astype(np.float32)
    return np.concatenate([np.sin(args), np.cos(args)], axis=-1).astype(np.float32)


def _kmaj(w):
    return np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(-1, w.shape[0]))


class SDUNetF32(object):
    def __init__(self, env, sd, N, H, W, groups=32, eps=1e-5, ckpt=False):
        self.env, self.N, self.H, self.W, self.G, self.eps = env, N, H, W, groups, eps
        self.ckpt = ckpt
        g = lambda n: sd[n].astype(np.float32)                                # noqa: E731
        self.sd = sd
        wi, wo = g('conv_in.weight'), g('conv_out.weight')
        self.C0, self.Cin = int(wi.shape[0]), int(wi.shape[1])
        self.Cout = int(wo.shape[0])
        self.w_in, self.b_in = env.up(_kmaj(wi)), env.up(g('conv_in.bias'))
        self.w_out, self.b_out = env.up(_kmaj(wo)), env.up(g('conv_out.bias'))
        # 时间步（host 计算，权重留在 numpy；反向时按需算梯度）
        self.te_w1 = g('time_embedding.linear_1.weight')
        self.te_b1 = g('time_embedding.linear_1.bias')
        self.te_w2 = g('time_embedding.linear_2.weight')
        self.te_b2 = g('time_embedding.linear_2.bias')
        self.temb_dim = self.te_w2.shape[0]

        def conv_pair(prefix):
            w = g(prefix + '.weight')
            return env.up(_kmaj(w)), env.up(g(prefix + '.bias'))

        self.down, self.up_blocks = [], []
        h, w = H, W
        for i in range(3):
            rb = ResBlockF32(env, sd, 'down_blocks.%d.resnets.0.' % i, N, h, w, groups, eps)
            at = Transformer2DF32(env, sd, 'down_blocks.%d.attentions.0.' % i, N, h, w)
            dn = conv_pair('down_blocks.%d.downsamplers.0.conv' % i) if i < 2 else None
            self.down.append(dict(rb=rb, at=at, dn=dn, h=h, w=w))
            if dn is not None:
                h, w = h // 2, w // 2
        h, w = H >> 2, W >> 2
        for j in range(3):
            blk = dict(resnets=[], attns=[], up=None, h=h, w=w)
            for kk in (0, 1):
                blk['resnets'].append(ResBlockF32(env, sd, 'up_blocks.%d.resnets.%d.' % (j, kk),
                                                  N, h, w, groups, eps))
                blk['attns'].append(Transformer2DF32(env, sd, 'up_blocks.%d.attentions.%d.'
                                                     % (j, kk), N, h, w))
            if j < 2:
                blk['up'] = conv_pair('up_blocks.%d.upsamplers.0.conv' % j)
                h, w = h * 2, w * 2
            self.up_blocks.append(blk)
        self.gn_out = GroupNormF32(env, N, self.C0, H, W, groups, eps)
        env.dev.up_into(self.gn_out.gamma, g('conv_norm_out.weight'))
        env.dev.up_into(self.gn_out.beta, g('conv_norm_out.bias'))
        self._gw = {}
        if ckpt:
            from gt1030.sd_fp32_ckpt import CkptBlock
            for blk in self.down:
                blk['rb'] = CkptBlock(blk['rb'])
                blk['at'] = CkptBlock(blk['at'])
            for blk in self.up_blocks:
                for kk in range(len(blk['resnets'])):
                    blk['resnets'][kk] = CkptBlock(blk['resnets'][kk])
                    blk['attns'][kk] = CkptBlock(blk['attns'][kk])
            self.gn_out_ckpt = True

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

    def _conv(self, x_nchw, wT, b, cin, cout, h, w, K=3, stride=1, pad=1):
        env = self.env
        y_tok, cols, sh = env.conv_fwd(x_nchw, wT, b, self.N, cin, h, w, cout,
                                       K=K, stride=stride, pad=pad)
        return self._tok2nchw(y_tok, cout, sh[2], sh[3]), cols, sh

    def _bsnap(self, name, buf, c, h, w):
        cb = getattr(self, 'snap_cb', None)
        if cb is not None:
            cb(name, buf, c, h, w)

    def _grad(self, name, n):
        if name not in self._gw:
            self._gw[name] = self.env.dev.buf(int(n) * 4)
        return self._gw[name]

    def _add(self, a, b):
        assert a.size == b.size, ('_add 尺寸不符（skip 下标映射错）', a.size, b.size)
        d = self.env.dev
        out = d.buf(a.size)
        n = a.size // 4
        self.env.k['f32_add'](d.q, _grid(n), None, a, b, out, np.int32(n))
        return out

    def temb_host(self, t_np):
        """host 侧时间步：sinusoidal → linear1+SiLU → linear2。返回 (N, temb) numpy。"""
        emb = timestep_embedding_host(t_np, self.te_w1.shape[1])
        h1 = emb @ self.te_w1.T + self.te_b1
        a1 = h1 / (1.0 + np.exp(-h1))
        return (a1 @ self.te_w2.T + self.te_b2).astype(np.float32)

    def param_list(self):
        """[(name, buf, n)]，名字与 backward 里的 grads 键一致。"""
        out = [('conv_in.w', self.w_in, self.Cin * 9 * self.C0),
               ('conv_in.b', self.b_in, self.Cin),
               ('conv_out.w', self.w_out, self.C0 * 9 * self.Cout),
               ('conv_out.b', self.b_out, self.Cout),
               ('gn_out.w', self.gn_out.gamma, self.C0),
               ('gn_out.b', self.gn_out.beta, self.C0)]
        for i, blk in enumerate(self.down):
            for kk, (buf, n) in blk['rb'].param_map().items():
                out.append(('down%d.%s' % (i, kk), buf, n))
            for kk, (buf, n) in blk['at'].param_map().items():
                out.append(('down%d.attn.%s' % (i, kk), buf, n))
            if blk['dn'] is not None:
                out.append(('ds%d.w' % i, blk['dn'][0], blk['rb'].C * 9 * blk['rb'].C))
                out.append(('ds%d.b' % i, blk['dn'][1], blk['rb'].C))
        for j, blk in enumerate(self.up_blocks):
            for kk in (0, 1):
                for nm, (buf, n) in blk['resnets'][kk].param_map().items():
                    out.append(('up%d_%d.%s' % (j, kk, nm), buf, n))
                for nm, (buf, n) in blk['attns'][kk].param_map().items():
                    out.append(('up%d_%d.attn.%s' % (j, kk, nm), buf, n))
            if blk['up'] is not None:
                c = blk['resnets'][-1].C
                out.append(('ups%d.w' % j, blk['up'][0], c * 9 * c))
                out.append(('ups%d.b' % j, blk['up'][1], c))
        return out

    def _install_flash(self, min_T=2048, tile=128, cross_max_tk=512):
        """T 够大时把**自注意力**换成 tile 化（flash）实现；小 Tk 的交叉注意力仍走原实现。

        实测：T=1024 时 flash 比基线慢 1.6x（88 次额外 launch），T=4096 时快 1.8x、
        峰值 1616->114 MB（14.2x）。但 flash 只在自注意力（Tk==T）上验过；
        T=4096/Tk=77 的交叉注意力它没验过（实测会把整网输出打成 0），所以按 Tk 分流。
        """
        from gt1030.sd_fp32_flash import install
        n = 0
        for blk in list(self.down) + list(getattr(self, 'up_blocks', [])):
            for at in ([blk.get('at')] if 'at' in blk else blk.get('attns', [])):
                if at is None or at.T < min_T:
                    continue
                fa = install(at, tile=tile)
                o_at, o_bwd = at._flash_orig_attn, at._flash_orig_attn_bwd
                stack = []

                def _attn(q, k_, v, Tk, rq, rk, _o=o_at, _f=fa, _s=stack,
                          _mb=cross_max_tk):
                    if Tk < _mb:                      # 交叉注意力：走原实现
                        _s.append(0)
                        return _o(q, k_, v, Tk, rq, rk)
                    _s.append(1)
                    return _f.attn(q, k_, v, Tk, rq, rk)

                def _bwd(dO, _o=o_bwd, _f=fa, _s=stack):
                    return _f.bwd(dO) if _s.pop() else _o(dO)

                at._attn, at._attn_bwd = _attn, _bwd
                n += 1
        if n:
            print("  flash attention wired: %d blocks (T>=%d, tile=%d, cross Tk<%d 走原实现)"
                  % (n, min_T, tile, cross_max_tk), flush=True)
        return n

    # ---------- 前向 ----------
    def forward(self, x, ctx_tok, t_np):
        env, d = self.env, self.env.dev
        k = env.k
        temb_np = self.temb_host(t_np)
        temb = env.up(temb_np)
        self.temb_np = temb_np
        h, cols_in, sh_in = self._conv(x, self.w_in, self.b_in, self.Cin, self.C0, self.H, self.W)
        cur_c = self.C0
        res = [(h, cur_c, self.H, self.W)]
        idx_res, idx_ds = {}, {}
        self.down_meta = {}
        for i, blk in enumerate(self.down):
            h = blk['rb'].forward(h, temb)
            cur_c = blk['rb'].C
            h = blk['at'].forward(h, ctx_tok)
            res.append((h, cur_c, blk['h'], blk['w']))
            idx_res[i] = len(res) - 1
            if blk['dn'] is not None:
                wT, b = blk['dn']
                blk['dn_in'] = h
                h, cols, sh = self._conv(h, wT, b, cur_c, cur_c, blk['h'], blk['w'],
                                          K=3, stride=2, pad=1)
                self.down_meta[i] = (cols, sh)
                res.append((h, cur_c, sh[2], sh[3]))
                idx_ds[i] = len(res) - 1
        pop_order = []
        for j, blk in enumerate(self.up_blocks):
            for kk in (0, 1):
                ridx = len(res) - 1
                skip, skip_c, sh_, sw_ = res.pop()
                pop_order.append((j, kk, ridx))
                rb = blk['resnets'][kk]
                assert rb.Cin == cur_c + skip_c, (rb.Cin, cur_c, skip_c)
                cat = d.buf(self.N * rb.Cin * blk['h'] * blk['w'] * 4)
                k['f32_cat2'](d.q, _grid(self.N * rb.Cin * blk['h'] * blk['w']), None,
                              h, skip, cat, np.int32(self.N), np.int32(cur_c),
                              np.int32(skip_c), np.int32(blk['h'] * blk['w']))
                h = rb.forward(cat, temb)
                cur_c = rb.C
                h = blk['attns'][kk].forward(h, ctx_tok)
            if blk['up'] is not None:
                wT, b = blk['up']
                hh, ww = blk['h'] * 2, blk['w'] * 2
                up_buf = d.buf(self.N * cur_c * hh * ww * 4)
                k['f32_upsample2'](d.q, _grid(self.N * cur_c * hh * ww), None, h, up_buf,
                                   np.int32(self.N), np.int32(cur_c),
                                   np.int32(blk['h']), np.int32(blk['w']))
                h, cols, sh = self._conv(up_buf, wT, b, cur_c, cur_c, hh, ww)
                blk['up_meta'] = (cols, sh)
                blk['up_in'] = up_buf
        up_last = h
        g_out = d.buf(self.N * self.C0 * self.H * self.W * 4)
        self.gn_out.forward(h, g_out)
        a = d.buf(self.N * self.C0 * self.H * self.W * 4)
        k['f32_silu'](d.q, _grid(self.N * self.C0 * self.H * self.W), None, g_out, a,
                      np.int32(self.N * self.C0 * self.H * self.W))
        y, cols_out, sh_out = self._conv(a, self.w_out, self.b_out, self.C0, self.Cout,
                                         self.H, self.W)
        self.saved = dict(temb=temb, temb_np=temb_np, x_in=x, cols_in=cols_in, sh_in=sh_in,
                          gn_out=g_out, a=a, cols_out=cols_out, sh_out=sh_out,
                          up_last=up_last, ctx=ctx_tok, idx_res=idx_res, idx_ds=idx_ds,
                          pop_order=pop_order)
        # res_meta 需要与下标对齐：重新算一遍
        meta = [(self.C0, self.H, self.W)]
        cur = self.C0
        for i, blk in enumerate(self.down):
            cur = blk['rb'].C
            meta.append((cur, blk['h'], blk['w']))
            if blk['dn'] is not None:
                meta.append((cur, blk['h'] // 2, blk['w'] // 2))
        self.saved['res_meta'] = meta
        return y

    # ---------- 反向 ----------
    def backward(self, dy, ctx_tok):
        env, d, k = self.env, self.env.dev, self.env.k
        S = self.saved
        C0, Cin, Cout = self.C0, self.Cin, self.Cout
        idx_res, idx_ds = S['idx_res'], S['idx_ds']
        self._pop_index = {(a, b): c for a, b, c in S['pop_order']}
        grads = {}
        # 1) conv_out
        dy_tok = self._nchw2tok(dy, Cout, self.H, self.W)
        da_tok, dw_out, db_out = conv_bwd(env, dy_tok, S['a'], self.w_out, S['cols_out'],
                                          S['sh_out'], self.N, C0, self.H, self.W, Cout)
        grads['conv_out.w'] = (dw_out, C0 * 9 * Cout)
        grads['conv_out.b'] = (db_out, Cout)
        da = da_tok            # col2im 已给 NCHW
        # 2) silu + norm_out
        self._bsnap('conv_out', dy, Cout, self.H, self.W)
        dg = d.buf(self.N * C0 * self.H * self.W * 4)
        k['f32_silu_bwd'](d.q, _grid(self.N * C0 * self.H * self.W), None, da, S['gn_out'], dg,
                          np.int32(self.N * C0 * self.H * self.W))
        self._bsnap('conv_norm_out', dg, C0, self.H, self.W)
        dh = self.gn_out.backward(dg, S['up_last'])
        grads['gn_out.w'] = (self.gn_out.dgamma, C0)
        grads['gn_out.b'] = (self.gn_out.dbeta, C0)
        # 3) up 块（逆序）
        dskip = {}
        cur_c = C0
        temb_grad = None
        for j in reversed(range(3)):
            blk = self.up_blocks[j]
            if blk['up'] is not None:
                self._bsnap('up_blocks.%d.upsamplers.0' % j, dh, cur_c, blk['h'] * 2, blk['w'] * 2)
                wT, b = blk['up']
                cols, sh = blk['up_meta']
                hh, ww = sh[2], sh[3]
                dh_tok = self._nchw2tok(dh, cur_c, hh, ww)
                dup_tok, dwv, dbv = conv_bwd(env, dh_tok, blk['up_in'], wT, cols, sh,
                                             self.N, cur_c, hh, ww, cur_c)
                grads['ups%d.w' % j] = (dwv, cur_c * 9 * cur_c)
                grads['ups%d.b' % j] = (dbv, cur_c)
                dup = dup_tok
                dh2 = d.buf(self.N * cur_c * blk['h'] * blk['w'] * 4)
                k['f32_downsample2'](d.q, _grid(self.N * cur_c * blk['h'] * blk['w']), None,
                                     dup, dh2, np.int32(self.N), np.int32(cur_c),
                                     np.int32(blk['h']), np.int32(blk['w']))
                dh = dh2
            for kk in (1, 0):
                rb, at = blk['resnets'][kk], blk['attns'][kk]
                self._bsnap('up_blocks.%d.attentions.%d' % (j, kk), dh, cur_c, blk['h'], blk['w'])
                dh = at.backward(dh, ctx_tok)
                self._bsnap('up_blocks.%d.resnets.%d' % (j, kk), dh, cur_c, blk['h'], blk['w'])
                g_ = getattr(at, 'grads', {})
                for gk, gb in g_.items():
                    grads['up%d_%d.attn.%s' % (j, kk, gk)] = (gb, at.grad_n[gk])
                dh, dst = rb.backward(dh, self.saved['temb'])
                temb_grad = dst if temb_grad is None else self._add(temb_grad, dst)
                grads['up%d_%d.w1' % (j, kk)] = (rb.dw1T, rb.Cin * 9 * rb.C)
                grads['up%d_%d.bt' % (j, kk)] = (rb.dbt, rb.C)
                grads['up%d_%d.gn1.g' % (j, kk)] = (rb.gn1.dgamma, rb.Cin)
                grads['up%d_%d.gn1.b' % (j, kk)] = (rb.gn1.dbeta, rb.Cin)
                grads['up%d_%d.gn2.g' % (j, kk)] = (rb.gn2.dgamma, rb.C)
                grads['up%d_%d.gn2.b' % (j, kk)] = (rb.gn2.dbeta, rb.C)
                grads['up%d_%d.w2' % (j, kk)] = (rb.dw2T, rb.C * 9 * rb.C)
                grads['up%d_%d.wt' % (j, kk)] = (rb.dwt, rb.C * self.temb_dim)
                grads['up%d_%d.b1' % (j, kk)] = (rb.db1, rb.C)
                grads['up%d_%d.b2' % (j, kk)] = (rb.db2, rb.C)
                if rb.wsc is not None:
                    grads['up%d_%d.wsc' % (j, kk)] = (rb.dsc, rb.C * rb.Cin)
                    # 审计 bug 1：shortcut 的 bias 梯度一直漏登记 ⇒ Adam 跳过它，权重永不更新
                    grads['up%d_%d.bsc' % (j, kk)] = (rb.dbsc, rb.C)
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
        # 4) down 块（逆序）
        for i in reversed(range(3)):
            blk = self.down[i]
            cur_c = blk['rb'].C
            kd = idx_ds.get(i)
            if kd is not None and kd in dskip:
                dh = self._add(dh, dskip.pop(kd))
            if blk['dn'] is not None:
                self._bsnap('down_blocks.%d.downsamplers.0' % i, dh, cur_c, blk['h'] // 2, blk['w'] // 2)
                wT, b = blk['dn']
                cols, sh = self.down_meta[i]
                dh_tok = self._nchw2tok(dh, cur_c, sh[2], sh[3])
                # ★ 下采样是 stride-2 卷积，col2im 必须用同样的 stride，
                #   否则 dx 的形状对、值全错（早先漏了这个参数）
                dxn_tok, dwv, dbv = conv_bwd(env, dh_tok, blk['dn_in'], wT, cols, sh,
                                             self.N, cur_c, blk['h'], blk['w'], cur_c,
                                             K=3, stride=2, pad=1)
                grads['ds%d.w' % i] = (dwv, cur_c * 9 * cur_c)
                grads['ds%d.b' % i] = (dbv, cur_c)
                dh = dxn_tok
                self._bsnap('down_blocks.%d.ds_after' % i, dh, cur_c, blk['h'], blk['w'])
            ki = idx_res[i]
            if ki in dskip:
                dh = self._add(dh, dskip.pop(ki))
            self._bsnap('down_blocks.%d.attentions.0' % i, dh, cur_c, blk['h'], blk['w'])
            dh = blk['at'].backward(dh, ctx_tok)
            self._bsnap('down_blocks.%d.resnets.0' % i, dh, cur_c, blk['h'], blk['w'])
            g_ = getattr(blk['at'], 'grads', {})
            for gk, gb in g_.items():
                grads['down%d.attn.%s' % (i, gk)] = (gb, blk['at'].grad_n[gk])
            dh, dst = blk['rb'].backward(dh, S['temb'])
            temb_grad = dst if temb_grad is None else self._add(temb_grad, dst)
            grads['down%d.w1' % i] = (blk['rb'].dw1T, blk['rb'].Cin * 9 * blk['rb'].C)
            grads['down%d.bt' % i] = (blk['rb'].dbt, blk['rb'].C)
            grads['down%d.gn1.g' % i] = (blk['rb'].gn1.dgamma, blk['rb'].Cin)
            grads['down%d.gn1.b' % i] = (blk['rb'].gn1.dbeta, blk['rb'].Cin)
            grads['down%d.gn2.g' % i] = (blk['rb'].gn2.dgamma, blk['rb'].C)
            grads['down%d.gn2.b' % i] = (blk['rb'].gn2.dbeta, blk['rb'].C)
            grads['down%d.w2' % i] = (blk['rb'].dw2T, blk['rb'].C * 9 * blk['rb'].C)
            grads['down%d.wt' % i] = (blk['rb'].dwt, blk['rb'].C * self.temb_dim)
            grads['down%d.b1' % i] = (blk['rb'].db1, blk['rb'].C)
            grads['down%d.b2' % i] = (blk['rb'].db2, blk['rb'].C)
            if blk['rb'].wsc is not None:
                grads['down%d.wsc' % i] = (blk['rb'].dsc, blk['rb'].C * blk['rb'].Cin)
                # 审计 bug 1：同上，shortcut bias 的梯度漏登记
                grads['down%d.bsc' % i] = (blk['rb'].dbsc, blk['rb'].C)
        if 0 in dskip:
            dh = self._add(dh, dskip.pop(0))
        # 5) conv_in
        self._bsnap('conv_in', dh, C0, self.H, self.W)
        dh_tok = self._nchw2tok(dh, C0, self.H, self.W)
        x_in = S['x_in']
        dx_tok, dw_in, db_in = conv_bwd(env, dh_tok, x_in, self.w_in, S['cols_in'], S['sh_in'],
                                        self.N, Cin, self.H, self.W, C0)
        grads['conv_in.w'] = (dw_in, Cin * 9 * C0)
        grads['conv_in.b'] = (db_in, Cin)
        self.grads = grads
        self.temb_grad = temb_grad
        return dx_tok
