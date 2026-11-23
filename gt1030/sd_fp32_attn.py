# -*- coding: utf-8 -*-
"""sd_fp32_attn.py — fp32 Transformer2D（真实 SD 权重，fwd + bwd）。

结构与已验证的 fp16 版一致（diffusers Transformer2DModel, use_linear_projection=False）：
    GroupNorm → 1×1 proj_in → [LN1→self-attn→残差, LN2→cross-attn→残差, LN3→GEGLU-FFN→残差]
    → 1×1 proj_out → 残差
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

from gt1030.sd_fp32 import _grid
from gt1030.sd_fp32_modules import GroupNormF32


class Transformer2DF32(object):
    def __init__(self, env, sd, prefix, N, H, W, heads=8, groups=32, eps=1e-5):
        self.env, self.N, self.H, self.W, self.G, self.eps = env, N, H, W, groups, eps
        g = lambda n: sd[prefix + n].astype(np.float32)                       # noqa: E731
        self.C = int(g('norm.weight').shape[0])
        self.heads = heads
        self.dh = self.C // heads
        self.scale = float(self.dh) ** -0.5
        self.ck = int(g('transformer_blocks.0.attn2.to_k.weight').shape[1])
        self.T = H * W
        self.inner = int(g('transformer_blocks.0.ff.net.0.proj.weight').shape[0]) // 2
        up = env.up
        self.gn = GroupNormF32(env, N, self.C, H, W, groups, eps)
        env.dev.up_into(self.gn.gamma, g('norm.weight'))
        env.dev.up_into(self.gn.beta, g('norm.bias'))
        self.wp_in, self.bp_in = up(g('proj_in.weight').reshape(self.C, self.C)), up(g('proj_in.bias'))
        self.wp_out = up(g('proj_out.weight').reshape(self.C, self.C))
        self.bp_out = up(g('proj_out.bias'))
        tb = 'transformer_blocks.0.'
        self.ln = [(up(g(tb + 'norm%d.weight' % i)), up(g(tb + 'norm%d.bias' % i)))
                   for i in (1, 2, 3)]
        def pack(p):
            return dict(q=up(g(tb + p + '.to_q.weight')), k=up(g(tb + p + '.to_k.weight')),
                        v=up(g(tb + p + '.to_v.weight')), o=up(g(tb + p + '.to_out.0.weight')),
                        bo=up(g(tb + p + '.to_out.0.bias')))
        self.a1 = pack('attn1')
        self.a2 = pack('attn2')
        self.wf0, self.bf0 = up(g(tb + 'ff.net.0.proj.weight')), up(g(tb + 'ff.net.0.proj.bias'))
        self.wf2, self.bf2 = up(g(tb + 'ff.net.2.weight')), up(g(tb + 'ff.net.2.bias'))
        self.grads, self.grad_n = {}, {}

    def param_map(self):
        """返回 {名字: (权重缓冲, 元素数)}，名字与 gradient 的键一致。"""
        C = self.C
        m = {('p_in.w'): (self.wp_in, C * C), 'p_in.b': (self.bp_in, C),
             'p_out.w': (self.wp_out, C * C), 'p_out.b': (self.bp_out, C),
             'ff0.w': (self.wf0, 2 * self.inner * C), 'ff0.b': (self.bf0, 2 * self.inner),
             'ff2.w': (self.wf2, C * self.inner), 'ff2.b': (self.bf2, C),
             'gn.w': (self.gn.gamma, C), 'gn.b': (self.gn.beta, C)}
        for i in (1, 2, 3):
            w, b = self.ln[i - 1]
            m['ln%d.w' % i] = (w, C)
            m['ln%d.b' % i] = (b, C)
        for tag, d in (('a1', self.a1), ('a2', self.a2)):
            cin_v = self.ck if tag == 'a2' else C
            for kk in ('q', 'k', 'v'):
                cin = cin_v if kk in ('k', 'v') else C
                m['%s.%s.w' % (tag, kk)] = (d[kk], C * cin)
                m['%s.%s.b' % (tag, kk)] = (None, 0)     # to_q/k/v 无 bias
            m['%s.o.w' % tag] = (d['o'], C * C)
            m['%s.o.b' % tag] = (d['bo'], C)
        return {k: v for k, v in m.items() if v[0] is not None}

    # ---------- 基础 ----------
    def _lin(self, x, w, b, rows, cin, cout):
        d = self.env.dev
        y = d.buf(rows * cout * 4)
        self.env.gemm_nt(x, w, y, rows, cout, cin)
        if b is not None:
            self.env.k['f32_add_row'](d.q, _grid(rows * cout), None, y, b,
                                      np.int32(rows), np.int32(cout))
        return y

    def _lin_bwd(self, dy, x, w, name, rows, cin, cout, want_dx=True):
        d, k = self.env.dev, self.env.k
        dW = self.grads.setdefault(name + '.w', d.buf(cin * cout * 4))
        self.grad_n[name + '.w'] = cin * cout
        # C(cin,cout) = Σ_rows x[row,cin]·dy[row,cout] ⇒ A=(k=rows,m=cin)=x, B=(k=rows,n=cout)=dy
        self.env.gemm_tn(x, dy, dW, cin, cout, rows)
        db = self.grads.setdefault(name + '.b', d.buf(cout * 4))
        self.grad_n[name + '.b'] = cout
        k['f32_colsum_rows'](d.q, _grid(cout), None, dy, db, np.int32(rows), np.int32(cout))
        if not want_dx:
            return None
        dx = d.buf(rows * cin * 4)
        self.env.gemm_nn(dy, w, dx, rows, cin, cout)
        return dx

    def _ln(self, x, idx, rows):
        d, k = self.env.dev, self.env.k
        w, b = self.ln[idx]
        mean = d.buf(rows * 4)
        rstd = d.buf(rows * 4)
        k['f32_ln_stats'](d.q, (rows * 256,), (256,), x, mean, rstd, np.int32(rows),
                          np.int32(self.C), np.float32(self.eps))
        y = d.buf(rows * self.C * 4)
        k['f32_ln_apply'](d.q, _grid(rows * self.C), None, x, w, b, mean, rstd, y,
                          np.int32(rows), np.int32(self.C))
        return y, mean, rstd

    def _ln_bwd(self, dy, x, idx, mean, rstd, rows):
        d, k = self.env.dev, self.env.k
        w, _b = self.ln[idx]
        dx = d.buf(rows * self.C * 4)
        k['f32_ln_bwd'](d.q, (rows * 256,), (256,), dy, x, w, mean, rstd, dx,
                        np.int32(rows), np.int32(self.C))
        dy_np = d.down(dy, (rows, self.C), np.float32)
        x_np = d.down(x, (rows, self.C), np.float32)
        m = d.down(mean, (rows,), np.float32)
        r = d.down(rstd, (rows,), np.float32)
        nrm = (x_np - m[:, None]) * r[:, None]
        for nm, val in (('w', (dy_np * nrm).sum(0)), ('b', dy_np.sum(0))):
            key = 'ln%d.%s' % (idx + 1, nm)
            buf = self.grads.setdefault(key, d.buf(self.C * 4))
            self.grad_n[key] = self.C
            d.up_into(buf, val.astype(np.float32))
        return dx

    def _attn(self, q, k_, v, Tk, rows_q, rows_k):
        d, k, N = self.env.dev, self.env.k, self.N
        heads, dh, T = self.heads, self.dh, self.T
        qh = d.buf(N * heads * T * dh * 4)
        kh = d.buf(N * heads * Tk * dh * 4)
        vh = d.buf(N * heads * Tk * dh * 4)
        k['f32_split_heads'](d.q, _grid(N * heads * T * dh), None, q, qh,
                             np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        k['f32_split_heads'](d.q, _grid(N * heads * Tk * dh), None, k_, kh,
                             np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        k['f32_split_heads'](d.q, _grid(N * heads * Tk * dh), None, v, vh,
                             np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        S = d.buf(N * heads * T * Tk * 4)
        P = d.buf(N * heads * T * Tk * 4)
        O = d.buf(N * heads * T * dh * 4)
        import pyopencl as cl
        qb, kb, vb = d.buf(T * dh * 4), d.buf(Tk * dh * 4), d.buf(Tk * dh * 4)
        sb, pb, ob = d.buf(T * Tk * 4), d.buf(T * Tk * 4), d.buf(T * dh * 4)
        for b in range(N * heads):
            cl.enqueue_copy(d.q, qb, qh, src_offset=b * T * dh * 4, byte_count=T * dh * 4)
            cl.enqueue_copy(d.q, kb, kh, src_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
            cl.enqueue_copy(d.q, vb, vh, src_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
            self.env.gemm_nt(qb, kb, sb, T, Tk, dh)
            k['f32_softmax'](d.q, (T * 256,), (256,), sb, pb, np.int32(T), np.int32(Tk),
                             np.float32(self.scale))
            self.env.gemm_nn(pb, vb, ob, T, dh, Tk)
            cl.enqueue_copy(d.q, O, ob, dst_offset=b * T * dh * 4, byte_count=T * dh * 4)
            cl.enqueue_copy(d.q, S, sb, dst_offset=b * T * Tk * 4, byte_count=T * Tk * 4)
            cl.enqueue_copy(d.q, P, pb, dst_offset=b * T * Tk * 4, byte_count=T * Tk * 4)
        out = d.buf(rows_q * dh * heads * 4)
        k['f32_merge_heads'](d.q, _grid(N * heads * T * dh), None, O, out,
                             np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        self._attn_states.append(dict(P=P, O=O, qh=qh, kh=kh, vh=vh, Tk=Tk))
        return out

    # ---------- 前向 ----------
    def forward(self, x, ctx):
        d, k, N = self.env.dev, self.env.k, self.N
        C, T, H, W = self.C, self.T, self.H, self.W
        rows = N * T
        self._attn_states = []
        gn_out = d.buf(N * C * H * W * 4)
        self.gn.forward(x, gn_out)
        t0 = d.buf(rows * C * 4)
        k['f32_nchw2nhwc'](d.q, _grid(N * C * H * W), None, gn_out, t0,
                            np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        h = self._lin(t0, self.wp_in, self.bp_in, rows, C, C)
        # self-attn
        a1, m1, r1 = self._ln(h, 0, rows)
        q1 = self._lin(a1, self.a1['q'], None, rows, C, C)
        k1 = self._lin(a1, self.a1['k'], None, rows, C, C)
        v1 = self._lin(a1, self.a1['v'], None, rows, C, C)
        o1 = self._attn(q1, k1, v1, T, rows, rows)
        p1 = self._lin(o1, self.a1['o'], self.a1['bo'], rows, C, C)
        h1 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, h, p1, h1, np.int32(rows * C))
        # cross-attn
        a2, m2, r2 = self._ln(h1, 1, rows)
        q2 = self._lin(a2, self.a2['q'], None, rows, C, C)
        rows_k = ctx.size // (self.ck * 4)
        Tk = rows_k // N
        kr = self._lin(ctx, self.a2['k'], None, rows_k, self.ck, C)
        vr = self._lin(ctx, self.a2['v'], None, rows_k, self.ck, C)
        o2 = self._attn(q2, kr, vr, Tk, rows, rows_k)
        p2 = self._lin(o2, self.a2['o'], self.a2['bo'], rows, C, C)
        h2 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, h1, p2, h2, np.int32(rows * C))
        # FFN
        a3, m3, r3 = self._ln(h2, 2, rows)
        proj = self._lin(a3, self.wf0, self.bf0, rows, C, 2 * self.inner)
        g2 = d.buf(rows * self.inner * 4)
        k['f32_geglu'](d.q, _grid(rows * self.inner), None, proj, g2,
                       np.int32(rows), np.int32(self.inner))
        o3 = self._lin(g2, self.wf2, self.bf2, rows, self.inner, C)
        h3 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, h2, o3, h3, np.int32(rows * C))
        # proj_out + 残差
        t3 = d.buf(rows * C * 4)
        k['f32_nhwc2nchw'](d.q, _grid(N * C * H * W), None, h3, t3,
                            np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        po_tok = d.buf(rows * C * 4)
        k['f32_nchw2nhwc'](d.q, _grid(N * C * H * W), None, t3, po_tok,
                            np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        p_out = self._lin(po_tok, self.wp_out, self.bp_out, rows, C, C)
        p_out_n = d.buf(N * C * H * W * 4)
        k['f32_nhwc2nchw'](d.q, _grid(N * C * H * W), None, p_out, p_out_n,
                            np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        # 把 h3 的 NCHW 版（t3）与 proj_out 的卷积视角对齐：proj_out 是 1×1 conv
        y = d.buf(N * C * H * W * 4)
        k['f32_add'](d.q, _grid(N * C * H * W), None, x, p_out_n, y, np.int32(N * C * H * W))
        self.saved = dict(x=x, gn_out=gn_out, t0=t0, h=h, a1=a1, m1=m1, r1=r1,
                          q1=q1, k1=k1, v1=v1, o1=o1, h1=h1, a2=a2, m2=m2, r2=r2,
                          q2=q2, kr=kr, vr=vr, o2=o2, h2=h2, a3=a3, m3=m3, r3=r3,
                          proj=proj, g2=g2, h3=h3, t3=t3, ctx=ctx)
        return y

    # ---------- 反向 ----------
    def backward(self, dy, ctx):
        d, k, N = self.env.dev, self.env.k, self.N
        C, T, H, W = self.C, self.T, self.H, self.W
        rows = N * T
        S = self.saved
        # 1) proj_out 反 + 残差
        dy_tok = d.buf(rows * C * 4)
        k['f32_nchw2nhwc'](d.q, _grid(N * C * H * W), None, dy, dy_tok,
                            np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        dp_out = self._lin_bwd(dy_tok, S['h3'], self.wp_out, 'p_out', rows, C, C)
        # y = x + proj_out(h3)：h3 的梯度只有 proj_out 那一路，
        # 残差 dy 属于**块输入** x，在最后和 GroupNorm 那一路相加（早先在这里多加了一次）
        dh = dp_out
        # 2) FFN
        do3 = dh
        dg2 = self._lin_bwd(do3, S['g2'], self.wf2, 'ff2', rows, self.inner, C)
        dproj = d.buf(rows * 2 * self.inner * 4)
        k['f32_geglu_bwd'](d.q, _grid(rows * self.inner), None, dg2, S['proj'], dproj,
                           np.int32(rows), np.int32(self.inner))
        da3 = self._lin_bwd(dproj, S['a3'], self.wf0, 'ff0', rows, C, 2 * self.inner)
        dln3 = self._ln_bwd(da3, S['h2'], 2, S['m3'], S['r3'], rows)
        dh2 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, dln3, dh, dh2, np.int32(rows * C))
        # 3) cross-attn
        do2 = self._lin_bwd(dh2, S['o2'], self.a2['o'], 'a2.o', rows, C, C)
        Tk = S['ctx'].size // (self.ck * 4) // N
        rows_k = N * Tk
        dq2, dk2, dv2 = self._attn_bwd(do2)
        da2 = self._lin_bwd(dq2, S['a2'], self.a2['q'], 'a2.q', rows, C, C)
        self._lin_bwd(dk2, S['ctx'], self.a2['k'], 'a2.k', rows_k, self.ck, C, want_dx=False)
        self._lin_bwd(dv2, S['ctx'], self.a2['v'], 'a2.v', rows_k, self.ck, C, want_dx=False)
        dln2 = self._ln_bwd(da2, S['h1'], 1, S['m2'], S['r2'], rows)
        dh1 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, dln2, dh2, dh1, np.int32(rows * C))
        # 4) self-attn
        do1 = self._lin_bwd(dh1, S['o1'], self.a1['o'], 'a1.o', rows, C, C)
        dq1, dk1, dv1 = self._attn_bwd(do1)
        dq1w = self._lin_bwd(dq1, S['a1'], self.a1['q'], 'a1.q', rows, C, C)
        dk1w = self._lin_bwd(dk1, S['a1'], self.a1['k'], 'a1.k', rows, C, C)
        dv1w = self._lin_bwd(dv1, S['a1'], self.a1['v'], 'a1.v', rows, C, C)
        da1 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, dq1w, dk1w, da1, np.int32(rows * C))
        k['f32_add_inplace'](d.q, _grid(rows * C), None, da1, dv1w, np.int32(rows * C))
        dln1 = self._ln_bwd(da1, S['h'], 0, S['m1'], S['r1'], rows)
        dh0 = d.buf(rows * C * 4)
        k['f32_add'](d.q, _grid(rows * C), None, dln1, dh1, dh0, np.int32(rows * C))
        # 5) proj_in + GroupNorm
        dt0 = self._lin_bwd(dh0, S['t0'], self.wp_in, 'p_in', rows, C, C)
        dgn_tok = d.buf(rows * C * 4)
        k['f32_nhwc2nchw'](d.q, _grid(N * C * H * W), None, dt0, dgn_tok,
                            np.int32(N), np.int32(C), np.int32(H), np.int32(W))
        dgn = self.gn.backward(dgn_tok, S['x'])
        self.grads['gn.w'] = self.gn.dgamma
        self.grads['gn.b'] = self.gn.dbeta
        self.grad_n['gn.w'] = C
        self.grad_n['gn.b'] = C
        dx = d.buf(N * C * H * W * 4)
        k['f32_add'](d.q, _grid(N * C * H * W), None, dgn, dy, dx, np.int32(N * C * H * W))
        return dx

    def _attn_bwd(self, dO):
        d, k, N = self.env.dev, self.env.k, self.N
        heads, dh, T = self.heads, self.dh, self.T
        st = self._attn_states.pop()
        P, Tk = st['P'], st['Tk']
        qh_s, kh_s, vh_s = st['qh'], st['kh'], st['vh']
        dOh = d.buf(N * heads * T * dh * 4)
        k['f32_split_heads'](d.q, _grid(N * heads * T * dh), None, dO, dOh,
                             np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        dQh = d.buf(N * heads * T * dh * 4)
        dKh = d.buf(N * heads * Tk * dh * 4)
        dVh = d.buf(N * heads * Tk * dh * 4)
        import pyopencl as cl
        dob, qb, kb, vb = d.buf(T * dh * 4), d.buf(T * dh * 4), d.buf(Tk * dh * 4), d.buf(Tk * dh * 4)
        pb, dpb, dsb = d.buf(T * Tk * 4), d.buf(T * Tk * 4), d.buf(T * Tk * 4)
        dqb, dkb, dvb = d.buf(T * dh * 4), d.buf(Tk * dh * 4), d.buf(Tk * dh * 4)
        for b in range(N * heads):
            cl.enqueue_copy(d.q, dob, dOh, src_offset=b * T * dh * 4, byte_count=T * dh * 4)
            cl.enqueue_copy(d.q, qb, qh_s, src_offset=b * T * dh * 4, byte_count=T * dh * 4)
            cl.enqueue_copy(d.q, kb, kh_s, src_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
            cl.enqueue_copy(d.q, vb, vh_s, src_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
            cl.enqueue_copy(d.q, pb, P, src_offset=b * T * Tk * 4, byte_count=T * Tk * 4)
            self.env.gemm_nt(dob, vb, dpb, T, Tk, dh)             # dP
            self.env.gemm_tn(pb, dob, dvb, Tk, dh, T)             # dV = Pᵀ dO
            k['f32_softmax_bwd'](d.q, (T * 256,), (256,), pb, dpb, dsb,
                                 np.int32(T), np.int32(Tk))
            self.env.gemm_nn(dsb, kb, dqb, T, dh, Tk)             # dQ = dS·k
            self.env.gemm_tn(dsb, qb, dkb, Tk, dh, T)             # dK = dSᵀ·q
            k['f32_scale'](d.q, _grid(T * dh), None, dqb, np.float32(self.scale), np.int32(T * dh))
            k['f32_scale'](d.q, _grid(Tk * dh), None, dkb, np.float32(self.scale), np.int32(Tk * dh))
            cl.enqueue_copy(d.q, dQh, dqb, dst_offset=b * T * dh * 4, byte_count=T * dh * 4)
            cl.enqueue_copy(d.q, dKh, dkb, dst_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
            cl.enqueue_copy(d.q, dVh, dvb, dst_offset=b * Tk * dh * 4, byte_count=Tk * dh * 4)
        dq_tok = d.buf(N * T * dh * heads * 4)
        dk_tok = d.buf(N * Tk * dh * heads * 4)
        dv_tok = d.buf(N * Tk * dh * heads * 4)
        k['f32_merge_heads'](d.q, _grid(N * heads * T * dh), None, dQh, dq_tok,
                             np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        k['f32_merge_heads'](d.q, _grid(N * heads * Tk * dh), None, dKh, dk_tok,
                             np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        k['f32_merge_heads'](d.q, _grid(N * heads * Tk * dh), None, dVh, dv_tok,
                             np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        return dq_tok, dk_tok, dv_tok
