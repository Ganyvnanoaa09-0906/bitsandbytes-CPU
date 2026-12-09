# -*- coding: utf-8 -*-
"""sd_t2d_backward.py — Transformer2D 的反向（patch 进 sd_transformer_t2d.py 的类）。

反向顺序：残差 & proj_out → FFN(GEGLU) → cross-attn → self-attn → proj_in → GroupNorm。
权重梯度写进 self.grad（device 缓冲，fwd 时按需分配）。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_conv as IC
from gt1030.ar_v2_multi import L as GEMM
from gt1030.sd_blocks import _grid
from gt1030.sd_transformer import kernels, tokenize, untokenize

CODE = r'''
    # ---------------- 反向辅助 ----------------
    def _grad(self, name, n, shape=None):
        if name not in self.grads:
            self.grads[name] = self.dev.buf(int(n) * 2)
        return self.grads[name]

    def _linear_bwd(self, dy, x, w, name, rows, cin, cout, want_dx=True):
        """dy(rows,cout) 已知：返回 dX(rows,cin)，并把 dW/db 累加进 self.grads。"""
        d, k = self.dev, self.k
        dW = self._grad(name + '.w', cin * cout)
        db = self._grad(name + '.b', cout)
        if rows >= 8:
            GEMM.hgemm_tn(dy, x, dW, cin, cout, rows)            # dW = dyᵀ·x  (cin,cout)
        else:
            dy_np = d.down(dy, (rows, cout)).astype(np.float32)
            x_np = d.down(x, (rows, cin)).astype(np.float32)
            d.up_into(dW, np.ascontiguousarray((dy_np.T @ x_np).astype(np.float16)))
        # bias 梯度：host 求和（rows*cout 量级，几十 KB）
        dy_np = d.down(dy, (rows, cout)).astype(np.float32)
        d.up_into(db, dy_np.sum(axis=0).astype(np.float16))
        dx = None
        if want_dx:
            dx = d.buf(rows * cin * 2)
            if rows >= 8:
                GEMM.hgemm_nn(dy, w, dx, rows, cin, cout)        # dX = dy·W
            else:
                w_np = d.down(w, (cout, cin)).astype(np.float32)
                d.up_into(dx, np.ascontiguousarray((dy_np @ w_np).astype(np.float16)))
        return dx

    def _ln_bwd(self, dy, x, idx, mean, inv, rows):
        d, k = self.dev, self.k
        w, _b = self.ln[idx]
        dx = d.buf(rows * self.C * 2)
        k['ln_bwd'](d.q, (rows * 64,), (64,), dy, x, w, mean, inv, dx,
                    np.int32(rows), np.int32(self.C))
        dw = self._grad('ln%d.w' % (idx + 1), self.C)
        db = self._grad('ln%d.b' % (idx + 1), self.C)
        x_np = d.down(x, (rows, self.C)).astype(np.float32)
        dy_np = d.down(dy, (rows, self.C)).astype(np.float32)
        m = mean and d.down(mean, (rows,), np.float32)
        iv = d.down(inv, (rows,), np.float32)
        nrm = (x_np - m[:, None]) * iv[:, None]
        d.up_into(dw, (dy_np * nrm).sum(axis=0).astype(np.float16))
        d.up_into(db, dy_np.sum(axis=0).astype(np.float16))
        return dx

    def _attn_bwd(self, dO_tok, q_t, k_t, v_t, Tk, rows_q, rows_k):
        """返回 (dq_tok, dk_tok, dv_tok)。"""
        import pyopencl as cl
        d, k = self.dev, self.k
        N, heads, dh, T = self.N, self.heads, self.dh, self.T
        last = self._last_attn
        qh, kh, vh, S, P, O = last['qh'], last['kh'], last['vh'], last['S'], last['P'], last['O']
        dOh = d.buf(N * heads * T * dh * 2)
        k['split_heads'](d.q, _grid(N * heads * T * dh), None, dO_tok, dOh,
                         np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        dQh = d.buf(N * heads * T * dh * 2)
        dKh = d.buf(N * heads * Tk * dh * 2)
        dVh = d.buf(N * heads * Tk * dh * 2)
        dob = d.buf(T * dh * 2)
        qb = d.buf(T * dh * 2)
        kb = d.buf(Tk * dh * 2)
        vb = d.buf(Tk * dh * 2)
        pb = d.buf(T * Tk * 2)
        sb = d.buf(T * Tk * 2)
        dpb = d.buf(T * Tk * 2)
        dsb = d.buf(T * Tk * 2)
        dqb = d.buf(T * dh * 2)
        dkb = d.buf(Tk * dh * 2)
        dvb = d.buf(Tk * dh * 2)
        for b in range(N * heads):
            cl.enqueue_copy(d.q, dob, dOh, src_offset=b * T * dh * 2, byte_count=T * dh * 2)
            cl.enqueue_copy(d.q, qb, qh, src_offset=b * T * dh * 2, byte_count=T * dh * 2)
            cl.enqueue_copy(d.q, kb, kh, src_offset=b * Tk * dh * 2, byte_count=Tk * dh * 2)
            cl.enqueue_copy(d.q, vb, vh, src_offset=b * Tk * dh * 2, byte_count=Tk * dh * 2)
            cl.enqueue_copy(d.q, pb, P, src_offset=b * T * Tk * 2, byte_count=T * Tk * 2)
            GEMM.hgemm_nt(dob, vb, dpb, T, Tk, dh)                # dP = dO·vᵀ
            GEMM.hgemm_tn(pb, dob, dvb, Tk, dh, T)                # dV = Pᵀ·dO
            k['softmax_rows_bwd'](d.q, (T * 128,), (128,), pb, dpb, dsb,
                                  np.int32(T), np.int32(Tk))
            # softmax 里乘过 scale（S' = S·scale），所以 dS 要再乘回来
            GEMM.hgemm_nn(dsb, kb, dqb, T, dh, Tk)                # dQ = dS·k
            GEMM.hgemm_tn(dsb, qb, dkb, Tk, dh, T)                # dK = dSᵀ·q
            # dQ/dK 乘 scale（把 dS 的 scale 提到结果上，等价于 dS*scale 后再乘）
            k['scale_v_half'](d.q, _grid(T * dh), None, dqb,
                              np.float32(self.scale), np.int32(T * dh))
            k['scale_v_half'](d.q, _grid(Tk * dh), None, dkb,
                              np.float32(self.scale), np.int32(Tk * dh))
            cl.enqueue_copy(d.q, dQh, dqb, dst_offset=b * T * dh * 2, byte_count=T * dh * 2)
            cl.enqueue_copy(d.q, dKh, dkb, dst_offset=b * Tk * dh * 2, byte_count=Tk * dh * 2)
            cl.enqueue_copy(d.q, dVh, dvb, dst_offset=b * Tk * dh * 2, byte_count=Tk * dh * 2)
        dq_tok = d.buf(rows_q * dh * heads * 2)
        dk_tok = d.buf(rows_k * dh * heads * 2)
        dv_tok = d.buf(rows_k * dh * heads * 2)
        k['merge_heads'](d.q, _grid(N * heads * T * dh), None, dQh, dq_tok,
                         np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        k['merge_heads'](d.q, _grid(N * heads * Tk * dh), None, dKh, dk_tok,
                         np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        k['merge_heads'](d.q, _grid(N * heads * Tk * dh), None, dVh, dv_tok,
                         np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        return dq_tok, dk_tok, dv_tok

    # ---------------- 反向主流程 ----------------
    def backward(self, dy_nchw, ctx_tok):
        d, k = self.dev, self.k
        C, T, N = self.C, self.T, self.N
        rows = N * T
        S = self.saved
        self.grads = getattr(self, 'grads', {})
        # 1) 残差 + proj_out
        dy_tok = tokenize(d, dy_nchw, N, C, self.H, self.W)
        dt_out = self._linear_bwd(dy_tok, S['t_out'], self.wp_out, 'p_out', rows, C, C)
        dh = dt_out                                   # (rows,C) tokens
        # 2) FFN: h3 = h2 + o3
        do3 = dh
        dg2 = self._linear_bwd(do3, S['g2'], self.wf2, 'ff2', rows, self.inner, C)
        dproj = d.buf(rows * 2 * self.inner * 2)
        k['gegu_bwd'](d.q, _grid(rows * self.inner), None, dg2, S['proj'], dproj,
                      np.int32(rows), np.int32(self.inner))
        da3 = self._linear_bwd(dproj, S['a3'], self.wf0, 'ff0', rows, C, 2 * self.inner)
        dh = self._ln_bwd(da3, S['h2'], 2, S['m3'], S['i3'], rows)
        # 3) cross-attn: h2 = h1 + p2
        do2 = self._linear_bwd(dh, S['o2'], self.attn2['o'], 'a2.o', rows, C, C)
        Tk = ctx_tok.size // (self.ck * 2) // N
        rows_k = N * Tk
        dq2, dk2, dv2 = self._attn_bwd(do2, S['q2'], S['kr'], S['vr'], Tk, rows, rows_k)
        da2 = self._linear_bwd(dq2, S['a2'], self.attn2['q'], 'a2.q', rows, C, C)
        self._linear_bwd(dk2, ctx_tok, self.attn2['k'], 'a2.k', rows_k, self.ck, C, want_dx=False)
        self._linear_bwd(dv2, ctx_tok, self.attn2['v'], 'a2.v', rows_k, self.ck, C, want_dx=False)
        dh = self._ln_bwd(da2, S['h1'], 1, S['m2'], S['i2'], rows)
        # 4) self-attn: h1 = h0 + p1
        do1 = self._linear_bwd(dh, S['o1'], self.attn1['o'], 'a1.o', rows, C, C)
        dq1, dk1, dv1 = self._attn_bwd(do1, S['q1'], S['k1'], S['v1'], T, rows, rows)
        # self-attn 的 k/v 也来自 a1 ⇒ 三条支路相加
        dq1w = self._linear_bwd(dq1, S['a1'], self.attn1['q'], 'a1.q', rows, C, C)
        dk1w = self._linear_bwd(dk1, S['a1'], self.attn1['k'], 'a1.k', rows, C, C)
        dv1w = self._linear_bwd(dv1, S['a1'], self.attn1['v'], 'a1.v', rows, C, C)
        da1 = d.buf(rows * C * 2)
        k['add_half'](d.q, _grid(rows * C), None, dq1w, dk1w, da1, np.int32(rows * C))
        k['add_half'](d.q, _grid(rows * C), None, da1, dv1w, da1, np.int32(rows * C))
        dh = self._ln_bwd(da1, S['h0'], 0, S['m1'], S['i1'], rows)
        # 5) proj_in
        dt0 = self._linear_bwd(dh, S['t0'], self.wp_in, 'p_in', rows, C, C)
        # 6) GroupNorm
        gn_in = untokenize(d, dt0, N, C, self.H, self.W)
        dx_gn = d.buf(N * C * self.H * self.W * 2)
        self.gn.backward(gn_in, self.saved['gn_in'], dx_gn)
        # norm 的 gamma/beta 梯度由 gn.backward 写进 gn.dgamma/dbeta
        self.grads['gn.w'] = self.gn.dgamma
        self.grads['gn.b'] = self.gn.dbeta
        # 残差 x
        dx = d.buf(N * C * self.H * self.W * 2)
        k['add_half'](d.q, _grid(N * C * self.H * self.W), None, dy_nchw, dx_gn, dx,
                      np.int32(N * C * self.H * self.W))
        return dx
'''


def apply_patch():
    p = r'D:\work\bitsandbytes-CPU\gt1030\sd_transformer_t2d.py'
    s = open(p, encoding='utf-8').read()
    if 'def backward(self, dy_nchw' in s:
        print('  backward 已存在')
        return
    s = s.rstrip('\n') + '\n' + CODE
    open(p, 'w', encoding='utf-8', newline='\n').write(s)
    print('  backward 已注入')


if __name__ == '__main__':
    apply_patch()
