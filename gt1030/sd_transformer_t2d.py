# -*- coding: utf-8 -*-
"""sd_transformer_t2d.py — Transformer2D 块（真实 SD 权重）：先做**前向**，与 diffusers 对拍。

前向对齐 diffusers `Transformer2DModel`（use_linear_projection=False, norm_type="group"）：
    g   = GroupNorm(x)
    h   = proj_in(g)                      # 1×1 conv + bias
    h  += attn1(LN1(h))                   # self-attn
    h  += attn2(LN2(h), ctx)              # cross-attn
    h  += ff(LN3(h))                      # GEGLU 前馈
    y   = x + proj_out(h)                 # 1×1 conv + bias
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_gn as GNMOD
from gt1030.ar_v2_multi import L as GEMM
from gt1030.sd_blocks import _grid
from gt1030.sd_transformer import kernels, tokenize, untokenize, linear


def _copy(dev, src, n_half):
    """拷一份快照，避免读到原地累加后的值。"""
    import pyopencl as cl
    dst = dev.buf(n_half * 2)
    cl.enqueue_copy(dev.q, dst, src)
    return dst


def _sub(buf, off, size):
    return buf.get_sub_region(off, size)


class Transformer2D(object):
    def __init__(self, dev, sd, prefix, N, H, W, heads=None, groups=32, eps=1e-5):
        self.dev, self.N, self.H, self.W, self.G, self.eps = dev, N, H, W, groups, eps
        self.T = H * W
        g = lambda n: sd[prefix + n]                                  # noqa: E731
        self.C = int(g('norm.weight').shape[0])
        self.heads = heads or 8
        self.dh = self.C // self.heads
        self.scale = float(self.dh) ** -0.5
        self.ck = int(g('transformer_blocks.0.attn2.to_k.weight').shape[1])
        self.k = kernels(dev)
        up = dev.up
        # outer GroupNorm
        self.gn = GNMOD.GroupNorm(dev, N, self.C, H, W, groups, eps=eps)
        dev.up_into(self.gn.gamma, g('norm.weight'))
        dev.up_into(self.gn.beta, g('norm.bias'))
        # 1×1 convs（w 是 (C,C,1,1) → 当 (C,C) 用）
        self.wp_in = up(np.ascontiguousarray(g('proj_in.weight').reshape(self.C, self.C)))
        self.bp_in = up(g('proj_in.bias'))
        self.wp_out = up(np.ascontiguousarray(g('proj_out.weight').reshape(self.C, self.C)))
        self.bp_out = up(g('proj_out.bias'))
        tb = 'transformer_blocks.0.'
        # LayerNorm 参数（3 个）
        self.ln = []
        for i in (1, 2, 3):
            self.ln.append((up(g(tb + 'norm%d.weight' % i)), up(g(tb + 'norm%d.bias' % i))))
        # self-attn
        self.attn1 = {
            'q': up(g(tb + 'attn1.to_q.weight')),
            'k': up(g(tb + 'attn1.to_k.weight')),
            'v': up(g(tb + 'attn1.to_v.weight')),
            'o': up(g(tb + 'attn1.to_out.0.weight')),
            'bo': up(g(tb + 'attn1.to_out.0.bias')),
        }
        # cross-attn（k/v 输入维是 ck）
        self.attn2 = {
            'q': up(g(tb + 'attn2.to_q.weight')),
            'k': up(g(tb + 'attn2.to_k.weight')),
            'v': up(g(tb + 'attn2.to_v.weight')),
            'o': up(g(tb + 'attn2.to_out.0.weight')),
            'bo': up(g(tb + 'attn2.to_out.0.bias')),
        }
        # FFN
        self.inner = int(g(tb + 'ff.net.0.proj.weight').shape[0]) // 2   # GEGLU: 2*inner
        self.wf0 = up(g(tb + 'ff.net.0.proj.weight'))
        self.bf0 = up(g(tb + 'ff.net.0.proj.bias'))
        self.wf2 = up(g(tb + 'ff.net.2.weight'))
        self.bf2 = up(g(tb + 'ff.net.2.bias'))

    # ---- LayerNorm（rows=N*T, cols=C）----
    def _ln(self, t, idx, rows):
        d, k = self.dev, self.k
        w, b = self.ln[idx]
        mean = d.buf(rows * 4)
        inv = d.buf(rows * 4)
        k['ln_stats'](d.q, (rows * 64,), (64,), t, mean, inv, np.int32(rows), np.int32(self.C),
                      np.float32(self.eps))
        y = d.buf(rows * self.C * 2)
        k['ln_apply'](d.q, _grid(rows * self.C), None, t, w, b, mean, inv, y,
                      np.int32(rows), np.int32(self.C))
        return y, mean, inv

    # ---- 多头注意力（per-head 朴素实现）----
    def _attn(self, q_t, k_t, v_t, Tk, rows_q, rows_k):
        """逐 head 做 S=q·kᵀ / softmax / O=P·v。

        不用 sub_region：设备要求子缓冲偏移对齐（MISALIGNED_SUB_BUFFER_OFFSET），
        而每个 head 的切片偏移是 Tk*dh*2 这种非对齐值。改为"拷进一块对齐的临时缓冲"。
        """
        import pyopencl as cl
        d, k = self.dev, self.k
        N, heads, dh, T = self.N, self.heads, self.dh, self.T
        qh = d.buf(N * heads * T * dh * 2)
        kh = d.buf(N * heads * Tk * dh * 2)
        vh = d.buf(N * heads * Tk * dh * 2)
        k['split_heads'](d.q, _grid(N * heads * T * dh), None, q_t, qh,
                         np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        k['split_heads'](d.q, _grid(N * heads * Tk * dh), None, k_t, kh,
                         np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        k['split_heads'](d.q, _grid(N * heads * Tk * dh), None, v_t, vh,
                         np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        # 注意 split_heads 的网格按元素数给，不是按 (N*heads*T)
        S = d.buf(N * heads * T * Tk * 2)
        P = d.buf(N * heads * T * Tk * 2)
        O = d.buf(N * heads * T * dh * 2)
        # 每个 head 的工作缓冲（一块，反复用，偏移恒为 0 ⇒ 对齐）
        qb = d.buf(T * dh * 2)
        kb = d.buf(Tk * dh * 2)
        vb = d.buf(Tk * dh * 2)
        sb = d.buf(T * Tk * 2)
        pb = d.buf(T * Tk * 2)
        ob = d.buf(T * dh * 2)
        for b in range(N * heads):
            cl.enqueue_copy(d.q, qb, qh, src_offset=b * T * dh * 2, byte_count=T * dh * 2)
            cl.enqueue_copy(d.q, kb, kh, src_offset=b * Tk * dh * 2, byte_count=Tk * dh * 2)
            cl.enqueue_copy(d.q, vb, vh, src_offset=b * Tk * dh * 2, byte_count=Tk * dh * 2)
            GEMM.hgemm_nt(qb, kb, sb, T, Tk, dh)                 # S = q·kᵀ
            k['softmax_rows'](d.q, (T * 128,), (128,), sb, pb,
                              np.int32(T), np.int32(Tk), np.float32(self.scale))
            GEMM.hgemm_nn(pb, vb, ob, T, dh, Tk)                 # O = P·v
            cl.enqueue_copy(d.q, O, ob, dst_offset=b * T * dh * 2, byte_count=T * dh * 2)
            cl.enqueue_copy(d.q, S, sb, dst_offset=b * T * Tk * 2, byte_count=T * Tk * 2)
            cl.enqueue_copy(d.q, P, pb, dst_offset=b * T * Tk * 2, byte_count=T * Tk * 2)
        out = d.buf(rows_q * dh * heads * 2)
        k['merge_heads'](d.q, _grid(N * heads * T * dh), None, O, out,
                         np.int32(N), np.int32(T), np.int32(heads), np.int32(dh))
        self._attn_states.append(dict(qh=qh, kh=kh, vh=vh, S=S, P=P, O=O))
        self._last_attn = self._attn_states[-1]
        return out

    # ---- 前向 ----
    def forward(self, x_nchw, ctx_tok):
        d, k = self.dev, self.k
        C, T, N = self.C, self.T, self.N
        rows = N * T
        self._attn_states = []          # 每轮前向重新收集，反向按逆序取
        gn_out = d.buf(N * C * self.H * self.W * 2)
        self.gn.forward(x_nchw, gn_out)
        t0 = tokenize(d, gn_out, N, C, self.H, self.W)
        h = linear(d, t0, self.wp_in, self.bp_in, rows, C, C)
        _snap = lambda src: _copy(d, src, rows * C)
        snap_h0 = _snap(h)
        snap_t0 = _snap(t0)
        # ---- self-attn ----
        a1, m1, i1 = self._ln(h, 0, rows)
        q1 = linear(d, a1, self.attn1['q'], None, rows, C, C)
        k1 = linear(d, a1, self.attn1['k'], None, rows, C, C)
        v1 = linear(d, a1, self.attn1['v'], None, rows, C, C)
        o1 = self._attn(q1, k1, v1, T, rows, rows)
        p1 = linear(d, o1, self.attn1['o'], self.attn1['bo'], rows, C, C)
        k['add_inplace'](d.q, _grid(rows * C), None, h, p1, np.int32(rows * C))
        snap_h1 = _snap(h)
        # ---- cross-attn ----
        a2, m2, i2 = self._ln(h, 1, rows)
        q2 = linear(d, a2, self.attn2['q'], None, rows, C, C)
        kr = linear(d, ctx_tok, self.attn2['k'], None, rows_k := ctx_tok.size // (self.ck * 2),
                    self.ck, C)
        vr = linear(d, ctx_tok, self.attn2['v'], None, rows_k, self.ck, C)
        Tk = rows_k // N
        o2 = self._attn(q2, kr, vr, Tk, rows, rows_k)
        p2 = linear(d, o2, self.attn2['o'], self.attn2['bo'], rows, C, C)
        k['add_inplace'](d.q, _grid(rows * C), None, h, p2, np.int32(rows * C))
        snap_h2 = _snap(h)
        # ---- FFN (GEGLU) ----
        a3, m3, i3 = self._ln(h, 2, rows)
        proj = linear(d, a3, self.wf0, self.bf0, rows, C, 2 * self.inner)
        g2 = d.buf(rows * self.inner * 2)
        k['gegu'](d.q, _grid(rows * self.inner), None, proj, g2,
                  np.int32(rows), np.int32(self.inner))
        o3 = linear(d, g2, self.wf2, self.bf2, rows, self.inner, C)
        k['add_inplace'](d.q, _grid(rows * C), None, h, o3, np.int32(rows * C))
        # ---- 回到 NCHW + proj_out 残差 ----
        h_nchw = untokenize(d, h, N, C, self.H, self.W)
        o = d.buf(N * C * self.H * self.W * 2)
        t_out = tokenize(d, h_nchw, N, C, self.H, self.W)
        p_out = linear(d, t_out, self.wp_out, self.bp_out, rows, C, C)
        snap_tout = _snap(t_out)
        o = untokenize(d, p_out, N, C, self.H, self.W)
        y = d.buf(N * C * self.H * self.W * 2)
        k['add_half'](d.q, _grid(N * C * self.H * self.W), None, x_nchw, o, y,
                      np.int32(N * C * self.H * self.W))
        self.saved = dict(gn_in=x_nchw, gn_out=gn_out, t0=snap_t0, t_out=snap_tout,
                          h0=snap_h0, h1=snap_h1, h2=snap_h2,
                          a1=a1, q1=q1, k1=k1, v1=v1, o1=o1,
                          a2=a2, q2=q2, kr=kr, vr=vr, o2=o2,
                          a3=a3, proj=proj, g2=g2,
                          m1=m1, i1=i1, m2=m2, i2=i2, m3=m3, i3=i3,
                          h_nchw=h_nchw)
        return y

    # ---------------- 反向辅助 ----------------
    def _grad(self, name, n, shape=None):
        if not hasattr(self, 'grad_n'):
            self.grad_n = {}
        self.grad_n[name] = int(n)
        if name not in self.grads:
            self.grads[name] = self.dev.buf(int(n) * 2)
        return self.grads[name]

    def _linear_bwd(self, dy, x, w, name, rows, cin, cout, want_dx=True):
        """dy(rows,cout) 已知：返回 dX(rows,cin)，并把 dW/db 累加进 self.grads。"""
        d, k = self.dev, self.k
        dW = self._grad(name + '.w', cin * cout)
        db = self._grad(name + '.b', cout)
        if rows >= 8:
            # hgemm_tn: C(m,n) = Σ_k A[k,m]·B[k,n]。要 dW(cout,cin) = Σ_row dy[row,cout]·x[row,cin]，
            # 所以 A=dy(k=rows,m=cout)、B=x(k=rows,n=cin) ⇒ m=cout, n=cin（先前把 m/n 写反了）
            GEMM.hgemm_tn(dy, x, dW, cout, cin, rows)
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
        last = self._attn_states.pop()      # 逆序：先取最后做的那次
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
        # 2) FFN: h3 = h2 + o3（残差那一路先存下来）
        dh_res = dh
        do3 = dh
        dg2 = self._linear_bwd(do3, S['g2'], self.wf2, 'ff2', rows, self.inner, C)
        dproj = d.buf(rows * 2 * self.inner * 2)
        k['gegu_bwd'](d.q, _grid(rows * self.inner), None, dg2, S['proj'], dproj,
                      np.int32(rows), np.int32(self.inner))
        da3 = self._linear_bwd(dproj, S['a3'], self.wf0, 'ff0', rows, C, 2 * self.inner)
        dln3 = self._ln_bwd(da3, S['h2'], 2, S['m3'], S['i3'], rows)
        dh = d.buf(rows * C * 2)
        k['add_half'](d.q, _grid(rows * C), None, dh_res, dln3, dh, np.int32(rows * C))
        # 3) cross-attn: h2 = h1 + p2
        do2 = self._linear_bwd(dh, S['o2'], self.attn2['o'], 'a2.o', rows, C, C)
        Tk = ctx_tok.size // (self.ck * 2) // N
        rows_k = N * Tk
        dq2, dk2, dv2 = self._attn_bwd(do2, S['q2'], S['kr'], S['vr'], Tk, rows, rows_k)
        da2 = self._linear_bwd(dq2, S['a2'], self.attn2['q'], 'a2.q', rows, C, C)
        self._linear_bwd(dk2, ctx_tok, self.attn2['k'], 'a2.k', rows_k, self.ck, C, want_dx=False)
        self._linear_bwd(dv2, ctx_tok, self.attn2['v'], 'a2.v', rows_k, self.ck, C, want_dx=False)
        dln2 = self._ln_bwd(da2, S['h1'], 1, S['m2'], S['i2'], rows)
        dh_res2 = dh
        dh = d.buf(rows * C * 2)
        k['add_half'](d.q, _grid(rows * C), None, dh_res2, dln2, dh, np.int32(rows * C))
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
        dln1 = self._ln_bwd(da1, S['h0'], 0, S['m1'], S['i1'], rows)
        dh_res1 = dh
        dh = d.buf(rows * C * 2)
        k['add_half'](d.q, _grid(rows * C), None, dh_res1, dln1, dh, np.int32(rows * C))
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
