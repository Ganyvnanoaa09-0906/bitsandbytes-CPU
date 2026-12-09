# -*- coding: utf-8 -*-
"""sd_fp32_muon.py — Muon 优化器在 **fp32 核显训练路径**（sd_fp32_*）上的实现。

算法照 Keller Jordan 等人 2024 的 *Muon: An optimizer for hidden layers in neural networks*
（以及 Moonshot 的参考实现 `zeropower_via_newtonschulz5`），不做自由发挥：

    对每个 2D 权重 W（形状 [out, in]）：
      1. B   = mu * B + g                       # 动量（不取 Nesterov）
      2. X   = B / (||B||_F + eps)              # 归一化
      3. 重复 ns_steps(=5) 次：
             A = X @ X.T
             X = a*X + (b*A + c*(A@A)) @ X      # a=3.4445, b=-4.7750, c=2.0315
      4. W  -= lr * sqrt(max(1, out/in)) * X    # RMS 匹配缩放
    一维参数（bias / GroupNorm 的 gamma,beta / LayerNorm）仍走 AdamW —— 直接复用
    `sd_fp32_adam2.AdamF32MfullVhalf`（w fp32 / m fp32 / sqrt(v) half），因此 1D 参数的行为
    与现有基线**逐位相同**，不受本文件影响。

几点实现说明（都是这个仓库踩过的坑，见报告 A.17.62/A.17.65 与 igpu_ctx 注释）：
  · 权重是 GEMM 用的布局：Linear 存 (out,in)、ResBlock 的 time_emb_proj 存 (out,in)、
    1x1 shortcut 存 (out,in)。**卷积核（K>1）不做 Muon**（它不是 2D 矩阵，规范用法只覆盖
    隐藏层 2D 权重）；extend 到卷积是可选项，本文件默认不开。
  · NS 在 **fp32** 上做（与本路径一致）。`igpu_muon.py` 那条 AR 线用 fp16 GEMM，这里不混用。
  · 当 out > in 时把矩阵转置成 (in, out) 再做 NS（与参考实现一致：正交化只对短边做），
    算完再转置回来；`X@X.T` 得到 (m,m)，故用 gemm_nt。
  · **所有缓冲在 __init__ 里一次分配**（X/Y/A/A2/Bm 共享工作区 + 每个 2D 权重一个动量）。
    step() 里零分配：`probe_task3.py` 把 opt.step() 放在 begin_session/end_session 之间，
    步内分配会被 end_session 回收，第二步就踩已回收区域。
  · 同一个 context 只用一个 DevCtx；每次 `dev.q.finish()` 保证计时真实（pyopencl 是异步的）。

自检（不需要真实权重，和 numpy 参考实现对拍）：

    python gt1030/sd_fp32_muon.py --check
"""
from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np  # noqa: E402

from gt1030.sd_fp32_adam2 import AdamF32MfullVhalf  # noqa: E402

# Muon 论文/参考实现的 quintic Newton-Schulz 系数
NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315

SRC = r"""
// ── 1) 动量 + 转置拷贝：mom = mu*mom + g ; X = mom（可选转置成 (cols,rows)）──
// 为什么在同一个 kernel 里做：省一趟全量读写（这些矩阵单步就要读几十 MB）。
__kernel void muon_mom(__global float* mom, __global const float* g, __global float* x,
                       int rows, int cols, float mu, int transposed) {
    int r = get_global_id(0), c = get_global_id(1);
    if (r >= rows || c >= cols) return;
    long i = (long)r * cols + c;
    float m = mu * mom[i] + g[i];
    mom[i] = m;
    long o = transposed ? ((long)c * rows + r) : i;
    x[o] = m;
}

// ── 2) 归一化：inv[0] = 1/(||x||_F + eps)（单 workgroup 归约，不回读 host）──
__kernel void ns_frob_inv(__global const float* x, long n, __global float* inv, float eps) {
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float red[256];
    float acc = 0.f;
    for (long i = lid; i < n; i += lsz) { float v = x[i]; acc += v * v; }
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) red[lid] += red[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) inv[0] = 1.f / (sqrt(red[0]) + eps);
}

__kernel void ns_scale(__global float* x, long n, __global const float* inv) {
    long i = get_global_id(0);
    if (i < n) x[i] *= inv[0];
}

// ── 3) NS 迭代里的两处逐元素：Bm = b*A + c*A²，X = a*X + Y ──
__kernel void ns_bm(__global const float* A, __global const float* A2, __global float* Bm,
                    long n, float b, float c) {
    long i = get_global_id(0);
    if (i < n) Bm[i] = b * A[i] + c * A2[i];
}

__kernel void ns_axpy(__global float* X, __global const float* Y, long n, float a) {
    long i = get_global_id(0);
    if (i < n) X[i] = a * X[i] + Y[i];
}

// ── 4) 应用：W = W*(1 - lr*wd) - lr*scale*X（X 可能需反转置回来）──
__kernel void muon_apply(__global float* w, __global const float* x,
                         int rows, int cols, int transposed, float lr, float wd, float scale) {
    int r = get_global_id(0), c = get_global_id(1);
    if (r >= rows || c >= cols) return;
    long i = (long)r * cols + c;
    long o = transposed ? ((long)c * rows + r) : i;
    w[i] = w[i] * (1.f - lr * wd) - lr * scale * x[o];
}
"""

_KERNELS = ("muon_mom", "ns_frob_inv", "ns_scale", "ns_bm", "ns_axpy", "muon_apply")

_KCACHE = {}


def kernels(dev):
    key = int(dev.ctx.int_ptr)
    if key not in _KCACHE:
        prog = dev.program(SRC, list(_KERNELS))
        _KCACHE[key] = prog
    return _KCACHE[key]


def _grid2(rows, cols):
    return (int(rows), int(cols))


class _Mat(object):
    """一个 2D 权重的 Muon 状态（动量 + NS 时的形状）。"""

    __slots__ = ("name", "w", "n", "m0", "n0", "mom", "tr", "m", "n_")

    def __init__(self, name, wbuf, n, shape, mom):
        self.name, self.w, self.n = name, wbuf, int(n)
        self.m0, self.n0 = int(shape[0]), int(shape[1])
        self.mom = mom
        # 参考实现：out > in 时转置，正交化只对短边（m = min）做
        self.tr = self.m0 > self.n0
        self.m, self.n_ = (self.n0, self.m0) if self.tr else (self.m0, self.n0)

    @property
    def scale(self):
        # RMS 匹配缩放：sqrt(max(1, out/in))，用**原始** (out,in)
        return float(max(1.0, float(self.m0) / float(self.n0))) ** 0.5


class MuonF32(object):
    """Muon(2D 权重) + AdamW(1D 参数)。接口与 `AdamF32MfullVhalf` 兼容：step(grads)。

    params: [(name, weight_buf, n)]（与 net.param_list() 同格式）
    shapes: {name: (out, in)} —— 只有出现在这里的参数才走 Muon，其余走 AdamW。
            `sd_unet_linear_shapes(net)` 可以给 SDUNetF32 生成这个表。
    """

    def __init__(self, dev, params, lr=3e-4, lr_adam=1e-5, momentum=0.95, ns_steps=5,
                 eps=1e-7, wd=0.0, shapes=None, env=None, adam_kw=None, profile=False,
                 verbose=True):
        if env is None:
            from gt1030.sd_fp32 import F32
            env = F32(dev)
        self.dev, self.env = dev, env
        self.k = kernels(dev)
        self.lr, self.lr_adam = float(lr), float(lr_adam)
        self.mu, self.ns_steps, self.eps, self.wd = float(momentum), int(ns_steps), float(eps), float(wd)
        self.profile = bool(profile)
        self.t_ns = self.t_adam = self.t_step = 0.0
        self.steps = 0

        shapes = dict(shapes or {})
        self.mats, one_d = [], []
        used_names = set()
        for nm, wb, n in params:
            n = int(n)
            sh = shapes.get(nm)
            if sh is None:
                one_d.append((nm, wb, n))
                continue
            out, inn = int(sh[0]), int(sh[1])
            if out * inn != n:
                raise ValueError("Muon 形状不符：%s shape=%s 但 n=%d" % (nm, (out, inn), n))
            used_names.add(nm)
            mom = dev.up(np.zeros(n, np.float32))     # fp32 动量，__init__ 里常驻
            self.mats.append(_Mat(nm, wb, n, (out, inn), mom))
        self.unmatched_shapes = sorted(set(shapes) - used_names)

        # 共享 NS 工作区（按最大形状一次分配；step() 里零分配）
        max_mn = max([mt.m * mt.n_ for mt in self.mats], default=1)
        max_mm = max([mt.m * mt.m for mt in self.mats], default=1)
        self.X = dev.buf(int(max_mn) * 4)
        self.Y = dev.buf(int(max_mn) * 4)
        self.A = dev.buf(int(max_mm) * 4)
        self.A2 = dev.buf(int(max_mm) * 4)
        self.Bm = dev.buf(int(max_mm) * 4)
        self.inv = dev.buf(256)                     # 一个 fp32（对齐到 buf 的最小粒度）
        dev.q.finish()

        kw = dict(adam_kw or {})
        self.adam = AdamF32MfullVhalf(dev, one_d, lr=self.lr_adam, wd=self.wd, **kw)
        self.one_d = one_d
        self.n_muon = len(self.mats)
        self.ns_mflop = sum(
            float(4 * mt.m * mt.m * mt.n_ + 2 * mt.m ** 3) for mt in self.mats
        ) * self.ns_steps / 1e6
        self.ns_gflop = self.ns_mflop / 1e3
        if verbose:
            el = sum(mt.n for mt in self.mats)
            print("  Muon: %d 个 2D 权重 / %.2f M 元素（动量 %.0f MB）· 1D 走 AdamW %d 项"
                  "（%.3f M 元素）· NS %d 步 ≈ **%.1f GFLOP/步**"
                  % (self.n_muon, el / 1e6, (el * 4) / 1e6, len(one_d),
                     sum(n for _nm, _w, n in one_d) / 1e6, self.ns_steps, self.ns_gflop), flush=True)

    # ── 主入口 ──
    def step(self, grads):
        d, k = self.dev, self.k
        t0 = time.perf_counter()
        for mt in self.mats:
            g = grads.get(mt.name)
            if g is None:
                continue
            gb = g[0] if isinstance(g, tuple) else g
            self._ns_step(mt, gb)
        if self.profile:
            d.q.finish()
        t1 = time.perf_counter()
        self.adam.step(grads)
        if self.profile:
            d.q.finish()
        t2 = time.perf_counter()
        self.steps += 1
        self.t_ns += t1 - t0
        self.t_adam += t2 - t1
        self.t_step += t2 - t0
        return self.n_muon + len(self.one_d)

    def _ns_step(self, mt, gb):
        d, k = self.dev, self.k
        m, n = mt.m, mt.n_
        k['muon_mom'](d.q, _grid2(mt.m0, mt.n0), None, mt.mom, gb, self.X,
                      np.int32(mt.m0), np.int32(mt.n0), np.float32(self.mu),
                      np.int32(1 if mt.tr else 0))
        k['ns_frob_inv'](d.q, (256,), (256,), self.X, np.int64(m * n), self.inv,
                         np.float32(self.eps))
        k['ns_scale'](d.q, ((m * n + 127) // 128 * 128,), None, self.X, np.int64(m * n), self.inv)
        for _ in range(self.ns_steps):
            self.env.gemm_nt(self.X, self.X, self.A, m, m, n)          # A  = X·Xᵀ  (m,m)
            self.env.gemm_nn(self.A, self.A, self.A2, m, m, m)         # A² = A·A   (m,m)
            k['ns_bm'](d.q, ((m * m + 127) // 128 * 128,), None, self.A, self.A2, self.Bm,
                      np.int64(m * m), np.float32(NS_B), np.float32(NS_C))
            self.env.gemm_nn(self.Bm, self.X, self.Y, m, n, m)         # Y  = (bA+cA²)·X
            k['ns_axpy'](d.q, ((m * n + 127) // 128 * 128,), None, self.X, self.Y,
                         np.int64(m * n), np.float32(NS_A))
        k['muon_apply'](d.q, _grid2(mt.m0, mt.n0), None, mt.w, self.X,
                        np.int32(mt.m0), np.int32(mt.n0), np.int32(1 if mt.tr else 0),
                        np.float32(self.lr), np.float32(self.wd), np.float32(mt.scale))
        d.q.finish()

    # ── 杂项 ──
    def set_lr(self, lr=None, lr_adam=None):
        if lr is not None:
            self.lr = float(lr)
        if lr_adam is not None:
            self.lr_adam = float(lr_adam)
            self.adam.lr = float(lr_adam)

    def state_bytes(self):
        return sum(mt.n * 4 for mt in self.mats) + self.adam.state_bytes()

    def workspace_bytes(self):
        return (self.X.size + self.Y.size + self.A.size + self.A2.size + self.Bm.size
                + self.inv.size)

    def prof_str(self):
        if not self.steps:
            return ""
        s = max(self.steps, 1)
        return ("NS %.1f ms/步 · AdamW(1D) %.1f ms/步 · opt 合计 %.1f ms/步"
                % (self.t_ns / s * 1e3, self.t_adam / s * 1e3, self.t_step / s * 1e3))


# ────────────────────── 形状表：SDUNetF32 的 2D 权重 ──────────────────────
def sd_unet_linear_shapes(net, include_1x1=True, max_min_side=None):
    """{param_name: (out, in)}，只含 **2D 矩阵**权重，名字与 param_list 一致。

    规则（按**维度**划界，与任务描述一致）：2D → Muon，1D → AdamW。
      · Linear 等价权重：Transformer2D 的 p_in/p_out/q/k/v/o/ff0/ff2 + ResBlock 的 time_emb_proj；
      · `include_1x1=True` 时把 1×1 shortcut 卷积（存成 (C,Cin) 的矩阵，前向就是一次 matmul）也算进来；
      · **K=3 卷积核不做 Muon**：`w1T` 等存的是 (Cin*9, C) 的 im2col 列主序，不是 2D 矩阵权重，
        要 flatten 成 (out, in*9) 才能正交化 —— 那是论文之外的扩展，本文件默认不做。
      · `max_min_side`：只把 min(out,in) ≤ 该值的矩阵交给 Muon（其余留 AdamW）。用来测
        "只对 NS 便宜的块用 Muon" 这个折中方案（NS 代价 ∝ m²n，m=min 边）。
    """
    sh = {}

    def attn(pref, at):
        C, ck, inner = at.C, at.ck, at.inner
        sh[pref + '.p_in.w'] = (C, C)
        sh[pref + '.p_out.w'] = (C, C)
        sh[pref + '.ff0.w'] = (2 * inner, C)
        sh[pref + '.ff2.w'] = (C, inner)
        for tag in ('a1', 'a2'):
            cinv = ck if tag == 'a2' else C
            sh[pref + '.%s.q.w' % tag] = (C, C)
            sh[pref + '.%s.k.w' % tag] = (C, cinv)
            sh[pref + '.%s.v.w' % tag] = (C, cinv)
            sh[pref + '.%s.o.w' % tag] = (C, C)

    def resblock(pref, rb):
        sh[pref + '.wt'] = (rb.C, rb.temb_dim)
        if include_1x1 and rb.wsc is not None:
            sh[pref + '.wsc'] = (rb.C, rb.Cin)

    for i, blk in enumerate(net.down):
        if blk.get('at') is not None:
            attn('down%d.attn' % i, blk['at'])
        resblock('down%d' % i, blk['rb'])
    for j, blk in enumerate(net.up_blocks):
        for kk in (0, 1):
            attn('up%d_%d.attn' % (j, kk), blk['attns'][kk])
            resblock('up%d_%d' % (j, kk), blk['resnets'][kk])
    if max_min_side is not None:
        sh = {k: v for k, v in sh.items() if min(v) <= int(max_min_side)}
    return sh


# ────────────────────────── 参考实现（numpy，双精度）──────────────────────────
def np_muon_step(w, g, mom, lr, mu=0.95, ns_steps=5, eps=1e-7, wd=0.0):
    """严格按论文/任务描述的一步 Muon（fp64 参考，用于对拍）。返回 (w, mom)。"""
    mom = mu * mom + g
    m0, n0 = w.shape
    X = mom.astype(np.float64) / (np.linalg.norm(mom.astype(np.float64)) + eps)
    tr = m0 > n0
    if tr:
        X = X.T
    for _ in range(ns_steps):
        A = X @ X.T
        X = NS_A * X + (NS_B * A + NS_C * (A @ A)) @ X
    if tr:
        X = X.T
    scale = max(1.0, float(m0) / float(n0)) ** 0.5
    w = w.astype(np.float64) * (1.0 - lr * wd) - lr * scale * X
    return w.astype(np.float32), mom


# ────────────────────────────── 自检 ──────────────────────────────
def check(shapes_steps=5):
    import gt1030.igpu_ctx as C
    from gt1030.sd_fp32 import F32
    dev = C.DevCtx(arena_mb=400, name="muon-selfcheck").activate()
    env = F32(dev)
    rng = np.random.default_rng(3)
    cases = [(64, 32), (32, 64), (48, 48), (128, 256), (256, 128)]
    params, shapes, host = [], {}, {}
    for i, (m0, n0) in enumerate(cases):
        nm = 'w%d' % i
        w0 = (rng.standard_normal((m0, n0)) * 0.05).astype(np.float32)
        g0 = (rng.standard_normal((m0, n0)) * 0.01).astype(np.float32)
        host[nm] = (w0, g0)
        params.append((nm, dev.up(w0), m0 * n0))
        shapes[nm] = (m0, n0)
    # 一个 1D 参数混进去，确认它走 AdamW 而不是 Muon
    b0 = np.zeros(8, np.float32)
    params.append(('b0', dev.up(b0), 8))
    dev.q.finish()

    lr = 0.05
    opt = MuonF32(dev, params, lr=lr, lr_adam=1e-3, shapes=shapes, env=env, verbose=False)
    assert opt.n_muon == len(cases) and len(opt.one_d) == 1, (opt.n_muon, len(opt.one_d))

    grads = {nm: dev.up(g) for nm, (_w, g) in host.items()}
    grads['b0'] = dev.up(np.ones(8, np.float32))
    moms = {nm: np.zeros(shapes[nm], np.float32) for nm in host}
    ok = True
    for it in range(2):
        opt.step(grads)
        dev.q.finish()
        for nm in host:
            w0, g0 = host[nm]
            m0, n0 = shapes[nm]
            wref, moms[nm] = np_muon_step(w0, g0, moms[nm], lr, ns_steps=shapes_steps)
            wdev = dev.down(opt.mats[[mt.name for mt in opt.mats].index(nm)].w, (m0, n0), np.float32)
            rel = float(np.linalg.norm(wdev - wref) / (np.linalg.norm(wref) + 1e-12))
            ok_and = rel < 3e-2
            ok = ok and ok_and
            print("  step%d %-3s %-9s rel %.3e  %s"
                  % (it, nm, '%dx%d' % (m0, n0), rel, 'OK' if ok_and else 'FAIL'))
            host[nm] = (wref, g0)            # 下一步接着比
    # 正交性单独验一次（m<=n 时 X·Xᵀ ≈ I）
    mt = opt.mats[0]
    k = kernels(dev)
    rng2 = np.random.default_rng(9)
    m0, n0 = mt.m0, mt.n0
    G = rng2.standard_normal((m0, n0)).astype(np.float32)
    gb = dev.up(G)
    k['muon_mom'](dev.q, _grid2(m0, n0), None, dev.up(np.zeros(m0 * n0, np.float32)), gb, opt.X,
                  np.int32(m0), np.int32(n0), np.float32(0.0), np.int32(1 if mt.tr else 0))
    k['ns_frob_inv'](dev.q, (256,), (256,), opt.X, np.int64(mt.m * mt.n_), opt.inv, np.float32(1e-7))
    k['ns_scale'](dev.q, ((mt.m * mt.n_ + 127) // 128 * 128,), None, opt.X,
                  np.int64(mt.m * mt.n_), opt.inv)
    for _ in range(5):
        env.gemm_nt(opt.X, opt.X, opt.A, mt.m, mt.m, mt.n_)
        env.gemm_nn(opt.A, opt.A, opt.A2, mt.m, mt.m, mt.m)
        k['ns_bm'](dev.q, ((mt.m * mt.m + 127) // 128 * 128,), None, opt.A, opt.A2, opt.Bm,
                  np.int64(mt.m * mt.m), np.float32(NS_B), np.float32(NS_C))
        env.gemm_nn(opt.Bm, opt.X, opt.Y, mt.m, mt.n_, mt.m)
        k['ns_axpy'](dev.q, ((mt.m * mt.n_ + 127) // 128 * 128,), None, opt.X, opt.Y,
                     np.int64(mt.m * mt.n_), np.float32(NS_A))
    dev.q.finish()
    Xd = dev.down(opt.X, (mt.m, mt.n_), np.float32)
    Xr = G / (np.linalg.norm(G.astype(np.float64)) + 1e-7)
    if mt.tr:
        Xr = Xr.T
    for _ in range(5):
        A = Xr @ Xr.T
        Xr = NS_A * Xr + (NS_B * A + NS_C * (A @ A)) @ Xr
    cos = float((Xd.ravel() @ Xr.ravel()) / (np.linalg.norm(Xd) * np.linalg.norm(Xr) + 1e-12))

    # 「正交化」的判据是**奇异值全部相等**（不要求等于 1：quintic NS 的稳定不动点是 σ≈0.868，
    # 见下面注释），所以看 spread = σmax/σmin，并与 fp64 参考自己的 spread 对比。
    def spread(M):
        s = np.linalg.svd(M.astype(np.float64), compute_uv=False)
        return float(s[0] / max(s[-1], 1e-30))
    sp_in, sp_dev, sp_ref = spread(G), spread(Xd), spread(Xr)
    XXT = Xd @ Xd.T
    mean_eig = float(np.trace(XXT) / mt.m)      # 收敛后 XXᵀ ≈ c·I，c 由 NS 的不动点决定（≈0.75）
    orth = float(np.linalg.norm(XXT / max(mean_eig, 1e-30) - np.eye(mt.m)) / np.sqrt(mt.m))
    print("  NS 正交性 %dx%d: 条件数 σmax/σmin 输入 %.1f → NS 后 %.3f（fp64 参考 %.3f）"
          " · ||XXᵀ-cI||/√m = %.3e · cos(vs fp64) = %.6f"
          % (mt.m, mt.n_, sp_in, sp_dev, sp_ref, orth, cos))
    rms = float(np.linalg.norm(Xd) / np.sqrt(mt.m * mt.n_))
    print("  NS 输出的逐元素 RMS = %.5f（理论 0.868/√in = %.5f）"
          " ⇒ Muon 每元素步长 ≈ lr·scale·%.4f，比 AdamW 的 ≈lr 小 %.0f 倍"
          % (rms, 0.868 / np.sqrt(mt.n_), rms, 1.0 / max(rms, 1e-9)))
    # 判据：**设备结果必须与 fp64 参考一致**（cos/rel），而不是"必须完全正交"——5 步 quintic NS
    # 对条件数 4.4 的高斯输入只把 σmax/σmin 压到 1.62（参考实现同样如此），这是算法性质，不是 bug。
    ok = ok and sp_dev <= sp_ref * 1.05 + 1e-3 and cos > 0.999 and orth < 0.5
    print("RESULT " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        return check()
    print(__doc__)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
