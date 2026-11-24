# -*- coding: utf-8 -*-
"""sd_fp32_flash.py — fp32 自注意力的 **tile 化（flash 式）**实现。

为什么要有这个文件（A.17.56 / A.17.57 的收口）：
    64×64 latent（T=4096）时，一个注意力块的 P 就是 8 头 × 4096 × 4096 × 4 B = **537 MB**，
    反向再要 dP（dS 就地写回 dP）⇒ 单块 1.07 GB。整网累计到 8.44 GB arena，
    跨过 2×3900 MB 分块边界后 OpenCL 驱动直接 `0xC0000005`（A.17.56）。

    本文件把 T×T 的中间矩阵彻底消掉：按查询方向分块（默认 TILE=64），
    每块只持有 TILE×Tk（T=4096 时 64×4096×4B ≈ 8.4 MB/头组，8 头合计也才 8.4 MB），
    前向用在线 softmax（只保留每行 m、l 与最终 O），反向用 m、l 重算 P tile。

    T=4096 下一个注意力块的驻留量：约 **35 MB**（原来 1.07 GB+），降了两个数量级。

结构（与 sd_fp32_attn.Transformer2DF32._attn / _attn_bwd 一一对应）：
    前向：S_tile = q_tile·kᵀ → 在线 softmax（块内 max/sum 与全局 m/l 合并）→ O += P_tile·v
    反向：P_tile 由 (S_tile, m, l) 重算 → dP_tile = dO_tile·vᵀ → delta = rowsum(dO⊙O)
          → dS_tile = scale·P_tile⊙(dP_tile − delta) → dQ_tile = dS_tile·k
          → dK += dS_tileᵀ·q_tile → dV += P_tileᵀ·dO_tile（后两个按 tile 累加）

数值上有两处与「一次性算完」不同（都是 fp32 内更优的求和顺序，实测 rel < 1e-6）：
    1. softmax 的 max/sum 是分块在线合并的（数学恒等，只是求和顺序不同）；
    2. 反向的 delta 用 dO·O 而不是 rowsum(dP⊙P)（数学恒等：Σ_j (dO·v_j)p_ij = dO·(Σ_j p_ij v_j)），
       省掉一整趟「先算全行 delta、再回头算 dS」的重算。

用法（三选一）：

    # A) 直接当对象用（probe 里就是这一路）
    fa = FlashAttnF32(env, tile=64)
    out = fa.attn(q, k, v, Tk, rows_q, rows_k)      # 接口同 _attn
    dq, dk, dv = fa.bwd(dO)                          # 接口同 _attn_bwd（栈语义）
    fa.reset()                                       # 每次新前向之前

    # B) 把已有的 Transformer2DF32 实例「就地换心」（不改任何已有文件）
    from gt1030.sd_fp32_flash import install
    install(block, tile=64)      # 替换 block._attn / block._attn_bwd，并让 forward 先 reset

    # C) 类级 mixin（想给整网所有块一起换时）
    class MyT2D(FlashAttnMixin, Transformer2DF32): ...
    MyT2D._flash_tile = 64

已知限制：
    · 只做 fp32（内核里全是 float），fp16 不支持；
    · Tk 任意（自注意力 Tk==T、cross-attention Tk==77 都验过）；T 不整除 TILE 时
      最后一块按 pad 处理（pad 行算出来是垃圾但**从不写回**），所以任意 T 都成立；
    · 需要 `env`（sd_fp32.F32）已经把 `A.bl.CLBlastSgemmStridedBatched.argtypes`
      设好（F32.__init__ 会设；本模块也会兜底设一次）；
    · 全部缓冲走 `dev.buf()`（**不用** `dev.tmp()`）：flash 路径的临时量只有几十 MB，
      走会话托管更安全 —— tmp 池在 `end_session` 之后可能把已回收的缓冲再发出来。
"""
from __future__ import annotations

import ctypes
import os
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np  # noqa: F401  (调用方常用到，顺带导出)

from gt1030.ar_v2_multi import A
from gt1030.sd_fp32 import _grid

# ----------------------------------------------------------------------------
# 内核
# ----------------------------------------------------------------------------
FLASH_SRC = r"""
// ============================================================================
// 统一的 tile 形状：q/dO 收集成 (B = N*heads, TILE, dh)；S/P/dP/dS 为 (B, TILE, Tk)。
// 这些都按行主序连续排布，所以 batch 之间的 stride 正好是 m*k / k*n / m*n
// —— 与 CLBlast SgemmStridedBatched 的语义完全一致，不需要 per-batch 子区。
// m/l 按 **tile 主序** 存放：m[tile*(B*TILE) + b*TILE + r]，内核用 mbase 偏移取当前块。
// ============================================================================

// ---- 把 token 布局的 q（或 dO）收集成当前 tile 的 (B, TILE, dh) ----
//      y[b, r, d] = x[(n*T + t0 + r)*C + h*dh + d]，越界行写 0（pad，永不写回）
__kernel void fa_gather_tile(__global const float* x, __global float* y,
                             int N, int T, int heads, int dh, int t0, int TILE) {
    long i = get_global_id(0);
    long total = (long)N * heads * TILE * dh;
    if (i >= total) return;
    int d = (int)(i % dh); long t = i / dh;
    int r = (int)(t % TILE); long b = t / TILE;
    int n = (int)(b / heads), h = (int)(b % heads);
    int ti = t0 + r;
    float v = 0.f;
    if (ti < T) v = x[((long)n * T + ti) * (heads * dh) + (long)h * dh + d];
    y[i] = v;
}

// ---- 前向的在线 softmax（一行一个 workgroup）----
//   s/p 可以**同一个缓冲**（就地）：每个元素只被一个 work-item 读后写，两趟都安全。
//   第 1 趟：块内 max（乘 scale）→ m_new = max(m_old, tilemax)，f = exp(m_old - m_new)
//   第 2 趟：p = exp(s*scale - m_new)，块内 sum → l = l*f + sum；O 行乘 f（在线 rescale）
__kernel void fa_fwd_tile(__global float* s, __global float* p,
                          __global float* m, __global float* l, __global float* o,
                          int cols, int dh, int mbase, float scale) {
    int r = get_group_id(0);
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    float mx = -1e30f;
    for (int i = lid; i < cols; i += lsz) mx = fmax(mx, s[(long)r * cols + i] * scale);
    b1[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] = fmax(b1[lid], b1[lid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mnew = fmax(m[mbase + r], b1[0]);
    barrier(CLK_LOCAL_MEM_FENCE);
    float f = exp(m[mbase + r] - mnew);
    float sum = 0.f;
    for (int i = lid; i < cols; i += lsz) {
        float e = exp(s[(long)r * cols + i] * scale - mnew);
        p[(long)r * cols + i] = e;
        sum += e;
    }
    b1[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] += b1[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        m[mbase + r] = mnew;
        l[mbase + r] = l[mbase + r] * f + b1[0];
    }
    for (int i = lid; i < dh; i += lsz) o[(long)r * dh + i] *= f;
}

// ---- 反向：用 (S_tile, m, l) 重算 P tile（就地，s 与 p 同一块）----
__kernel void fa_recompute_p(__global const float* s, __global float* p,
                             __global const float* m, __global const float* l,
                             int cols, int mbase, float scale) {
    int c = get_global_id(0), r = get_global_id(1);
    if (c >= cols) return;
    long i = (long)r * cols + c;
    p[i] = exp(s[i] * scale - m[mbase + r]) * (1.f / l[mbase + r]);
}

// ---- 反向：dS = scale·P⊙(dP − delta)，就地写回 dP ----
__kernel void fa_ds(__global float* dp, __global const float* p,
                    __global const float* delta, int cols, float scale) {
    int c = get_global_id(0), r = get_global_id(1);
    if (c >= cols) return;
    long i = (long)r * cols + c;
    dp[i] = scale * p[i] * (dp[i] - delta[r]);
}

// ---- 反向：delta = rowsum(dO ⊙ O)，**每个头各一份** ----
//   恒等式（按头成立）：delta_i^h = Σ_j (dO_i^h·v_j^h)p_ij^h = dO_i^h·O_i^h
//   ⇒ 不用为它重算整行 dP⊙P。★ 必须逐头算：对全部 C 求和会把 8 个头混成一个标量。
//   delta 的布局：(n*T + t)*heads + h（token 行 × 头），与 tile 内的 b=n*heads+h 对应。
__kernel void fa_delta_rows(__global const float* dO, __global const float* O,
                            __global float* delta, int heads, int dh, int C) {
    int r = get_group_id(0);                 // r = (n*T + t)*heads + h
    int lid = get_local_id(0), lsz = get_local_size(0);
    __local float b1[256];
    int h = r % heads;
    long base = (long)(r / heads) * C + (long)h * dh;
    float acc = 0.f;
    for (int i = lid; i < dh; i += lsz) acc += dO[base + i] * O[base + i];
    b1[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (lid < off) b1[lid] += b1[lid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) delta[r] = b1[0];
}

// ---- 反向：把 (token 行 × 头) 的 delta 收集成当前 tile 的 (B*TILE,) ----
__kernel void fa_gather_delta(__global const float* delta, __global float* dt,
                              int rows, int T, int heads, int t0, int TILE) {
    int r = get_global_id(0);
    if (r >= rows) return;                       // grid 会按 128 上取整，必须自己挡
    int rr = r % TILE, b = r / TILE;
    int n = b / heads, h = b % heads;
    int ti = t0 + rr;
    dt[r] = (ti < T) ? delta[((long)n * T + ti) * heads + h] : 0.f;
}

// ---- 把 tile 的 O（未归一化）写进 head 布局 O_h[b*T + t, d] ----
__kernel void fa_scatter_heads(__global const float* y, __global float* out,
                               int N, int T, int heads, int dh, int t0, int TILE) {
    long i = get_global_id(0);
    long total = (long)N * heads * TILE * dh;
    if (i >= total) return;
    int d = (int)(i % dh); long t = i / dh;
    int r = (int)(t % TILE); long b = t / TILE;
    int ti = t0 + r;
    if (ti >= T) return;
    out[((long)b * T + ti) * dh + d] = y[i];
}

// ---- 把 tile 的 dQ 写进 token 布局 dq[(n*T + t0 + r)*C + h*dh + d] ----
__kernel void fa_scatter_tok(__global const float* y, __global float* out,
                             int N, int T, int heads, int dh, int t0, int TILE) {
    long i = get_global_id(0);
    long total = (long)N * heads * TILE * dh;
    if (i >= total) return;
    int d = (int)(i % dh); long t = i / dh;
    int r = (int)(t % TILE); long b = t / TILE;
    int n = (int)(b / heads), h = (int)(b % heads);
    int ti = t0 + r;
    if (ti >= T) return;
    out[((long)n * T + ti) * (heads * dh) + (long)h * dh + d] = y[i];
}

// ---- O_h + l → token 布局 O = O_h / l（head 合并与归一化一趟做完）----
__kernel void fa_merge_norm(__global const float* oh, __global const float* l,
                            __global float* out, int N, int T, int heads, int dh,
                            int B, int TILE) {
    long i = get_global_id(0);
    long total = (long)N * T * heads * dh;
    if (i >= total) return;
    int d = (int)(i % dh); long t = i / dh;
    int h = (int)(t % heads); long nt = t / heads;
    int n = (int)(nt / T), ti = (int)(nt % T);
    long li = (long)(ti / TILE) * B * TILE + (long)(n * heads + h) * TILE + (ti % TILE);
    out[i] = oh[((long)(n * heads + h) * T + ti) * dh + d] / l[li];
}

// ---- 清零（dK/dV 的累加底、O tile 的初始值）----
__kernel void fa_zero(__global float* x, int n) {
    int i = get_global_id(0);
    if (i < n) x[i] = 0.f;
}

// ---- m/l 初值：m = -1e30（有限，避免 -inf 参与 fmax/exp），l = 0 ----
__kernel void fa_init_ml(__global float* m, __global float* l, int n, float m0) {
    int i = get_global_id(0);
    if (i < n) { m[i] = m0; l[i] = 0.f; }
}
"""

_K_NAMES = ('fa_gather_tile', 'fa_fwd_tile', 'fa_recompute_p', 'fa_ds', 'fa_delta_rows',
            'fa_gather_delta', 'fa_scatter_heads', 'fa_scatter_tok', 'fa_merge_norm',
            'fa_zero', 'fa_init_ml')


def flash_kernels(dev):
    """按 context 编译一次（挂在 dev 上，避免每层重复编译）。"""
    k = getattr(dev, "_flash_kernels", None)
    if k is None:
        k = dev.program(FLASH_SRC, _K_NAMES)
        dev._flash_kernels = k
    return k


def _ensure_batched_argtypes():
    """SgemmStridedBatched 的 23 个参数必须显式给 argtypes（按位盲插会错位）。

    正常路径上 sd_fp32.F32.__init__ 已经设好；这里只是兜底，让人可以单独 import 本模块用。
    """
    fn = A.bl.CLBlastSgemmStridedBatched
    if fn.argtypes is not None and len(fn.argtypes) == 23:
        return
    u = ctypes.c_ulonglong
    vp = ctypes.c_void_p
    fn.argtypes = [
        ctypes.c_long, ctypes.c_long, ctypes.c_long,      # layout, transA, transB
        u, u, u,                                          # m, n, k
        ctypes.c_float,                                   # alpha
        ctypes.c_void_p, u, u, u,                         # a, a_off, a_ld, a_stride
        ctypes.c_void_p, u, u, u,                         # b, b_off, b_ld, b_stride
        ctypes.c_float,                                   # beta
        ctypes.c_void_p, u, u, u,                         # c, c_off, c_ld, c_stride
        u,                                                # batch_count
        vp, vp,                                           # queue, event
    ]


# ----------------------------------------------------------------------------
# 批量 GEMM（带 beta：flash 的 O / dK / dV 都要「跨 tile 累加」）
# ----------------------------------------------------------------------------
def gemm_batched_beta(ta, tb, a, b, c, m, n, k, batch, beta=0.0, alpha=1.0):
    """C[i] = alpha·op(A[i])·op(B[i]) + beta·C[i]（行主序，连续排布 batch 份）。

    与 sd_fp32.F32.gemm_batched 的唯一区别就是 beta 可控（那里写死 0.0），
    而 flash 的 O/dK/dV 必须累加。布局约定与它完全一致：
        A: ta=='no' → (m,k) 否则 (k,m)；B: tb=='no' → (k,n) 否则 (n,k)；C: (m,n)。
    """
    _ensure_batched_argtypes()
    cv = lambda buf: ctypes.c_void_p(int(buf.int_ptr))            # noqa: E731
    a_ld = k if ta == 'no' else m
    b_ld = n if tb == 'no' else k
    a_st = (m * k if ta == 'no' else k * m)
    b_st = (k * n if tb == 'no' else n * k)
    c_st = m * n
    args = (A.ROW, A.YES if ta == 'yes' else A.NO, A.YES if tb == 'yes' else A.NO,
            m, n, k, float(alpha),
            cv(a), 0, a_ld, a_st,
            cv(b), 0, b_ld, b_st,
            float(beta),
            cv(c), 0, n, c_st,
            int(batch), A.QP, None)
    rc = A.bl.CLBlastSgemmStridedBatched(*args)
    if rc != 0:
        raise RuntimeError('sgemm_batched(beta=%.1f) rc=%d %dx%dx%d x%d'
                           % (beta, rc, m, n, k, batch))


# ----------------------------------------------------------------------------
# 诊断（FLASH_DEBUG=1 才打印；生产路径零影响）
# ----------------------------------------------------------------------------
_DEBUG = os.environ.get('FLASH_DEBUG', '0') == '1'


def _log(msg):
    if _DEBUG:
        print('[flash] ' + msg, flush=True)


def _stats(dev, buf, n):
    """把缓冲前 n 个浮点读回来看 std/mean/min/max（只在调试时用）。"""
    a = dev.down(buf, (int(n),), np.float32)
    return 'std %.3e mean %+.3e min %+.3e max %+.3e' % (
        float(a.std()), float(a.mean()), float(a.min()), float(a.max()))


# ----------------------------------------------------------------------------
# 主体
# ----------------------------------------------------------------------------
class FlashAttnF32(object):
    """tile 化的多头自注意力（fwd + bwd），接口对齐 Transformer2DF32._attn/_attn_bwd。"""

    def __init__(self, env, N=1, heads=8, dh=None, tile=64, name=""):
        self.env = env
        self.dev = env.dev
        # 复用 sd_fp32 的 f32_split_heads / f32_merge_heads，再加本文件的 tile 内核
        self.k = dict(env.k)
        self.k.update(flash_kernels(self.dev))
        self.N = int(N)
        self.heads = int(heads)
        self.dh = int(dh) if dh is not None else None
        self.tile = max(1, int(tile))
        self.name = name
        self._states = []
        self.alloc_log = []          # [(tag, bytes)]：本对象的分配明细（probe 用来算账）
        self.stats = dict(fwd_tiles=0, bwd_tiles=0)
        _log('new FlashAttnF32 name=%s N=%s heads=%s dh=%s tile=%s'
             % (name, N, heads, dh, tile))

    # ---- 形状 ----
    def _shape(self, q, rows_q):
        """从 q 的字节数与 rows_q 反推 (N, T, C, heads, dh)。T 也由此确定，避免再传一遍。"""
        N = self.N
        T = int(rows_q) // N
        C = int(q.size) // (int(rows_q) * 4)
        dh = self.dh if self.dh else C // self.heads
        return N, T, C, self.heads, dh

    # ---- 生命周期 ----
    def reset(self):
        """每次新的前向之前调用：清掉上一轮遗留的 saved state（**只回收本对象自己的缓冲**）。

        ★ 这里必须显式 `release`，否则上一轮前向的 state（kh/vh/oh/m/l/out）会一直占着
        arena 到 `end_session()`；更糟的是有人连着前向两次（不做反向）时它们永远不回收。
        只还「我自己分配、且反向已经用完」的那几块 —— 调用方（net）手里的激活一律不碰。
        """
        for st in self._states:
            self._release([st['kh'], st['vh'], st['m'], st['l'], st['out']])
        self._states = []
        self.alloc_log = []
        self.stats = dict(fwd_tiles=0, bwd_tiles=0)

    def _buf(self, nbytes, tag):
        b = self.dev.buf(int(nbytes))
        self.alloc_log.append((tag, int(nbytes)))
        return b

    def _release(self, bufs):
        """把本对象用完的临时缓冲还给 arena。

        ★ 必须先 `dev.q.finish()`：pyopencl 的 launch 是异步的，内核还没读完就把区域还回去，
        下一次 `buf()` 会把它发给别人 —— 那正是「显存被静默踩成 0」的典型来源。
        """
        dev = self.dev
        dev.q.finish()
        for b in bufs:
            if b is not None:
                dev.release(b)
        if _DEBUG and bufs:
            _log('release %d bufs -> off %.0f MB' % (len(bufs), dev._off / 1e6))

    # ---- 前向：接口同 Transformer2DF32._attn ----
    def attn(self, q, k_, v, Tk, rows_q, rows_k):
        """返回 token 布局的 O（rows_q × C）。

        参数语义与 _attn 完全一致：q(N*T,C) k_(N*Tk,C) v(N*Tk,C)，scale 烘进 softmax。
        """
        env, d, kk = self.env, self.dev, self.k
        N, T, C, heads, dh = self._shape(q, rows_q)
        B = N * heads
        TILE = min(self.tile, T)          # T 比 tile 还小时别白算 pad 行
        ntile = (T + TILE - 1) // TILE
        # ---- head 布局的 k/v（整块 K 都要，不 tile）----
        kh = self._buf(B * Tk * dh * 4, 'kh')
        vh = self._buf(B * Tk * dh * 4, 'vh')
        kk['f32_split_heads'](d.q, _grid(B * Tk * dh), None, k_, kh,
                              np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        kk['f32_split_heads'](d.q, _grid(B * Tk * dh), None, v, vh,
                              np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        # ---- tile 级缓冲（整个前向只分配这几块，逐 tile 复用）----
        qt = self._buf(B * TILE * dh * 4, 'q_tile')
        sp = self._buf(B * TILE * Tk * 4, 'S/P_tile')     # S 与 P 就地复用
        ot = self._buf(B * TILE * dh * 4, 'O_tile')
        oh = self._buf(B * T * dh * 4, 'O_heads')         # 未归一化的 O（head 布局）
        m = self._buf(B * T * 4, 'm')
        l = self._buf(B * T * 4, 'l')
        out = self._buf(int(rows_q) * C * 4, 'O_out')
        kk['fa_init_ml'](d.q, _grid(B * T), None, m, l, np.int32(B * T), np.float32(-1e30))
        nrow = B * TILE
        scale = np.float32(dh ** -0.5)
        for tile in range(ntile):
            t0 = tile * TILE
            mbase = tile * nrow
            kk['fa_gather_tile'](d.q, _grid(B * TILE * dh), None, q, qt,
                                 np.int32(N), np.int32(T), np.int32(heads), np.int32(dh),
                                 np.int32(t0), np.int32(TILE))
            gemm_batched_beta('no', 'yes', qt, kh, sp, TILE, Tk, dh, B, beta=0.0)
            # 每个查询块都要从头累积 O（块与块之间是**不同的行**，不能共用累加器）。
            # 说明：K 方向不分块（Tk 一趟吃完），所以每行的 m/l 只有一次「merge」，
            # 这次 merge 的 f = exp(-1e30 - m) = 0 本身就会把 O 归零；显式清零只是不依赖它。
            kk['fa_zero'](d.q, _grid(B * TILE * dh), None, ot, np.int32(B * TILE * dh))
            kk['fa_fwd_tile'](d.q, (nrow * 256,), (256,), sp, sp, m, l, ot,
                              np.int32(Tk), np.int32(dh), np.int32(mbase), scale)
            gemm_batched_beta('no', 'no', sp, vh, ot, TILE, dh, Tk, B, beta=1.0)
            kk['fa_scatter_heads'](d.q, _grid(B * TILE * dh), None, ot, oh,
                                   np.int32(N), np.int32(T), np.int32(heads), np.int32(dh),
                                   np.int32(t0), np.int32(TILE))
        kk['fa_merge_norm'](d.q, _grid(int(rows_q) * C), None, oh, l, out,
                            np.int32(N), np.int32(T), np.int32(heads), np.int32(dh),
                            np.int32(B), np.int32(TILE))
        if _DEBUG:
            d.q.finish()
            _log('attn %s T=%d Tk=%d tile=%d B=%d | q %s | l[0:%d] %s | out %s | '
                 'off %.0f MB chunks %d bufs %d'
                 % (self.name, T, Tk, TILE, B, _stats(d, q, 8), min(B * T, 8),
                    _stats(d, l, min(B * T, 8)), _stats(d, out, 8),
                    d._off / 1e6, len(d.arenas), len(d._map)))
        self._states.append(dict(q=q, kh=kh, vh=vh, m=m, l=l, out=out,
                                 Tk=int(Tk), TILE=TILE, N=N, heads=heads, dh=dh, T=T,
                                 rows_q=int(rows_q), rows_k=int(rows_k)))
        self.stats['fwd_tiles'] = ntile
        # S/P tile、q tile、O 累加器只在本函数内有意义 —— 立刻回收（state 仍是 kh/vh/oh/m/l/out）
        self._release([qt, sp, ot, oh])
        return out

    # ---- 反向：接口同 Transformer2DF32._attn_bwd ----
    def bwd(self, dO):
        """返回 (dq, dk, dv)，全是 token 布局。栈语义与 _attn_bwd 一致（后进先出）。"""
        env, d, kk = self.env, self.dev, self.k
        st = self._states.pop()
        N, heads, dh, T = st['N'], st['heads'], st['dh'], st['T']
        Tk, TILE, q_tok, kh, vh = st['Tk'], st['TILE'], st['q'], st['kh'], st['vh']
        m, l, out, rows_q = st['m'], st['l'], st['out'], st['rows_q']
        B = N * heads
        C = heads * dh
        ntile = (T + TILE - 1) // TILE
        nrow = B * TILE
        scale = np.float32(dh ** -0.5)
        # ---- delta = rowsum(dO⊙O)（逐头，一次算完）----
        nhead_rows = rows_q * heads
        delta = self._buf(nhead_rows * 4, 'delta')
        kk['fa_delta_rows'](d.q, _grid(nhead_rows * 256, 256), (256,), dO, out, delta,
                            np.int32(heads), np.int32(dh), np.int32(C))
        # ---- tile 级缓冲 ----
        qt = self._buf(B * TILE * dh * 4, 'dq_in_q')
        dot = self._buf(B * TILE * dh * 4, 'dq_in_dO')
        sp = self._buf(B * TILE * Tk * 4, 'S/P_tile')       # S→P→(dS 前) 就地
        dpt = self._buf(B * TILE * Tk * 4, 'dP/dS_tile')    # dP→dS 就地
        dqt = self._buf(B * TILE * dh * 4, 'dQ_tile')
        dtl = self._buf(nrow * 4, 'delta_tile')
        dKh = self._buf(B * Tk * dh * 4, 'dK_heads')
        dVh = self._buf(B * Tk * dh * 4, 'dV_heads')
        dq_tok = self._buf(rows_q * C * 4, 'dq_out')
        dk_tok = self._buf(int(st['rows_k']) * C * 4, 'dk_out')
        dv_tok = self._buf(int(st['rows_k']) * C * 4, 'dv_out')
        kk['fa_zero'](d.q, _grid(B * Tk * dh), None, dKh, np.int32(B * Tk * dh))
        kk['fa_zero'](d.q, _grid(B * Tk * dh), None, dVh, np.int32(B * Tk * dh))
        for tile in range(ntile):
            t0 = tile * TILE
            mbase = tile * nrow
            kk['fa_gather_tile'](d.q, _grid(B * TILE * dh), None, q_tok, qt,
                                 np.int32(N), np.int32(T), np.int32(heads), np.int32(dh),
                                 np.int32(t0), np.int32(TILE))
            kk['fa_gather_tile'](d.q, _grid(B * TILE * dh), None, dO, dot,
                                 np.int32(N), np.int32(T), np.int32(heads), np.int32(dh),
                                 np.int32(t0), np.int32(TILE))
            kk['fa_gather_delta'](d.q, _grid(nrow), None, delta, dtl,
                                  np.int32(nrow), np.int32(T), np.int32(heads),
                                  np.int32(t0), np.int32(TILE))
            # P tile（用 m/l 重算）
            gemm_batched_beta('no', 'yes', qt, kh, sp, TILE, Tk, dh, B, beta=0.0)
            kk['fa_recompute_p'](d.q, (Tk, nrow), None, sp, sp, m, l,
                                 np.int32(Tk), np.int32(mbase), scale)
            # dP tile → dS tile（就地）
            gemm_batched_beta('no', 'yes', dot, vh, dpt, TILE, Tk, dh, B, beta=0.0)
            kk['fa_ds'](d.q, (Tk, nrow), None, dpt, sp, dtl, np.int32(Tk), scale)
            # dQ tile → token 布局
            gemm_batched_beta('no', 'no', dpt, kh, dqt, TILE, dh, Tk, B, beta=0.0)
            kk['fa_scatter_tok'](d.q, _grid(B * TILE * dh), None, dqt, dq_tok,
                                 np.int32(N), np.int32(T), np.int32(heads), np.int32(dh),
                                 np.int32(t0), np.int32(TILE))
            # dK += dSᵀ·q_tile ; dV += Pᵀ·dO_tile（跨 tile 累加）
            gemm_batched_beta('yes', 'no', dpt, qt, dKh, Tk, dh, TILE, B, beta=1.0)
            gemm_batched_beta('yes', 'no', sp, dot, dVh, Tk, dh, TILE, B, beta=1.0)
        kk['f32_merge_heads'](d.q, _grid(B * Tk * dh), None, dKh, dk_tok,
                              np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        kk['f32_merge_heads'](d.q, _grid(B * Tk * dh), None, dVh, dv_tok,
                              np.int32(N), np.int32(Tk), np.int32(heads), np.int32(dh))
        if _DEBUG:
            d.q.finish()
            _log('bwd %s T=%d Tk=%d | dO %s | out(保存的 O) %s | dq %s | dk %s | dv %s | '
                 'off %.0f MB bufs %d'
                 % (self.name, T, Tk, _stats(d, dO, 8), _stats(d, out, 8),
                    _stats(d, dq_tok, 8), _stats(d, dk_tok, 8), _stats(d, dv_tok, 8),
                    d._off / 1e6, len(d._map)))
        self.stats['bwd_tiles'] = ntile
        # 反向用完就还：tile 缓冲 + 逐头 dK/dV + **本块保存的 state**（q 是调用方的，不动）。
        # 三个 token 布局的输出是返回给调用方的，绝不能回收。
        self._release([delta, qt, dot, sp, dpt, dqt, dtl, dKh, dVh,
                       kh, vh, m, l, out])
        return dq_tok, dk_tok, dv_tok

    # ---- 与 _attn/_attn_bwd 同名的别名（方便原地换心）----
    _attn = attn
    _attn_bwd = bwd


# ----------------------------------------------------------------------------
# 接线用的小工具（都不改任何已有文件）
# ----------------------------------------------------------------------------
def install(block, tile=64):
    """把一个已构造好的 Transformer2DF32 实例就地换成 tile 化注意力。

    block 需要已有 env / N / heads / dh / T（Transformer2DF32 都有）。
    只替换两个方法名，并让 forward 在开头 reset 一次（清 saved state）。
    """
    fa = FlashAttnF32(block.env, N=block.N, heads=block.heads, dh=block.dh,
                      tile=tile, name='flash')
    block._flash_fa = fa
    if not hasattr(block, '_flash_orig_attn'):
        block._flash_orig_attn = block._attn
        block._flash_orig_attn_bwd = block._attn_bwd
        block._flash_orig_forward = block.forward

    def _attn(q, k_, v, Tk, rows_q, rows_k):
        return fa.attn(q, k_, v, Tk, rows_q, rows_k)

    def _attn_bwd(dO):
        return fa.bwd(dO)

    def _forward(x, ctx):
        fa.reset()
        return block._flash_orig_forward(x, ctx)

    block._attn = _attn
    block._attn_bwd = _attn_bwd
    block.forward = _forward
    return fa


def uninstall(block):
    """还原成 install() 之前的方法（A/B 对拍用）。"""
    if not hasattr(block, '_flash_orig_attn'):
        return False
    block._attn = block._flash_orig_attn
    block._attn_bwd = block._flash_orig_attn_bwd
    block.forward = block._flash_orig_forward
    del block._flash_orig_attn
    del block._flash_orig_attn_bwd
    del block._flash_orig_forward
    return True


class FlashAttnMixin(object):
    """类级 mixin：`class MyT2D(FlashAttnMixin, Transformer2DF32): _flash_tile = 64`。"""

    _flash_tile = 64

    def _flash_impl(self):
        fa = getattr(self, '_flash_fa', None)
        if fa is None:
            fa = FlashAttnF32(self.env, N=self.N, heads=self.heads, dh=self.dh,
                              tile=self._flash_tile)
            self._flash_fa = fa
        return fa

    def _attn(self, q, k_, v, Tk, rows_q, rows_k):
        return self._flash_impl().attn(q, k_, v, Tk, rows_q, rows_k)

    def _attn_bwd(self, dO):
        return self._flash_impl().bwd(dO)

    def flash_reset(self):
        self._flash_impl().reset()
