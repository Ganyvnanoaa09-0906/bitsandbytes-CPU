# -*- coding: utf-8 -*-
"""attn_flash.py — 因果注意力的分块（flash 式）实现，为 gfx90c（Vega 6 核显）而写。

为什么这么写（每一条都是实测出来的，不是照抄论文）：

1. **片上预算只有 32 KB**（`local_mem_size`），work-group 上限 256 线程。
   所以块只能做到 64 行 × 64 键：Q 块 8 KB + K/V 块 8 KB + P 块 8 KB = 24 KB。
   64×128 的 S 块（16 KB）加上另外两块就是 40 KB，内核直接编译失败——不要试。

2. **local 必须是"转置布局"**（`X[k*ROWS + row]`，k 是归约轴）。
   `gt1030/flash_attn.py` 里那版前向用 `Qt[row*64+kk]` 的行主序布局，内层循环按列取
   → 同一 wave 内 16 个 ly 命中同一个 bank（16 路冲突），实测 22.4 ms，
   比现有三个 kernel 的 13.25 ms 还慢 1.7×。本文件全部改成转置布局 +
   `vload4`（`ds_read_b64`），和 `sgemm_nt64` 的做法一致。

3. **线程块 8×8 而不是 8×4**。每线程每次归约步的指令数：
   8×4 → 32 FMA + 12 转换 + 3 次 local 读；8×8 → 64 FMA + 16 转换 + 4 次 local 读。
   FMA 占比从 68% 提到 76%，每 FMA 的 local 字节数从 0.75 降到 0.5。
   `sgemm_nt64` 用 8×4 拿到 221 GFLOPS，而 CLBlast 在大形状上能到 608 GFLOPS，
   差距主要就在这里。配置通过 -D 宏可换（CFGS 表），用 `--sweep` 扫。

4. **P 不归一化存储**。flash 前向拿不到整行的和（lrow 要等所有键块跑完），
   所以写出的 P̃ = exp(s − m) 是未归一化的，同时写出 rinv = 1/lrow。
   反向用恒等式 Σ_j p_j·dP_j = dO·O（p = P̃·rinv）把它变成一次 T×HD 的预计算
   （`attn_delta`），于是 dS 可以一遍算出，不需要整行归约，也就不用存 dP。

内存布局（每个 head 连续）：
    Q/K/V/dO/dQ/dK/dV : (BH, T, 64)   P̃/dS : (BH, T, T) 因果下三角
    rinv/delta        : (BH, T) float32

用法：
    python gt1030/attn_flash.py --check            # 对拍 torch SDPA
    python gt1030/attn_flash.py --bench            # 与现有 8 个子步骤计时对比
    python gt1030/attn_flash.py --sweep            # 扫线程块配置
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
import numpy as np  # noqa: E402

ROWS = 64          # 行块（query）
KEYS = 64          # 键块（key）
HD = 64            # head_dim

SRC = r"""
// dS 在 fp16 里会掉进次正规区（实测 50% 的元素 |dS| < 6.1e-5 = fp16 最小正规数），
// 直接存 half 会让 dQ 的 rel 误差到 5.9e-2。存之前统一乘 DSC，用的时候再除回来
// （dQ/dK 的输出各乘一次 1/DSC，零额外开销）。这与引擎里 CE_SCALE 的做法同理。
#define DSC 1024.0f

// ---------------------------------------------------------------------------
// 通用取数宏：把 local 里连续的 N 个 half 取成 float（N ∈ {4,8,16}）
// 用 vload4 是因为它对应 ds_read_b64，比逐元素 ds_read_u16 快得多
// ---------------------------------------------------------------------------
#define LOADV(dst, ptr, N) do {                                   \
    _Pragma("unroll")                                             \
    for (int _i = 0; _i < (N); _i += 4) {                         \
        half4 _v = vload4(0, (__local half*)(ptr) + _i);           \
        (dst)[_i + 0] = (float)_v.x; (dst)[_i + 1] = (float)_v.y;  \
        (dst)[_i + 2] = (float)_v.z; (dst)[_i + 3] = (float)_v.w;  \
    } } while (0)

// ---------------------------------------------------------------------------
// 前向：O = (1/Z)·Σ_j exp(S_ij − m_i)·V_j，一次算完 S/softmax/O，不落 S。
//
// ⚠️ 关键细节（第一版就在这里算错了）：在线 max 是单调上升的，而别的键块写出去的
// P̃ 不会被回改，所以「写出的 P̃」其实是 exp(s − m_kb)，每个键块用的是各自当时的
// max，不是最终 max。反向必须知道这件事，否则 p = P̃·rinv 是错的（实测 dV 9e-3、
// dQ 5.9e-2）。这里把每块用的 max 记进 mk[row][kb]，反向用
//     corr(row,kb) = exp(mk[row][kb] − mk[row][row/64])
// 还原成 exp(s − m_final)，数学上精确且几乎不花时间（每键块 RT 次 exp）。
// ---------------------------------------------------------------------------
__kernel void flash_fwd(__global const half* Q, __global const half* K,
                        __global const half* V, __global half* O,
                        __global half* Pout, __global float* rinv,
                        __global float* mk, int T, int NB, float scale, int write_p) {
    __local half QT[64 * ROWS];     // QT[k][row]  转置
    __local half KT[64 * KEYS];     // KT[k][key]  转置；算完 S 后复用为 V[key][hd]
    __local half ST[KEYS * ROWS];   // ST[key][row] = P̃ 转置，供 O=P·V 用
    __local float part[ROWS * LX];
    __local float mrow[ROWS];
    __local float lrow[ROWS];
    __local float rsc[ROWS];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * LX + lx;
    const int NT = LX * LY;
    const int rb = get_group_id(0);
    const int bh = get_group_id(2);
    const int r0 = rb * ROWS;
    const int row_l = ly * RT;
    const int col_l = lx * CT;
    __global const half* Qp = Q + (long)bh * T * 64;
    __global const half* Kp = K + (long)bh * T * 64;
    __global const half* Vp = V + (long)bh * T * 64;
    __global half* Op = O + (long)bh * T * 64;
    __global half* Pp = Pout + (long)bh * T * T;

    // ---- Q 块（转置）
    for (int t = tid; t < ROWS * 16; t += NT) {
        int r = t >> 4, c4 = (t & 15) << 2;
        half4 v = vload4(0, Qp + (long)(r0 + r) * 64 + c4);
        QT[(c4 + 0) * ROWS + r] = v.x;
        QT[(c4 + 1) * ROWS + r] = v.y;
        QT[(c4 + 2) * ROWS + r] = v.z;
        QT[(c4 + 3) * ROWS + r] = v.w;
    }
    if (tid < ROWS) { mrow[tid] = -1e30f; lrow[tid] = 0.f; }
    barrier(CLK_LOCAL_MEM_FENCE);

    float oa[RT][CT];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < CT; ++j) oa[i][j] = 0.f;

    for (int kb = 0; kb <= rb; ++kb) {
        const int c0 = kb * KEYS;
        // ---- K 块（转置）
        for (int t = tid; t < KEYS * 16; t += NT) {
            int r = t >> 4, c4 = (t & 15) << 2;
            half4 v = vload4(0, Kp + (long)(c0 + r) * 64 + c4);
            KT[(c4 + 0) * KEYS + r] = v.x;
            KT[(c4 + 1) * KEYS + r] = v.y;
            KT[(c4 + 2) * KEYS + r] = v.z;
            KT[(c4 + 3) * KEYS + r] = v.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- S = Q·Kᵀ（k = HD = 64）
        float sa[RT][CT];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < CT; ++j) sa[i][j] = 0.f;
        for (int kk = 0; kk < 64; ++kk) {
            float av[RT], bv[CT];
            LOADV(av, QT + kk * ROWS + row_l, RT);
            LOADV(bv, KT + kk * KEYS + col_l, CT);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < CT; ++j) sa[i][j] += av[i] * bv[j];
        }
        // ---- 行 max（本线程负责 RT 行、CT 列的部分 max）
        float pm[RT];
#pragma unroll
        for (int i = 0; i < RT; ++i) pm[i] = -1e30f;
        for (int i = 0; i < RT; ++i) {
            int row = r0 + row_l + i;
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                int col = c0 + col_l + j;
                if (row >= col) pm[i] = fmax(pm[i], sa[i][j] * scale);
            }
        }
        for (int i = 0; i < RT; ++i) part[(row_l + i) * LX + lx] = pm[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lx == 0) {
            for (int i = 0; i < RT; ++i) {
                int r = row_l + i;
                float mx = -1e30f;
                for (int q = 0; q < LX; ++q) mx = fmax(mx, part[r * LX + q]);
                float mn = fmax(mrow[r], mx);
                rsc[r] = exp(mrow[r] - mn);
                mrow[r] = mn;
                lrow[r] *= rsc[r];
                mk[(long)(bh * T + r0 + r) * NB + kb] = mn;   // 本块用的 max，反向要用
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- P̃ = exp(s − m)：写 local（转置）+ 写 global（行主序）+ 行和
        float ps[RT];
        for (int i = 0; i < RT; ++i) {
            int r = row_l + i;
            float m = mrow[r], rs = rsc[r];
            float sum = 0.f;
            int row = r0 + r;
            __global half* pr = Pp + (long)row * T + c0 + col_l;
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                int col = c0 + col_l + j;
                float e = (row >= col) ? exp(sa[i][j] * scale - m) : 0.f;
                ST[(col_l + j) * ROWS + r] = (half)e;
                sa[i][j] = e;
                sum += e;
            }
            if (write_p) {
#if CT == 4
                half4 h;
                h.x = (half)sa[i][0]; h.y = (half)sa[i][1];
                h.z = (half)sa[i][2]; h.w = (half)sa[i][3];
                vstore4(h, 0, pr);
#else
                half4 h0, h1;
                h0.x = (half)sa[i][0]; h0.y = (half)sa[i][1];
                h0.z = (half)sa[i][2]; h0.w = (half)sa[i][3];
                h1.x = (half)sa[i][4]; h1.y = (half)sa[i][5];
                h1.z = (half)sa[i][6]; h1.w = (half)sa[i][7];
                vstore4(h0, 0, pr); vstore4(h1, 0, pr + 4);
#endif
            }
            ps[i] = sum;
#pragma unroll
            for (int j = 0; j < CT; ++j) oa[i][j] *= rs;   // 换 max 后重缩放 O
        }
        for (int i = 0; i < RT; ++i) part[(row_l + i) * LX + lx] = ps[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lx == 0) {
            for (int i = 0; i < RT; ++i) {
                int r = row_l + i;
                float s = 0.f;
                for (int q = 0; q < LX; ++q) s += part[r * LX + q];
                lrow[r] += s;
            }
        }
        // ---- V 块（行主序直拷，O=P·V 需要 [key][hd]）
        for (int t = tid; t < KEYS * 8; t += NT) {
            int r = t >> 3, c8 = (t & 7) << 3;
            vstore8(vload8(0, Vp + (long)(c0 + r) * 64 + c8), 0,
                    (__local half*)KT + r * 64 + c8);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- O += P̃·V（k = KEYS）
        for (int kk = 0; kk < KEYS; ++kk) {
            float av[RT], bv[CT];
            LOADV(av, ST + kk * ROWS + row_l, RT);
            LOADV(bv, KT + kk * 64 + col_l, CT);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < CT; ++j) oa[i][j] += av[i] * bv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // ---- 输出 O 与 rinv
    for (int i = 0; i < RT; ++i) {
        int r = row_l + i;
        int row = r0 + r;
        float inv = 1.f / lrow[r];
        if (lx == 0) rinv[(long)bh * T + row] = inv;
        __global half* orow = Op + (long)row * 64 + col_l;
#if CT == 4
        half4 h;
        h.x = (half)(oa[i][0] * inv); h.y = (half)(oa[i][1] * inv);
        h.z = (half)(oa[i][2] * inv); h.w = (half)(oa[i][3] * inv);
        vstore4(h, 0, orow);
#else
        half4 h0, h1;
        h0.x = (half)(oa[i][0] * inv); h0.y = (half)(oa[i][1] * inv);
        h0.z = (half)(oa[i][2] * inv); h0.w = (half)(oa[i][3] * inv);
        h1.x = (half)(oa[i][4] * inv); h1.y = (half)(oa[i][5] * inv);
        h1.z = (half)(oa[i][6] * inv); h1.w = (half)(oa[i][7] * inv);
        vstore4(h0, 0, orow); vstore4(h1, 0, orow + 4);
#endif
    }
}

// ---------------------------------------------------------------------------
// 反向主 kernel：一个工作组 = 一个行块 × 一个 head
//   ⓪ delta_i = Σ_hd dO∘O（就地算掉，省一个 kernel 和 4 MB 往返流量）
//   ① dP_ij = dO_i·V_jᵀ                （k = HD）
//   ② p_ij  = P̃_ij·rinv_i·corr(i,j)     （corr 把各键块不同的 max 归一）
//      dS_ij = p∘(dP_ij − delta_i)·scale
//   ③ 写 dS·DSC（行主序，供 dK 用）
//   ④ dQ_i += dS_ij·K_j                （k = KEYS，因果累积成 k = T 的长归约）
// ---------------------------------------------------------------------------
__kernel void attn_dpds_dq(__global const half* dO, __global const half* V,
                           __global const half* K, __global const half* P,
                           __global const half* O,
                           __global const float* rinv, __global const float* mk,
                           __global half* dSout, __global half* dQ,
                           int T, int NB, float scale, int write_ds) {
    __local half dOT[64 * ROWS];    // dOT[hd][row] 转置
    __local half BUF[64 * KEYS];    // 先放 V[hd][key]（转置），后放 K[key][hd]（行主序）
    __local half ST[KEYS * ROWS];   // ST[key][row] = dS·DSC 转置
    __local float linv[ROWS];
    __local float ldel[ROWS];
    __local float part[ROWS * LX];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * LX + lx;
    const int NT = LX * LY;
    const int rb = get_group_id(0);
    const int bh = get_group_id(2);
    const int r0 = rb * ROWS;
    const int row_l = ly * RT;
    const int col_l = lx * CT;
    __global const half* dOp = dO + (long)bh * T * 64;
    __global const half* Vp = V + (long)bh * T * 64;
    __global const half* Kp = K + (long)bh * T * 64;
    __global const half* Op = O + (long)bh * T * 64;
    __global const half* Pp = P + (long)bh * T * T;
    __global half* dSp = dSout + (long)bh * T * T;
    __global half* dQp = dQ + (long)bh * T * 64;
    __global const float* mkp = mk + (long)bh * T * NB;

    // ---- delta = rowsum(dO∘O)
    {
        float dacc[RT];
        for (int i = 0; i < RT; ++i) {
            long row = r0 + row_l + i;
            float s = 0.f;
            for (int j = 0; j < CT; ++j) {
                int c = col_l + j;
                s += (float)dOp[row * 64 + c] * (float)Op[row * 64 + c];
            }
            dacc[i] = s;
        }
        for (int i = 0; i < RT; ++i) part[(row_l + i) * LX + lx] = dacc[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lx == 0) {
            for (int i = 0; i < RT; ++i) {
                int r = row_l + i;
                float s = 0.f;
                for (int q = 0; q < LX; ++q) s += part[r * LX + q];
                ldel[r] = s;
            }
        }
    }
    // 本行块的最终 max（各行的「最后一个键块」= 本行块），用于 corr 的分母
    float mfin[RT];
    for (int i = 0; i < RT; ++i)
        mfin[i] = mkp[(long)(r0 + row_l + i) * NB + rb];
    for (int t = tid; t < ROWS * 16; t += NT) {
        int r = t >> 4, c4 = (t & 15) << 2;
        half4 v = vload4(0, dOp + (long)(r0 + r) * 64 + c4);
        dOT[(c4 + 0) * ROWS + r] = v.x;
        dOT[(c4 + 1) * ROWS + r] = v.y;
        dOT[(c4 + 2) * ROWS + r] = v.z;
        dOT[(c4 + 3) * ROWS + r] = v.w;
    }
    if (tid < ROWS) {
        linv[tid] = rinv[(long)bh * T + r0 + tid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float oa[RT][CT];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < CT; ++j) oa[i][j] = 0.f;

    for (int kb = 0; kb <= rb; ++kb) {
        const int c0 = kb * KEYS;
        // ---- V 块（转置到 [hd][key]）
        for (int t = tid; t < KEYS * 16; t += NT) {
            int r = t >> 4, c4 = (t & 15) << 2;
            half4 v = vload4(0, Vp + (long)(c0 + r) * 64 + c4);
            BUF[(c4 + 0) * KEYS + r] = v.x;
            BUF[(c4 + 1) * KEYS + r] = v.y;
            BUF[(c4 + 2) * KEYS + r] = v.z;
            BUF[(c4 + 3) * KEYS + r] = v.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- dP = dO·Vᵀ
        float da[RT][CT];
#pragma unroll
        for (int i = 0; i < RT; ++i)
#pragma unroll
            for (int j = 0; j < CT; ++j) da[i][j] = 0.f;
        for (int kk = 0; kk < 64; ++kk) {
            float av[RT], bv[CT];
            LOADV(av, dOT + kk * ROWS + row_l, RT);
            LOADV(bv, BUF + kk * KEYS + col_l, CT);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < CT; ++j) da[i][j] += av[i] * bv[j];
        }
        // ---- dS = p∘(dP − delta)·scale，写 local（转置）+ global（行主序）
        for (int i = 0; i < RT; ++i) {
            int r = row_l + i;
            int row = r0 + r;
            float iv = linv[r], dl = ldel[r];
            float cf = iv * exp(mkp[(long)row * NB + kb] - mfin[i]);   // rinv·corr
            __global const half* prow = Pp + (long)row * T + c0 + col_l;
            __global half* drow = dSp + (long)row * T + c0 + col_l;
            float pv[CT];
#if CT == 4
            half4 hp = vload4(0, prow);
            pv[0] = (float)hp.x; pv[1] = (float)hp.y;
            pv[2] = (float)hp.z; pv[3] = (float)hp.w;
#else
            half4 hp0 = vload4(0, prow), hp1 = vload4(0, prow + 4);
            pv[0] = (float)hp0.x; pv[1] = (float)hp0.y;
            pv[2] = (float)hp0.z; pv[3] = (float)hp0.w;
            pv[4] = (float)hp1.x; pv[5] = (float)hp1.y;
            pv[6] = (float)hp1.z; pv[7] = (float)hp1.w;
#endif
#pragma unroll
            for (int j = 0; j < CT; ++j) {
                float d = pv[j] * cf * (da[i][j] - dl) * scale * DSC;
                da[i][j] = d;
                ST[(col_l + j) * ROWS + r] = (half)d;
            }
            if (write_ds) {
#if CT == 4
                half4 h;
                h.x = (half)da[i][0]; h.y = (half)da[i][1];
                h.z = (half)da[i][2]; h.w = (half)da[i][3];
                vstore4(h, 0, drow);
#else
                half4 h0, h1;
                h0.x = (half)da[i][0]; h0.y = (half)da[i][1];
                h0.z = (half)da[i][2]; h0.w = (half)da[i][3];
                h1.x = (half)da[i][4]; h1.y = (half)da[i][5];
                h1.z = (half)da[i][6]; h1.w = (half)da[i][7];
                vstore4(h0, 0, drow); vstore4(h1, 0, drow + 4);
#endif
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- K 块（行主序直拷，dQ = dS·K 需要 [key][hd]）
        for (int t = tid; t < KEYS * 8; t += NT) {
            int r = t >> 3, c8 = (t & 7) << 3;
            vstore8(vload8(0, Kp + (long)(c0 + r) * 64 + c8), 0,
                    (__local half*)BUF + r * 64 + c8);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- dQ += dS·K
        for (int kk = 0; kk < KEYS; ++kk) {
            float av[RT], bv[CT];
            LOADV(av, ST + kk * ROWS + row_l, RT);
            LOADV(bv, BUF + kk * 64 + col_l, CT);
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < CT; ++j) oa[i][j] += av[i] * bv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < RT; ++i) {
        int row = r0 + row_l + i;
        __global half* orow = dQp + (long)row * 64 + col_l;
        const float osc = 1.0f / DSC;       // dS 存的时候乘了 DSC
#if CT == 4
        half4 h;
        h.x = (half)(oa[i][0] * osc); h.y = (half)(oa[i][1] * osc);
        h.z = (half)(oa[i][2] * osc); h.w = (half)(oa[i][3] * osc);
        vstore4(h, 0, orow);
#else
        half4 h0, h1;
        h0.x = (half)(oa[i][0] * osc); h0.y = (half)(oa[i][1] * osc);
        h0.z = (half)(oa[i][2] * osc); h0.w = (half)(oa[i][3] * osc);
        h1.x = (half)(oa[i][4] * osc); h1.y = (half)(oa[i][5] * osc);
        h1.z = (half)(oa[i][6] * osc); h1.w = (half)(oa[i][7] * osc);
        vstore4(h0, 0, orow); vstore4(h1, 0, orow + 4);
#endif
    }
}

// ---------------------------------------------------------------------------
// dV / dK：都是「AᵀB、输出 64×64、归约轴 k = T」的形状。
// 一个工作组 = 一个键块 × 一个 head，只累加 row ≥ key 的部分（因果省一半）。
// dV[key][hd] = Σ_row p[row][key]·dO[row][hd]   p = P̃·rinv·corr
// dK[key][hd] = Σ_row dS[row][key]·Q[row][hd]   dS 已含 DSC，输出乘 osc 除回来
// USE_SCALE=1 时 A 侧再乘 rinv[row]·corr(row,keyblk)（把 P̃ 变成 p）。
// ---------------------------------------------------------------------------
__kernel void attn_dkdv(__global const half* A, __global const half* B,
                        __global const float* rinv, __global const float* mk,
                        __global half* C, int T, int NB, int use_scale, float osc) {
    __local half AT[64 * KEYS];     // AT[row][key] 行主序（A 的分块直拷）
    __local half BT[64 * 64];       // BT[row][hd]  行主序
    __local float linv[64];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * LX + lx;
    const int NT = LX * LY;
    const int kb = get_group_id(0);
    const int bh = get_group_id(2);
    const int k0 = kb * KEYS;
    const int row_l = ly * RT;
    const int col_l = lx * CT;
    __global const half* Ap = A + (long)bh * T * T + k0;
    __global const half* Bp = B + (long)bh * T * 64;
    __global half* Cp = C + (long)bh * 64 * 64;
    __global const float* mkp = mk + (long)bh * T * NB;

    float oa[RT][CT];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < CT; ++j) oa[i][j] = 0.f;

    const int nrb = T / 64;
    for (int rb = kb; rb < nrb; ++rb) {
        // A[row][key] 分块：64 行 × KEYS 列（全局行跨 T）
        for (int t = tid; t < 64 * 8; t += NT) {
            int r = t >> 3, c8 = (t & 7) << 3;
            vstore8(vload8(0, Ap + (long)(rb * 64 + r) * T + c8), 0,
                    (__local half*)AT + r * KEYS + c8);
        }
        for (int t = tid; t < 64 * 8; t += NT) {
            int r = t >> 3, c8 = (t & 7) << 3;
            vstore8(vload8(0, Bp + (long)(rb * 64 + r) * 64 + c8), 0,
                    (__local half*)BT + r * 64 + c8);
        }
        if (use_scale && tid < 64) {
            // rinv[row]·exp(mk[row][kb] − mk[row][rb])：把 P̃·rinv 变回 exp(s−m_final)
            long row = (long)(rb * 64 + tid);
            linv[tid] = rinv[(long)bh * T + row]
                        * exp(mkp[row * NB + kb] - mkp[row * NB + rb]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int rr = 0; rr < 64; ++rr) {
            float av[RT], bv[CT];
            LOADV(av, AT + rr * KEYS + row_l, RT);   // A 的 row 轴是归约轴
            LOADV(bv, BT + rr * 64 + col_l, CT);
            if (use_scale) {
                float iv = linv[rr];
#pragma unroll
                for (int i = 0; i < RT; ++i) av[i] *= iv;
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < CT; ++j) oa[i][j] += av[i] * bv[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < RT; ++i) {
        __global half* crow = Cp + (long)(k0 + row_l + i) * 64 + col_l;
#if CT == 4
        half4 h;
        h.x = (half)(oa[i][0] * osc); h.y = (half)(oa[i][1] * osc);
        h.z = (half)(oa[i][2] * osc); h.w = (half)(oa[i][3] * osc);
        vstore4(h, 0, crow);
#else
        half4 h0, h1;
        h0.x = (half)(oa[i][0] * osc); h0.y = (half)(oa[i][1] * osc);
        h0.z = (half)(oa[i][2] * osc); h0.w = (half)(oa[i][3] * osc);
        h1.x = (half)(oa[i][4] * osc); h1.y = (half)(oa[i][5] * osc);
        h1.z = (half)(oa[i][6] * osc); h1.w = (half)(oa[i][7] * osc);
        vstore4(h0, 0, crow); vstore4(h1, 0, crow + 4);
#endif
    }
}
"""

# 候选线程块配置：LY×LX 线程，每线程 RT×CT 输出
# 实测（B=2,T=1024,HD=64,BH=16）：线程数比每线程 tile 大小重要得多 ——
# 64 线程的两组（8x8/16x4）反而比 128 线程慢 40%，占用率/延迟隐藏压倒一切。
CFGS = {
    "4x8": dict(LY=16, LX=8, RT=4, CT=8),    # 128 线程，实测最快
    "8x4": dict(LY=8, LX=16, RT=8, CT=4),    # 128 线程（sgemm_nt64 的形态）
    "8x8": dict(LY=8, LX=8, RT=8, CT=8),     # 64 线程，慢
    "16x4": dict(LY=4, LX=16, RT=16, CT=4),  # 64 线程，更慢
    "4x4": dict(LY=16, LX=16, RT=4, CT=4),   # 256 线程（设备上限）
    "2x8": dict(LY=32, LX=8, RT=2, CT=8),    # 256 线程
}
DEFAULT_CFG = os.environ.get("AR_FLASH_CFG", "4x8")


def _local_bytes(cfg):
    """每个 kernel 的 local 用量（字节），用于确保不超过设备上限。"""
    return {
        "flash_fwd": (64 * ROWS + 64 * KEYS + KEYS * ROWS) * 2
                     + (ROWS * cfg["LX"] + 3 * ROWS) * 4,
        "attn_dpds_dq": (64 * ROWS + 64 * KEYS + KEYS * ROWS) * 2
                        + (ROWS * cfg["LX"] + 2 * ROWS) * 4,
        "attn_dkdv": (64 * KEYS + 64 * 64) * 2 + 64 * 4,
    }


class FlashAttn(object):
    """编译 + 保存 4 个 kernel，并做 local 预算 / local size 的合法性检查。"""

    def __init__(self, dev, cfg=None, opts=None, verify_budget=True):
        import pyopencl as cl
        name = cfg or DEFAULT_CFG
        if isinstance(name, str):
            self.cfg_name = name
            self.cfg = CFGS[name]
        else:
            self.cfg_name = "custom"
            self.cfg = dict(name)
        c = self.cfg
        assert c["RT"] * c["LY"] == ROWS and c["CT"] * c["LX"] == KEYS, \
            "线程块必须正好铺满 %dx%d 的 S 块：LY*RT=%d LX*CT=%d" % (
                ROWS, KEYS, c["RT"] * c["LY"], c["CT"] * c["LX"])
        nthreads = c["LY"] * c["LX"]
        dev_max = int(dev.ctx.devices[0].max_work_group_size)
        assert nthreads <= dev_max, "local size %d > device max %d" % (nthreads, dev_max)
        lb = _local_bytes(c)
        if verify_budget:
            lim = int(dev.ctx.devices[0].local_mem_size)
            for k, v in lb.items():
                assert v <= lim, "%s 需要 %d B local > 设备上限 %d B" % (k, v, lim)
        self.nthreads = nthreads
        self.local_bytes = lb
        o = ["-cl-mad-enable"] + ["-D%s=%d" % (k, v) for k, v in c.items()]
        o += ["-DROWS=%d" % ROWS, "-DKEYS=%d" % KEYS]
        if opts:
            o += list(opts)
        self.opts = o
        self.args = (dev.ctx, SRC)
        prog = cl.Program(dev.ctx, SRC).build(options=o)
        self.k = {n: cl.Kernel(prog, n) for n in
                  ("flash_fwd", "attn_dpds_dq", "attn_dkdv")}

    def cfgdesc(self):
        c = self.cfg
        return "%s(LY=%d,LX=%d,RT=%d,CT=%d, %d线程)" % (
            self.cfg_name, c["LY"], c["LX"], c["RT"], c["CT"], self.nthreads)

    # ---- 前向（因果；O、P̃、rinv、mk）----
    def fwd(self, q, Q, K, V, O, P, rinv, mk, T, BH, scale, write_p=True):
        c = self.cfg
        self.k["flash_fwd"](
            q, (T // ROWS * c["LX"], c["LY"], BH), (c["LX"], c["LY"], 1),
            Q, K, V, O, P, rinv, mk, np.int32(T), np.int32(T // ROWS),
            np.float32(scale), np.int32(1 if write_p else 0))

    # ---- 反向主体（delta、dP→dS→dQ，可选写 dS）----
    def dpds_dq(self, q, dO, V, K, P, O, rinv, mk, dS, dQ, T, BH, scale,
                write_ds=True):
        c = self.cfg
        self.k["attn_dpds_dq"](
            q, (T // ROWS * c["LX"], c["LY"], BH), (c["LX"], c["LY"], 1),
            dO, V, K, P, O, rinv, mk, dS, dQ, np.int32(T), np.int32(T // ROWS),
            np.float32(scale), np.int32(1 if write_ds else 0))

    # ---- dV / dK ----
    def dkdv(self, q, A, B, rinv, mk, C, T, BH, use_scale, out_scale=1.0):
        c = self.cfg
        self.k["attn_dkdv"](
            q, (T // KEYS * c["LX"], c["LY"], BH), (c["LX"], c["LY"], 1),
            A, B, rinv if use_scale else A, mk if use_scale else A, C,
            np.int32(T), np.int32(T // KEYS), np.int32(1 if use_scale else 0),
            np.float32(out_scale))


# dS 在 kernel 里被乘了 DSC，dK 输出要除回来
DSC = 1024.0


# ---------------------------------------------------------------------------
#                            对拍 / 计时
# ---------------------------------------------------------------------------
def _mk(dev, bh, t, hd=HD, seed=0, scale=0.5):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(6):
        a = (rng.standard_normal((bh, t, hd)).astype(np.float32) * scale).astype(np.float16)
        out.append(a)
    return out


def _sdpa(q, k, v):
    import torch
    import torch.nn.functional as F
    tq = torch.from_numpy(q.astype(np.float32))
    tk = torch.from_numpy(k.astype(np.float32))
    tv = torch.from_numpy(v.astype(np.float32))
    return F.scaled_dot_product_attention(tq, tk, tv, is_causal=True).numpy()


def check(dev, cfgs=None, Ts=(128, 1024), seed=0, verbose=True):
    """与 torch SDPA 对拍（前向 + 反向梯度）。返回 [(cfg, T, fwd_rel, dq, dk, dv)]"""
    import pyopencl as cl
    import torch
    import torch.nn.functional as F
    scale = 1.0 / np.sqrt(HD)
    rows = []
    for cname in (cfgs or [DEFAULT_CFG]):
        fa = FlashAttn(dev, cname)
        for T in Ts:
            BH = 1
            Q, K, V, dO, _, _ = _mk(dev, BH, T, seed=seed)
            Q, K, V, dO = [np.ascontiguousarray(a) for a in (Q, K, V, dO)]
            nb = BH * T * HD * 2
            nblk = T // ROWS
            bq, bk, bv = dev.buf(nb), dev.buf(nb), dev.buf(nb)
            bo, bdo, bdq, bdk, bdv = dev.buf(nb), dev.buf(nb), dev.buf(nb), dev.buf(nb), dev.buf(nb)
            bp = dev.buf(BH * T * T * 2)
            bds = dev.buf(BH * T * T * 2)
            br = dev.buf(BH * T * 4)
            bm = dev.buf(BH * T * nblk * 4)
            for buf, a in ((bq, Q), (bk, K), (bv, V), (bdo, dO)):
                cl.enqueue_copy(dev.q, buf, a)
            dev.q.finish()      # 明确同步：跨后端/拷贝与 kernel 之间不靠队列顺序保证
            fa.fwd(dev.q, bq, bk, bv, bo, bp, br, bm, T, BH, scale)
            fa.dpds_dq(dev.q, bdo, bv, bk, bp, bo, br, bm, bds, bdq, T, BH, scale)
            fa.dkdv(dev.q, bp, bdo, br, bm, bdv, T, BH, 1, 1.0)
            fa.dkdv(dev.q, bds, bq, None, None, bdk, T, BH, 0, 1.0 / DSC)
            dev.q.finish()
            O = np.empty((BH, T, HD), np.float16)
            cl.enqueue_copy(dev.q, O, bo)
            dQ = np.empty((BH, T, HD), np.float16); cl.enqueue_copy(dev.q, dQ, bdq)
            dK = np.empty((BH, T, HD), np.float16); cl.enqueue_copy(dev.q, dK, bdk)
            dV = np.empty((BH, T, HD), np.float16); cl.enqueue_copy(dev.q, dV, bdv)
            dev.q.finish()

            def rel(a, b):
                a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
                return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))

            ref_o = _sdpa(Q, K, V)
            r_o = rel(O, ref_o)
            # 反向：用 fp32 autograd 作为参照
            tq = torch.from_numpy(Q.astype(np.float32)).requires_grad_(True)
            tk = torch.from_numpy(K.astype(np.float32)).requires_grad_(True)
            tv = torch.from_numpy(V.astype(np.float32)).requires_grad_(True)
            o = F.scaled_dot_product_attention(tq, tk, tv, is_causal=True)
            o.backward(torch.from_numpy(dO.astype(np.float32)))
            r_dq = rel(dQ, tq.grad.numpy())
            r_dk = rel(dK, tk.grad.numpy())
            r_dv = rel(dV, tv.grad.numpy())
            rows.append((cname, T, r_o, r_dq, r_dk, r_dv))
            if verbose:
                print("  %-6s BH=%d T=%-5d O rel=%.2e | dQ %.2e dK %.2e dV %.2e %s"
                      % (cname, BH, T, r_o, r_dq, r_dk, r_dv,
                         "OK" if max(r_o, r_dq, r_dk, r_dv) < 3e-2 else "FAIL"))
            # 缓冲是 arena 子区域，没有显式释放接口；先同步再让引用失效
            dev.q.finish()
            del bq, bk, bv, bo, bdo, bdq, bdk, bdv, bp, bds, br, bm
    return rows


def bench(dev, cfgs=None):
    """与现有 8 个子步骤同口径对比（B=2,T=1024,HD=64,BH=16）。"""
    import pyopencl as cl
    import gt1030.attention_gpu as A
    from statistics import median
    B, T, NH = 2, 1024, 8
    BH = B * NH
    scale = 1.0 / np.sqrt(HD)
    nb = BH * T * HD * 2
    nt = BH * T * T * 2
    Q, K, V, dO, _, _ = _mk(dev, BH, T, seed=1)
    mf = cl.mem_flags
    bq, bk, bv, bdo = [cl.Buffer(dev.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
                       for a in (Q, K, V, dO)]
    bo, bdq, bdk, bdv = [cl.Buffer(dev.ctx, mf.READ_WRITE, nb) for _ in range(4)]
    bp, bds = [cl.Buffer(dev.ctx, mf.READ_WRITE, nt) for _ in range(2)]
    br, bd = [cl.Buffer(dev.ctx, mf.READ_WRITE, BH * T * 4) for _ in range(2)]
    bm = cl.Buffer(dev.ctx, mf.READ_WRITE, BH * T * (T // ROWS) * 4)
    dev.q.finish()
    causal = 0.5
    f_mm = 2 * BH * T * T * HD * causal
    Kold = dev.K
    res = {}

    def t(name, fn, flops=0.0, traffic=0.0, reps=3):
        fn(); dev.q.finish()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); dev.q.finish()
            ts.append(time.perf_counter() - t0)
        v = median(ts)
        res[name] = v * 1e3
        ex = ""
        if flops: ex += "  %.0f GFLOPS" % (flops / v / 1e9)
        if traffic: ex += "  %.0f GB/s" % (traffic / v / 1e9)
        print("  %-26s %7.2f ms%s" % (name, v * 1e3, ex), flush=True)
        return v

    def old_fwd():
        Kold['sgemm_nt64'](dev.q, ((T + 127) // 128 * 16, (T + 63) // 64 * 16, BH), (16, 16, 1),
                           bq, bk, bp, np.int32(T), np.float32(1.0))
        Kold['softmax_causal_v'](dev.q, (T * 64, BH), (64, 1), bp, bp, np.int32(T),
                                 np.float32(scale))
        Kold['sgemm_nn_bt'](dev.q, ((T + 127) // 128 * 16, 16, BH), (16, 16, 1),
                            bp, bv, bo, np.int32(T), np.float32(1.0))

    print("  ---- 旧路径（当前引擎逐项）----", flush=True)
    t_old_f = t("旧: S+softmax+O (3 kernel)", old_fwd, f_mm)
    t("旧 S=sgemm_nt64", lambda: Kold['sgemm_nt64'](
        dev.q, ((T + 127) // 128 * 16, (T + 63) // 64 * 16, BH), (16, 16, 1),
        bq, bk, bp, np.int32(T), np.float32(1.0)), f_mm)
    t("旧 softmax_causal_v", lambda: Kold['softmax_causal_v'](
        dev.q, (T * 64, BH), (64, 1), bp, bp, np.int32(T), np.float32(scale)),
        traffic=nt * 2)
    t("旧 O=sgemm_nn_bt", lambda: Kold['sgemm_nn_bt'](
        dev.q, ((T + 127) // 128 * 16, 16, BH), (16, 16, 1),
        bp, bv, bo, np.int32(T), np.float32(1.0)), f_mm)
    t("旧 dP=sgemm_nt64", lambda: Kold['sgemm_nt64'](
        dev.q, ((T + 127) // 128 * 16, (T + 63) // 64 * 16, BH), (16, 16, 1),
        bdo, bv, bds, np.int32(T), np.float32(1.0)), f_mm)
    t("旧 softmax_bwd_causal_v", lambda: Kold['softmax_bwd_causal_v'](
        dev.q, (T * 128, BH), (128, 1), bp, bds, bds, np.int32(T), np.float32(scale)),
        traffic=nt * 3)
    t("旧 dV=CLBlast batched", lambda: A.hgemm_batched(
        bp, bdo, bdv, T, HD, T, A.YES, A.NO, T, HD, HD, T * T, T * HD, T * HD), f_mm)
    t("旧 dQ=sgemm_nn_bt", lambda: Kold['sgemm_nn_bt'](
        dev.q, ((T + 127) // 128 * 16, 16, BH), (16, 16, 1),
        bds, bk, bdq, np.int32(T), np.float32(1.0)), f_mm)
    t("旧 dK=CLBlast batched", lambda: A.hgemm_batched(
        bds, bq, bdk, T, HD, T, A.YES, A.NO, T, HD, HD, T * T, T * HD, T * HD), f_mm)
    old_bwd = (res["旧 dP=sgemm_nt64"] + res["旧 softmax_bwd_causal_v"]
               + res["旧 dV=CLBlast batched"] + res["旧 dQ=sgemm_nn_bt"]
               + res["旧 dK=CLBlast batched"])

    for cname in (cfgs or [DEFAULT_CFG]):
        fa = FlashAttn(dev, cname)
        print("  ---- flash %s · %s ----" % (cname, fa.cfgdesc()), flush=True)
        print("     local 预算: %s" % {k: "%d B" % v for k, v in fa.local_bytes.items()}, flush=True)
        t_new = t("新 flash_fwd (+P̃/rinv/mk)", lambda: fa.fwd(
            dev.q, bq, bk, bv, bo, bp, br, bm, T, BH, scale), f_mm)
        t_dp = t("新 dpds_dq (delta+dP+dS+dQ)", lambda: fa.dpds_dq(
            dev.q, bdo, bv, bk, bp, bo, br, bm, bds, bdq, T, BH, scale), 2 * f_mm)
        t_dv = t("新 dV (tiled)", lambda: fa.dkdv(dev.q, bp, bdo, br, bm, bdv, T, BH, 1, 1.0),
                 f_mm)
        t_dk = t("新 dK (tiled)", lambda: fa.dkdv(dev.q, bds, bq, None, None, bdk, T, BH, 0,
                                                  1.0 / DSC), f_mm)
        new_bwd = (t_dp + t_dv + t_dk) * 1e3
        print("  前向: 旧 %7.2f ms → 新 %7.2f ms  (%.2fx)" % (
            t_old_f * 1e3, t_new * 1e3, t_old_f / t_new))
        print("  反向: 旧 %7.2f ms → 新 %7.2f ms  (%.2fx)" % (
            old_bwd, new_bwd, old_bwd / new_bwd))
        print("  合计: 旧 %7.2f ms → 新 %7.2f ms  (%.2fx)" % (
            t_old_f * 1e3 + old_bwd, t_new * 1e3 + new_bwd,
            (t_old_f * 1e3 + old_bwd) / (t_new * 1e3 + new_bwd)))
    dev.q.finish()
    return res


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--cfg", default=None)
    a = ap.parse_args(argv)
    import gt1030.ar_v2_multi as MM
    dev = MM.Dev()
    dev.activate()
    if a.check or not (a.bench or a.sweep):
        print("== 对拍 torch SDPA（fp16 输入，rel < 3e-2 为通过）==")
        check(dev, cfgs=[a.cfg or DEFAULT_CFG], Ts=(128, 1024))
    if a.sweep:
        print("== 配置扫描（前向 + 反向主 kernel）==")
        for c in CFGS:
            try:
                bench(dev, cfgs=[c])
            except Exception as e:      # noqa: BLE001
                print("  %s 失败: %s" % (c, e))
    elif a.bench:
        bench(dev, cfgs=[a.cfg or DEFAULT_CFG])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
