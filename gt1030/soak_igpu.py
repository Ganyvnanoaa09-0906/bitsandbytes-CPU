# -*- coding: utf-8 -*-
"""soak_igpu.py — 核显稳定性浸泡测试（新驱动）。

混合真实负载（GEMM + conv + 注意力/softmax + 带宽）连续跑，按轮采样，
输出每轮的耗时趋势，用来判断：是否降频、是否退化、是否出现数值漂移。

用法：
  python -u gt1030/soak_igpu.py --minutes 10
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import pyopencl as cl

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import L as GEMM
from gt1030.igpu_attn_chunk import attn_chunked, _buf
from gt1030.igpu_conv import Conv2d, K as CVK


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--rounds", type=int, default=0, help="0 = 按分钟数自动")
    a = ap.parse_args()

    dev = C.DevCtx(arena_mb=3900, name="soak").activate()

    # GEMM 2048^3
    M = N = K = 2048
    gA, gB, gC = dev.buf(M * K * 2), dev.buf(N * K * 2), dev.buf(M * N * 2)
    # conv 320->320 @32x32
    Nc, Cc, Hc, Wc, Oc = 1, 320, 32, 32, 320
    cv = Conv2d(dev, Nc, Cc, Hc, Wc, Oc, 3, 3, 1, 1, 1, 1, bias=True)
    xc = dev.buf(Nc * Cc * Hc * Wc * 2)
    wc_ = dev.buf(Oc * Cc * 9 * 2)
    bc_ = dev.buf(Oc * 2)
    cv_out = dev.buf(Nc * Oc * Hc * Wc * 2)
    # 注意力 T=1024 C=320
    Tq, Cd = 1024, 320
    qb, kb, vb = dev.buf(Tq * Cd * 2), dev.buf(Tq * Cd * 2), dev.buf(Tq * Cd * 2)
    ob = _buf(dev, Tq * Cd)
    # 带宽
    bw_n = 64 * 2 ** 20
    bw_a, bw_b = dev.buf(bw_n), dev.buf(bw_n)

    # 用非零数据，便于检查数值漂移
    rng = np.random.default_rng(0)
    for buf, shape in ((gA, (M, K)), (gB, (N, K)), (xc, (Nc, Cc, Hc, Wc)),
                       (wc_, (Oc, Cc * 9)), (bc_, (Oc,)), (qb, (Tq, Cd)),
                       (kb, (Tq, Cd)), (vb, (Tq, Cd))):
        cl.enqueue_copy(dev.q, buf, np.ascontiguousarray(
            rng.standard_normal(shape).astype(np.float16)))
    dev.q.finish()

    def one_round() -> dict:
        t = {}
        t0 = time.perf_counter()
        GEMM.hgemm_nt(gA, gB, gC, M, N, K)
        GEMM.hgemm_nt(gA, gB, gC, M, N, K)
        dev.q.finish()
        t["gemm"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        y = cv.forward(xc, wc_, bc_)
        CVK(dev)["nhwc2nchw"](dev.q, (Nc * Oc * Hc * Wc,), None, y, cv_out,
                              np.int32(Nc), np.int32(Oc), np.int32(Hc), np.int32(Wc))
        dev.q.finish()
        t["conv"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        attn_chunked(dev, qb, kb, vb, ob, 1, Tq, Tq, Cd, bq=1024)
        dev.q.finish()
        t["attn"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        cl.enqueue_copy(dev.q, bw_b, bw_a, byte_count=bw_n)
        dev.q.finish()
        t["copy"] = time.perf_counter() - t0
        return t

    # 采样一次 GEMM 输出的指纹，用于检测数值漂移
    def fingerprint() -> float:
        v = dev.down(gC, (16, 16)).astype(np.float32)
        return float(np.abs(v).mean())

    deadline = time.perf_counter() + a.minutes * 60
    rounds = []
    fp0 = None
    i = 0
    while time.perf_counter() < deadline:
        i += 1
        t = one_round()
        tot = sum(t.values())
        if fp0 is None:
            fp0 = fingerprint()
        rounds.append((i, tot, t["gemm"], t["conv"], t["attn"], t["copy"]))
        print("  轮 %2d · 总 %6.0f ms (gemm %5.0f conv %5.0f attn %5.0f copy %4.0f)"
              % (i, tot * 1e3, t["gemm"] * 1e3, t["conv"] * 1e3, t["attn"] * 1e3, t["copy"] * 1e3),
              flush=True)

    fp1 = fingerprint()
    # 基准取第 10~19 轮（热身已过），避免把首次分配/预热当成退化
    base = [r[1] for r in rounds[9:19]] or [r[1] for r in rounds[:3]]
    last = [r[1] for r in rounds[-3:]]
    med_first, med_last = statistics.median(base), statistics.median(last)
    print("  ---- 汇总 ----")
    print("  轮数 %d · 时长 %.1f 分钟" % (len(rounds), a.minutes))
    print("  基准(10~19 轮)中位 %.0f ms · 末 3 轮中位 %.0f ms · 变化 %+.1f%%"
          % (med_first * 1e3, med_last * 1e3, (med_last / med_first - 1) * 100))
    print("  指纹 %.6f → %.6f（漂移 %.2e）" % (fp0, fp1, abs(fp1 - fp0) / (abs(fp0) + 1e-12)))
    # 只要没有明显变慢（>10%）且数值不漂移，就算稳定；变快不算问题
    ok = (med_last / med_first - 1) < 0.10 and abs(fp1 - fp0) / (abs(fp0) + 1e-12) < 1e-3
    print("  RESULT " + ("STABLE" if ok else "UNSTABLE"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
