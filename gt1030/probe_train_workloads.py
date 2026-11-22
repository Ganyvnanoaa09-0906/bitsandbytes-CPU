# -*- coding: utf-8 -*-
"""probe_train_workloads.py — 换几种训练负载看核显的真实算力利用率。

回答一个问题：30.5M AR 那步只有 274 GFLOPS（12% 峰值），是"6 CU 就这样"，
还是"这个负载把核显拖住了"？分别测：
  1) 纯 FMA 峰值（确认 2.3 TFLOPS 这个数）
  2) 卷积 fwd+bwd（高算术强度，核显该擅长）
  3) 稠密 MLP fwd+bwd（GEMM 主导）
每项给出 GFLOPS 与占峰值百分比。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.ar_v2_multi import L as GEMM
from gt1030.igpu_conv import Conv2d, K as CVK

# 6 CU @ 1.5 GHz, 64 SP/CU, fp16 packed = 2 FMA/flop → 2.3 TFLOPS
PEAK = 6 * 64 * 2 * 2 * 1.5e9 / 1e12
dev = C.DevCtx(arena_mb=1500, name="wl").activate()
print("  峰值口径 %.2f TFLOPS（6 CU × 64 SP × 2 flop × 1.5 GHz，fp16 打包）" % PEAK)


def timeit(fn, reps=3):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best


# ---- 1) 纯 FMA ----
N = 1 << 22
a = dev.buf(N * 2)
b = dev.buf(N * 2)
c = dev.buf(N * 2)
t = timeit(lambda: CVK(dev)["copy_h"](dev.q, (N,), None, a, c) if "copy_h" in CVK(dev) else None, 3) if False else None
# 用 GEMM 的 k=1 情况近似 ALU 上限没有意义；改测大 K 的 GEMM 累积吞吐（已含 FMA）
for k in (4096,):
    M = Nn = 2048
    A2 = dev.buf(M * k * 2)
    B2 = dev.buf(Nn * k * 2)
    C2 = dev.buf(M * Nn * 2)
    dt = timeit(lambda: GEMM.hgemm_nt(A2, B2, C2, M, Nn, k))
    print("  GEMM %dx%dx%d（纯 FMA 累积）: %6.1f ms · %5.0f GFLOPS · %.0f%% 峰值"
          % (M, Nn, k, dt * 1e3, 2 * M * Nn * k / dt / 1e9, 100 * (2 * M * Nn * k / dt / 1e9) / (PEAK * 1000)))
    dev.release(A2); dev.release(B2); dev.release(C2)

# ---- 2) 卷积 fwd + bwd ----
Nb, Ch, H, Wd, Oc = 2, 320, 32, 32, 320
cv = Conv2d(dev, Nb, Ch, H, Wd, Oc, 3, 3, 1, 1, 1, 1, bias=True)
x = dev.buf(Nb * Ch * H * Wd * 2)
w = dev.buf(Oc * Ch * 9 * 2)
bias = dev.buf(Oc * 2)
dy = dev.buf(Nb * Oc * H * Wd * 2)
conv_flops = 2 * Nb * H * Wd * Oc * Ch * 9          # 前向乘加
cv.forward(x, w, bias)
dev.q.finish()
dt = timeit(lambda: cv.forward(x, w, bias))
print("  conv fwd  320->320 @32x32xB2: %6.2f ms · %5.0f GFLOPS" % (dt * 1e3, conv_flops / dt / 1e9))
cv.backward(dy, x, w)          # 反向大概 2× 前向 FLOPs
dev.q.finish()
dt = timeit(lambda: cv.backward(dy, x, w))
print("  conv bwd  同上              : %6.2f ms · %5.0f GFLOPS"
      % (dt * 1e3, 2 * conv_flops / dt / 1e9))
# ---- 3) 稠密 MLP：2048 token × (512→2736→512)，两个大 GEMM ----
M, K1, K2 = 2048, 512, 2736
h = dev.buf(M * K1 * 2)          # (M,512) 输入
W1 = dev.buf(K2 * K1 * 2)        # (2736,512)
a2 = dev.buf(M * K2 * 2)         # (M,2736) 中间
W2 = dev.buf(K1 * K2 * 2)        # (512,2736)
out = dev.buf(M * K1 * 2)        # (M,512) 输出
dout = dev.buf(M * K1 * 2)       # (M,512) 上游梯度
dW2 = dev.buf(K2 * K1 * 2)       # (2736,512)
dh = dev.buf(M * K2 * 2)         # (M,2736)
dW1 = dev.buf(K1 * K2 * 2)       # (512,2736)


def mlp_fwd():
    GEMM.hgemm_nt(h, W1, a2, M, K2, K1)        # a2 = h·W1ᵀ      (M,2736)
    GEMM.hgemm_nt(a2, W2, out, M, K1, K2)      # out = a2·W2ᵀ    (M,512)


fwd_flops = 2 * M * K2 * K1 * 2
dt = timeit(mlp_fwd)
print("  MLP fwd   (2 个 GEMM)      : %6.2f ms · %5.0f GFLOPS · %.0f%% 峰值"
      % (dt * 1e3, fwd_flops / dt / 1e9, 100 * (fwd_flops / dt / 1e9) / (PEAK * 1000)))


def mlp_bwd():
    GEMM.hgemm_tn(a2, dout, dW2, K2, K1, M)    # dW2 = a2ᵀ·dout   (2736,512)
    GEMM.hgemm_nt(dout, W2, dh, M, K2, K1)     # dh  = dout·W2ᵀ   (M,2736)
    GEMM.hgemm_tn(h, dh, dW1, K1, K2, M)       # dW1 = hᵀ·dh      (512,2736)


bwd_flops = 3 * 2 * M * K2 * K1
dt = timeit(mlp_bwd)
print("  MLP bwd   (3 个 GEMM)      : %6.2f ms · %5.0f GFLOPS · %.0f%% 峰值"
      % (dt * 1e3, bwd_flops / dt / 1e9, 100 * (bwd_flops / dt / 1e9) / (PEAK * 1000)))
print("  —— 对比：AR 训练步实测 274 GFLOPS（占峰值 12%，其中注意力吃 52%）")
