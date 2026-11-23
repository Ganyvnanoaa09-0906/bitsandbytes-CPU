# -*- coding: utf-8 -*-
"""probe_convh_check.py — fp16 卷积零件能不能用：精度（对 fp32 参考）+ 速度（对 fp32 卷积）。

形状取真实 level0：N=6, H=W=16, C=320, Cout=320, K=3 —— 与最优配置一致。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_convh import conv_fwd_h

N, H, W, Cin, Cout = 6, 16, 16, 320, 320
dev = C.DevCtx(arena_mb=2600, name="convh").activate()
env = F32(dev)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, Cin, H, W)) * 0.5).astype(np.float32)
w_np = (rng.standard_normal((Cout, Cin, 3, 3)) * 0.05).astype(np.float32)
b_np = (rng.standard_normal(Cout) * 0.1).astype(np.float32)
wT = np.ascontiguousarray(w_np.transpose(1, 2, 3, 0).reshape(Cin * 9, Cout))

x = env.up(x_np)
wT_d, b_d = env.up(wT), env.up(b_np)
M = N * H * W


def t_of(fn, reps=3):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best


t32 = t_of(lambda: env.conv_fwd(x, wT_d, b_d, N, Cin, H, W, Cout))
y32, _, _ = env.conv_fwd(x, wT_d, b_d, N, Cin, H, W, Cout)
dev.q.finish()
ref = env.down(y32, (M, Cout))

t16 = t_of(lambda: conv_fwd_h(env, x, wT_d, b_d, N, Cin, H, W, Cout))
y16, cols_h, sh, wT_h = conv_fwd_h(env, x, wT_d, b_d, N, Cin, H, W, Cout)
dev.q.finish()
got = env.down(y16, (M, Cout))

rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
print("  conv %d×%d×%dx%d  N=%d H=%d" % (Cin, Cout, 3, 3, N, H))
print("  fp32 %.3f s · fp16 %.3f s ⇒ **%.2f×**" % (t32, t16, t32 / t16))
print("  fp16 卷积相对 fp32 的误差 %.2e（std %.4f vs %.4f）"
      % (rel, got.std(), ref.std()))
