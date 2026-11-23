# -*- coding: utf-8 -*-
"""probe_f32_gemm_shapes.py — 找出 fp32 GEMM 在哪些形状上不可靠（tn 形式、大 k、小 m）。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=2000, name="shp").activate()
env = F32(dev)
rng = np.random.default_rng(0)

print("  tn: A(k,m)ᵀ·B(k,n) → C(m,n)")
for (m, n, k) in ((32, 640, 2880), (32, 640, 288), (128, 640, 2880), (32, 320, 2880),
                  (64, 320, 2880), (32, 3, 18)):
    A_np = np.ascontiguousarray(rng.standard_normal((k, m)).astype(np.float32))
    B_np = np.ascontiguousarray(rng.standard_normal((k, n)).astype(np.float32))
    A, B = env.up(A_np), env.up(B_np)
    Cb = dev.buf(m * n * 4)
    env.gemm_tn(A, B, Cb, m, n, k)
    dev.q.finish()
    got = env.down(Cb, (m, n))
    ref = A_np.T @ B_np
    print("    m=%4d n=%4d k=%5d : %.3e" % (m, n, k, np.linalg.norm(got - ref)
                                            / (np.linalg.norm(ref) + 1e-12)))
