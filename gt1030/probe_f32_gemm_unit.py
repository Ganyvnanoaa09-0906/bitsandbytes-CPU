# -*- coding: utf-8 -*-
"""probe_f32_gemm_unit.py — 逐个验证 fp32 GEMM 包装（nn/nt/tn）与 numpy 一致。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=800, name="f32g").activate()
env = F32(dev)
rng = np.random.default_rng(0)
m, n, k = 16, 8, 32

A_np = rng.standard_normal((m, k)).astype(np.float32)
B_np = rng.standard_normal((k, n)).astype(np.float32)
A = env.up(A_np)
B = env.up(B_np)

# nn: C = A·B
Cb = dev.buf(m * n * 4)
env.gemm_nn(A, B, Cb, m, n, k)
dev.q.finish()
C_np = env.down(Cb, (m, n))
print("  nn: %.2e" % (np.linalg.norm(C_np - A_np @ B_np) / np.linalg.norm(A_np @ B_np)))

# nt: C = A·Bᵀ, B 给 (n,k)
B2 = env.up(B_np.T.copy())
Cb2 = dev.buf(m * n * 4)
env.gemm_nt(A, B2, Cb2, m, n, k)
dev.q.finish()
C2 = env.down(Cb2, (m, n))
print("  nt: %.2e" % (np.linalg.norm(C2 - A_np @ B_np) / np.linalg.norm(A_np @ B_np)))

# tn: C = Aᵀ·B, A 给 (k,m)
A3_np = np.ascontiguousarray(A_np.T)
A3 = env.up(A3_np)
Cb3 = dev.buf(m * n * 4)
env.gemm_tn(A3, B, Cb3, m, n, k)
dev.q.finish()
C3 = env.down(Cb3, (m, n))
ref3 = A3_np.T @ B_np
print("  tn: %.2e" % (np.linalg.norm(C3 - ref3) / np.linalg.norm(ref3)))
