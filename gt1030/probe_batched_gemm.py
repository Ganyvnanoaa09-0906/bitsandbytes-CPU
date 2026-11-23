# -*- coding: utf-8 -*-
"""probe_batched_gemm.py — 验证 fp32 批量 GEMM（nt / nn / tn 三种）与 numpy 一致。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=600, name="bg").activate()
env = F32(dev)
rng = np.random.default_rng(0)
B, T, Tk, dh = 16, 8, 77, 40      # N*heads, T, Tk, dh

# nt: S(T,Tk) = q(T,dh)·k(Tk,dh)ᵀ
q = rng.standard_normal((B, T, dh)).astype(np.float32)
k = rng.standard_normal((B, Tk, dh)).astype(np.float32)
S = np.empty((B, T, Tk), np.float32)
qb, kb = env.up(q.reshape(-1)), env.up(k.reshape(-1))
Sb = dev.buf(B * T * Tk * 4)
env.gemm_batched('no', 'yes', qb, kb, Sb, T, Tk, dh, B)
dev.q.finish()
S = env.down(Sb, (B, T, Tk))
ref = np.einsum('btd,bud->btu', q, k)
print("  nt 批量: %.2e" % (np.linalg.norm(S - ref) / np.linalg.norm(ref)))

# nn: O(T,dh) = P(T,Tk)·v(Tk,dh)
P = rng.standard_normal((B, T, Tk)).astype(np.float32)
v = rng.standard_normal((B, Tk, dh)).astype(np.float32)
Pb, vb = env.up(P.reshape(-1)), env.up(v.reshape(-1))
Ob = dev.buf(B * T * dh * 4)
env.gemm_batched('no', 'no', Pb, vb, Ob, T, dh, Tk, B)
dev.q.finish()
O = env.down(Ob, (B, T, dh))
ref2 = np.einsum('btu,bud->btd', P, v)
print("  nn 批量: %.2e" % (np.linalg.norm(O - ref2) / np.linalg.norm(ref2)))

# tn: dV(Tk,dh) = Pᵀ(T,Tk)·dO(T,dh)
dO = rng.standard_normal((B, T, dh)).astype(np.float32)
dOb = env.up(dO.reshape(-1))
dVb = dev.buf(B * Tk * dh * 4)
env.gemm_batched('yes', 'no', Pb, dOb, dVb, Tk, dh, T, B)
dev.q.finish()
dV = env.down(dVb, (B, Tk, dh))
ref3 = np.einsum('btu,btd->bud', P, dO)
print("  tn 批量: %.2e" % (np.linalg.norm(dV - ref3) / np.linalg.norm(ref3)))
