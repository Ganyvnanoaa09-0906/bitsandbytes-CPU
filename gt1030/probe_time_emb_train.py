# -*- coding: utf-8 -*-
"""probe_time_emb_train.py — UNet 时间步 embedding 的 fwd+bwd（最后一个缺件）。

结构（SD 的 TimestepEmbedding）：temb = sinusoidal(t) → L1 → SiLU → L2 → out
sinusoidal 无参数，需要梯度的是 L1/W1,b1 与 L2/W2,b2。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
import gt1030.igpu_time_emb as ITE
from gt1030.ar_v2_multi import L as GEMM
from gt1030.unet_resblock_train import kernels as rb_kernels

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=1200, name="temb").activate()

N, D, Dout = 2, 1280, 1280
rng = np.random.default_rng(0)
W1 = (rng.standard_normal((1280, 320)) * 0.05).astype(np.float32)   # (out,in)
b1 = (rng.standard_normal(1280) * 0.01).astype(np.float32)
W2 = (rng.standard_normal((Dout, 1280)) * 0.05).astype(np.float32)
b2 = (rng.standard_normal(Dout) * 0.01).astype(np.float32)
emb = rng.standard_normal((N, 320)).astype(np.float32)             # sinusoidal 输出

# device 缓冲
emb_b = dev.up(emb.astype(np.float16))
W1_b = dev.up(W1.astype(np.float16)); b1_b = dev.up(b1.astype(np.float16))
W2_b = dev.up(W2.astype(np.float16)); b2_b = dev.up(b2.astype(np.float16))
h1 = dev.buf(N * 1280 * 2); a1 = dev.buf(N * 1280 * 2)
out = dev.buf(N * Dout * 2)
dout = dev.buf(N * Dout * 2)
da1 = dev.buf(N * 1280 * 2); dh1 = dev.buf(N * 1280 * 2)
dW2 = dev.buf(Dout * 1280 * 2); db2 = dev.buf(Dout * 4)
dW1 = dev.buf(1280 * 320 * 2); db1 = dev.buf(1280 * 4)
tmp = dev.buf(max(N * 1280, N * Dout) * 4)
k = rb_kernels(dev)

import gt1030.igpu_ops2 as OPS2


def fwd():
    GEMM.hgemm_nt(emb_b, W1_b, h1, N, 1280, 320)                 # h1 = emb·W1ᵀ
    ITE._bias_add(dev, h1, b1_b, N, 1280)
    k['silu_fwd'](dev.q, ((N * 1280 + 127) // 128 * 128,), None, h1, a1, np.int32(N * 1280))
    GEMM.hgemm_nt(a1, W2_b, out, N, Dout, 1280)                  # out = a1·W2ᵀ
    ITE._bias_add(dev, out, b2_b, N, Dout)
    return out


def bwd():
    # da1 = dOut·W2 ; dW2 = dOutᵀ·a1 ; db2 = colsum(dOut)
    GEMM.hgemm_nn(dout, W2_b, da1, N, 1280, Dout)
    GEMM.hgemm_tn(dout, a1, dW2, Dout, 1280, N)
    # 偏置梯度：对 N=2 这种极小规模，host 求和比调 col_sum 更省事也更不容易错
    dev.up_into(db2, dev.down(dout, (N, Dout)).astype(np.float32).sum(0))
    # dh1 = da1 * silu'(h1)
    k['silu_bwd'](dev.q, ((N * 1280 + 127) // 128 * 128,), None, da1, h1, dh1, np.int32(N * 1280))
    # dW1 = dh1ᵀ·emb ; db1 = colsum(dh1)
    GEMM.hgemm_tn(dh1, emb_b, dW1, 1280, 320, N)
    dev.up_into(db1, dev.down(dh1, (N, 1280)).astype(np.float32).sum(0))


fwd(); bwd(); dev.q.finish()
got = dev.down(out, (N, Dout)).astype(np.float32)

# ---- torch 参考 ----
et = torch.from_numpy(emb.copy())
w1 = torch.from_numpy(W1.copy()).requires_grad_(True); bb1 = torch.from_numpy(b1.copy()).requires_grad_(True)
w2 = torch.from_numpy(W2.copy()).requires_grad_(True); bb2 = torch.from_numpy(b2.copy()).requires_grad_(True)
ref = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(et, w1, bb1)), w2, bb2)
dyt = torch.randn_like(ref)
ref.backward(dyt)
rel_fwd = np.linalg.norm(got - ref.detach().numpy()) / np.linalg.norm(ref.detach().numpy())

dev.up_into(dout, dyt.numpy().astype(np.float16))
bwd(); dev.q.finish()
g_dW2 = dev.down(dW2, (Dout, 1280)).astype(np.float32)
g_dW1 = dev.down(dW1, (1280, 320)).astype(np.float32)
g_db2 = dev.down(db2, (Dout,), np.float32)
g_db1 = dev.down(db1, (1280,), np.float32)


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


t_fwd = 0.0
for _ in range(3):
    t0 = time.perf_counter(); fwd(); dev.q.finish(); t_fwd = min(t_fwd or 9e9, time.perf_counter() - t0)
t_bwd = 0.0
for _ in range(3):
    t0 = time.perf_counter(); bwd(); dev.q.finish(); t_bwd = min(t_bwd or 9e9, time.perf_counter() - t0)

print("  time-emb  fwd %.2f ms + bwd %.2f ms = %.2f ms" % (t_fwd * 1e3, t_bwd * 1e3, (t_fwd + t_bwd) * 1e3))
print("  对拍 torch：out %.2e · dW1 %.2e · dW2 %.2e · db1 %.2e · db2 %.2e"
      % (rel_fwd, rel(g_dW1, w1.grad.numpy()), rel(g_dW2, w2.grad.numpy()),
         rel(g_db1, bb1.grad.numpy()), rel(g_db2, bb2.grad.numpy())))


def cpu_step():
    y = torch.nn.functional.linear(
        torch.nn.functional.silu(torch.nn.functional.linear(et, w1, bb1)), w2, bb2)
    y.backward(torch.ones_like(y))
    for t in (w1, bb1, w2, bb2):
        t.grad = None


t0 = time.perf_counter(); cpu_step(); cpu_ms = (time.perf_counter() - t0) * 1e3
print("  CPU 同结构：%.2f ms · 核显/CPU = %.2fx" % (cpu_ms, (t_fwd + t_bwd) * 1e3 / cpu_ms))
