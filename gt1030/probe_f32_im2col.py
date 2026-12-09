# -*- coding: utf-8 -*-
"""probe_f32_im2col.py — 直接验 im2col 的 k-major 排布是否与 numpy 参考一致。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=800, name="i2c").activate()
env = F32(dev)
N, C_, H, W, K, stride, pad = 1, 2, 4, 4, 3, 1, 1
OH = (H + 2 * pad - K) // stride + 1
OW = (W + 2 * pad - K) // stride + 1
M = N * OH * OW
KK = C_ * K * K
x_np = np.arange(N * C_ * H * W, dtype=np.float32).reshape(N, C_, H, W)

x = env.up(x_np)
cols = dev.buf(M * KK * 4)
env.k['f32_im2col'](dev.q, (M * KK,), None, x, cols, np.int32(N), np.int32(C_),
                    np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                    np.int32(stride), np.int32(pad), np.int32(KK))
dev.q.finish()
got = env.down(cols, (KK, M))

xp = np.pad(x_np, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
ref = np.zeros((KK, M), np.float32)
for n in range(N):
    for c in range(C_):
        for kh in range(K):
            for kw in range(K):
                k = c * K * K + kh * K + kw
                for oh in range(OH):
                    for ow in range(OW):
                        m = (n * OH + oh) * OW + ow
                        ref[k, m] = xp[n, c, oh * stride + kh, ow * stride + kw]
print("  im2col rel %.2e" % (np.linalg.norm(got - ref) / np.linalg.norm(ref)))

# col2im 的伴随性质：<im2col(x), dy> == <x, col2im(dy)>
dy = np.random.default_rng(0).standard_normal((KK, M)).astype(np.float32)
dy_dev = env.up(np.ascontiguousarray(dy))
dx = dev.buf(N * C_ * H * W * 4)
env.k['f32_col2im'](dev.q, (N * C_ * H * W,), None, dy_dev, dx, np.int32(N), np.int32(C_),
                    np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                    np.int32(stride), np.int32(pad), np.int32(KK))
dev.q.finish()
got_dx = env.down(dx, (N * C_ * H * W,))
lhs = float((got * dy).sum())
rhs = float((x_np.reshape(-1) * got_dx).sum())
print("  col2im 伴随: <cols,dy>=%.4f  <x,dx>=%.4f  rel %.2e"
      % (lhs, rhs, abs(lhs - rhs) / max(abs(lhs), 1e-9)))

# conv_fwd（im2col + GEMM + bias）与 torch 比
import torch
Cout = 3
w_np = np.random.default_rng(1).standard_normal((Cout, C_, K, K)).astype(np.float32)
b_np = np.random.default_rng(2).standard_normal(Cout).astype(np.float32)
wT_np = np.ascontiguousarray(w_np.transpose(1, 2, 3, 0).reshape(KK, Cout))
y, cols2, sh2 = env.conv_fwd(x, env.up(wT_np), env.up(b_np), N, C_, H, W, Cout)
dev.q.finish()
got_y = env.down(y, (M, Cout))
ref_y = torch.nn.functional.conv2d(torch.from_numpy(x_np), torch.from_numpy(w_np),
                                   torch.from_numpy(b_np), padding=1).numpy()
ref_tok = ref_y.transpose(0, 2, 3, 1).reshape(M, Cout)   # (N,Cout,OH,OW) -> tokens
print("  conv_fwd rel %.2e" % (np.linalg.norm(got_y - ref_tok) / np.linalg.norm(ref_tok)))
# 用 conv 的真实形状单独测 gemm_tn
Cg = dev.buf(M * Cout * 4)
env.gemm_tn(cols, env.up(wT_np), Cg, M, Cout, KK)
dev.q.finish()
got_g = env.down(Cg, (M, Cout))
ref_g = got.T @ wT_np
print("  gemm_tn 同形 %.2e" % (np.linalg.norm(got_g - ref_g) / np.linalg.norm(ref_g)))

# conv_fwd 不带 bias，和 torch 的无 bias 结果比 —— 区分"GEMM 错"还是"bias 加错"
y0, _c0, _s0 = env.conv_fwd(x, env.up(wT_np), None, N, C_, H, W, Cout)
dev.q.finish()
got_y0 = env.down(y0, (M, Cout))
ref0 = torch.nn.functional.conv2d(torch.from_numpy(x_np), torch.from_numpy(w_np), None,
                                  padding=1).numpy().reshape(M, Cout)
print("  conv 无 bias %.2e" % (np.linalg.norm(got_y0 - ref0) / np.linalg.norm(ref0)))
print("  ref-got(带bias) 前3行差: %s" % np.round((ref_tok - got_y)[:3], 4))

# 用 conv_fwd 自己的 cols 再算一遍 GEMM：区分"cols 坏"还是"gemm 写错位置"
cols2_np = env.down(cols2, (KK, M))
print("  conv 内部 cols rel %.2e" % (np.linalg.norm(cols2_np - ref) / np.linalg.norm(ref)))
Cg2 = dev.buf(M * Cout * 4)
env.gemm_tn(cols2, env.up(wT_np), Cg2, M, Cout, KK)
dev.q.finish()
print("  conv 内部 cols 重算 GEMM rel %.2e"
      % (np.linalg.norm(env.down(Cg2, (M, Cout)) - ref_g) / np.linalg.norm(ref_g)))
print("  y vs 重算 rel %.2e"
      % (np.linalg.norm(got_y0 - env.down(Cg2, (M, Cout))) / np.linalg.norm(ref0)))
print("  got[0] %s" % np.round(got_y[0], 4))
print("  ref[0] %s" % np.round(ref_tok[0], 4))
