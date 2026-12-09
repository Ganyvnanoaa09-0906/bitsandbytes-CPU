# -*- coding: utf-8 -*-
"""probe_f32_im2col2.py — im2col/col2im/conv 在**随机数据 + 多种尺寸**下的验证。

教训：用 np.arange 的数据时，"行主序 vs k-major"这类错误会互相抵消，得到假阳性 0.00；
必须用随机数据，并且覆盖 N>1（样本维是最容易被漏掉的）。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=3000, name="i2c2").activate()
env = F32(dev)
rng = np.random.default_rng(0)


def check(N, Cc, H, W, K=3, stride=1, pad=1, Cout=None):
    OH = (H + 2 * pad - K) // stride + 1
    OW = (W + 2 * pad - K) // stride + 1
    M = N * OH * OW
    KK = Cc * K * K
    x_np = rng.standard_normal((N, Cc, H, W)).astype(np.float32)
    x = env.up(x_np)
    cols = dev.buf(M * KK * 4)
    env.k['f32_im2col'](dev.q, (M * KK,), None, x, cols, np.int32(N), np.int32(Cc),
                        np.int32(H), np.int32(W), np.int32(K), np.int32(OH), np.int32(OW),
                        np.int32(stride), np.int32(pad), np.int32(KK))
    dev.q.finish()
    got = env.down(cols, (KK, M))
    xp = np.pad(x_np, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ref = np.zeros((KK, M), np.float32)
    for n in range(N):
        for c in range(Cc):
            for kh in range(K):
                for kw in range(K):
                    k = c * K * K + kh * K + kw
                    ref[k, n * OH * OW:(n + 1) * OH * OW] = \
                        xp[n, c, kh:kh + OH * stride:stride, kw:kw + OW * stride:stride].reshape(-1)
    r_i2c = np.linalg.norm(got - ref) / np.linalg.norm(ref)

    # conv
    Cout = Cout or max(3, Cc * 2)
    w_np = rng.standard_normal((Cout, Cc, K, K)).astype(np.float32)
    b_np = rng.standard_normal(Cout).astype(np.float32)
    wT_np = np.ascontiguousarray(w_np.transpose(1, 2, 3, 0).reshape(KK, Cout))
    y, _c, _s = env.conv_fwd(x, env.up(wT_np), env.up(b_np), N, Cc, H, W, Cout,
                             K=K, stride=stride, pad=pad)
    dev.q.finish()
    got_y = env.down(y, (M, Cout))
    ref_y = torch.nn.functional.conv2d(torch.from_numpy(x_np), torch.from_numpy(w_np),
                                       torch.from_numpy(b_np), stride=stride, padding=pad)
    ref_tok = ref_y.permute(0, 2, 3, 1).reshape(M, Cout).numpy()
    r_conv = np.linalg.norm(got_y - ref_tok) / np.linalg.norm(ref_tok)

    # col2im 伴随
    dy = rng.standard_normal((KK, M)).astype(np.float32)
    dx = dev.buf(N * Cc * H * W * 4)
    env.k['f32_col2im'](dev.q, (N * Cc * H * W,), None, env.up(np.ascontiguousarray(dy)), dx,
                        np.int32(N), np.int32(Cc), np.int32(H), np.int32(W), np.int32(K),
                        np.int32(OH), np.int32(OW), np.int32(stride), np.int32(pad), np.int32(KK))
    dev.q.finish()
    dx_np = env.down(dx, (N * Cc * H * W,))
    lhs = float((ref * dy).sum())
    rhs = float((x_np.reshape(-1) * dx_np).sum())
    r_adj = abs(lhs - rhs) / max(abs(lhs), 1e-12)
    print("  N=%d C=%3d %dx%d K=%d s=%d p=%d → im2col %.2e · conv %.2e · col2im伴随 %.2e"
          % (N, Cc, H, W, K, stride, pad, r_i2c, r_conv, r_adj))


check(1, 2, 4, 4)
check(2, 2, 4, 4)
check(2, 4, 4, 4)
check(3, 8, 5, 7, Cout=9)
check(2, 32, 4, 4, Cout=32)
check(2, 320, 4, 4, Cout=640)
check(2, 64, 8, 8, stride=2, Cout=64)
check(2, 64, 8, 8, K=1, pad=0, Cout=64)
