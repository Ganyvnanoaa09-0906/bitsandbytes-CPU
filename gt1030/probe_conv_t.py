# -*- coding: utf-8 -*-
"""probe_conv_t.py — 验证并测量 k-major 版 im2col（conv_t）：对拍 torch + 与旧路径比时间。

核心问题：物化是不是真的从"不合并写"变成"合并写"，端到端能快多少。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
import gt1030.conv_t as CT
import gt1030.igpu_conv as IC
from gt1030.ar_v2_multi import L as GEMM

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=3000, name="convt").activate()
Kold = IC.K(dev)

CASES = [
    ("320->320 @32x32 B2", 2, 320, 32, 32, 320),
    ("128->128 @64x64 B4", 4, 128, 64, 64, 128),
    ("64->3   @64x64 B4",  4, 64, 64, 64, 3),
]


def bench(fn, reps=3):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


for label, B, Ci, H, W, Co in CASES:
    torch.manual_seed(0)
    xt = torch.randn(B, Ci, H, W)
    wt = torch.randn(Co, Ci, 3, 3)
    ref = torch.nn.functional.conv2d(xt, wt, padding=1)          # (B,Co,H,W)

    x = dev.up(xt.numpy().astype(np.float16))
    wT_np = np.ascontiguousarray(wt.permute(1, 2, 3, 0).reshape(Ci * 9, Co).numpy().astype(np.float16))
    wT = dev.up(wT_np)
    w_old = dev.up(np.ascontiguousarray(wt.reshape(Co, Ci * 9).numpy().astype(np.float16)))

    y = CT.forward_t(dev, x, wT, B, Ci, H, W, Co)
    dev.q.finish()
    got = dev.down(y, (B, H, W, Co)).astype(np.float32).transpose(0, 3, 1, 2)
    rel = np.linalg.norm(got - ref.numpy()) / np.linalg.norm(ref.numpy())

    # 旧路径：im2col + hgemm_nt
    M = B * H * W
    KK = Ci * 9
    cols = dev.buf(M * KK * 2)
    yold = dev.buf(M * Co * 2)

    def old_fwd():
        Kold['im2col'](dev.q, (M, KK), None, x, cols,
                       np.int32(B), np.int32(Ci), np.int32(H), np.int32(W),
                       np.int32(3), np.int32(3), np.int32(H), np.int32(W),
                       np.int32(1), np.int32(1), np.int32(1), np.int32(1))
        GEMM.hgemm_nt(cols, w_old, yold, M, Co, KK)

    def new_fwd():
        y2 = CT.forward_t(dev, x, wT, B, Ci, H, W, Co)
        dev.q.finish()
        dev.release(y2)

    t_old = bench(old_fwd)
    t_new = bench(new_fwd)
    t_mat_new = bench(lambda: CT.im2col_t(dev, x, cols, B, Ci, H, W, KK, H, W))
    print("  %-22s rel %.2e | 旧 %.1f ms → 新 %.1f ms（%.1fx）| 新 im2col %.2f ms"
          % (label, rel, t_old, t_new, t_old / t_new, t_mat_new))
    for b in (x, wT, w_old, cols, yold):
        dev.release(b)
