# -*- coding: utf-8 -*-
"""probe_conv_t_bwd.py — 验证并测量 k-major 卷积的**反向**（dx + dw），对拍 torch autograd。"""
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
dev = C.DevCtx(arena_mb=3000, name="convb").activate()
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
    xt = torch.randn(B, Ci, H, W, requires_grad=True)
    wt = torch.randn(Co, Ci, 3, 3, requires_grad=True)
    ref = torch.nn.functional.conv2d(xt, wt, padding=1)
    dyt = torch.randn_like(ref)
    ref.backward(dyt)
    ref_dx, ref_dw = xt.grad.numpy(), wt.grad.numpy()

    x = dev.up(xt.detach().numpy().astype(np.float16))
    wT = dev.up(np.ascontiguousarray(
        wt.detach().permute(1, 2, 3, 0).reshape(Ci * 9, Co).numpy().astype(np.float16)))
    dy = dev.up(np.ascontiguousarray(
        dyt.permute(0, 2, 3, 1).reshape(B * H * W, Co).numpy().astype(np.float16)))
    dx = dev.buf(B * Ci * H * W * 2)
    dw = dev.buf(Co * Ci * 9 * 2)
    w_old = dev.up(np.ascontiguousarray(wt.detach().reshape(Co, Ci * 9).numpy().astype(np.float16)))

    y, cols, shape = CT.forward_t(dev, x, wT, B, Ci, H, W, Co)
    CT.backward_t(dev, dy, dx, dw, wT, cols, shape, B, Ci, H, W, Co)
    dev.q.finish()
    gdx = dev.down(dx, (B, Ci, H, W)).astype(np.float32)
    gdw = dev.down(dw, (Co, Ci * 9)).astype(np.float32)
    rel_dx = np.linalg.norm(gdx - ref_dx) / np.linalg.norm(ref_dx)
    rel_dw = np.linalg.norm(gdw - ref_dw.reshape(Co, Ci * 9)) / np.linalg.norm(ref_dw)

    # 旧路径反向：hgemm_nn(dy,w) + col2im
    M, KK = B * H * W, Ci * 9
    dcols = dev.buf(M * KK * 2)
    dxo = dev.buf(B * Ci * H * W * 2)
    dwo = dev.buf(Co * KK * 2)

    def old_bwd():
        GEMM.hgemm_nn(dy, w_old, dcols, M, KK, Co)
        Kold['col2im'](dev.q, (B * Ci * H * W,), None, dcols, dxo,
                       np.int32(B), np.int32(Ci), np.int32(H), np.int32(W),
                       np.int32(3), np.int32(3), np.int32(H), np.int32(W),
                       np.int32(1), np.int32(1), np.int32(1), np.int32(1))
        GEMM.hgemm_tn(dy, dcols, dwo, Co, KK, M)

    def new_bwd():
        CT.backward_t(dev, dy, dx, dw, wT, cols, shape, B, Ci, H, W, Co)
        dev.q.finish()

    t_old = bench(old_bwd)
    t_new = bench(new_bwd)
    print("  %-22s dX %.1e dW %.1e | 旧反向 %.1f ms → 新 %.1f ms（%.1fx）"
          % (label, rel_dx, rel_dw, t_old, t_new, t_old / t_new))
    dev.release(cols)
    for b in (x, wT, dy, dx, dw, w_old, dcols, dxo, dwo):
        dev.release(b)
