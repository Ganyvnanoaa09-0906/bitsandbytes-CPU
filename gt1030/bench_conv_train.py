# -*- coding: utf-8 -*-
"""bench_conv_train.py — 卷积训练的 CPU vs 核显（fwd+bwd），回答"换谱系后核显还行吗"。

核显侧用 gt1030/igpu_conv.Conv2d（fwd/bwd 都已与 torch 对拍过），CPU 侧用 torch fp32。
形状覆盖"高通道×低分辨率"（核显应赢）与"低通道×高分辨率"（应输）。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.igpu_conv import Conv2d

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=1500, name="convtr").activate()

CASES = [
    ("320->320 @32x32 B2", 2, 320, 32, 32, 320),
    ("320->320 @32x32 B8", 8, 320, 32, 32, 320),
    ("128->128 @64x64 B4", 4, 128, 64, 64, 128),
    ("64->64  @64x64 B4",  4, 64, 64, 64, 64),
    ("64->3   @64x64 B4",  4, 64, 64, 64, 3),
]


def bench(fn, reps=3):
    fn()
    if torch.cuda.is_available():
        pass
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


print("  %-24s %10s %10s %8s" % ("形状", "CPU fwd+bwd", "核显 fwd+bwd", "比值"))
for label, B, Ci, H, W, Oc in CASES:
    x = torch.randn(B, Ci, H, W)
    conv = torch.nn.Conv2d(Ci, Oc, 3, 1, 1, bias=True)
    xr = x.clone().requires_grad_(True)
    flops = 3 * 2 * B * H * W * Oc * Ci * 9     # fwd 1 + bwd 2

    def cpu_step():
        y = conv(xr)
        y.backward(torch.ones_like(y))
        conv.zero_grad(set_to_none=True)
        xr.grad = None

    cpu_ms = bench(cpu_step, 2) * 1e3

    cv = Conv2d(dev, B, Ci, H, W, Oc, 3, 3, 1, 1, 1, 1, bias=True)
    xb = dev.up(x.numpy().astype(np.float16))
    wb = dev.up(np.ascontiguousarray(conv.weight.detach().numpy().astype(np.float16)))
    bb = dev.up(np.ascontiguousarray(conv.bias.detach().numpy().astype(np.float16)))
    yb = cv.forward(xb, wb, bb)

    def gpu_step():
        cv.forward(xb, wb, bb)
        cv.backward(yb, xb, wb)
        dev.q.finish()

    gpu_ms = bench(gpu_step, 3) * 1e3
    print("  %-24s %8.1f ms %8.1f ms %7.2fx" % (label, cpu_ms, gpu_ms, gpu_ms / cpu_ms))
    print("       （核显 %.0f GFLOPS · %.0f GFLOPS）" % (flops / (gpu_ms / 1e3) / 1e9,
                                                    flops / (cpu_ms / 1e3) / 1e9))
