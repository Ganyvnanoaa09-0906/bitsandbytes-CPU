# -*- coding: utf-8 -*-
"""probe_scaling.py — 训练吞吐随 (N, latent) 的变化：找"在 6.5 GB 内最快"的配置。

一步的 FLOP 近似：6 × 参数量 × H×W × N（前向 2 + 反向 4）。
用它折算 GFLOPS，与实测 GEMM 峰值（fp32 ~372、小 m 时 ~150）对照，判断是不是 GEMM 效率问题。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32

CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
Tk = 77
PARAMS = 323e6
print("  N  H    一步耗时   折算 GFLOPS   峰值MB   （FLOP≈6×参数×HW×N）")
for (N, H) in ((2, 8), (4, 8), (8, 8), (2, 12), (1, 16), (2, 16)):
    try:
        dev = C.DevCtx(arena_mb=4600, name="sc%d_%d" % (N, H)).activate()
        env = F32(dev)
        net = SDUNetF32(env, sd, N, H, H)
        rng = np.random.default_rng(0)
        x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
        ctx = env.up(np.ascontiguousarray(
            (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
        dy_np = (rng.standard_normal((N, 4, H, H)) * 0.1).astype(np.float32)
        t_np = np.repeat(np.array([500.0], np.float32), N)
        best = 1e9
        for it in range(3):
            dev.begin_session()
            t0 = time.perf_counter()
            net.forward(x, ctx, t_np)
            net.backward(env.up(dy_np), ctx)
            dev.q.finish()
            best = min(best, time.perf_counter() - t0)
            dev.end_session()
            dev.q.finish()
        flop = 6.0 * PARAMS * H * H * N
        print("  %d %3d   %6.2f s   %7.1f GFLOPS   %5.0f"
              % (N, H, best, flop / best / 1e9, dev._peak / 1e6))
        dev.close()
    except Exception as exc:                                        # noqa: BLE001
        print("  %d %3d   失败：%s" % (N, H, str(exc).split('\n')[0][:70]))
        try:
            dev.close()
        except Exception:                                           # noqa: BLE001
            pass
