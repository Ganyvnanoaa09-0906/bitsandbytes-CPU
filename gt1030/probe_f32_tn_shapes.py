# -*- coding: utf-8 -*-
"""probe_f32_tn_shapes.py — CLBlast fp32 tn 形式的可用形状范围（找 -1011 的边界）。"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32

dev = C.DevCtx(arena_mb=2000, name="tnshp").activate()
env = F32(dev)
rng = np.random.default_rng(0)


def try_tn(m, n, k):
    A = env.up(np.ascontiguousarray(rng.standard_normal((k, m)).astype(np.float32)))
    B = env.up(np.ascontiguousarray(rng.standard_normal((k, n)).astype(np.float32)))
    Cb = dev.buf(m * n * 4)
    try:
        env.gemm_tn(A, B, Cb, m, n, k)
        dev.q.finish()
        got = env.down(Cb, (m, n))
        ref = env.down(A, (k, m)).T @ env.down(B, (k, n))
        print("  m=%4d n=%4d k=%5d : ok  %.2e" % (m, n, k,
                                                 np.linalg.norm(got - ref) / np.linalg.norm(ref)))
    except Exception as exc:                                        # noqa: BLE001
        print("  m=%4d n=%4d k=%5d : FAIL %s" % (m, n, k, str(exc)[:60]))


for (m, n, k) in ((1280, 320, 128), (320, 1280, 128), (1280, 320, 1024),
                  (1280, 2560, 128), (2048, 320, 128), (1280, 320, 4096),
                  (1024, 320, 128), (1280, 320, 64), (1280, 320, 512)):
    try_tn(m, n, k)
