# -*- coding: utf-8 -*-
"""gemm_layout_probe.py — m=128 时 CLBlast 的四种转置组合谁最快（决定权重该按什么布局存）。

我们的调用是 sgemm(x, W, out, M, N, K)，即行主序 A(M,K)·B(K,N) = **NN**。
NN 在 CLBlast 里常常是最慢的；NT（A·Bᵀ）通常更快。如果 NT 明显快，就值得把权重改存成 (N,K)。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

SHAPES = [(128, 4096, 2048), (128, 6144, 2048), (128, 2048, 6144), (128, 2048, 2048)]
rng = np.random.default_rng(0)

print("  %-22s %10s %10s %10s %10s" % ("(m,n,k)", "NN", "NT", "TN", "TT"))
for (m, n, k) in SHAPES:
    A = LR.up((rng.standard_normal((m, k)) * 0.02).astype(np.float32))
    A2 = LR.up((rng.standard_normal((k, m)) * 0.02).astype(np.float32))
    B = LR.up((rng.standard_normal((k, n)) * 0.02).astype(np.float32))
    B2 = LR.up((rng.standard_normal((n, k)) * 0.02).astype(np.float32))
    C = LR.up(np.zeros((m, n), np.float32))
    res = {}
    for nm, (a, b, ta, tb) in dict(NN=(A, B, False, False), NT=(A, B2, False, True),
                                  TN=(A2, B, True, False), TT=(A2, B2, True, True)).items():
        for _ in range(2):
            LR.sgemm(a, b, C, m, n, k, ta=ta, tb=tb)
        LR.queue.finish()
        t0 = time.perf_counter()
        for _ in range(5):
            LR.sgemm(a, b, C, m, n, k, ta=ta, tb=tb)
        LR.queue.finish()
        dt = (time.perf_counter() - t0) / 5
        gflops = 2 * m * n * k / dt / 1e9
        res[nm] = (dt * 1000, gflops)
    print("  %-22s %10s %10s %10s %10s"
          % ("%dx%dx%d" % (m, n, k),
             *["%.1fms" % res[x][0] for x in ("NN", "NT", "TN", "TT")]))
    print("  %-22s %10s %10s %10s %10s"
          % ("  ↑ GFLOPS",
             *["%.0f" % res[x][1] for x in ("NN", "NT", "TN", "TT")]))
