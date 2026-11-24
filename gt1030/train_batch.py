# -*- coding: utf-8 -*-
"""train_batch.py — 用 batch 把 m 做大（M = B×T），看 Sgemm 效率能不能提上来。

用法：python train_batch.py [steps] [T] [B] [lr]
m = B*T：m=128 时有效算力只有 135 GFLOPS（峰值 300~506），m=512 应该更接近峰值。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 128
B = int(sys.argv[3]) if len(sys.argv) > 3 else 4
LRATE = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
MODEL = r"D:\work\llm_env\Qwen3-1.7B"

eng = LR.Engine(MODEL, TOK, use_half=True, batch=B)
print("  28 层 · T=%d · B=%d ⇒ **m=%d** · use_half=True" % (TOK, B, eng.M), flush=True)

rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=(B, TOK)).astype(np.int64)
targets = np.roll(ids, -1, axis=1).astype(np.int64)      # 每条序列内右移一位
ids_f, tgt_f = ids.reshape(-1), targets.reshape(-1)

t0 = time.perf_counter()
rec = []
for it in range(STEPS + 1):
    t1 = time.perf_counter()
    ret = eng.step(ids_f, LRATE, tgt_f)
    loss = ret[0] if isinstance(ret, (tuple, list)) else ret
    dt = time.perf_counter() - t1
    rec.append((it, float(loss), dt))
    if it % 2 == 0 or it == STEPS:
        print("  step %3d  loss %.4f  %.2f s（%.1f token/s）"
              % (it, float(loss), dt, eng.M / max(dt, 1e-9)), flush=True)

tot = sum(r[2] for r in rec[1:])
n = max(len(rec) - 1, 1)
print("\n  m=%d：平均 %.2f s/步 · **%.1f token/s** · loss %.4f → %.4f"
      % (eng.M, tot / n, eng.M * n / max(tot, 1e-9), rec[0][1], rec[-1][1]))
