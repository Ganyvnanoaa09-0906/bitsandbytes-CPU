# -*- coding: utf-8 -*-
"""bisect_t256.py — 定位 T=256 第二步崩溃：只前向 / 前向+反向 分别跑两步。

用法：python bisect_t256.py <T> <fwd|both> [layers]
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

T = int(sys.argv[1]) if len(sys.argv) > 1 else 256
MODE = sys.argv[2] if len(sys.argv) > 2 else 'fwd'
NL = int(sys.argv[3]) if len(sys.argv) > 3 else 1

eng = LR.Engine(r"D:\work\llm_env\Qwen3-1.7B", T, limit_layers=NL, use_half=True)
print("  %d 层 · T=%d · 模式=%s" % (NL, T, MODE), flush=True)
rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)

for it in range(3):
    t0 = time.perf_counter()
    eng.forward(ids)
    LR.queue.finish()
    if MODE == 'both':
        logits = LR.down(eng.logits, (eng.M, eng.VOCAB))
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        LR.cl.enqueue_copy(LR.queue, eng.dlogits, (p / eng.M).astype(np.float32))
        eng.backward()
        LR.queue.finish()
    print("  第 %d 轮 %s 完成 · %.2f s" % (it, MODE, time.perf_counter() - t0), flush=True)
