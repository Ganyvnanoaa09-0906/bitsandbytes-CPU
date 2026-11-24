# -*- coding: utf-8 -*-
"""full_model_step.py — 28 层整模型（fp16 权重存储）跑 fwd+bwd+AdamW 步循环。

用法：python full_model_step.py [steps] [tokens] [half:0|1]
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 8
HALF = (sys.argv[3] if len(sys.argv) > 3 else '1') == '1'
MODEL = r"D:\work\llm_env\Qwen3-1.7B"

t0 = time.perf_counter()
eng = LR.Engine(MODEL, TOK, use_half=HALF)
print("  引擎就绪：%d 层 · T=%d · use_half=%s · 构建 %.1f s"
      % (eng.NL, TOK, HALF, time.perf_counter() - t0), flush=True)

rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)
targets = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)
lr = 1e-3
for it in range(STEPS):
    t1 = time.perf_counter()
    loss = eng.step(ids, lr, targets)
    dt = time.perf_counter() - t1
    _l = loss[0] if isinstance(loss, (tuple, list)) else loss
    print("  step %d  loss %.4f  %.2f s" % (it, float(_l), dt), flush=True)
print("  完成 %d 步" % STEPS)
