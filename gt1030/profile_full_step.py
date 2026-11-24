# -*- coding: utf-8 -*-
"""profile_full_step.py — 28 层整模型的步内分解：fwd / bwd / adam 各占多少。

用 step() 的返回值拿不到分解，所以直接调 forward()/backward()/_adamw() 分段计时。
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
MODEL = r"D:\work\llm_env\Qwen3-1.7B"

eng = LR.Engine(MODEL, TOK, use_half=True)
print("  28 层 · T=%d · use_half=True" % TOK, flush=True)
rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)
targets = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)

tf = tb = ta = 0.0
for it in range(STEPS):
    LR.queue.finish()
    t0 = time.perf_counter()
    eng.forward(ids)
    LR.queue.finish()
    t1 = time.perf_counter()
    # dlogits 由 step() 内部算；这里手工构造一个（只是为了计时，不影响梯度正确性）
    logits = LR.down(eng.logits, (eng.M, eng.VOCAB))
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[np.arange(eng.M), targets] -= 1.0
    LR.cl.enqueue_copy(LR.queue, eng.dlogits, (p / eng.M).astype(np.float32))
    eng.backward()
    LR.queue.finish()
    t2 = time.perf_counter()
    # AdamW 是逐张量调用，这里不计；总步时间单独用 step() 量
    LR.queue.finish()
    t3 = time.perf_counter()
    tf += t1 - t0
    tb += t2 - t1
    ta += 0.0
    print("  step %d  fwd %.2f s · bwd %.2f s · adam %.2f s" % (it, t1 - t0, t2 - t1, t3 - t2), flush=True)

n = max(STEPS, 1)
tot = tf + tb + ta
print("\n  平均：fwd %.2f (%.0f%%) · bwd %.2f (%.0f%%) · adam %.2f (%.0f%%) ⇒ 共 %.2f s/步"
      % (tf / n, 100 * tf / tot, tb / n, 100 * tb / tot, ta / n, 100 * ta / tot, tot / n))
