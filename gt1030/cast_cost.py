# -*- coding: utf-8 -*-
"""cast_cost.py — 量一下"_w(li) 的 5 次 half→fp32 cast"在整步里占多少。

如果占比只有几个百分点，就不值得为了它改 sgemm 的偏移寻址（改动的风险 > 收益）。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

T = int(sys.argv[1]) if len(sys.argv) > 1 else 128
eng = LR.Engine(r"D:\work\llm_env\Qwen3-1.7B", T, use_half=True)
print("  28 层 · T=%d · fp16 权重" % T, flush=True)

# 1) 只测 cast：28 层 × 5 个权重
LR.queue.finish()
t0 = time.perf_counter()
for _rep in range(3):
    for li in range(eng.NL):
        eng._w(li)
LR.queue.finish()
t_cast = (time.perf_counter() - t0) / 3
print("  28 层全部 cast 一次：**%.3f s**" % t_cast, flush=True)

# 2) 完整一步
rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)
targets = np.roll(ids, -1).astype(np.int64)
eng.step(ids, 1e-3, targets)          # 预热
LR.queue.finish()
t1 = time.perf_counter()
eng.step(ids, 1e-3, targets)
LR.queue.finish()
t_step = time.perf_counter() - t1
print("  一步总计：**%.2f s**" % t_step)
print("  ⇒ cast 占整步 **%.1f%%**（%.3f / %.2f）" % (100 * t_cast / t_step, t_cast, t_step))
print("  ⇒ %s" % ("值得优化（>10%）" if t_cast / t_step > 0.10 else "不值得（<10%），应去优化 m"))
