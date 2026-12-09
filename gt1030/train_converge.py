# -*- coding: utf-8 -*-
"""train_converge.py — 28 层 Qwen3-1.7B（GQA + fp16 权重）在核显上做**真实收敛**测试。

任务：下一 token 预测（ids 固定序列、targets = 右移一位）。LoRA 训练，看 loss 是否单调下降。
用法：python train_converge.py [steps] [T] [lr]
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 128
LR_ = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
MODEL = r"D:\work\llm_env\Qwen3-1.7B"

eng = LR.Engine(MODEL, TOK, use_half=True)
print("  28 层 · T=%d · use_half=True · LoRA lr=%g · %d 步" % (TOK, LR_, STEPS), flush=True)

rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)
targets = np.roll(ids, -1).astype(np.int64)      # 下一 token 预测

t0 = time.perf_counter()
rec = []
for it in range(STEPS + 1):
    t1 = time.perf_counter()
    ret = eng.step(ids, LR_, targets)
    loss = ret[0] if isinstance(ret, (tuple, list)) else ret
    dt = time.perf_counter() - t1
    el = time.perf_counter() - t0
    rec.append((it, float(loss), dt, el))
    if it % 5 == 0 or it == STEPS:
        print("  step %3d  loss %.4f  %.2f s（累计 %.0f s）" % (it, float(loss), dt, el), flush=True)

print("\n  loss %.4f → %.4f（%+.1f%%）· 平均 %.2f s/步 · 总计 %.0f s"
      % (rec[0][1], rec[-1][1], 100 * (rec[-1][1] / rec[0][1] - 1),
         float(np.mean([r[2] for r in rec[1:]])), rec[-1][3]))
io.open(r"D:\work\research\converge_28L_T%d.json" % TOK, "w", encoding="utf-8").write(
    json.dumps(dict(steps=STEPS, T=TOK, lr=LR_, rec=rec), ensure_ascii=False, indent=1))
