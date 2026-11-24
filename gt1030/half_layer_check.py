# -*- coding: utf-8 -*-
"""half_layer_check.py — 验证 fp16 权重接线：同一层，fp32 引擎 vs fp16 存储引擎，前向输出必须一致。

权重来自 bf16 checkpoint，bf16→fp16 不损失信息 ⇒ 两者差异应在 1e-6 量级。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

MODEL = r"D:\work\llm_env\Qwen3-1.7B"
T = 8
outs = []
for half in (False, True):
    eng = LR.Engine(MODEL, T, limit_layers=1, keep_host=True, use_half=half)
    g = np.random.default_rng(0)
    x = (g.standard_normal((eng.M, eng.DH)) * 0.1).astype(np.float32)
    LR.cl.enqueue_copy(LR.queue, eng.xb[0], x)
    eng.forward_layer(0, eng.xb[0], eng.xb[1])
    LR.queue.finish()
    outs.append(LR.down(eng.xb[1], (eng.M, eng.DH)))
    if half:
        print("  fp16 存储：%.1f -> %.1f MB（省 %.1f MB）"
              % (eng.hl._fp32_bytes / 1e6, eng.hl.bytes() / 1e6, eng.hl.saved_bytes() / 1e6))

a, b = outs
print("  fp32 vs fp16 前向：max abs diff %.3e · rel %.3e"
      % (float(np.abs(a - b).max()), float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))))
print("  ⇒ %s" % ("PASS" if np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12) < 1e-4 else "FAIL"))
