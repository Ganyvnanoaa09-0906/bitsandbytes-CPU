# -*- coding: utf-8 -*-
"""fp16_storage_probe.py — §7.122 下一步的 CPU 侧前置论证：fp16 存权重损失多少精度。

抽样读 safetensors（不整模型加载），对每个二维权重算 fp32→fp16→fp32 的相对误差，
并给出"fp16 存储能省多少显存"的直接数字。决定 llama_resident 要不要走 fp16 权重。
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from safetensors.torch import load_file

CKPT = sys.argv[1] if len(sys.argv) > 1 else r"D:\work\llm_env\Qwen3-1.7B\model-00001-of-00002.safetensors"
N_SAMPLE = int(sys.argv[2]) if len(sys.argv) > 2 else 12

f = load_file(CKPT)
keys = [k for k in f.keys() if k.endswith(".weight")]
pick = keys[:: max(1, len(keys) // N_SAMPLE)][:N_SAMPLE]

rows = []
for k in pick:
    w = f[k].to(torch.float32).numpy()
    if w.ndim < 2 or w.size < 4096:
        continue
    h = w.astype(np.float16).astype(np.float32)
    rel = float(np.linalg.norm(h - w) / (np.linalg.norm(w) + 1e-12))
    mx = float(np.abs(h - w).max())
    q = float(np.abs(h - w).mean() / (w.std() + 1e-12))
    rows.append((k, w.nbytes / 1e6, rel, mx, q))

print("  抽样 %d 个二维权重（fp32→fp16→fp32）" % len(rows))
print("  %-46s %8s %10s %10s %9s" % ("张量", "MB", "rel", "max_abs", "q/std"))
for k, mb, rel, mx, q in rows:
    print("  %-46s %8.2f %10.2e %10.2e %9.2e" % (k[-46:], mb, rel, mx, q))

if rows:
    tot = sum(r[1] for r in rows)
    print("\n  合计 %.1f MB ⇒ fp16 存储可省 **%.1f MB（50%%）**" % (tot, tot * 0.5))
    print("  相对误差中位 %.2e · 最大 %.2e"
          % (float(np.median([r[2] for r in rows])), float(np.max([r[2] for r in rows]))))
    print("  量化噪声/权重标准差 中位 %.2e（远小于 1 说明量化误差在权重尺度之下）"
          % float(np.median([r[4] for r in rows])))
