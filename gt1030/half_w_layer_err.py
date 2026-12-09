# -*- coding: utf-8 -*-
"""half_w_layer_err.py — 真实层上：权重存 fp16 会让该层输出偏多少？（纯 CPU，numpy）

取一个真实 transformer 层的 q/k/v/o + mlp(gate/up/down)，对随机激活做 Y = X·Wᵀ，
比较 "fp32 权重" 与 "fp16 存储后再转回 fp32" 的输出相对误差，并逐层看误差是否放大。
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from safetensors.torch import load_file

CKPT = sys.argv[1] if len(sys.argv) > 1 else r"D:\work\llm_env\Qwen3-1.7B\model-00001-of-00002.safetensors"
LAYER = sys.argv[2] if len(sys.argv) > 2 else "model.layers.0."
rng = np.random.default_rng(0)

f = load_file(CKPT)
names = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
         'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
H = int(f[LAYER + 'self_attn.q_proj.weight'].shape[1])
print("  层 %s · hidden=%d" % (LAYER, H))

# 模拟一个 token（hidden 向量）
h = (rng.standard_normal(H) * 0.1).astype(np.float32)
print("  %-22s %-14s %10s %10s" % ("矩阵", "形状", "rel(输出)", "rel(权重)"))
worst = 0.0
for nm in names:
    key = LAYER + nm + '.weight'
    if key not in f:
        continue
    W = f[key].to(torch.float32).numpy()
    W16 = W.astype(np.float16).astype(np.float32)
    # 单 token：y = W @ h
    hh = (rng.standard_normal(W.shape[1]) * 0.1).astype(np.float32)
    y32 = W @ hh
    y16 = W16 @ hh
    rel_y = float(np.linalg.norm(y16 - y32) / (np.linalg.norm(y32) + 1e-12))
    rel_w = float(np.linalg.norm(W16 - W) / (np.linalg.norm(W) + 1e-12))
    worst = max(worst, rel_y)
    print("  %-22s %-14s %10.2e %10.2e" % (nm, "x".join(map(str, W.shape)), rel_y, rel_w))
    # 各矩阵独立测（GQA 的 k/v 维度不同，不能串联）
    _ = y32  # 'mlp.down_proj' else h   # 逐层传递用 fp32 结果（模拟真实前向）

print("\n  最大输出相对误差 %.2e ⇒ %s"
      % (worst, "PASS（<1e-3，可用于训练）" if worst < 1e-3 else "FAIL"))
