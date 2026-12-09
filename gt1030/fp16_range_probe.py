# -*- coding: utf-8 -*-
"""fp16_range_probe.py — §7.122 走 fp16 权重存储的**唯一前提**：权重是否落在 fp16 可表示范围内。

fp16：正规数范围 [6.10e-5, 65504]，最大 65504。bf16/fp32 的指数范围更宽，
所以必须确认没有 |w| > 65504（上溢成 inf）或 0 < |w| < 6.1e-5（退化到 subnormal，精度骤降）。

逐个分片流式扫描（不整模型常驻），输出每个张量的 min/max |w| 与越界计数。
"""
from __future__ import annotations

import glob
import sys

import torch
from safetensors.torch import load_file

FP16_MAX = 65504.0
FP16_MIN_NORMAL = 6.103515625e-05

pat = sys.argv[1] if len(sys.argv) > 1 else r"D:\work\llm_env\Qwen3-1.7B\model-*.safetensors"
files = sorted(glob.glob(pat))
print("  扫描 %d 个分片" % len(files))

tot_elems = 0
worst_over = []
worst_under = 0
gmax = 0.0
gmin = float("inf")
for fn in files:
    f = load_file(fn)
    for k, w in f.items():
        if w.ndim < 1:
            continue
        a = w.to(torch.float32).abs()
        mx = float(a.max())
        nz = a[a > 0]
        mn = float(nz.min()) if nz.numel() else 0.0
        n_over = int((a > FP16_MAX).sum())
        n_under = int(((a > 0) & (a < FP16_MIN_NORMAL)).sum())
        tot_elems += a.numel()
        gmax = max(gmax, mx)
        gmin = min(gmin, mn)
        if n_over:
            worst_over.append((k, mx, n_over))
        worst_under += n_under
    del f

print("  总元素 %.2f B" % (tot_elems / 1e9))
print("  全局 |w| 范围：**%.3e ~ %.3e**" % (gmin, gmax))
print("  fp16 上限 %.0f ⇒ 上溢元素 **%d 个**；小于 fp16 最小正规数 %.2e 的元素 **%d 个**"
      % (FP16_MAX, sum(x[2] for x in worst_over), FP16_MIN_NORMAL, worst_under))
if worst_over:
    print("  上溢张量（前 5）：")
    for k, mx, n in sorted(worst_over, key=lambda x: -x[2])[:5]:
        print("    %-46s max %.3e · 越界 %d" % (k[-46:], mx, n))
verdict = "✅ fp16 安全" if (not worst_over and worst_under == 0) else "⚠ 有越界，需特殊处理"
print("  **判定：%s**" % verdict)
