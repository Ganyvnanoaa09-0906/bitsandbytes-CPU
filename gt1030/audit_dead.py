# -*- coding: utf-8 -*-
"""audit_dead.py — 扫 gt1030/ 下"定义了但没人调用"的内核与函数。

判据：名字在**其它行**里出现的次数（排除定义行 / 内核清单字符串本身）。
对内核：`__kernel void NAME` 的定义不算调用；`k['NAME']` 或清单里出现算"被注册"，
但只有 `k['NAME'](...)` 这种带括号调用才算"真被用"。
"""
from __future__ import annotations

import io
import re
from collections import defaultdict

files = [r"gt1030\sd_fp32.py", r"gt1030\sd_fp32_modules.py", r"gt1030\sd_fp32_resblock.py",
         r"gt1030\sd_fp32_attn.py", r"gt1030\sd_fp32_unet.py", r"gt1030\sd_fp32_adam2.py",
         r"gt1030\sd_fp32_adam.py", r"gt1030\sd_fp32_adam_half.py", r"gt1030/sd_fp32_convh.py",
         r"gt1030\sd_fp32_ckpt.py", r"gt1030\sd_fp32_flash.py"]
src = {}
for f in files:
    try:
        src[f] = io.open(r"D:\work\bitsandbytes-CPU" + "\\" + f, encoding="utf-8").read()
    except FileNotFoundError:
        pass

all_text = "\n".join(src.values())


def calls(name):
    return len(re.findall(r"\[\s*['\"]" + re.escape(name) + r"['\"]\s*\]\s*\(", all_text))


def refs(name):
    return len(re.findall(re.escape(name), all_text))


print("=== 内核：定义了但从未被 k['name'](...) 调用 ===")
dead_k = []
for f, t in src.items():
    for m in re.finditer(r"__kernel void (\w+)\(", t):
        n = m.group(1)
        c = calls(n)
        if c == 0:
            dead_k.append((n, f, refs(n)))
for n, f, r in sorted(dead_k, key=lambda x: -x[2]):
    print("  %-28s %-32s 名字总出现 %d 次（只有定义/清单）" % (n, f.split("\\")[-1], r))
print("  合计 %d 个内核未被调用" % len(dead_k))

print("\n=== 函数/类：定义了但除定义外几乎无引用 ===")
dead_f = []
for f, t in src.items():
    for m in re.finditer(r"^(?:    )?def (\w+)\(|^class (\w+)", t, re.M):
        n = m.group(1) or m.group(2)
        if n is None or n.startswith("_"):
            continue
        r = refs(n)
        if r <= 1:
            dead_f.append((n, f, r))
for n, f, r in sorted(dead_f, key=lambda x: x[1]):
    print("  %-30s %-32s 引用 %d 次" % (n, f.split("\\")[-1], r))
print("  合计 %d 个函数/类疑似未被使用" % len(dead_f))
