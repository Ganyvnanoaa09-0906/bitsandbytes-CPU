# -*- coding: utf-8 -*-
"""kernel_profile.py — 逐 kernel 同步计时：28 层一步里时间和调用次数到底花在哪。

做法：包住模块级的 `sgemm` / `sgemm_batched` 与内核字典 `K[...]`，每次调用后 `finish()`，
按名字累计。**注**：`finish()` 每次会引入开销，所以看**相对占比**而不是绝对时间。
用法：python kernel_profile.py [层数] [T]
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.llama_resident as LR

NL = int(sys.argv[1]) if len(sys.argv) > 1 else 2
T = int(sys.argv[2]) if len(sys.argv) > 2 else 128
MODEL = r"D:\work\llm_env\Qwen3-1.7B"

stats = defaultdict(lambda: [0.0, 0])          # name -> [秒, 次数]


def wrap(orig, name):
    def f(*a, **kw):
        LR.queue.finish()
        t0 = time.perf_counter()
        r = orig(*a, **kw)
        LR.queue.finish()
        s = stats[name]
        s[0] += time.perf_counter() - t0
        s[1] += 1
        return r
    return f


_gs, _gb = LR.sgemm, LR.sgemm_batched
LR.sgemm = wrap(_gs, 'GEMM(sgemm)')
LR.sgemm_batched = wrap(_gb, 'GEMM(batched)')
for _n in list(LR.K.keys()):
    LR.K[_n] = wrap(LR.K[_n], 'K:' + _n)

eng = LR.Engine(MODEL, T, limit_layers=NL, use_half=True)
print("  %d 层 · T=%d · fp16" % (NL, T), flush=True)
rng = np.random.default_rng(0)
ids = rng.integers(0, eng.VOCAB, size=eng.M).astype(np.int64)
targets = np.roll(ids, -1).astype(np.int64)

# 清掉构建期与热身期的统计
stats.clear()
eng.step(ids, 1e-3, targets)
stats.clear()

t0 = time.perf_counter()
eng.step(ids, 1e-3, targets)
total = time.perf_counter() - t0
print("  一步（%d 层）壁钟 **%.2f s**" % (NL, total))

items = sorted(stats.items(), key=lambda kv: -kv[1][0])
meas = sum(v[0] for _k, v in items)
print("\n  %-26s %9s %7s %7s" % ("项目", "秒", "次数", "占比"))
for k, (s, n) in items[:14]:
    print("  %-26s %9.3f %7d %6.1f%%" % (k, s, n, 100 * s / total))
print("  %-26s %9.3f %7s %6.1f%%" % ("[以上合计]", meas, "", 100 * meas / total))
print("  %-26s %9.3f %7s %6.1f%%" % ("[未计时部分=Python/launch]", total - meas, "", 100 * (total - meas) / total))
print("\n  每次 GEMM 平均 %.2f ms"
      % (1000 * stats['GEMM(sgemm)'][0] / max(stats['GEMM(sgemm)'][1], 1)))
