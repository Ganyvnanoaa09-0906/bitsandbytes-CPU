# -*- coding: utf-8 -*-
"""probe_step_profile.py — 一步训练的分段耗时（AR_PROF=1 生效时），用于定位"非矩阵乘"开销。

段名：attn_fwd / mlp_fwd / mlp_bwd / attn_bwd（每层累加），opt 由 opt_step 单独量。
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.ar_v2_multi as MM

CKPT = r"F:\weibo_cos\_from76000\ckpt_76400.pt"
TOKENS = r"F:\weibo_cos\tokens_32x32_weibo.pt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-7)
    a = ap.parse_args()
    os.environ.setdefault("AR_DYN_SCALE", "1")
    os.environ.setdefault("AR_DYN_INIT", "1024")
    os.environ.setdefault("AR_ARENA_MB", "3100")
    if not MM.PROF_ON:
        print("  需要 AR_PROF=1 才有分段数据")
        return 1

    toks = torch.load(TOKENS, map_location="cpu", weights_only=False)
    toks = toks.numpy() if torch.is_tensor(toks) else np.asarray(toks)
    toks = np.ascontiguousarray(toks[:, : MM.T])
    model = MM.Model(CKPT)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(toks))
    pos = 0

    totals = {"fwd": [], "bwd": [], "opt": []}
    snap = None
    for st in range(1, a.warmup + a.steps + 1):
        if pos + MM.B > len(order):
            order = rng.permutation(len(toks))
            pos = 0
        idx = order[pos:pos + MM.B]
        pos += MM.B
        tokens = np.ascontiguousarray(toks[idx].astype(np.int64))
        MM.PROF.clear()          # 每步从零开始累加，避免把热身算进来
        t0 = time.perf_counter()
        model.forward(tokens)
        t1 = time.perf_counter()
        model.backward(tokens)
        t2 = time.perf_counter()
        model.opt_step(a.lr, st)
        t3 = time.perf_counter()
        if st > a.warmup:
            totals["fwd"].append(t1 - t0)
            totals["bwd"].append(t2 - t1)
            totals["opt"].append(t3 - t2)
            snap = dict(MM.PROF)
    after = snap or {}
    step_total = statistics.median(totals["fwd"]) + statistics.median(totals["bwd"]) + statistics.median(totals["opt"])
    print("  每步总计 %.3f s（fwd %.3f / bwd %.3f / opt %.3f）"
          % (step_total, statistics.median(totals["fwd"]),
             statistics.median(totals["bwd"]), statistics.median(totals["opt"])))
    print("  %-10s %8s %8s" % ("段", "耗时(s)", "占比"))
    acc = 0.0
    for k, v in sorted(after.items(), key=lambda kv: -kv[1]):
        acc += v
        print("  %-10s %8.3f %7.1f%%" % (k, v, 100 * v / step_total))
    other = step_total - acc
    print("  %-10s %8.3f %7.1f%%" % ("其他", other, 100 * other / step_total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
