# -*- coding: utf-8 -*-
"""q3 全参 STE 矩阵驱动：多 seed / 多步数 / 不同模型尺寸。

用法：
  py -3.11 scripts/test/q3_ste_matrix.py --steps 30 --seeds 0,1,2
  py -3.11 scripts/test/q3_ste_matrix.py --steps 100 --arms fp32,q3,q3_ste_latent,q3_ste_codes,q3_ste_codes_ef,fp32_sgd
  py -3.11 scripts/test/q3_ste_matrix.py --steps 50 --d 256 --layers 3 --vocab 128
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if os.path.abspath(os.path.join(_HERE, "..", "..")) not in sys.path:
    sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

import torch

from test_quant_base_q3_ste_train import run

# 每臂的推荐配置（lr 为 AdamW 的 lr；codes 模式另有 code_lr 作为码字 SGD 步长）
CONFIGS = {
    "fp32": dict(lr=1e-3),
    "fp32_sgd": dict(lr=1.0),
    "q3": dict(lr=1e-3),
    "q3_ste_latent": dict(lr=1e-3),
    "q3_ste_latent_fp16": dict(lr=1e-3, adam_eps=1e-4),
    "q3_ste_codes": dict(lr=1e-3, code_lr=1.0),
    "q3_ste_codes_ef": dict(lr=1e-3, code_lr=1.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="fp32,fp32_sgd,q3,q3_ste_latent,q3_ste_latent_fp16,"
                                     "q3_ste_codes,q3_ste_codes_ef")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    rows = []
    for arm in arms:
        cfg = CONFIGS[arm]
        for seed in seeds:
            r = run(arm, steps=a.steps, seed=seed, vocab=a.vocab, d=a.d,
                    n_layer=a.layers, eval_batches=16, **cfg)
            rows.append(r)
            print("  %-20s seed %d | loss %.4f->%.4f eval %.4f->%.4f | %.1f ms | active %8d | moved %.3f%s"
                  % (arm, seed, r["loss0"], r["loss_end"], r["eval0"], r["eval_end"],
                     r["ms_per_step"], r["active_bytes_after"], r["code_flip_frac"],
                     "" if arm != "q3_ste_latent_fp16" else " (eps=%g)" % cfg.get("adam_eps", 1e-8)),
                  flush=True)
    # aggregate means across seeds per arm
    print("\n== mean over seeds ==")
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        print("  %-20s eval %.4f (min %.4f max %.4f) loss %.4f | active %8d | moved %.3f"
              % (arm,
                 sum(r["eval_end"] for r in rs) / len(rs),
                 min(r["eval_end"] for r in rs), max(r["eval_end"] for r in rs),
                 sum(r["loss_end"] for r in rs) / len(rs),
                 rs[0]["active_bytes_after"],
                 sum(r["code_flip_frac"] for r in rs) / len(rs)))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
