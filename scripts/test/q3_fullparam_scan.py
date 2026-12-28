# -*- coding: utf-8 -*-
"""q3 全参真实模型扫描：把磁盘上已解压的 HF 模型逐个过一遍 q3 quant_base。

- 发现：给若干根目录，找含 config.json + 权重文件的模型目录。
- 分类：quant_meta.json 存在 → 已是 NF4 自定义量化模型（跳过，说明原因）；
        架构含 ForCausalLM/ForConditionalGeneration → 逐个跑 test_q3_fullparam_real.py；
        其他 → 跳过。
- 每个模型 × 每个臂一个子进程（避免内存叠加），结果写到 out-dir/<model>__<arm>.json。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REAL = os.path.join(_HERE, "test_q3_fullparam_real.py")


def discover(roots, depth=2):
    found = []
    seen = set()

    def walk(d, lvl):
        d = os.path.abspath(d)
        if d in seen or lvl > depth:
            return
        seen.add(d)
        if not os.path.isdir(d):
            return
        entries = os.listdir(d)
        cfg = os.path.join(d, "config.json")
        weights = [f for f in entries if f.endswith((".safetensors", ".bin")) or "safetensors" in f]
        if os.path.exists(cfg) and weights:
            found.append(d)
        if lvl < depth:
            for e in entries:
                if os.path.isdir(os.path.join(d, e)) and not e.startswith("."):
                    walk(os.path.join(d, e), lvl + 1)

    for r in roots:
        walk(r, 0)
    return found


def classify(d):
    files = os.listdir(d)
    if "quant_meta.json" in files:
        return "nf4-custom", "already NF4 quantised (custom layout) — not a q3 full-param target"
    try:
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    except Exception as e:
        return "unknown", "config unreadable: %s" % e
    arch = cfg.get("architectures") or []
    mt = cfg.get("model_type", "")
    if any("ForCausalLM" in a or "ForConditionalGeneration" in a for a in arch):
        return "causal_lm", "%s / %s" % (mt, ",".join(arch))
    return "other", "%s / %s" % (mt, ",".join(arch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", default=r"D:\deepsleep\models;D:\deepsleep\_test\models;D:\deepsleep\qwen3-1.7B")
    ap.add_argument("--arms", default="none,codes_ef")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--code-lr", type=float, default=0.02)
    ap.add_argument("--train-mode", default="fixed")
    ap.add_argument("--eval-batches", type=int, default=1)
    ap.add_argument("--out-dir", default=r"D:\work\_igpu_train\q3_scan")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    roots = [x for x in a.roots.split(";") if x]
    skip = [x for x in a.skip.split(";") if x]
    models = discover(roots)
    print("discovered %d model dirs:" % len(models), flush=True)
    plan = []
    for d in models:
        kind, note = classify(d)
        name = os.path.basename(d.rstrip("\\/")) + "__" + str(abs(hash(d)) % 10000)
        print("  %-70s %-10s %s" % (d, kind, note), flush=True)
        plan.append((d, kind, note, name))

    results = []
    for d, kind, note, name in plan:
        if kind != "causal_lm" or any(s in d for s in skip):
            results.append(dict(model=d, kind=kind, note=note, skipped=True))
            continue
        for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
            tag = "%s__%s" % (name, arm)
            out = os.path.join(a.out_dir, tag + ".json")
            log = os.path.join(a.out_dir, tag + ".log")
            if os.path.exists(out):
                print("  [skip existing] %s" % out, flush=True)
                results.append(dict(model=d, kind=kind, arm=arm, json=out, note=note, skipped=False))
                continue
            cmd = [sys.executable, _REAL, "--model", d, "--ste-mode", arm,
                   "--steps", str(a.steps), "--seq", str(a.seq), "--lr", str(a.lr),
                   "--code-lr", str(a.code_lr), "--train-mode", a.train_mode,
                   "--eval-batches", str(a.eval_batches), "--json", out]
            env = dict(os.environ)
            env["PYTHONPATH"] = os.path.abspath(os.path.join(_HERE, "..", ".."))
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            print("  [run] %s %s step=%d seq=%d lr=%g code_lr=%g" %
                  (os.path.basename(d), arm, a.steps, a.seq, a.lr, a.code_lr), flush=True)
            t0 = time.time()
            with open(log, "w", encoding="utf-8", errors="replace") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            dt = time.time() - t0
            print("  [done] rc=%d %.1fs" % (rc, dt), flush=True)
            results.append(dict(model=d, kind=kind, arm=arm, json=out, log=log,
                                rc=rc, wall_s=round(dt, 1), note=note, skipped=False))
            with open(os.path.join(a.out_dir, "scan_summary.json"), "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)

    print("\n== summary ==", flush=True)
    for r in results:
        if r.get("skipped"):
            print("  SKIP %s (%s)" % (r["model"], r["kind"]))
            continue
        try:
            j = json.load(open(r["json"], encoding="utf-8"))
            print("  %-28s %-9s rc=%d | fp32 %.4f -> q3 %.4f -> trained %.4f | moved %.4f | w %.0f MB | %s ms/step"
                  % (os.path.basename(r["model"]), r["arm"], r["rc"], j["fp32_loss"], j["q_loss"],
                     j["after_loss"], j["code_flip_frac"], j["wbytes"] / 1e6, j["ms_per_step"][:3]))
        except Exception as e:
            print("  %-28s %-9s rc=%d FAILED (%s)" % (os.path.basename(r["model"]), r["arm"], r["rc"], e))


if __name__ == "__main__":
    main()
