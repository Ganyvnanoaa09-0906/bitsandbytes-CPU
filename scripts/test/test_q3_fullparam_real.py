# -*- coding: utf-8 -*-
"""q3 全参（quant_base + q3，码字可学 STE 模式）在真实 HF 模型上的冒烟测试。

流程：加载模型(fp32) → 语料 eval loss(fp32) → apply_method(model, "quant_base",
quant_dtype="q3", ste_mode=...) → eval loss(量化后) → N 步训练（AdamW 更新所有
requires_grad；codes/codes_ef 额外在 backward 后调 step_codes(code_lr)）→ 末次 eval。

报：loss 曲线、量化前后 eval、步时、RSS、量化/训练态/优化器字节、码字翻转比例。
用法：
  py -3.11 scripts/test/test_q3_fullparam_real.py --model D:\deepsleep\_test\models\deepseek-coder-1.3b-base --ste-mode codes --steps 5 --seq 64 --lr 1e-4 --code-lr 1.0 --json out.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch

from scripts.lib.peft_backends import apply_method
from bitsandbytes import q3bit


def log(msg):
    print(msg, flush=True)


def rss():
    try:
        import psutil
        i = psutil.Process().memory_info()
        return i.rss / 1e9, (getattr(i, "peak_wset", None) or i.rss) / 1e9
    except Exception:
        return float("nan"), float("nan")


def load_corpus():
    paths = [
        os.path.join(_ROOT, "bitsandbytes", "README.md"),
        os.path.join(_ROOT, "bitsandbytes", "docs_cpu", "QUICKSTART.md"),
        os.path.join(_ROOT, "bitsandbytes", "docs_cpu", "TECHNICAL_GUIDE.md"),
        os.path.join(_ROOT, "README.md"),
        r"D:\work\research\CPU_FORGE_TECHNICAL_PAPER.md",
    ]
    chunks = []
    for p in paths:
        try:
            chunks.append(open(p, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    return "\n\n".join(chunks)[:3_000_000]


def make_batches(tok, text, seq, count, seed, fallback_vocab=1024):
    ids = tok(text, return_tensors="np", add_special_tokens=False)["input_ids"].reshape(-1)
    if len(ids) < seq + 2:
        rng0 = np.random.default_rng(seed + 7)
        ids = rng0.integers(0, max(2, fallback_vocab), size=seq * 64 + 1024).astype(np.int64)
    rng = np.random.default_rng(seed)
    max_start = max(1, len(ids) - seq - 2)
    out = []
    for _ in range(count):
        s = int(rng.integers(0, max_start))
        chunk = ids[s:s + seq + 1].astype(np.int64)
        out.append(torch.from_numpy(chunk).unsqueeze(0))
    return out


def loss_on(model, batches, limit=4):
    model.eval()
    vals = []
    with torch.no_grad():
        for b in batches[:limit]:
            out = model(input_ids=b[:, :-1], labels=b[:, :-1], use_cache=False)
            vals.append(float(out.loss))
    model.train()
    return float(np.mean(vals))


def layer_codes_u8(m):
    """本层当前码字，uint8 一维（不转 long，省内存）。"""
    n = m.out_features * m.in_features
    nb = m.scale.numel()
    b = m.blocksize
    if m.ste_mode in ("latent", "latent_fp16"):
        lat = m.latent.detach().float().reshape(-1)
        pad = nb * b - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        step = (m.scale.detach().float().reshape(-1) / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, b) / step.unsqueeze(1) + 3.5).clamp(0, 7).to(torch.uint8)
        return q.reshape(-1)[:n]
    return q3bit.unpack_3bit(m.wq, b).reshape(-1)[:n]


def opt_state_bytes(opt):
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ste-mode", default="codes",
                    choices=["none", "latent", "latent_fp16", "codes", "codes_ef"])
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--code-lr", type=float, default=1.0)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--eval-batches", type=int, default=2)
    ap.add_argument("--train-mode", default="stream", choices=["stream", "fixed"])
    ap.add_argument("--skip-lm-head", action="store_true")
    ap.add_argument("--freeze-embed", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from transformers import AutoTokenizer, AutoModelForCausalLM

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            a.model, torch_dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=True)
    model.config.use_cache = False
    total = sum(p.numel() for p in model.parameters())
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    log("model %s | %.3f B params | class %s | load %.1fs | RSS %.2f GB"
        % (a.model, total / 1e9, type(model).__name__, time.perf_counter() - t0, rss()[0]))

    text = load_corpus()
    train = make_batches(tok, text, a.seq, a.steps + 4, seed=1)
    evals = make_batches(tok, text, a.seq, max(1, a.eval_batches), seed=99)
    log("eval batches %d seq %d" % (len(evals), a.seq))

    model.eval()
    fp32_loss = loss_on(model, evals, limit=a.eval_batches)
    log("[fp32] eval loss %.4f | RSS %.2f GB (peak %.2f)" % (fp32_loss, *rss()))

    t1 = time.perf_counter()
    if a.ste_mode != "none" or True:
        info = apply_method(model, "quant_base", quant_dtype="q3",
                            ste_mode=None if a.ste_mode == "none" else a.ste_mode,
                            skip_names=("lm_head",) if a.skip_lm_head else ())
    gc.collect()
    qlayers = [m for m in model.modules() if hasattr(m, "quant_weight_bytes")]
    qbytes = sum(m.quant_weight_bytes() for m in qlayers)
    sbytes = sum(m.training_state_bytes() for m in qlayers)
    hist0 = torch.zeros(8, dtype=torch.int64)
    total_codes = 0
    for m in qlayers:
        c0 = layer_codes_u8(m)
        hist0 += torch.bincount(c0.to(torch.int64), minlength=8)
        total_codes += int(c0.numel())
    del c0
    if a.freeze_embed:
        for p in model.parameters():
            p.requires_grad_(False)
        for m in qlayers:
            for p in m.parameters():
                p.requires_grad_(True)
    log("[convert] %d quant layers | wbytes %.1f MB | extra %.1f MB | %.1fs | RSS %.2f GB (peak %.2f)"
        % (len(qlayers), qbytes / 1e6, sbytes / 1e6, time.perf_counter() - t1, *rss()))

    model.eval()
    q_loss = loss_on(model, evals, limit=a.eval_batches)
    log("[q3 %s] eval after convert %.4f (damage %+.4f)" % (a.ste_mode, q_loss, q_loss - fp32_loss))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pg = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pg, lr=a.lr, eps=a.adam_eps)
    model.train()
    losses, times, flips = [], [], 0
    flips_steps = []
    parts = {"fwd": 0.0, "bwd": 0.0, "code": 0.0, "opt": 0.0}
    for step in range(a.steps):
        b = train[0] if a.train_mode == "fixed" else train[step]
        t2 = time.perf_counter()
        out = model(input_ids=b[:, :-1], labels=b[:, :-1], use_cache=False)
        loss = out.loss
        t3 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t4 = time.perf_counter()
        if a.ste_mode in ("codes", "codes_ef"):
            if step == 0:
                with torch.no_grad():
                    for m in (qlayers[0], qlayers[len(qlayers) // 2], qlayers[-1]):
                        n = m.out_features * m.in_features
                        g = m._gw.detach().reshape(-1)[:n].abs()
                        am = m.scale.detach().reshape(-1).float().repeat_interleave(m.blocksize)[:n]
                        st = (am / 3.5).clamp_min(1e-12)
                        u = g / st
                        log("  [grad] %dx%d mean|g| %.3e mean(|g|/step) %.3e max %.3e -> mean|u|@code_lr %.1e = %.3e"
                            % (m.out_features, m.in_features, float(g.mean()), float(u.mean()),
                               float(u.max()), a.code_lr, float(u.mean()) * a.code_lr))
                        del g, am, st, u
            fstep = 0
            for m in qlayers:
                fstep += m.step_codes(a.code_lr)
            flips += fstep
            flips_steps.append(fstep)
        t5 = time.perf_counter()
        opt.step()
        t6 = time.perf_counter()
        dt = time.perf_counter() - t2
        parts["fwd"] += t3 - t2
        parts["bwd"] += t4 - t3
        parts["code"] += t5 - t4
        parts["opt"] += t6 - t5
        losses.append(float(loss))
        times.append(dt)
        log("  step %d | loss %.4f | %.1fs (fwd %.1f bwd %.1f code %.1f opt %.1f) | RSS %.2f (peak %.2f)"
            % (step + 1, losses[-1], dt, t3 - t2, t4 - t3, t5 - t4, t6 - t5, *rss()))

    model.eval()
    after = loss_on(model, evals, limit=a.eval_batches)
    hist = torch.zeros(8, dtype=torch.int64)
    for m in qlayers:
        c1 = layer_codes_u8(m)
        hist += torch.bincount(c1.to(torch.int64), minlength=8)
    moved = flips / max(1, total_codes)
    hist = hist.tolist()
    osb = opt_state_bytes(opt)
    res = dict(model=a.model, ste_mode=a.ste_mode, steps=a.steps, seq=a.seq, batch=a.batch,
               lr=a.lr, code_lr=a.code_lr, params=total, trainable=trainable,
               train_mode=a.train_mode,
               qlayers=len(qlayers), wbytes=qbytes, extra_bytes=sbytes, opt_bytes=osb,
               fp32_loss=fp32_loss, q_loss=q_loss, after_loss=after,
               losses=losses, ms_per_step=[round(t * 1e3, 1) for t in times],
               parts_s={k: round(v, 2) for k, v in parts.items()},
               code_flip_frac=moved, code_hist=hist, hist0=hist0.tolist(),
               flips=flips, flips_steps=flips_steps, total_codes=total_codes, rss=rss())
    log("RESULT fp32 %.4f -> q3 %.4f -> trained %.4f | moved %.3f | w %.1f MB extra %.1f MB opt %.1f MB"
        % (fp32_loss, q_loss, after, moved, qbytes / 1e6, sbytes / 1e6, osb / 1e6))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        log("saved " + a.json)


if __name__ == "__main__":
    main()
