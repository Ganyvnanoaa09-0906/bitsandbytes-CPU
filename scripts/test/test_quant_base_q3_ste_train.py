# -*- coding: utf-8 -*-
"""q3 全参（码字可学）ToyLM 冒烟对照。

对照臂（同一数据/初始化/步数）：
  fp32                 全 fp32 + AdamW（参考上界）
  fp32_sgd             全 fp32 + SGD（给 codes 模式的同优化器参照）
  q3                   旧行为：只学 scale（LSQ）
  q3_ste_latent        码字可学：fp32 影子权重 + STE（前向量化码字，反向直通 latent）
  q3_ste_latent_fp16   同上，影子为 fp16（权重大约 fp32 的一半）
  q3_ste_codes         无影子：按梯度对 3-bit 码字做随机舍入更新（SGD，无额外状态）
  q3_ste_codes_ef      无影子：码字更新 + fp16 误差反馈残差

指标：loss 曲线、训练后码字变化比例、可训练参数、权重字节、额外训练态字节、
优化器状态字节、ms/step。

用法：
  py -3.11 scripts/test/test_quant_base_q3_ste_train.py --steps 30
  py -3.11 scripts/test/test_quant_base_q3_ste_train.py --arms q3_ste_codes --code-lr 0.01 --steps 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn

from scripts.lib.peft_backends import apply_method
from bitsandbytes import q3bit


class ToyLM(nn.Module):
    def __init__(self, vocab=128, d=128, n_layer=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(n_layer)]
        )
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = h + b(h)
        return self.lm_head(h)


def make_batch(gen, B=16, T=32, vocab=128):
    x = torch.randint(0, vocab, (B, T), generator=gen)
    y = (x * 7 + 3) % vocab
    return x, y


_APPLY = {
    "q3": dict(quant_dtype="q3", ste_mode=None),
    "q3_ste_latent": dict(quant_dtype="q3", ste_mode="latent"),
    "q3_ste_latent_fp16": dict(quant_dtype="q3", ste_mode="latent_fp16"),
    "q3_ste_codes": dict(quant_dtype="q3", ste_mode="codes"),
    "q3_ste_codes_ef": dict(quant_dtype="q3", ste_mode="codes_ef"),
}
_CODES = ("q3_ste_codes", "q3_ste_codes_ef")
_LATENT_MODES = ("latent", "latent_fp16")


def _layer_codes(m):
    """当前这一步的 3-bit 码字（flat long），latent 模式由 latent 现算。"""
    n = m.out_features * m.in_features
    nb = m.scale.numel()
    b = m.blocksize
    if m.ste_mode in _LATENT_MODES:
        lat = m.latent.detach().float().reshape(-1)
        pad = nb * b - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        step = (m.scale.detach().float().reshape(-1) / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, b) / step.unsqueeze(1) + 3.5).clamp(0, 7).long()
        return q.reshape(-1)[:n]
    return q3bit.unpack_3bit(m.wq, b).reshape(-1).long()[:n]


def _opt_state_bytes(opt):
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


def evaluate(model, n_batches=16, seed=999, vocab=128):
    eg = torch.Generator().manual_seed(seed)
    model.eval()
    tot = 0.0
    lossf = nn.CrossEntropyLoss()
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = make_batch(eg, vocab=vocab)
            lg = model(x)
            tot += float(lossf(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)))
    model.train()
    return tot / n_batches


def _code_hist(model):
    qlayers = [m for m in model.modules() if hasattr(m, "quant_weight_bytes")]
    if not qlayers:
        return None
    c = torch.cat([_layer_codes(m) for m in qlayers])
    hist = torch.bincount(c.clamp(0, 7), minlength=8).tolist()
    return dict(hist=hist, sat_frac=float(((c == 0) | (c == 7)).float().mean()),
                distinct=int((torch.tensor(hist) > 0).sum()))


def run(arm, steps=30, lr=1e-3, code_lr=0.0, seed=0, log_every=0, eval_batches=16,
        adam_eps=1e-8, vocab=128, d=128, n_layer=2):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1234)
    model = ToyLM(vocab=vocab, d=d, n_layer=n_layer)
    quant = arm in _APPLY
    if quant:
        apply_method(model, "quant_base", **_APPLY[arm])
        qlayers = [m for m in model.modules() if hasattr(m, "quant_weight_bytes")]
        qbytes = sum(m.quant_weight_bytes() for m in qlayers)
        sbytes = sum(m.training_state_bytes() for m in qlayers)
        codes0 = torch.cat([_layer_codes(m) for m in qlayers])
        ncodes = int(codes0.numel())
    else:
        qlayers = []
        qbytes = sum(p.numel() * p.element_size() for p in model.parameters())
        sbytes = 0
        codes0 = None
        ncodes = 0

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = sum(p.numel() for p in model.parameters())
    pg = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.SGD(pg, lr=lr) if arm == "fp32_sgd"
           else torch.optim.AdamW(pg, lr=lr, eps=adam_eps))
    lossf = nn.CrossEntropyLoss()
    ev0 = evaluate(model, eval_batches, vocab=vocab)

    losses, times = [], []
    flips = 0
    for step in range(steps):
        x, y = make_batch(g, vocab=vocab)
        t0 = time.perf_counter()
        logits = model(x)
        loss = lossf(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if arm in _CODES:
            for m in qlayers:
                flips += m.step_codes(code_lr)
        opt.step()
        times.append(time.perf_counter() - t0)
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print("    %-20s step %4d loss %.4f" % (arm, step + 1, losses[-1]), flush=True)

    if quant:
        codes1 = torch.cat([_layer_codes(m) for m in qlayers])
        moved = float((codes1 != codes0).float().mean())
    else:
        moved = 0.0
    ev1 = evaluate(model, eval_batches, vocab=vocab)
    hist = _code_hist(model)
    times_sorted = sorted(times)
    # 量化臂：qbytes 已含 scale（+码字）；latent/res 在 sbytes；bias/embed 等其余可训练参数另算
    qparam_ids = set()
    for m in qlayers:
        qparam_ids.add(id(m.scale))
        if m.ste_mode in _LATENT_MODES:
            qparam_ids.add(id(m.latent))
    param_extra = (sum(p.numel() * p.element_size() for p in model.parameters()
                       if p.requires_grad and id(p) not in qparam_ids) if quant else 0)
    return dict(
        arm=arm, steps=steps, lr=lr, code_lr=code_lr, seed=seed,
        loss0=losses[0], loss_end=losses[-1], loss_min=min(losses),
        losses=losses,
        ms_per_step=sum(times) / len(times) * 1e3,
        ms_median=times_sorted[len(times_sorted) // 2] * 1e3,
        trainable=trainable, total_params=params,
        weight_bytes=qbytes, train_state_bytes=sbytes, opt_state_bytes=_opt_state_bytes(opt),
        num_codes=ncodes, code_flip_frac=moved, code_flips_total=flips,
        active_bytes_after=qbytes + sbytes + _opt_state_bytes(opt) + param_extra,
        eval0=ev0, eval_end=ev1, code_hist=hist,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="fp32,fp32_sgd,q3,q3_ste_latent,q3_ste_latent_fp16,"
                                     "q3_ste_codes,q3_ste_codes_ef")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--code-lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", default="")
    ap.add_argument("--loss-every", type=int, default=0)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--vocab", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rows = []
    for arm in [s.strip() for s in a.arms.split(",") if s.strip()]:
        if arm.startswith("q3_ste_codes") and a.code_lr <= 0:
            print("skip %s (code_lr<=0)" % arm)
            continue
        r = run(arm, steps=a.steps, lr=a.lr, code_lr=a.code_lr, seed=a.seed,
                log_every=a.loss_every, eval_batches=a.eval_batches, adam_eps=a.adam_eps,
                vocab=a.vocab, d=a.d, n_layer=a.layers)
        rows.append(r)
        print("  %-20s loss %.4f -> %.4f | eval %.4f -> %.4f | %.2f ms/step  trainable %7d  "
              "wbytes %8d  extra %8d  opt %8d  active %8d  codes %8d moved %.3f"
              % (arm, r["loss0"], r["loss_end"], r["eval0"], r["eval_end"], r["ms_per_step"],
                 r["trainable"], r["weight_bytes"], r["train_state_bytes"],
                 r["opt_state_bytes"], r["active_bytes_after"], r["num_codes"],
                 r["code_flip_frac"]), flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        print("saved", a.json)
