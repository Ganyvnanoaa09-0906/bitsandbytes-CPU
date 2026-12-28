"""q3 全参（量化基座直接训练 + LSQ）冒烟：能不能训、省多少、多快。

quant_base 现在多了 q3 一档：权重存成 q3bit 的 3-bit 块（3 字节/8 权重 + 每 64 个一个
fp32 absmax），没有码本，没有 fp32 master；梯度只流进 absmax（LSQ）。

对照：fp32 全参  vs  quant_base(q3)  vs  quant_base(8bit)（老档，做参照）。
不追精度——只回答「跑不跑得通、掉不掉点、省多少、多快」。

用法：py -3.11 scripts/test/test_quant_base_q3_train.py
"""
from __future__ import annotations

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
    # 有结构的数据：下一个 token = (tok*7 + 3) % vocab —— 学得到就有 loss 下降
    x = torch.randint(0, vocab, (B, T), generator=gen)
    y = (x * 7 + 3) % vocab
    return x, y


def run(mode, steps=30, lr=1e-3):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1234)
    model = ToyLM()
    if mode != "fp32":
        info = apply_method(model, "quant_base", quant_dtype=mode)
        qbytes = sum(
            m.quant_weight_bytes() for m in model.modules() if hasattr(m, "quant_weight_bytes")
        )
    else:
        qbytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    lossf = nn.CrossEntropyLoss()

    losses, times = [], []
    for step in range(steps):
        x, y = make_batch(g)
        t0 = time.perf_counter()
        logits = model(x)
        loss = lossf(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t0)
        losses.append(float(loss))
    return dict(mode=mode, loss0=losses[0], loss_end=losses[-1], ms=sum(times) / len(times) * 1e3,
                trainable=trainable, params=params, weight_bytes=qbytes)


if __name__ == "__main__":
    torch.set_num_threads(4)
    print("q3 全参（quant_base + LSQ）训练冒烟 · ToyLM(vocab=128,d=128,2层)")
    rows = []
    for mode in ("fp32", "8bit", "q3", "q2"):
        rows.append(run(mode))
    print()
    print("  %-6s %10s %10s %10s %12s %14s" % ("mode", "loss0", "loss30", "ms/step", "trainable", "weight MB"))
    for r in rows:
        print("  %-6s %10.4f %10.4f %10.2f %12d %14.2f"
              % (r["mode"], r["loss0"], r["loss_end"], r["ms"], r["trainable"], r["weight_bytes"] / 1e6))
    print()
    for r in rows[1:]:
        print("  %-6s vs fp32: weight %.2fx smaller, step %.2fx" % (
            r["mode"], rows[0]["weight_bytes"] / r["weight_bytes"], r["ms"] / rows[0]["ms"]))
