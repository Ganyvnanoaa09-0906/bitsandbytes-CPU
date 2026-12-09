# -*- coding: utf-8 -*-
"""bench_cpu_step.py — 同一份 30.5M AR 权重在 CPU(torch fp32) 上的训练步基线。

与 gt1030/bench_step_breakdown.py 同模型同形状（d=512, 10 层, GQA 8/4 头, head_dim 64,
GEGLU MLP, T=1024, B=2），便于直接对比"核显 vs CPU 每步"。
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT = r"F:\weibo_cos\_from76000\ckpt_76400.pt"
TOKENS = r"F:\weibo_cos\tokens_32x32_weibo.pt"


class Block(nn.Module):
    def __init__(self, sd, p):
        super().__init__()
        self.q = nn.Linear(512, 512, bias=False)
        self.k = nn.Linear(512, 256, bias=False)
        self.v = nn.Linear(512, 256, bias=False)
        self.o = nn.Linear(512, 512, bias=False)
        self.w12 = nn.Linear(512, 2736, bias=False)
        self.w3 = nn.Linear(1368, 512, bias=False)
        self.ln1 = nn.Parameter(sd[p + "ln1.w"].float().clone())
        self.ln2 = nn.Parameter(sd[p + "ln2.w"].float().clone())
        with torch.no_grad():
            # ckpt 里就是 (out, in) 布局，直接拷
            self.q.weight.copy_(sd[p + "attn.q.weight"].float())
            self.k.weight.copy_(sd[p + "attn.k.weight"].float())
            self.v.weight.copy_(sd[p + "attn.v.weight"].float())
            self.o.weight.copy_(sd[p + "attn.o.weight"].float())
            self.w12.weight.copy_(sd[p + "mlp.w12.weight"].float())
            self.w3.weight.copy_(sd[p + "mlp.w3.weight"].float())

    def forward(self, x):
        B, T, D = x.shape
        h = F.rms_norm(x, (D,), self.ln1, 1e-6)
        q = self.q(h).view(B, T, 8, 64).transpose(1, 2)
        k = self.k(h).view(B, T, 4, 64).transpose(1, 2)
        v = self.v(h).view(B, T, 4, 64).transpose(1, 2)
        k = k.repeat_interleave(2, dim=1)
        v = v.repeat_interleave(2, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.o(a)
        h = F.rms_norm(x, (D,), self.ln2, 1e-6)
        g, u = self.w12(h).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ck["model"]
    toks = torch.load(TOKENS, map_location="cpu", weights_only=False)
    toks = toks[:, :1024] if toks.dim() == 2 else toks
    n_img = toks.shape[0]
    rng = torch.Generator().manual_seed(0)

    emb = nn.Parameter(sd["token_emb.weight"].float().clone())
    row_emb = sd["row_emb"].float()
    col_emb = sd["col_emb"].float()
    # 32x32 网格的二维位置嵌入
    _r = torch.arange(1024) // 32
    _c = torch.arange(1024) % 32
    pos = (row_emb[_r] + col_emb[_c])
    blocks = nn.ModuleList([Block(sd, "blocks.%d." % i) for i in range(10)])
    head = nn.Linear(512, 1024, bias=False)
    with torch.no_grad():
        head.weight.copy_(sd["token_emb.weight"].float())

    params = [emb, head.weight] + [p for b in blocks for p in b.parameters()]
    opt = torch.optim.AdamW(params, lr=5e-7)

    rows = []
    for st in range(1, a.warmup + a.steps + 1):
        idx = torch.randint(0, n_img, (2,), generator=rng)
        tok = toks[idx].long()
        t0 = time.perf_counter()
        x = emb[tok]
        x = x + pos
        for b in blocks:
            x = b(x)
        logits = head(F.rms_norm(x, (512,), blocks[-1].ln2, 1e-6))
        loss = F.cross_entropy(logits.reshape(-1, 1024), tok.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        dt = time.perf_counter() - t0
        if st > a.warmup:
            rows.append((dt, float(loss)))
    med = statistics.median(r[0] for r in rows)
    gflop = 6.0 * 30.5e6 * 2048 / 1e9
    print("  CPU(%d 线程) 中位 %.3f s/步 · 等效 %.0f GFLOPS · loss %.4f"
          % (a.threads, med, gflop / med, rows[-1][1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
