"""eval_lm2bit_ar.py -- end-to-end validation loss of 2-bit weight quantisers (32x32 AR).

Same protocol as scripts/misc/quantize_model_eval.py: 512 validation samples, block=64,
every float32 weight with ndim >= 2 is quantised.  Compares the three 2-bit scalar
quantisers at identical storage (2.5 bits/weight):

  uniform   levels equal-spaced over the block absmax   (quant2bit.py default shape)
  nf        normal mid-quantiles over the block absmax
  LM sigma  Gaussian Lloyd-Max levels over the block RMS sigma   (scripts/lib/quant_lm.py)

Measured (2026-12-25, 6 threads):

  ckpt _ar32_v3_12k_BEST.pt : fp32 6.9276 | uniform +0.0930 | nf +0.0150 | LM -0.0857
  ckpt _ar32_v3_20k_BEST.pt : fp32 6.9562 | uniform +0.1166 | nf +0.0391 | LM -0.0902

LM sigma is the only 2-bit quantiser that does not lose points here -- it even lands
below the fp32 baseline on both checkpoints.  Weight variance grows x1.218 after the
quantisation, so this is NOT a simple shrink; treat "below fp32" as an open question.

Usage:
  python scripts/misc/eval_lm2bit_ar.py --ckpt D:\\work\\_ar32_v3_12k_BEST.pt
"""
from __future__ import annotations

import argparse
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _here
while _root and not _os.path.isdir(_os.path.join(_root, "bitsandbytes")):
    _parent = _os.path.dirname(_root)
    if _parent == _root:
        break
    _root = _parent
for _p in (_root, _here):
    if _p and _p not in _sys.path:
        _sys.path.insert(0, _p)

import numpy as np
import torch

from scripts.lib.loop_transformer import LoopConfig
from scripts.lib.quant_lm import quantize as quantize_lm
from scripts.lib.small_image_model_v2 import SmallARImageModelV2, SmallImageConfigV2

BLOCK = 64
DEFAULT_CKPT = r"D:\work\_ar32_v3_12k_BEST.pt"
DEFAULT_TOKENS = r"D:\work\cloud_salvage\ScPeP7\tokens_32x32_full.pt"


def nf_table(levels):
    from statistics import NormalDist
    nd = NormalDist()
    n = 1 << levels
    q = np.array([nd.inv_cdf((i + 0.5) / n) for i in range(n)])
    q = q / np.abs(q).max()
    q[0], q[-1] = -1.0, 1.0
    return np.sort(q).astype(np.float32)


def uniform_table(levels):
    return np.linspace(-1.0, 1.0, 1 << levels).astype(np.float32)


def quantize_absmax(w, levels, table):
    flat = w.detach().float().reshape(-1).numpy()
    wb = flat.reshape(-1, BLOCK)
    s = np.abs(wb).max(axis=1, keepdims=True)
    s[s == 0] = 1.0
    x = wb / s
    idx = np.abs(x[:, :, None] - table[None, None, :]).argmin(axis=2)
    dq = (table[idx] * s).reshape(-1)[: w.numel()]
    return torch.from_numpy(dq.copy()).reshape(w.shape)


def evaluate(model_cfg, val, state):
    m = SmallARImageModelV2(model_cfg)
    m.set_loop(LoopConfig(loop_start=model_cfg.loop_start, loop_end=model_cfg.loop_end,
                          loop_L=1, loop_L_max=3, loop_random=False, loop_cache='shared'))
    m.load_state_dict(state, strict=False)
    m.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val), 8):
            x = val[i:i + 8]
            o = m.forward_logits(x, None)
            lg = o[1]
            lg = lg[0] if isinstance(lg, tuple) else lg
            tot += float(torch.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, model_cfg.vocab_size), x[:, 1:].reshape(-1),
                reduction='sum'))
            cnt += x[:, 1:].numel()
    return tot / max(cnt, 1)


def quantize_state(sd, fn):
    st = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        st[k] = fn(v) if (v.dtype == torch.float32 and v.ndim >= 2) else v
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--tokens", default=DEFAULT_TOKENS)
    ap.add_argument("--nval", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    import dataclasses
    names = {f.name for f in dataclasses.fields(SmallImageConfigV2)}
    cfg = SmallImageConfigV2(**{k: v for k, v in (ck.get("cfg") or {}).items() if k in names})
    tok = torch.load(args.tokens, map_location="cpu")
    val = tok[-args.nval:].long()
    print(f"ckpt {_os.path.basename(args.ckpt)} | {args.nval} val samples | block {BLOCK} | "
          f"{sum(v.numel() for v in sd.values() if torch.is_tensor(v)) / 1e6:.1f}M params",
          flush=True)

    base_state = {k: v.clone() for k, v in sd.items() if torch.is_tensor(v)}
    base = evaluate(cfg, val, base_state)
    print(f"fp32 baseline val loss {base:.4f}", flush=True)

    configs = [
        ("2bit uniform", lambda w: quantize_absmax(w, 2, uniform_table(2))),
        ("2bit nf (mid-quantile)", lambda w: quantize_absmax(w, 2, nf_table(2))),
        ("2bit LM sigma", lambda w: quantize_lm(w, 2)),
    ]
    for name, fn in configs:
        vl = evaluate(cfg, val, quantize_state(sd, fn))
        print(f"{name:<24} val loss {vl:.4f}  delta {vl - base:+.4f}", flush=True)


if __name__ == "__main__":
    main()
