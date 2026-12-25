"""quant_lm.py -- sigma-scaled Gaussian Lloyd-Max weight quantisation (2/3/4-bit).

The 2-bit weight study (docs_cpu/TECH_REPORT.md §3.10.1) needed a better scalar
quantiser than "uniform levels on the per-block absmax":

  * scale: the block RMS sigma instead of absmax (block = 64)
  * levels: the Gaussian Lloyd-Max optimum for that sigma:
        2-bit  +-0.4528 sigma, +-1.5104 sigma   (branch +-0.9816 sigma)
        3-bit  +-0.2451, +-0.7560, +-1.3439, +-2.1520 sigma  (table below)
        4-bit  the 16-level table below (symmetric)

Same 2.5 bits/weight as scripts/lib/quant2bit.py (2 bit code + fp32 sigma per 64
weights) but weight relL2 on real Qwen3-1.7B linears drops from 0.52-0.55 to
0.34-0.35, and the 32x32 AR validation loss comes back below the fp32 baseline
(see docs_cpu/TECH_REPORT.md §3.10.1 and bench_results/2bit_lm.md).

This module is the *format reference / simulator*: quantize() returns the
dequantised tensor (there is no packed storage here yet, and no C kernel).
Pure torch on CPU.
"""
from __future__ import annotations

import torch

# Gaussian Lloyd-Max levels in sigma units (k-means on N(0,1); the classic tables).
LLOYD_MAX = {
    2: (-1.5104, -0.4528, 0.4528, 1.5104),
    3: (-2.1564, -1.3489, -0.7621, -0.2503, 0.2402, 0.7517, 1.3394, 2.1498),
    4: (-2.7235, -2.0556, -1.6043, -1.2430, -0.9306, -0.6482, -0.3830, -0.1277,
        0.1248, 0.3800, 0.6455, 0.9288, 1.2423, 1.6064, 2.0609, 2.7230),
}

BLOCK = 64


def quantize(w, bits=2, block=BLOCK):
    """Blockwise sigma-Lloyd-Max quantise+dequantise; returns a tensor shaped like ``w``."""
    tab = torch.tensor(LLOYD_MAX[bits], dtype=torch.float32)
    shape = w.shape
    flat = w.detach().float().reshape(-1)
    n = flat.numel()
    pad = (-n) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block)
    sigma = blocks.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-30)
    idx = ((blocks / sigma)[:, :, None] - tab).abs().argmin(2)
    return (tab[idx] * sigma).reshape(-1)[:n].reshape(shape)


def rel_l2(w, rec):
    """Relative L2 error of a reconstruction."""
    return ((w.float() - rec.float()).norm() / w.float().norm()).item()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(65536, BLOCK)
    for b in (2, 3, 4):
        print(f"{b}-bit sigma-Lloyd-Max, Gaussian block relL2 = {rel_l2(x, quantize(x, b)):.4f}")
