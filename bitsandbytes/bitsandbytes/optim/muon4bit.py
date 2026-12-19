# -*- coding: utf-8 -*-
"""muon4bit.py — Muon with a 4-bit blockwise momentum buffer (CPU, pure torch).

Muon (Jordan et al., 2024) is not an elementwise optimizer: its update on 2-D weight
matrices is Newton-Schulz orthogonalisation of the (Nesterov) momentum, so it has no
``optimizer_id`` in the C blockwise kernel.  What *can* be compressed is its only state:
the momentum buffer ``buf`` (same shape as the parameter, 4 bytes/param as fp32).

``Muon4bit`` stores ``buf`` with the same packing contract as the 4-bit optimizer
families: 16 symmetric 4-bit levels (two codes per byte, high nibble = even index),
one fp32 absmax per 256 elements  ->  ceil(n/2) + 4*ceil(n/256) bytes, ~0.52 B/param
(the fp32 buffer is 4 B/param: ~7.8x less state on the matrix weights).

Semantics mirror the fp32 Muon in ``scripts/lib/train_ar_v2.py`` exactly:
    buf = momentum*buf + g
    d   = g + momentum*buf                 # Nesterov-style direction
    d2d = zeropower_via_newtonschulz5(d, ns_iters) * max(1, rows/cols)**0.5
    p  *= 1 - lr*weight_decay   (if wd > 0)
    p  -= lr*d
Parameters may be any shape; 1-D params skip the orthogonalisation, as in Muon.
"""
from __future__ import annotations

import torch

from .adamw4bit import _pack4
from .blockwise4bit import _deq, _requant, BLOCKSIZE

__all__ = ["Muon4bit", "zeropower_via_newtonschulz5"]


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Newton-Schulz quintic orthogonalisation (same coefficients as the fp32 Muon)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    X = X / (X.norm() + eps)
    tr = False
    if X.size(0) > X.size(1):
        X = X.T
        tr = True
    for _ in range(steps):
        A = X @ X.T
        Bm = b * A + c * (A @ A)
        X = a * X + Bm @ X
    return X.T if tr else X


class Muon4bit(torch.optim.Optimizer):
    """Muon for 2-D weights with the momentum buffer stored as blockwise 4-bit codes.

    Defaults match the fp32 Muon embedded in ``scripts/lib/train_ar_v2.py``
    (lr=0.02, momentum=0.95, ns_iters=5, weight_decay=0.0). The group is marked
    ``is_muon=True`` so the trainer's LR schedule skips it (constant LR, as measured).
    """

    def __init__(self, params, lr=0.02, momentum=0.95, ns_iters=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_iters=ns_iters,
                                      weight_decay=weight_decay))
        for g in self.param_groups:
            g["is_muon"] = True

    def _state_bytes_of(self, st) -> int:
        return sum(st[k].numel() * st[k].element_size()
                   for k in ("state1", "absmax1") if k in st)

    def state_bytes(self) -> int:
        """Actual optimizer-state bytes held (codes + absmax), like AdamW4bit.state_bytes()."""
        return sum(self._state_bytes_of(st) for st in self.state.values())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr = g["lr"]
            mom = g["momentum"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.float32:
                    raise TypeError("Muon4bit supports fp32 params only; got %s" % (p.dtype,))
                grad = p.grad
                n = p.numel()
                blocks = (n + BLOCKSIZE - 1) // BLOCKSIZE
                half = (n + 1) // 2
                st = self.state[p]
                if "state1" not in st:
                    st["state1"] = torch.zeros(half, dtype=torch.uint8)
                    st["absmax1"] = torch.zeros(blocks, dtype=torch.float32)
                # dequantise the previous momentum buffer (zeros on the first step)
                buf = _deq(st["state1"], st["absmax1"], n).reshape(p.shape)
                buf = buf * mom + grad
                d = grad + buf * mom
                if d.ndim == 2:
                    d = zeropower_via_newtonschulz5(d, g["ns_iters"])
                    d = d * max(1.0, d.size(0) / d.size(1)) ** 0.5
                wd = float(g.get("weight_decay", 0.0) or 0.0)
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(d, alpha=-lr)
                # store the *unorthogonalised* momentum buffer back as 4-bit codes
                code, am = _requant(buf.reshape(-1), n, blocks)
                st["state1"] = _pack4(code)[:half].clone()
                st["absmax1"] = am
        return loss
