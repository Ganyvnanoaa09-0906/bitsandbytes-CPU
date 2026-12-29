# -*- coding: utf-8 -*-
"""test_optim4bit_families.py — 4-bit blockwise optimizer families beyond AdamW4bit.

Checks, per family (Lion4bit / SGD4bit / RMSprop4bit / Adagrad4bit / AdEMAMix4bit):
  * native kernel and pure-torch fallback produce the same parameters & state bytes
  * state size follows the 4-bit layout (half byte / param per state + fp32 absmax / 256)
  * a quadratic objective goes down
Also checks AdamW4bit is still importable & functional (regression).
"""
import os as _os, sys as _sys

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
_PKG = _os.path.join(_root, "bitsandbytes")
if _os.path.isdir(_os.path.join(_PKG, "bitsandbytes")):
    while _PKG in _sys.path:
        _sys.path.remove(_PKG)
    _sys.path.insert(0, _PKG)

import torch
import bitsandbytes.optim as O
from bitsandbytes.optim import adamw4bit as A4

GB = lambda name: getattr(O, name)

FAMILIES = [
    ("Lion4bit", lambda p: O.Lion4bit([p], lr=1e-2), 516, 528),
    ("SGD4bit", lambda p: O.SGD4bit([p], lr=1.0, momentum=0.9), 516, 528),
    ("RMSprop4bit", lambda p: O.RMSprop4bit([p], lr=1e-2), 516, 528),
    ("Adagrad4bit", lambda p: O.Adagrad4bit([p], lr=1e-1), 516, 528),
    ("AdEMAMix4bit", lambda p: O.AdEMAMix4bit([p], lr=1e-2), 1548, 1584),
]


def run(name, factory, n, native):
    torch.manual_seed(1234)
    p0 = torch.randn(n)
    # two optimizers: one native (if available), one torch fallback
    pa = p0.clone().requires_grad_(True)
    pb = p0.clone().requires_grad_(True)
    A4._set_force_torch(False)
    oa = factory(pa)
    A4._set_force_torch(True)
    ob = factory(pb)
    torch.manual_seed(42)
    maxdiff = 0.0
    for t in range(6):
        ga = torch.randn(n) * 0.5
        pa.grad = ga.clone()
        pb.grad = ga.clone()
        oa.step()
        ob.step()
        maxdiff = max(maxdiff, (pa.detach() - pb.detach()).abs().max().item())
    A4._set_force_torch(False)
    sb = oa.state_bytes()
    sb2 = ob.state_bytes()
    assert sb == sb2, (name, sb, sb2)
    return maxdiff, sb, native


if __name__ == "__main__":
    torch.set_num_threads(4)
    native = A4.native_available()
    print("native_available:", native)
    for name, fac, exp1000, exp1024 in FAMILIES:
        diffs = []
        for n, exp in ((1000, exp1000), (1024, exp1024)):
            out = run(name, fac, n, native)
            diffs.append(out)
            assert out[1] == exp, (name, n, out[1], exp)
        d = max(x[0] for x in diffs)
        stat = "OK" if d < 2e-4 else "DIFF"
        print("[%s] %-13s native-vs-torch max|dp|=%.3e  state_bytes=%d" % (stat, name, d, diffs[0][1]))
        assert stat == "OK", (name, d)

    # training smoke: quadratic loss must go down for every family
    for name, fac, _, _ in FAMILIES:
        torch.manual_seed(7)
        p = torch.nn.Parameter(torch.randn(1000))
        A4._set_force_torch(True)   # deterministic fallback path (same arithmetic as kernel)
        opt = fac(p)
        def loss_fn():
            return ((p - 3.0) ** 2).mean()
        l0 = loss_fn().item()
        for _ in range(200):
            opt.zero_grad()
            loss_fn().backward()
            opt.step()
        l1 = loss_fn().item()
        A4._set_force_torch(False)
        print("[%s] %-13s loss %.4f -> %.4f" % ("OK" if l1 < l0 * 0.9 else "BAD", name, l0, l1))
        assert l1 < l0 * 0.9, (name, l0, l1)

    # AdamW4bit regression (existing optimizer untouched)
    torch.manual_seed(7)
    p = torch.nn.Parameter(torch.randn(1000))
    A4._set_force_torch(True)
    opt = O.AdamW4bit([p], lr=1e-2)
    l0 = ((p - 3.0) ** 2).mean().item()
    for _ in range(200):
        opt.zero_grad(); ((p - 3.0) ** 2).mean().backward(); opt.step()
    l1 = ((p - 3.0) ** 2).mean().item()
    A4._set_force_torch(False)
    print("[%s] AdamW4bit     loss %.4f -> %.4f  state_bytes=%d" % ("OK" if l1 < l0 else "BAD", l0, l1, opt.state_bytes()))
    assert l1 < l0
    print("test_optim4bit_families: ALL PASS")
