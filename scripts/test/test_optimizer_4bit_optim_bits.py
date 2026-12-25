# -*- coding: utf-8 -*-
"""optim_bits=4 for the unified bnb.optim classes (CPU).

AdamW(optim_bits=4) must be bit-identical to the dedicated AdamW4bit class (same C
kernel). Every family that has a 4-bit C kernel must step and produce the documented
state layout: uint8 ceil(n/2) nibble states + fp32 ceil(n/256) absmax per state.
"""
from __future__ import annotations
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _here
while _root and not _os.path.isdir(_os.path.join(_root, "bitsandbytes")):
    _parent = _os.path.dirname(_root)
    if _parent == _root:
        break
    _root = _parent
for _p in (_root, _here, _os.path.join(_root, "bitsandbytes")):
    if _p and _p not in _sys.path:
        _sys.path.insert(0, _p)

import torch

import bitsandbytes as bnb
from bitsandbytes.optim import AdamW4bit

torch.manual_seed(0)


def _step(o, q, n, steps=3):
    for _ in range(steps):
        q.grad = torch.randn(n)
        o.step()


def test_adamw4bit_parity():
    n = 8192
    a = torch.nn.Parameter(torch.randn(n))
    b = torch.nn.Parameter(a.detach().clone())
    oa = bnb.optim.AdamW([a], lr=1e-2, weight_decay=0.01, optim_bits=4, min_8bit_size=1)
    ob = AdamW4bit([b], lr=1e-2, weight_decay=0.01)
    g = torch.randn(n)
    for _ in range(4):
        a.grad = g.clone()
        b.grad = g.clone()
        oa.step()
        ob.step()
    assert torch.equal(a, b), (a - b).abs().max().item()
    st = oa.state[a]
    assert st["state1"].shape == (n // 2,) and st["state1"].dtype == torch.uint8
    assert st["absmax1"].shape == (n // 256,)
    tot = sum(st[k].numel() * st[k].element_size() for k in ("state1", "state2", "absmax1", "absmax2"))
    assert abs(tot / n - 1.03125) < 1e-6, tot / n
    print("[PASS] AdamW(optim_bits=4) == AdamW4bit (%.3f B/param)" % (tot / n))


def test_all_families():
    import math

    n = 8195  # odd: exercises the tail block / odd nibble
    half = (n + 1) // 2
    blocks = math.ceil(n / 256)
    cases = [
        ("Adam", lambda p: bnb.optim.Adam(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("AdamW", lambda p: bnb.optim.AdamW(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("LAMB", lambda p: bnb.optim.LAMB(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, False),
        ("Lion", lambda p: bnb.optim.Lion(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("RMSprop", lambda p: bnb.optim.RMSprop(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("Adagrad", lambda p: bnb.optim.Adagrad(p, lr=1e-2, optim_bits=4, min_8bit_size=1), False, False),
        ("LARS", lambda p: bnb.optim.LARS(p, lr=1e-2, momentum=0.9, optim_bits=4, min_8bit_size=1), False, False),
        ("SGD", lambda p: bnb.optim.SGD(p, lr=1e-2, momentum=0.9, optim_bits=4, min_8bit_size=1), False, False),
        ("AdEMAMix", lambda p: bnb.optim.AdEMAMix(p, lr=1e-2, optim_bits=4, min_8bit_size=1), True, True),
        ("AdEMAMix(sched)",
         lambda p: bnb.optim.AdEMAMix(p, lr=1e-2, optim_bits=4, min_8bit_size=1, alpha=2.0, t_alpha=10, t_beta3=10),
         True, True),
    ]
    for name, mk, two_state, ademamix in cases:
        q = torch.nn.Parameter(torch.randn(n))
        o = mk([q])
        _step(o, q, n)
        assert torch.isfinite(q).all(), name
        st = o.state[q]
        assert st["state1"].dtype == torch.uint8, name
        assert st["state1"].shape == ((2 * half,) if ademamix else (half,)), (name, st["state1"].shape)
        assert st["absmax1"].shape == ((2 * blocks,) if ademamix else (blocks,)), (name, st["absmax1"].shape)
        if two_state:
            assert st["state2"].shape == (half,) and st["absmax2"].shape == (blocks,), name
        else:
            assert "state2" not in st, name
        print("[PASS] %-15s n=%d state1=%s" % (name, n, tuple(st["state1"].shape)))


def test_small_param_falls_back():
    q = torch.nn.Parameter(torch.randn(64))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=4)  # min_8bit_size default 4096
    q.grad = torch.randn(64)
    o.step()
    assert o.state[q]["state1"].dtype == torch.float32
    assert torch.isfinite(q).all()
    print("[PASS] small param (below min_8bit_size) keeps fp32 state")


def test_8bit_untouched():
    q = torch.nn.Parameter(torch.randn(8192))
    o = bnb.optim.AdamW([q], lr=1e-2, optim_bits=8, min_8bit_size=1)
    q.grad = torch.randn(8192)
    o.step()
    assert o.state[q]["state1"].shape == (8192,) and o.state[q]["state1"].dtype == torch.uint8
    assert torch.isfinite(q).all()
    print("[PASS] optim_bits=8 still works")


if __name__ == "__main__":
    test_adamw4bit_parity()
    test_all_families()
    test_small_param_falls_back()
    test_8bit_untouched()
    print("OPTIM_BITS=4 TESTS PASSED")
