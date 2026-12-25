# -*- coding: utf-8 -*-
"""AdamW4bit foreach path (C multi-tensor entry) vs the single-parameter path (CPU).

A group with >= 8 same-dtype params takes one ctypes call into
coptimizer_update_4bit_blockwise_multi_cpu; smaller / mixed-dtype / fallback cases use the
per-parameter path. Both must produce bit-identical parameters.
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

from bitsandbytes.optim import AdamW4bit


def test_multi_equals_single():
    torch.manual_seed(0)
    k = 16
    n = 1024
    init = [torch.randn(n) for _ in range(k)]
    ps = [torch.nn.Parameter(t.clone()) for t in init]
    o = AdamW4bit(ps, lr=1e-2, weight_decay=0.01)
    refs = []
    ropts = []
    for t in init:
        q = torch.nn.Parameter(t.clone())
        refs.append(q)
        ropts.append(AdamW4bit([q], lr=1e-2, weight_decay=0.01))  # single-param path
    gs = [torch.randn(n) for _ in range(k)]
    for _ in range(3):
        for i in range(k):
            ps[i].grad = gs[i].clone()
            refs[i].grad = gs[i].clone()
        o.step()
        for ro in ropts:
            ro.step()
    for i in range(k):
        assert torch.equal(ps[i], refs[i]), i
    print("[PASS] foreach (16 params, one call) == per-parameter path (3 steps)")


def test_mixed_dtype_group():
    torch.manual_seed(0)
    n = 1024
    ps = [torch.nn.Parameter(torch.randn(n)) for _ in range(5)]
    ps += [torch.nn.Parameter(torch.randn(n).to(torch.bfloat16)) for _ in range(5)]
    o = AdamW4bit(ps, lr=1e-2)
    for p in ps:
        p.grad = torch.randn(n).to(p.dtype)
    o.step()
    assert all(torch.isfinite(p).all() for p in ps)
    assert all(o.state[p]["state1"].dtype == torch.uint8 for p in ps)
    print("[PASS] mixed-dtype group falls back to per-param path")


def test_none_grads_skipped():
    torch.manual_seed(0)
    k = 16
    n = 512
    ps = [torch.nn.Parameter(torch.randn(n)) for _ in range(k)]
    o = AdamW4bit(ps, lr=1e-2)
    before = [p.detach().clone() for p in ps]
    for i, p in enumerate(ps):
        if i % 2 == 0:
            p.grad = torch.randn(n)
    o.step()
    for i, p in enumerate(ps):
        if i % 2 == 0:
            assert not torch.equal(p, before[i])
            assert "step" in o.state[p]
        else:
            assert torch.equal(p, before[i])
            assert p not in o.state or "step" not in o.state[p]
    print("[PASS] params with grad=None are skipped")


if __name__ == "__main__":
    test_multi_equals_single()
    test_mixed_dtype_group()
    test_none_grads_skipped()
    print("4-BIT FOREACH TESTS PASSED")
