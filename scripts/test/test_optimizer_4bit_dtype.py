# -*- coding: utf-8 -*-
"""AdamW4bit / optim_bits=4 with bfloat16 and float16 parameters (CPU).

The C kernel's dtype id 1/2 reads g and p as bf16/fp16 and accumulates in fp32,
so the whole 4-bit optimizer now accepts half-precision parameters too.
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
import bitsandbytes.optim.adamw4bit as a4
from bitsandbytes.optim import AdamW4bit

torch.manual_seed(0)


def test_native_vs_torch_fallback(dtype):
    n = 8192
    p1 = torch.nn.Parameter(torch.randn(n).to(dtype))
    p2 = torch.nn.Parameter(p1.detach().clone())
    o1 = AdamW4bit([p1], lr=1e-2, weight_decay=0.01)
    o2 = AdamW4bit([p2], lr=1e-2, weight_decay=0.01)
    g = torch.randn(n).to(dtype)
    try:
        for _ in range(5):
            p1.grad = g.clone()
            p2.grad = g.clone()
            o1.step()
            a4._set_force_torch(True)
            o2.step()
            a4._set_force_torch(False)
    finally:
        a4._set_force_torch(False)
    diff = (p1.float() - p2.float()).abs()
    rel = (diff.norm() / p1.float().norm()).item()
    # Same arithmetic, but the fp32 rounding order differs slightly between the native kernel
    # and torch (e.g. om1 is 1.0f - beta1 in the kernel).  On 16-bit params a 1-ulp fp32
    # difference can flip a handful of state codes at a quantization boundary, which moves a
    # few params by ~1 storage ulp (measured with the zig-built dev DLL: bf16 rel 1.3e-4 on
    # 3/8192 elements; the MSVC-built DLL happened to flip none on this seed).
    assert rel < 3e-4, (dtype, rel, diff.max().item())
    print("[PASS] %s AdamW4bit native ~= pure-torch fallback (5 steps, rel %.2e)" % (dtype, rel))


def test_unified_equals_adamw4bit(dtype):
    n = 8192
    a = torch.nn.Parameter(torch.randn(n).to(dtype))
    b = torch.nn.Parameter(a.detach().clone())
    oa = bnb.optim.AdamW([a], lr=1e-2, weight_decay=0.01, optim_bits=4, min_8bit_size=1)
    ob = AdamW4bit([b], lr=1e-2, weight_decay=0.01)
    g = torch.randn(n).to(dtype)
    for _ in range(4):
        a.grad = g.clone()
        b.grad = g.clone()
        oa.step()
        ob.step()
    assert torch.equal(a, b)
    print("[PASS] %s AdamW(optim_bits=4) == AdamW4bit" % dtype)


def test_float64_params():
    n = 8192
    q64 = torch.nn.Parameter(torch.randn(n).double())
    q32 = torch.nn.Parameter(q64.detach().float().clone())
    o64 = AdamW4bit([q64], lr=1e-2, weight_decay=0.01)
    o32 = AdamW4bit([q32], lr=1e-2, weight_decay=0.01)
    g = torch.randn(n)
    for _ in range(4):
        q64.grad = g.double().clone()
        q32.grad = g.clone()
        o64.step()
        o32.step()
    assert torch.equal(q64.float(), q32)
    for name, mk in (
        ("AdamW", lambda p: bnb.optim.AdamW(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
        ("Lion", lambda p: bnb.optim.Lion(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
    ):
        q = torch.nn.Parameter(torch.randn(n).double())
        o = mk([q])
        q.grad = torch.randn(n).double()
        o.step()
        assert torch.isfinite(q).all(), name
    print("[PASS] float64 params accepted (AdamW4bit == float32 result; unified AdamW/Lion finite)")


def test_other_families_half_dtype():
    n = 8192
    for dt in (torch.bfloat16, torch.float16):
        for name, mk in (
            ("AdamW", lambda p: bnb.optim.AdamW(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
            ("Lion", lambda p: bnb.optim.Lion(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
            ("RMSprop", lambda p: bnb.optim.RMSprop(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
            ("Adagrad", lambda p: bnb.optim.Adagrad(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
            ("AdEMAMix", lambda p: bnb.optim.AdEMAMix(p, lr=1e-2, optim_bits=4, min_8bit_size=1)),
        ):
            q = torch.nn.Parameter(torch.randn(n).to(dt))
            o = mk([q])
            q.grad = torch.randn(n).to(dt)
            o.step()
            assert torch.isfinite(q).all(), (name, dt)
            assert o.state[q]["state1"].dtype == torch.uint8
    print("[PASS] bf16/fp16 optim_bits=4 works for the other families too")


if __name__ == "__main__":
    for dt in (torch.bfloat16, torch.float16):
        test_native_vs_torch_fallback(dt)
        test_unified_equals_adamw4bit(dt)
    test_float64_params()
    test_other_families_half_dtype()
    print("4-BIT DTYPE TESTS PASSED")
