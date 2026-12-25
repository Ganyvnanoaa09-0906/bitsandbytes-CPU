# -*- coding: utf-8 -*-
"""AdamW4bit configurable block size (CPU): 64 / 128 / 256 / 512 / 1024.

The 4-bit kernels are templated on the block size (BS); absmax has ceil(n / BS)
blocks. The native result must stay within a few fp32 ULPs of the pure-torch
fallback for every size (odd n exercises the tail block).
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
import bitsandbytes.optim.adamw4bit as a4

BLOCK_SIZES = (64, 128, 256, 512, 1024)


def test_blocksize_parity():
    torch.manual_seed(0)
    n = 8195
    g = torch.randn(n)
    for bs in BLOCK_SIZES:
        p1 = torch.nn.Parameter(torch.randn(n))
        p2 = torch.nn.Parameter(p1.detach().clone())
        o1 = AdamW4bit([p1], lr=1e-2, weight_decay=0.01, blocksize=bs)
        o2 = AdamW4bit([p2], lr=1e-2, weight_decay=0.01, blocksize=bs)
        for _ in range(3):
            p1.grad = g.clone()
            p2.grad = g.clone()
            o1.step()
            a4._set_force_torch(True)
            o2.step()
            a4._set_force_torch(False)
        rel = ((p1 - p2).norm() / p1.norm()).item()
        assert rel < 1e-6, (bs, rel)
        st = o1.state[p1]
        assert st["absmax1"].numel() == (n + bs - 1) // bs, (bs, st["absmax1"].numel())
        assert st["absmax2"].numel() == (n + bs - 1) // bs
        print("[PASS] bs=%4d native ~= fallback (rel %.1e), absmax blocks=%d" % (bs, rel, st["absmax1"].numel()))


def test_invalid_blocksize():
    for bad in (0, 32, 100, 200, 2048, -64):
        try:
            AdamW4bit([torch.nn.Parameter(torch.randn(16))], blocksize=bad)
        except ValueError:
            continue
        raise AssertionError("blocksize %r should raise ValueError" % (bad,))
    print("[PASS] invalid blocksize raises ValueError")


def test_blocksize_state_cost():
    n = 1 << 20
    for bs in BLOCK_SIZES:
        p = torch.nn.Parameter(torch.randn(n))
        o = AdamW4bit([p], lr=1e-3, blocksize=bs)
        p.grad = torch.randn(n)
        o.step()
        bpp = o.state_bytes() / n
        # state1+state2 = n bytes; absmax1+absmax2 = 2 * ceil(n/bs) * 4 bytes
        expect = (n + 2 * ((n + bs - 1) // bs) * 4) / n
        assert abs(bpp - expect) < 1e-9, (bs, bpp, expect)
        print("[PASS] bs=%4d state %.4f B/param (expect %.4f)" % (bs, bpp, expect))


def test_default_still_256():
    o = AdamW4bit([torch.nn.Parameter(torch.randn(1024))])
    assert o.blocksize == 256
    print("[PASS] default blocksize is still 256")


if __name__ == "__main__":
    test_blocksize_parity()
    test_invalid_blocksize()
    test_blocksize_state_cost()
    test_default_still_256()
    print("4-BIT BLOCKSIZE TESTS PASSED")
