# -*- coding: utf-8 -*-
"""Regression test: 4-bit AdEMAMix on the AVX2 path must use the AdEMAMix update (CPU).

Bug (fixed 2026-12-28 in csrc/cpu_ops.cpp, optimizer_4bit_blockwise_avx2): the vectorised
2-state path computed the *Adam* p update for AdEMAMix (`p + step_size * m / (sqrt(v) +
c2*eps)`), ignoring ``alpha`` and the slow EMA ``s3``.  Only elements in the scalar tail
(n % 8) used the correct ``opt_update_p`` formula, so for n = 8192 (a multiple of 8)
``alpha=5`` and ``alpha=0`` gave bit-identical parameters.

This test runs the same optim_bits=4 AdEMAMix scenarios twice in child processes:
  * AVX2 path (default)
  * scalar path (BNB_CPU_NO_AVX2=1 -- the reference, always had the correct formula)
and compares state codes / absmax / params.  It also asserts that ``alpha`` actually changes
the result on the vectorised path (n = 8192, fp32 and bf16), and keeps a couple of AdamW /
Lion sanity checks.

Run:  py -3.11 scripts/test/test_optimizer_4bit_ademamix_avx2.py
"""
from __future__ import annotations
import os as _os
import sys as _sys
import subprocess as _sp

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

import torch  # noqa: E402


CASES = [
    # name, cls, n, dtype, kwargs
    ("ademamix_alpha5_fp32", "AdEMAMix", 8192, torch.float32, dict(lr=1e-2, weight_decay=0.01, alpha=5.0)),
    ("ademamix_alpha0_fp32", "AdEMAMix", 8192, torch.float32, dict(lr=1e-2, weight_decay=0.01, alpha=0.0)),
    ("ademamix_alpha2_wd0_fp32", "AdEMAMix", 8192, torch.float32, dict(lr=1e-2, weight_decay=0.0, alpha=2.0)),
    ("ademamix_sched_fp32", "AdEMAMix", 8192, torch.float32,
     dict(lr=1e-2, weight_decay=0.01, alpha=2.0, t_alpha=10, t_beta3=10)),
    ("ademamix_odd_fp32", "AdEMAMix", 8195, torch.float32, dict(lr=1e-2, weight_decay=0.01, alpha=5.0)),
    ("ademamix_small_fp32", "AdEMAMix", 1000, torch.float32, dict(lr=1e-2, alpha=5.0)),
    ("ademamix_alpha5_bf16", "AdEMAMix", 8192, torch.bfloat16, dict(lr=1e-2, weight_decay=0.01, alpha=5.0)),
    ("ademamix_alpha0_bf16", "AdEMAMix", 8192, torch.bfloat16, dict(lr=1e-2, weight_decay=0.01, alpha=0.0)),
    ("adamw_sanity_fp32", "AdamW", 8192, torch.float32, dict(lr=1e-2, weight_decay=0.01)),
    ("lion_sanity_fp32", "Lion", 8192, torch.float32, dict(lr=1e-3, weight_decay=0.01)),
]


def _child(out_path):
    import bitsandbytes as bnb

    results = {}
    for k, (name, cls, n, dt, kw) in enumerate(CASES):
        torch.manual_seed(1000 + k)
        p0 = torch.randn(n).to(dt)
        grads = [torch.randn(n).to(dt) for _ in range(4)]
        p = torch.nn.Parameter(p0.clone())
        opt = getattr(bnb.optim, cls)([p], optim_bits=4, min_8bit_size=1, **kw)
        for g in grads:
            p.grad = g.clone()
            opt.step()
        st = opt.state[p]
        results[name] = {
            "p": p.detach().clone(),
            "state": {kk: st[kk].clone() for kk in ("state1", "state2", "absmax1", "absmax2") if kk in st},
            "dtype": str(dt),
        }
    torch.save(results, out_path)


def _codes_diff(a, b):
    au, bu = a.to(torch.uint8), b.to(torch.uint8)
    hi = ((au >> 4) != (bu >> 4)).to(torch.int32).sum().item()
    lo = ((au & 15) != (bu & 15)).to(torch.int32).sum().item()
    dhi = ((au >> 4).to(torch.int32) - (bu >> 4).to(torch.int32)).abs().max().item()
    dlo = ((au & 15).to(torch.int32) - (bu & 15).to(torch.int32)).abs().max().item()
    return int(hi + lo), int(max(dhi, dlo))


def main():
    tmp = _os.path.join(_here, "_ademamix_avx2_tmp")
    _os.makedirs(tmp, exist_ok=True)
    ax = _os.path.join(tmp, "avx.pt")
    sc = _os.path.join(tmp, "scalar.pt")
    this = _os.path.abspath(__file__)
    # child 1: AVX2 vector path (default)
    env = dict(_os.environ)
    env.pop("BNB_CPU_NO_AVX2", None)
    rc = _sp.call([_sys.executable, this, "--child", ax], env=env)
    assert rc == 0, "AVX2 child failed (rc=%d)" % rc
    # child 2: scalar reference path
    env["BNB_CPU_NO_AVX2"] = "1"
    rc = _sp.call([_sys.executable, this, "--child", sc], env=env)
    assert rc == 0, "scalar child failed (rc=%d)" % rc

    avx = torch.load(ax, weights_only=False)
    scalar = torch.load(sc, weights_only=False)
    n_fail = 0
    for name in avx:
        a, b = avx[name], scalar[name]
        bad = []
        dt = a["dtype"]
        low = ("bfloat16" in dt or "float16" in dt)
        # MSVC /fp:fast (the official build_manual.bat flags) contracts FMA differently in the
        # scalar vs AVX2 path; on bf16 params this gives occasional 1-code rounding-boundary
        # flips (seed 1006 alpha=5: 53 nibbles at step 4). Checked over 500 steps: parameter
        # rel_rms plateaus at ~3.6e-3, no NaN, state codes end up identical. Keep fp32 strict.
        for k in ("state1", "state2"):
            if k in a["state"]:
                nd, dmax = _codes_diff(a["state"][k], b["state"][k])
                # AVX2 vs scalar are expected to produce the same codes; allow a tiny number
                # of 1-code rounding-boundary flips (they differed by 1 ulp in intermediate fp32)
                limit = max(8, a["state"][k].numel() // 100) if low else max(2, a["state"][k].numel() // 2000)
                if nd > limit or dmax > 1:
                    bad.append("%s codes differ: %d nibbles, max delta %d" % (k, nd, dmax))
        for k in ("absmax1", "absmax2"):
            if k in a["state"] and not torch.allclose(a["state"][k], b["state"][k],
                                                      rtol=(5e-2 if low else 2e-3), atol=1e-6):
                bad.append("%s differs (max abs %.3g)" % (k, (a["state"][k] - b["state"][k]).abs().max().item()))
        tol = (2e-2, 1e-2) if low else (2e-4, 2e-5)
        if not torch.allclose(a["p"].float(), b["p"].float(), rtol=tol[0], atol=tol[1]):
            bad.append("p differs (max abs %.3g)" % ((a["p"].float() - b["p"].float()).abs().max().item()))
        if bad:
            n_fail += 1
            print("FAIL %-26s %s" % (name, "; ".join(bad)))
        else:
            print("PASS %-26s AVX2 == scalar kernel" % name)

    # alpha must actually matter on the vectorised path (n = 8192 = 32 * 256)
    for tag in ("fp32", "bf16"):
        pa = avx["ademamix_alpha5_" + tag]["p"].float()
        pb = avx["ademamix_alpha0_" + tag]["p"].float()
        d = (pa - pb).abs().max().item()
        if not d > 1e-6:
            n_fail += 1
            print("FAIL alpha sensitivity (%s): alpha=5 vs alpha=0 max diff %.3g (should be > 1e-6)" % (tag, d))
        else:
            print("PASS alpha sensitivity (%s): alpha=5 vs alpha=0 max diff %.3g" % (tag, d))

    rc = 1 if n_fail else 0
    print("=" * 70)
    print("ADEMAMIX AVX2 REGRESSION:", "PASS" if rc == 0 else "FAIL (%d)" % n_fail)
    return rc


if __name__ == "__main__":
    if len(_sys.argv) == 3 and _sys.argv[1] == "--child":
        _child(_sys.argv[2])
        raise SystemExit(0)
    raise SystemExit(main())
