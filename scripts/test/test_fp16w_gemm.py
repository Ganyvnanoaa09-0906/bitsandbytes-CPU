# -*- coding: utf-8 -*-
"""gemv_fp16w wiring: out = A @ W.T with an fp16 weight, fp32 accumulation."""
import torch

from bitsandbytes import functional as F

torch.manual_seed(0)

for dtype in (torch.float32, torch.bfloat16, torch.float16):
    for M in (1, 4, 17):
        K, N = 256, 128
        A = torch.randn(M, K).to(dtype)
        W = torch.randn(N, K).to(torch.float16)
        out = F.gemv_fp16w(A, W)
        ref = A.float() @ W.float().t()
        assert out.shape == (M, N), out.shape
        assert out.dtype == dtype
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        assert rel < 0.01, (dtype, M, rel)
        print("[PASS] dtype=%s M=%d rel=%.2e" % (dtype, M, rel))

# 3-D activation -> leading dims preserved
A = torch.randn(2, 3, 256)
W = torch.randn(64, 256).to(torch.float16)
out = F.gemv_fp16w(A, W)
assert out.shape == (2, 3, 64), out.shape
print("[PASS] 3-D shape", tuple(out.shape))


def _expect_raises(fn):
    try:
        fn()
    except (TypeError, ValueError):
        return
    raise AssertionError("expected a TypeError/ValueError")


# validation: wrong K, wrong weight dtype and a non-2-D weight must raise
# (the kernel reads W as (N, K) fp16, so letting these through would be an OOB read)
_A = torch.randn(2, 16)
_W = torch.randn(4, 16).to(torch.float16)
_expect_raises(lambda: F.gemv_fp16w(torch.randn(2, 8), _W))
_expect_raises(lambda: F.gemv_fp16w(_A, _W.float()))
_expect_raises(lambda: F.gemv_fp16w(_A, _W[0]))
print("[PASS] validation errors")
print("FP16W TESTS PASSED")
