# -*- coding: utf-8 -*-
"""ctypes-only smoke test for the q3bit GEMM / transposed GEMM (no torch, no bitsandbytes import).

Reference: dequantize the same packed table with the (unchanged) cbdequantize_3bit_cpu
and multiply with numpy.  Lets the Linux/AVX-512 cloud box test the q3bit loop
changes without importing the package (its torch build is MUSA and import fails).
"""
import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DLL = os.environ.get("BNB_TEST_LIB") or os.path.join(ROOT, "bitsandbytes", "bitsandbytes", "libbitsandbytes_cpu.dll")
if not os.path.exists(DLL):
    so = os.path.join(ROOT, "bitsandbytes", "bitsandbytes", "libbitsandbytes_cpu.so")
    if os.path.exists(so):
        DLL = so

lib = ctypes.CDLL(DLL)
LL = ctypes.c_longlong
VP = ctypes.c_void_p

lib.cbdequantize_3bit_cpu.argtypes = [VP, VP, VP, LL, LL]
lib.cbdequantize_3bit_cpu.restype = LL
for name in ("cbq3bit_gemm_cpu", "cbq3bit_gemm_t_cpu"):
    f = getattr(lib, name)
    f.argtypes = [VP, LL, VP, VP, VP, LL, LL, LL, LL, LL]
    f.restype = LL


def main():
    rng = np.random.default_rng(0)
    N, K, block = 256, 512, 64
    nblocks = K // block
    row_stride = (block // 8) * 3
    packed = rng.integers(0, 256, (N, nblocks * row_stride), dtype=np.uint8)
    absmax = rng.uniform(0.01, 1.0, (N, nblocks)).astype(np.float32)

    W = np.zeros((N, K), np.float32)
    for n in range(N):
        lib.cbdequantize_3bit_cpu(
            packed[n].ctypes.data, absmax[n].ctypes.data,
            W[n].ctypes.data, nblocks, block,
        )

    M = 8
    A = rng.normal(0, 1, (M, K)).astype(np.float32)
    C = np.zeros((M, N), np.float32)
    rc = lib.cbq3bit_gemm_cpu(A.ctypes.data, M, packed.ctypes.data, absmax.ctypes.data,
                              C.ctypes.data, N, K, block, 8, 64)
    assert rc == 0
    ref = A @ W.T
    e1 = float(np.linalg.norm(C - ref) / np.linalg.norm(ref))

    dY = rng.normal(0, 1, (M, N)).astype(np.float32)
    dX = np.zeros((M, K), np.float32)
    rc = lib.cbq3bit_gemm_t_cpu(dY.ctypes.data, M, packed.ctypes.data, absmax.ctypes.data,
                                dX.ctypes.data, N, K, block, 8, 64)
    assert rc == 0
    ref2 = dY @ W
    e2 = float(np.linalg.norm(dX - ref2) / np.linalg.norm(ref2))

    print("lib:", DLL)
    print("q3bit fwd rel err %.3e  |  transposed rel err %.3e" % (e1, e2))
    ok = e1 < 1e-4 and e2 < 1e-4
    print("Q3BIT CTYPES:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
