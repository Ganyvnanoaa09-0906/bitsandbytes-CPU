# -*- coding: utf-8 -*-
"""AVX2 8-bit fused GEMM with K % blocksize != 0 (blocksize % 8 == 0).

Before: the AVX2 path required K % blocksize == 0 and the whole GEMM fell back
to scalar for a non-multiple K. Now the per-row absmax stride is ceil(K/blocksize)
and the K-tail is handled like the scalar twin.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DLL = os.path.join(ROOT, "bitsandbytes", "bitsandbytes", "libbitsandbytes_cpu.dll")
if os.environ.get("BNB_TEST_LIB"):
    DLL = os.environ["BNB_TEST_LIB"]
elif not os.path.exists(DLL):
    _so = os.path.join(ROOT, "bitsandbytes", "bitsandbytes", "libbitsandbytes_cpu.so")
    if os.path.exists(_so):
        DLL = _so

SHAPES = [  # (M, N, K, blocksize)
    (3, 5, 100, 64),
    (8, 4, 37, 8),
    (2, 3, 64, 64),
    (4, 6, 96, 32),
    (1, 7, 150, 24),
]


def _fn():
    import ctypes
    lib = ctypes.CDLL(DLL)
    f = lib.cgemm_8bit_inference_cpu_fp32
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
                  ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong]
    return f


def dump(outpath):
    import ctypes
    f = _fn()
    rng = np.random.default_rng(5)
    out = {}
    for j, (M, N, K, bs) in enumerate(SHAPES):
        A = rng.normal(0, 1, M * K).astype(np.float32)
        B = rng.integers(0, 256, N * K, dtype=np.uint8)
        am = rng.uniform(0.01, 1.0, N * ((K + bs - 1) // bs)).astype(np.float32)
        o = np.zeros(M * N, np.float32)
        f(A.ctypes.data, B.ctypes.data, am.ctypes.data, o.ctypes.data, M, N, K,
          K, K, N, bs)
        out["%d_o" % j] = o.copy()
    np.savez(outpath, **out)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
        return 0
    td = tempfile.mkdtemp(prefix="bnb_g8p_")
    av = os.path.join(td, "avx.npz")
    sc = os.path.join(td, "scalar.npz")
    env = dict(os.environ)
    env.pop("BNB_CPU_NO_AVX2", None)
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", av], check=True, env=env)
    env["BNB_CPU_NO_AVX2"] = "1"
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", sc], check=True, env=env)
    a = np.load(av)
    b = np.load(sc)
    md = 0.0
    for k in a.files:
        md = max(md, float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)))))
    ok = md < 1e-3
    print("compared %d arrays: max abs diff %.3e -> %s" % (len(a.files), md, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
