# -*- coding: utf-8 -*-
"""AVX2 4-bit dequantize with a partial last block (n % blocksize != 0, n % 8 == 0).

Before: the AVX2 path required n % blocksize == 0; a partial last block fell
back to scalar. The AVX2 path now indexes absmax flat (row*n + k*2)/blocksize
like the scalar twin and handles partial blocks.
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

SHAPES = [  # (m, n, blocksize)
    (1, 1000, 64),
    (3, 104, 32),
    (2, 128, 48),
    (2, 64, 64),
    (1, 1024, 128),
    (3, 96, 64),
]


def _fn(nf4):
    import ctypes
    lib = ctypes.CDLL(DLL)
    f = lib.cdequantize_blockwise_cpu_nf4_fp32 if nf4 else lib.cdequantize_blockwise_cpu_fp4_fp32
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong]
    return f


def dump(outpath):
    import ctypes
    out = {}
    rng = np.random.default_rng(77)
    for j, (m, n, bs) in enumerate(SHAPES):
        total = m * n
        A = rng.integers(0, 256, (total + 1) // 2, dtype=np.uint8)
        am = rng.uniform(0.01, 2.0, (total + bs - 1) // bs).astype(np.float32)
        for nf4 in (False, True):
            o = np.zeros(total, np.float32)
            f = _fn(nf4)
            f(A.ctypes.data, am.ctypes.data, o.ctypes.data, bs, m, n)
            out["%d_%d_am" % (j, int(nf4))] = am
            out["%d_%d_o" % (j, int(nf4))] = o.copy()
    np.savez(outpath, **out)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
        return 0
    td = tempfile.mkdtemp(prefix="bnb_dq4p_")
    av = os.path.join(td, "avx.npz")
    sc = os.path.join(td, "scalar.npz")
    env = dict(os.environ)
    env.pop("BNB_CPU_NO_AVX2", None)
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", av], check=True, env=env)
    env["BNB_CPU_NO_AVX2"] = "1"
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", sc], check=True, env=env)
    a = np.load(av)
    b = np.load(sc)
    bad = [k for k in a.files if not np.array_equal(a[k], b[k])]
    print("compared %d arrays: %s" % (len(a.files),
          "bit-identical ✓" if not bad else ("FAILED " + str(bad[:5]))))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
