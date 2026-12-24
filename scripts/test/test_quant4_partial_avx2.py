# -*- coding: utf-8 -*-
"""AVX2 4-bit quantize with a partial last block (blocksize % 8 == 0, total % blocksize != 0).

Before: AVX2 only ran when total % blocksize == 0; a partial last block fell
back to the scalar path for the whole tensor. Now the AVX2 path handles the
partial block with a scalar tail.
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
    (1, 1000, 64),   # partial last block: 40 elements
    (3, 100, 32),    # total 300 -> 9 full + 12
    (2, 64, 64),     # exact / full blocks (regression)
    (5, 37, 8),      # many partial, blocksize 8
    (1, 1024, 128),
]


def _fn():
    import ctypes
    lib = ctypes.CDLL(DLL)
    f = lib.cquantize_blockwise_cpu_4bit_fp32
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
    return f


def dump(outpath):
    import ctypes
    f = _fn()
    out = {}
    rng = np.random.default_rng(42)
    for j, (m, n, bs) in enumerate(SHAPES):
        total = m * n
        A = rng.normal(0, 1, total).astype(np.float32)
        nb = (total + bs - 1) // bs
        for dt in (1, 2):  # FP4 / NF4
            am = np.zeros(nb, np.float32)
            o = np.full((total + 1) // 2, 0xAB, np.uint8)   # poison to catch no-write
            f(A.ctypes.data, am.ctypes.data, o.ctypes.data, bs, m, n, dt)
            out["%d_%d_%d_%d_am" % (j, dt, m, n)] = am.copy()
            out["%d_%d_%d_%d_o" % (j, dt, m, n)] = o.copy()
    np.savez(outpath, **out)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
        return 0
    td = tempfile.mkdtemp(prefix="bnb_q4p_")
    av = os.path.join(td, "avx.npz")
    sc = os.path.join(td, "scalar.npz")
    env = dict(os.environ)
    env.pop("BNB_CPU_NO_AVX2", None)
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", av], check=True, env=env)
    env["BNB_CPU_NO_AVX2"] = "1"
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", sc], check=True, env=env)
    a = np.load(av)
    b = np.load(sc)
    bad = []
    for k in a.files:
        if not k.endswith("_o"):
            if not np.array_equal(a[k], b[k]):
                bad.append(k)
            continue
        x = a[k].copy()
        y = b[k].copy()
        total = int(k.split("_")[2]) * int(k.split("_")[3])
        if total & 1:   # the low nibble of the last byte is padding (not an element)
            x[-1] &= 0xF0
            y[-1] &= 0xF0
        if not np.array_equal(x, y):
            bad.append(k)
    print("compared %d arrays (absmax + codes): %s" % (len(a.files),
          "identical ✓" if not bad else ("FAILED " + str(bad[:5]))))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
