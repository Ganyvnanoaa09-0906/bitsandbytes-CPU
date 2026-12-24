# -*- coding: utf-8 -*-
"""Strided SwiGLU fwd/bwd: the AVX2 path now handles arbitrary column strides.

Compares the AVX2 path with the scalar path (BNB_CPU_NO_AVX2=1, a child process
because has_avx2_cpu caches).  Non-contiguous views are made with column stride
2 and 3 (and a mixed one where every operand has its own stride).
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

CASES = {
    "contig": (1, 1, 1, 1, 1),
    "s2": (2, 2, 2, 2, 2),
    "s3": (3, 3, 3, 3, 3),
    "mixed": (2, 1, 3, 1, 2),
}


def _lib():
    import ctypes
    lib = ctypes.CDLL(DLL)
    f = lib.cfused_swiglu_strided_fwd_cpu
    f.restype = ctypes.c_longlong
    f.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_longlong,
                  ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_longlong,
                  ctypes.POINTER(ctypes.c_float), ctypes.c_longlong,
                  ctypes.c_longlong, ctypes.c_longlong]
    b = lib.cfused_swiglu_strided_bwd_cpu
    b.restype = ctypes.c_longlong
    b.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_longlong] * 3 + \
                 [ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_longlong,
                  ctypes.POINTER(ctypes.c_float), ctypes.c_longlong, ctypes.c_longlong,
                  ctypes.c_longlong, ctypes.c_longlong]
    return f, b


def dump(outpath):
    import ctypes
    ffn, bfn = _lib()
    FP = ctypes.POINTER(ctypes.c_float)
    M, D = 5, 37
    out = {}
    for name, (s1, s2, s3, s4, s5) in CASES.items():
        rng = np.random.default_rng(11)
        g = rng.normal(0, 1, M * D * s1).astype(np.float32)
        u = rng.normal(0, 1, M * D * s2).astype(np.float32)
        d = rng.normal(0, 1, M * D * s3).astype(np.float32)
        o = np.zeros(M * D, np.float32)
        ffn(g.ctypes.data_as(FP), D * s1, s1, u.ctypes.data_as(FP), D * s2, s2,
            o.ctypes.data_as(FP), D, M, D)
        out[name + "_fwd"] = o.copy()

        dg = np.zeros(M * D * s4, np.float32)
        du = np.zeros(M * D * s5, np.float32)
        bfn(g.ctypes.data_as(FP), D * s1, s1, u.ctypes.data_as(FP), D * s2, s2,
            d.ctypes.data_as(FP), D * s3, s3,
            dg.ctypes.data_as(FP), D * s4, s4, du.ctypes.data_as(FP), D * s5, s5, M, D)
        out[name + "_dg"] = dg.copy()
        out[name + "_du"] = du.copy()
    np.savez(outpath, **out)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
        return 0
    td = tempfile.mkdtemp(prefix="bnb_swiglu_")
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
    ok = md < 1e-5      # AVX2/scalar differ only in rounding (fma / vector path)
    print("compared %d arrays: max abs diff %.3e -> %s" % (len(a.files), md, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
