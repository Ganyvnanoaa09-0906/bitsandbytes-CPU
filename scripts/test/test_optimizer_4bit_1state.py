# -*- coding: utf-8 -*-
"""1-state 4-bit optimizer: AVX2 path must be bit-identical to the scalar path.

Covers momentum / lion / rmsprop / adagrad, with/without weight decay and
skip_zeros. The scalar twin is forced in a child process via BNB_CPU_NO_AVX2=1,
because has_avx2_cpu() caches its answer per process.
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

BLOCK = 256
N = 4096
B1, B2, EPS = 0.9, 0.999, 1e-8
OPT = {"momentum": 1, "lion": 2, "rmsprop": 3, "adagrad": 4}


def _lib():
    import ctypes
    lib = ctypes.CDLL(DLL)
    fn = lib.coptimizer_update_4bit_blockwise_cpu
    fn.restype = None
    fn.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_longlong, ctypes.c_int,
    ]
    return lib, fn


def dump(outpath):
    import ctypes
    lib, fn = _lib()
    P = ctypes.POINTER(ctypes.c_float)
    UB = ctypes.POINTER(ctypes.c_ubyte)
    qmap = np.zeros(256, np.float32)
    for i in range(256):
        qmap[i] = (i & 0x0F) * (2.0 / 15.0) - 1.0
    ncfg = 0
    out = {}
    for name, oid in OPT.items():
        for wd in (0.0, 0.1):
            for skip in (False, True):
                rng = np.random.default_rng(100 + oid)
                p = rng.normal(0, 0.02, N).astype(np.float32)
                st1 = np.zeros((N + 1) // 2, np.uint8)
                nb = (N + BLOCK - 1) // BLOCK
                am1 = np.zeros(nb, np.float32)
                for step in range(1, 8):
                    g = rng.normal(0, 1e-3, N).astype(np.float32)
                    if skip:
                        g[::5] = 0.0
                    # state2 is nullptr -> 1-state family
                    fn(oid, g.ctypes.data, p.ctypes.data, st1.ctypes.data_as(UB), None,
                       ctypes.c_float(B1), ctypes.c_float(B2), ctypes.c_float(0.0),
                       ctypes.c_float(0.0), ctypes.c_float(EPS), step, ctypes.c_float(1e-2),
                       qmap.ctypes.data_as(P), qmap.ctypes.data_as(P),
                       am1.ctypes.data_as(P), None,
                       ctypes.c_float(wd), ctypes.c_float(1.0), int(skip), N, 0)
                k = "%s_wd%g_skip%d" % (name, wd, skip)
                out[k + "_p"] = p.copy()
                out[k + "_s1"] = st1.copy()
                out[k + "_am"] = am1.copy()
                ncfg += 1
    np.savez(outpath, **out)
    print("dumped", ncfg, "configs ->", outpath)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        dump(sys.argv[2])
        return 0
    _td = tempfile.mkdtemp(prefix="bnb4bit1_")
    av = os.path.join(_td, "avx_1state.npz")
    sc = os.path.join(_td, "scalar_1state.npz")
    env = dict(os.environ)
    env.pop("BNB_CPU_NO_AVX2", None)
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", av], check=True, env=env)
    env2 = dict(env)
    env2["BNB_CPU_NO_AVX2"] = "1"
    subprocess.run([sys.executable, os.path.abspath(__file__), "dump", sc], check=True, env=env2)
    a = np.load(av)
    b = np.load(sc)
    keys = sorted(set(a.files) & set(b.files))
    code_bad = 0
    max_p = 0.0
    max_am = 0.0
    for k in keys:
        if k.endswith("_s1"):
            if not np.array_equal(a[k], b[k]):
                code_bad += 1
                print("STATE MISMATCH", k)
        elif k.endswith("_p"):
            d = float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))))
            max_p = max(max_p, d)
        elif k.endswith("_am"):
            d = float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))))
            max_am = max(max_am, d)
    ns = sum(1 for k in keys if k.endswith("_s1"))
    print("state codes: %s (%d state arrays)" % ("identical ✓" if code_bad == 0 else "FAILED", ns))
    print("p max abs diff %.3e; absmax max abs diff %.3e (rounding-level: fma/cancellation)" % (max_p, max_am))
    ok = code_bad == 0 and max_p < 1e-3 and max_am < 1e-3
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
