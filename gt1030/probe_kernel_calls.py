# -*- coding: utf-8 -*-
"""probe_kernel_calls.py — 内核调用计数探针（运行时，不碰业务代码）。

为什么需要它：本项目的系统性毛病是"内核写好了、注册进内核字典了，但一次都没被调度"
（f32_timestep / f32_scale_add / f32_softmax_bwd* 都是这样，见报告 A.17.41/A.17.60）。
静态扫描只能看出"名字有没有被引用"，看不出"这次训练到底跑没跑"，所以这里在
`pyopencl.Program` / `pyopencl.Kernel` 外面包一层计数代理：

  · 每个 `cl.Program(ctx, src)` 的源码里 `__kernel void NAME(` 都登记为"已编译"；
  · 每次取内核（`prog.NAME` / `prog['NAME']` / `cl.Kernel(prog,'NAME')`）记一次"被取用"；
  · 每次真正调用内核（`k(...)`）累加一次"被调度"。

然后原样跑 `bench_f32_unet.py`（默认 3 步 / N=1 / H=32），最后打印全量内核计数表：

  count == 0 且 fetched  -> 取到了却一次没跑（典型"注册了但没接线"）
  count == 0 且 not fetched -> 编译进去了但连取都没取过（更彻底的死代码）
  count  > 0 且很少       -> 说明它在当前配置下是"分支上的死路"（比如 H=32 时的 gn_bwd_loc）

用法：
    python gt1030/probe_kernel_calls.py [steps] [N] [H] [arena_mb] [adam]
默认：3 步、N=1、H=32、arena 4000 MB、adam=half（与 bench 的默认一致）。

注意：本文件只读业务代码，不修改任何 sd_fp32*.py；计数全部在内存里完成。
"""
from __future__ import annotations

import io
import json
import os
import re
import runpy
import sys

REPO = r"D:\work\bitsandbytes-CPU"
GT = os.path.join(REPO, "gt1030")
BENCH = os.path.join(GT, "bench_f32_unet.py")
OUT_JSON = r"D:\work\research\artifacts\bench_f32_unet_probe.json"

if REPO not in sys.path:
    sys.path.insert(0, REPO)
if GT not in sys.path:
    sys.path.insert(0, GT)

import pyopencl as cl  # noqa: E402

KRE = re.compile(r"__kernel\s+void\s+(\w+)\s*\(")

COUNTS = {}          # name -> 调用次数
FETCHED = {}         # name -> 取用次数
COMPILED = {}        # name -> 来自哪个 Program 的源码（只留一份）

_real_program = cl.Program
_real_kernel = cl.Kernel


def _names_in(src):
    """从内核源码里抓出所有 __kernel 名字。"""
    if isinstance(src, bytes):
        try:
            src = src.decode("utf-8", "replace")
        except Exception:
            return []
    if not isinstance(src, str):
        return []
    return KRE.findall(src)


class _K(object):
    """内核代理：只统计 `k(...)`，其余属性透传。"""

    __slots__ = ("_k", "name")

    def __init__(self, k, name):
        object.__setattr__(self, "_k", k)
        object.__setattr__(self, "name", name)

    def __call__(self, *a, **kw):
        COUNTS[self.name] = COUNTS.get(self.name, 0) + 1
        return self._k(*a, **kw)

    def __getattr__(self, nm):
        return getattr(object.__getattribute__(self, "_k"), nm)

    def __repr__(self):
        return "<K %s calls=%d>" % (self.name, COUNTS.get(self.name, 0))


class _Prog(object):
    """Program 代理：登记源码里的内核名，属性/下标访问返回计数内核。"""

    __slots__ = ("_p", "_names")

    def __init__(self, p, names):
        object.__setattr__(self, "_p", p)
        object.__setattr__(self, "_names", frozenset(names))
        for n in names:
            COMPILED.setdefault(n, "compiled")

    def build(self, *a, **kw):
        return _Prog(object.__getattribute__(self, "_p").build(*a, **kw),
                     object.__getattribute__(self, "_names"))

    def _wrap(self, nm, k):
        FETCHED[nm] = FETCHED.get(nm, 0) + 1
        # pyopencl 的 Program.__getattr__ 内部调的是模块级的 Kernel，而我们替换过它，
        # 所以 getattr 回来的可能已经是 _K；再包一层会把每次调用数成两次。
        if isinstance(k, _K):
            return k
        return _K(k, nm)

    def __getattr__(self, nm):
        names = object.__getattribute__(self, "_names")
        raw = getattr(object.__getattribute__(self, "_p"), nm)
        return self._wrap(nm, raw) if nm in names else raw

    def __getitem__(self, nm):
        names = object.__getattribute__(self, "_names")
        raw = object.__getattribute__(self, "_p")[nm]
        return self._wrap(nm, raw) if nm in names else raw

    def __repr__(self):
        return "<Prog %d kernels>" % len(object.__getattribute__(self, "_names"))


def _Program(*a, **kw):
    """替换 cl.Program：源码来自第 2 个位置参（context, src）或 kw。"""
    src = a[1] if len(a) > 1 else kw.get("source", kw.get("src"))
    return _Prog(_real_program(*a, **kw), _names_in(src))


def _Kernel(prog, name):
    """替换 cl.Kernel：兼容传入 _Prog 的情况。"""
    if isinstance(prog, _Prog):
        prog = object.__getattribute__(prog, "_p")
    return _K(_real_kernel(prog, name), name)


def _def_files():
    """静态扫 gt1030/*.py，给内核名找定义文件（只用于表格标注）。"""
    out = {}
    for fn in sorted(os.listdir(GT)):
        if not fn.endswith(".py"):
            continue
        try:
            txt = io.open(os.path.join(GT, fn), encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        for n in KRE.findall(txt):
            out.setdefault(n, fn)
    return out


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    arena = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    adam = sys.argv[5] if len(sys.argv) > 5 else "half"

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    cl.Program = _Program
    cl.Kernel = _Kernel
    print("[probe] 计数探针已挂载：Program/Kernel 代理生效", flush=True)
    print("[probe] 跑 bench_f32_unet.py %d 步 · N=%d · H=%d · arena=%d MB · adam=%s"
          % (steps, n, h, arena, adam), flush=True)

    argv_backup = sys.argv[:]
    sys.argv = [BENCH, str(steps), str(n), str(h), OUT_JSON, adam, str(arena)]
    try:
        runpy.run_path(BENCH, run_name="__main__")
    finally:
        sys.argv = argv_backup
        cl.Program = _real_program
        cl.Kernel = _real_kernel

    defs = _def_files()
    rows = []
    for name in sorted(set(COMPILED) | set(COUNTS) | set(FETCHED)):
        rows.append(dict(kernel=name, calls=COUNTS.get(name, 0),
                         fetches=FETCHED.get(name, 0),
                         defined_in=defs.get(name, "?")))
    rows.sort(key=lambda r: (-r["calls"], r["kernel"]))

    n_steps = steps + 1     # bench 里是 range(STEPS+1)，含 warm-up
    print("\n" + "=" * 96)
    print("内核调用计数表（%d 步含 warm-up；N=%d H=%d；%d 个内核编译进本次运行）"
          % (n_steps, n, h, len(rows)))
    print("=" * 96)
    print("%-30s %8s %8s %5s  %-26s %s" %
          ("kernel", "calls", "per-step", "fetch", "defined_in", "verdict"))
    print("-" * 96)
    for r in rows:
        if r["calls"] == 0:
            verdict = "NEVER CALLED (fetched)" if r["fetches"] else "DEAD (never fetched)"
        elif r["calls"] <= n_steps:
            verdict = "barely used"
        else:
            verdict = ""
        print("%-30s %8d %8.1f %5d  %-26s %s" %
              (r["kernel"], r["calls"], r["calls"] / float(n_steps),
               r["fetches"], r["defined_in"], verdict))
    print("-" * 96)
    dead = [r for r in rows if r["calls"] == 0]
    print("已编译 %d 个内核；本次运行真正调度过 %d 个；一次没跑 %d 个（其中取过但没调 %d、"
          "连取都没取 %d）"
          % (len(rows), sum(1 for r in rows if r["calls"] > 0), len(dead),
             sum(1 for r in dead if r["fetches"]), sum(1 for r in dead if not r["fetches"])))
    out = r"D:\work\research\artifacts\kernel_calls_probe.json"
    io.open(out, "w", encoding="utf-8").write(json.dumps(
        dict(config=dict(steps=n_steps, N=n, H=h, arena_mb=arena, adam=adam),
             kernels=rows), ensure_ascii=False, indent=2))
    print("（明细也写到了 %s）" % os.path.abspath(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
