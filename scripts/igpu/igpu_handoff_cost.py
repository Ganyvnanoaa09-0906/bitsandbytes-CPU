"""E1：激活交接到底要多少钱？（决定「逐层交接」这条路是否值得写实现）

背景（CONCURRENCY_DESIGN.md 第三节）：一层一次的 CPU<->iGPU 激活交接是 33.6 MB，按 R5-4500U 实测的
14.7 GB/s copy 带宽算约 2.3 ms/层；32 层就是 39–73 ms/步，足以吃掉一半以上的重叠收益。

但那个 2.3 ms 是「核显空闲」时的 copy 带宽。真正的并发里，核显正在跑 GEMM，DMA 与计算抢同
一条 DDR4 —— 忙时的单程耗时才是要用的数。这个脚本只测这一件事：

  A. 核显空闲：16.8 MB 的 H2D / D2H 各测一次
  B. 核显满载：同一个队列上跑 GEMM 风暴，同时测同一个 16.8 MB 的一来一回
  C. 同上，但 copy 走**独立的 command queue**（dGPU/APU 的 copy 引擎可能与计算队列并行）

判据（写死，避免事后找台阶）：忙时单程 > 3 ms ⇒ 逐层交接按 32 层算是 96 ms/步，直接判死，
不再写实现；< 1.5 ms ⇒ 值得写 P1（逐层流水）。

用法：py -3.11 scripts/igpu/igpu_handoff_cost.py        （约 1 分钟）
      机器忙时不要跑——它测的就是「忙」，不测别人在忙。
"""

from __future__ import annotations

import ctypes
import os as _os
import statistics as st
import sys as _sys
import time

import numpy as np
import pyopencl as cl

# 归组 bootstrap：把仓库根加回 sys.path（与本目录其他脚本一致）
_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _here
while _root and not _os.path.isdir(_os.path.join(_root, "bitsandbytes")):
    _parent = _os.path.dirname(_root)
    if _parent == _root:
        break
    _root = _parent
for _p in (_root, _here):
    if _p and _p not in _sys.path:
        _sys.path.insert(0, _p)

try:
    _sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

DLL = _os.environ.get(
    "CLBLAST_DLL", r"D:\work\clblast_build\CLBlast-master\build\clblast.dll"
)
if not _os.path.isfile(DLL):
    raise SystemExit(f"CLBlast not found: {DLL} (set CLBLAST_DLL)")

bl = ctypes.CDLL(DLL)
bl.CLBlastSgemm.restype = ctypes.c_int
bl.CLBlastSgemm.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p),
]
LAYOUT_COL, TRANSPOSE_NO = 0, 111

ctx = cl.create_some_context(interactive=False)
q_compute = cl.CommandQueue(ctx)
q_copy = cl.CommandQueue(ctx)  # C 组专用：与计算队列分开
qp_compute = ctypes.c_void_p(int(q_compute.int_ptr))
qp_copy = ctypes.c_void_p(int(q_copy.int_ptr))

N = 2048
BYTES = N * N * 4  # 16.8 MB，一层激活的大小
host = np.zeros((N, N), np.float32)
dev = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, BYTES)
gemm_bufs = [cl.Buffer(ctx, cl.mem_flags.READ_WRITE, BYTES) for _ in range(3)]
for b in gemm_bufs:  # 必须先写一次：未提交的页会让驱动 fast-fail
    cl.enqueue_copy(q_compute, b, host).wait()
q_compute.finish()


def sgemm(q_ptr, a, b, c):
    rc = bl.CLBlastSgemm(
        LAYOUT_COL,
        TRANSPOSE_NO,
        TRANSPOSE_NO,
        N,
        N,
        N,
        ctypes.c_float(1.0),
        ctypes.c_void_p(int(b.int_ptr)),
        0,
        N,
        ctypes.c_void_p(int(a.int_ptr)),
        0,
        N,
        ctypes.c_float(0.0),
        ctypes.c_void_p(int(c.int_ptr)),
        0,
        N,
        ctypes.byref(q_ptr),
        None,
    )
    if rc != 0:
        raise RuntimeError(f"CLBlast rc={rc}")


def timed_roundtrip(queue, rounds=7):
    """D2H + H2D 各一次，返回 (下行 ms, 上行 ms, GB/s)。"""
    down, up = [], []
    for _ in range(rounds):
        t0 = time.perf_counter()
        cl.enqueue_copy(queue, host, dev).wait()
        down.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cl.enqueue_copy(queue, dev, host).wait()
        up.append(time.perf_counter() - t0)
    d, u = st.median(down), st.median(up)
    gbs = 2 * BYTES / (d + u) / 1e9
    return d * 1e3, u * 1e3, gbs


print(f"device: {ctx.devices[0].name} | {ctx.devices[0].max_compute_units} CU")
print(f"payload {BYTES / 1e6:.1f} MB per direction")

print("\n=== A：核显空闲 ===")
d, u, gbs = timed_roundtrip(q_compute)
print("  D2H %.2f ms | H2D %.2f ms | 合并 %.1f GB/s" % (d, u, gbs))

print("\n=== 预热核显 8 s（让频率到稳态）===")
t0 = time.perf_counter()
while time.perf_counter() - t0 < 8:
    sgemm(qp_compute, gemm_bufs[0], gemm_bufs[1], gemm_bufs[2])
    q_compute.finish()
print("  done")

print("\n=== B：核显满载，copy 走同一个计算队列 ===")
gemm_count = [0]
stop_at = time.perf_counter() + 6
d_samples, u_samples = [], []
while time.perf_counter() < stop_at:
    sgemm(qp_compute, gemm_bufs[0], gemm_bufs[1], gemm_bufs[2])
    if len(d_samples) < 7:
        t0 = time.perf_counter()
        cl.enqueue_copy(q_compute, host, dev).wait()
        d_samples.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cl.enqueue_copy(q_compute, dev, host).wait()
        u_samples.append(time.perf_counter() - t0)
    else:
        # 采样结束后仍要每轮同步：几千个 GEMM 堆在队列里会让驱动 fast-fail
        q_compute.finish()
    gemm_count[0] += 1
q_compute.finish()
busy_d, busy_u = st.median(d_samples) * 1e3, st.median(u_samples) * 1e3
print(
    "  D2H %.2f ms | H2D %.2f ms（%d 个 GEMM 期间）" % (busy_d, busy_u, gemm_count[0])
)

print("\n=== C：核显满载，copy 走独立队列 ===")
d2, u2 = [], []
stop_at = time.perf_counter() + 6
while time.perf_counter() < stop_at:
    sgemm(qp_compute, gemm_bufs[0], gemm_bufs[1], gemm_bufs[2])
    if len(d2) < 7:
        t0 = time.perf_counter()
        cl.enqueue_copy(q_copy, host, dev).wait()
        d2.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cl.enqueue_copy(q_copy, dev, host).wait()
        u2.append(time.perf_counter() - t0)
    else:
        q_compute.finish()   # 同样的理由：不让队列堆满
q_compute.finish()
q_copy.finish()
sep_d, sep_u = st.median(d2) * 1e3, st.median(u2) * 1e3
print("  D2H %.2f ms | H2D %.2f ms" % (sep_d, sep_u))

print("\n" + "=" * 72)
print("  场景              D2H ms   H2D ms   单程均值   32 层/步")
print("  " + "-" * 62)
for tag, dd, uu in (
    ("A 空闲", d, u),
    ("B 满载同队列", busy_d, busy_u),
    ("C 满载双队列", sep_d, sep_u),
):
    one = (dd + uu) / 2
    print("  %-16s %8.2f %8.2f %9.2f %10.1f ms" % (tag, dd, uu, one, one * 32))
print()
worst = max(busy_d, busy_u, sep_d, sep_u)
if worst > 3.0:
    print(
        "  ⇒ 判定：忙时单程 %.2f ms > 3 ms，逐层交接按 32 层 = %.0f ms/步，判死，不写 P1。"
        % (worst, worst * 32)
    )
elif worst < 1.5:
    print("  ⇒ 判定：忙时单程 %.2f ms < 1.5 ms，值得写逐层流水（P1）。" % worst)
else:
    print(
        "  ⇒ 判定：忙时单程 %.2f ms 在 1.5–3 ms，只有层数少或每层只交接一次时才值得。"
        % worst
    )
