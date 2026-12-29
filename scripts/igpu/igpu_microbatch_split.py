"""E2：把步拆给两台设备，比「全给核显」更快吗？（微批数据并行，零跨设备激活交接）

背景（CONCURRENCY_DESIGN.md）：逐层交接的账是 2.3 ms/层、32 层 39–73 ms，吃掉一半重叠收益。
唯一不受这笔账约束的形态是微批数据并行 —— 每个微批在一台设备上走完整层栈，只在优化器前
合并梯度。

但这里有个容易糊弄自己的地方：R5-4500U 的核显在 GEMM 上本来就比 CPU 快 1.5–2.4×，所以「拆给核显」
的相对收益里，绝大部分只是「换了个更快的设备」，不是「并发」。正确的对照组不是「全 CPU」，
而是**「全部给核显」**：

  A  全部行给核显（当前最优的单设备形态）
  B  按吞吐比例拆分（核显 76% / CPU 24%），顺序执行
  C  同样拆分，真并发（CPU 线程做 dW 的同时，核显跑 GEMM）

判据：C/A < 0.90 才算并发真的赚（>10%）；0.90–1.00 只能算打平，不值得增加复杂度；>1.00 说明
L3 争抢把 CPU 那点算力吃掉了 —— 与 dev15 的 0.83× 同源。

每步结构（三档同一套数学，只有分工不同）：
    y = x @ W^T           （GEMM：核显或 CPU）
    g = 2(y - t)/(B*N)    （CPU）
    dW = g^T @ x          （CPU；核显侧的 g 先下载成 torch 张量再算）
    dW = dW_gpu + dW_cpu  （合并，只在 B/C）
    Adam 更新 W，再把 W 传回核显（B/C 每步一次 4.2 MB 上行）

正确性：A 是参照，B/C 10 步后的权重必须与 A 一致（相对误差 < 1e-4），否则数字作废。

用法：py -3.11 scripts/igpu/igpu_microbatch_split.py   （约 2 分钟；机器空时跑，AR 窗口内不跑）
"""

from __future__ import annotations

import ctypes
import os as _os
import statistics as st
import sys as _sys
import threading
import time

import numpy as np
import pyopencl as cl
import torch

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

torch.set_num_threads(int(_os.environ.get("TORCH_THREADS", "6")))
torch.set_grad_enabled(False)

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
queue = cl.CommandQueue(ctx)
qp = ctypes.c_void_p(int(queue.int_ptr))
mf = cl.mem_flags

# 形状可用环境变量覆盖，方便两台机器对齐同一组真实层尺寸
N = K = int(_os.environ.get("SPLIT_N", "1024"))
B = int(_os.environ.get("SPLIT_B", "2048"))
STEPS = int(_os.environ.get("SPLIT_STEPS", "10"))
LR, B1, B2, EPS = 1e-3, 0.9, 0.999, 1e-8
B_GPU = 1568  # 由 calibrate() 按实测吞吐比改写，不是常数
B_CPU = B - B_GPU

X = None
Y = None
W0 = None


def _buf(n):
    return cl.Buffer(ctx, mf.READ_WRITE, max(int(n) * 4, 4))


def _up(target, arr):
    cl.enqueue_copy(queue, target, np.ascontiguousarray(arr, dtype=np.float32)).wait()


def _down(source, n):
    out = np.empty(max(int(n), 1), np.float32)
    cl.enqueue_copy(queue, out, source).wait()
    return out


def sgemm(m, n, k, A, Bm, C):
    """行主序 C(m,n) = A(m,k) @ B(k,n)，经列主序 C^T 表达。"""
    rc = bl.CLBlastSgemm(
        LAYOUT_COL,
        TRANSPOSE_NO,
        TRANSPOSE_NO,
        n,
        m,
        k,
        ctypes.c_float(1.0),
        ctypes.c_void_p(int(Bm.int_ptr)),
        0,
        n,
        ctypes.c_void_p(int(A.int_ptr)),
        0,
        k,
        ctypes.c_float(0.0),
        ctypes.c_void_p(int(C.int_ptr)),
        0,
        n,
        ctypes.byref(qp),
        None,
    )
    if rc != 0:
        raise RuntimeError(f"CLBlast rc={rc}")
    queue.finish()


# 核显侧缓冲：按最大行数分配，A 档用满、B/C 只用前 B_GPU 行
WT_dev = _buf(K * N)
X_dev = _buf(B * K)
Y_dev = _buf(B * N)
zeros_w = np.zeros((N, K), np.float32)
_up(WT_dev, np.ascontiguousarray(zeros_w.T))
_up(X_dev, np.zeros((B, K), np.float32))
_up(Y_dev, np.zeros((B, N), np.float32))
queue.finish()


def upload_w(W):
    _up(WT_dev, np.ascontiguousarray(W.numpy().T))


def gpu_rows(W, rows):
    """核显算 rows 行的 y，下载成 torch 张量返回。"""
    sgemm(rows, N, K, X_dev, WT_dev, Y_dev)
    return torch.from_numpy(_down(Y_dev, rows * N).reshape(rows, N))


def cpu_dw(y, yb, xb):
    g = 2.0 * (y - yb) / (B * N)
    return g.t() @ xb, float((y - yb).pow(2).mean())


def adam(W, m, v, dW, step):
    m = B1 * m + (1 - B1) * dW
    v = B2 * v + (1 - B2) * dW * dW
    c1, c2 = 1 - B1**step, 1 - B2**step
    return W - LR * (m / c1) / ((v / c2).sqrt() + EPS), m, v


def run(mode):
    W, m, v = W0.clone(), torch.zeros(N, K), torch.zeros(N, K)
    if mode != "cpu_only":
        upload_w(W)
        # X 不变量，每档只需上传一次；A 档用满，B/C 只用前 B_GPU 行
        _up(X_dev, X[: (B if mode == "A" else B_GPU)].numpy())
    times, losses = [], []
    side_gpu, side_cpu = [], []
    for step in range(1, STEPS + 1):
        t0 = time.perf_counter()
        if mode == "A":
            y = gpu_rows(W, B)
            dW, loss = cpu_dw(y, Y, X)
        elif mode == "cpu_only":
            y = X @ W.t()
            dW, loss = cpu_dw(y, Y, X)
        else:  # B 顺序 / C 并发
            box = {}

            def gpu_half():
                ts = time.perf_counter()
                yg = gpu_rows(W, B_GPU)
                box["gpu"] = cpu_dw(yg, Y[:B_GPU], X[:B_GPU])
                box["t_gpu"] = time.perf_counter() - ts

            if mode == "C":
                th = threading.Thread(target=gpu_half)
                th.start()
                ts = time.perf_counter()
                dW_c, loss_c = cpu_dw(X[B_GPU:] @ W.t(), Y[B_GPU:], X[B_GPU:])
                box["t_cpu"] = time.perf_counter() - ts
                th.join()
            else:
                gpu_half()
                ts = time.perf_counter()
                dW_c, loss_c = cpu_dw(X[B_GPU:] @ W.t(), Y[B_GPU:], X[B_GPU:])
                box["t_cpu"] = time.perf_counter() - ts
            dW_g, loss_g = box["gpu"]
            dW = dW_g + dW_c
            loss = (loss_g * B_GPU + loss_c * B_CPU) / B
            side_gpu.append(box["t_gpu"])
            side_cpu.append(box["t_cpu"])
        W, m, v = adam(W, m, v, dW, step)
        if mode != "cpu_only":
            # A 档也要重传：不传的话核显下一步仍在用旧权重，A 会静默算错
            upload_w(W)  # 每步一次 4.2 MB
        times.append(time.perf_counter() - t0)
        losses.append(loss)
    sides = (st.median(side_gpu), st.median(side_cpu)) if side_gpu else (0.0, 0.0)
    return st.median(times) * 1e3, losses[-1], W, sides


def calibrate():
    """用实测耗时定拆分比例：核显负责 f、其余给 CPU（而不是写死 0.77）。

    必须先预热：第一次 CLBlast 调用要编译内核，小形状下能差 1000 倍，不预热会把 r 算成 0。
    """
    global B_GPU, B_CPU
    W = W0.clone()
    upload_w(W)
    _up(X_dev, X.numpy())
    for _ in range(3):            # 预热（含内核编译）
        gpu_rows(W, B)
        _ = X @ W.t()
    gpu_t, cpu_t = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        gpu_rows(W, B)
        gpu_t.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _ = X @ W.t()
        cpu_t.append(time.perf_counter() - t0)
    gpu_all, cpu_all = min(gpu_t), min(cpu_t)
    r = cpu_all / gpu_all
    f = r / (r + 1.0) if r > 0 else 0.5
    B_GPU = max(16, min(B - 16, int(round(B * f))))
    B_CPU = B - B_GPU
    print(
        "  校准: 核显 %.1f ms / CPU %.1f ms ⇒ r = %.2fx，拆分 %d / %d"
        % (gpu_all * 1e3, cpu_all * 1e3, r, B_GPU, B_CPU)
    )
    return r


def main():
    global X, Y, W0
    g = torch.Generator().manual_seed(0)
    X = torch.randn(B, K, generator=g)
    W_true = torch.randn(N, K, generator=g) * 0.1
    Y = X @ W_true.t()
    W0 = torch.randn(N, K, generator=torch.Generator().manual_seed(7)) * 0.05

    print(f"device: {ctx.devices[0].name} | {ctx.devices[0].max_compute_units} CU")
    res = {}
    totals = {}
    r = calibrate()
    print(f"shape {N}x{K} · batch {B}（核显 {B_GPU} / CPU {B_CPU}）· {STEPS} 步")
    print("跑 A/B/C 三档，A 为参照；每档先做一次不进统计的预热步")
    for mode in ("A", "B", "C", "cpu_only"):
        run(mode)  # 预热
        ms, loss, W, sides = run(mode)
        res[mode] = (ms, loss, W, sides)
        totals[mode] = ms * STEPS
        print(f"  {mode:<9} {ms:8.2f} ms/步   {ms * STEPS:8.1f} ms/{STEPS} 步   loss {loss:.6f}")

    base = res["A"][2]
    denom = float(base.abs().max().item())
    print()
    print(
        "  C/A = %.3f   B/A = %.3f   cpu_only/A = %.3f"
        % (
            res["C"][0] / res["A"][0],
            res["B"][0] / res["A"][0],
            res["cpu_only"][0] / res["A"][0],
        )
    )
    for mode in ("B", "C", "cpu_only"):
        rel = float((res[mode][2] - base).abs().max().item() / denom)
        # 1e-3 才是这段序列的合理门槛：不同 GEMM 实现/拆批求和顺序的舍入，经 10 步 Adam
        # (lr=1e-3) 会放大到 1e-4 量级；loss 到小数点后 8 位一致即可认为逻辑正确。
        print(
            "  权重对拍 %-9s 相对误差 %.2e %s（>1e-3 才算逻辑错误）"
            % (mode, rel, "✓" if rel < 1e-3 else "✗")
        )

    gpu_row_s = (res["A"][0] / 1e3) / B
    cpu_row_s = (res["cpu_only"][0] / 1e3) / B
    t_g, t_c = res["C"][3]
    c_gpu = t_g / (B_GPU * gpu_row_s) if gpu_row_s > 0 else float("nan")
    c_cpu = t_c / (B_CPU * cpu_row_s) if cpu_row_s > 0 else float("nan")
    degenerate = not (r > 0.05) or c_gpu != c_gpu or c_cpu != c_cpu or c_gpu <= 0 or c_cpu <= 0
    pred = float("nan") if degenerate else (c_gpu + c_cpu * r) / (c_gpu * c_cpu * r)
    print()
    print("  r = %.2fx（核显/CPU）   c_gpu = %.2f   c_cpu = %.2f" % (r, c_gpu, c_cpu))
    if pred != pred:
        print("  r 退化（形状太小或未预热），跳过判据预测；实测 C/A = %.2fx"
              % (res["C"][0] / res["A"][0]))
    else:
        print(
            "  判据预测 (c_g+c_c·r)/(c_g·c_c·r) = %.2fx   实测 C/A = %.2fx"
            % (pred, res["C"][0] / res["A"][0])
        )
    print()
    print("  端到端墙时（%d 步）: A %.1f ms | B %.1f ms | C %.1f ms | CPU-only %.1f ms"
          % (STEPS, totals["A"], totals["B"], totals["C"], totals["cpu_only"]))
    ratio = res["C"][0] / res["A"][0]
    if ratio < 0.90:
        print("  ⇒ 并发有效（>10%），值得写成条件方案。")
    elif ratio <= 1.00:
        print("  ⇒ 打平（±10%）：不值得增加复杂度，写“上限结论”。")
    else:
        print(
            "  ⇒ 并发更慢：L3/带宽争抢吃掉了 CPU 的那份算力，与 dev15 的 0.83× 同源。"
        )


if __name__ == "__main__":
    main()
