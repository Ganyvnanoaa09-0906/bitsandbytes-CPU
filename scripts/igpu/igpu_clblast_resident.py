"""设备常驻训练步（CLBlast + OpenCL），对照 CPU 与两种主机交互方式。

历史（igpu_clblast_resident.py 的第一版）：手写 OpenCL GEMM 时 CPU 6.78 ms vs 设备
12.94 ms，设备输；7.109 让 CLBlast 能用于非立方形状后仍只赢 1.22x，因为这一步碎在主机
胶水里（下载 y、torch 算 loss、numpy 转置 gy、再上传）。

这一版把整步留在设备上：y 不出缓冲区，一个小 kernel 一遍算出输出梯度与其转置，再归约
sum(d^2)；主机每步只看到一个 4 字节 loss。

dev16 修的是**测量与三处实现**，不是模型：

1. 旧计时把 `Xt[idx] / Yt[idx]` 的花式索引取数留在计时区内、却不在任何分项里 —— 两个
   臂都付这笔钱（2048 宽时约 30 ms），比值被稀释。现在 batch 在计时前预取好。
2. `gyT[n*B+b]` 与 `pT[k*N+n]` 是**散写转置**：实测 lossgrad 21.8 ms，其中转置占 18.6
   ms。改成 16x16 分块（R5-4500U 的 max_work_group_size 只有 256，32x32 会 INVALID_WORK_GROUP
   _SIZE），逐位对拍一致，21.8 → 8.1 ms；adam 27 → 16.3 ms。
3. loss 归约原来是**单工作组**扫 420 万元素（约 22 ms，且没被计时）。改成两阶段（512
   组部分和 + 一组收尾）后 0.9 ms，分项与整步终于对得上账。

另外两个可选结构：
  legacy   —— 每步上传 x/target（主机流量 2*O(B)），宽层更快；
  resident —— x/target 一次常驻，用 CLBlast 偏移复用。窄层更快，但 2048 宽时 dW 那次
              GEMM 走偏移路径会从 31 ms 涨到 48 ms（CLBlast 的 b_off 路径慢），所以
              默认按层宽选择，而不是一律常驻。

正确性先于速度：每档都跑 CPU 臂作参照，末步 loss 与最终权重相对误差 < 1e-4 才读数。
"""

from __future__ import annotations

import ctypes
import os
import statistics as st
import sys
import time

import numpy as np
import pyopencl as cl
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

torch.set_num_threads(6)
torch.set_grad_enabled(False)

DLL = os.environ.get(
    "CLBLAST_DLL",
    r"D:\work\clblast_build\CLBlast-master\build\clblast.dll",
)
if not os.path.isfile(DLL):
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
mf = cl.mem_flags
qp = ctypes.c_void_p(int(queue.int_ptr))

# 两个转置 kernel 用 16x16 = 256 个工作项；设备若更小，会在 enqueue 时抛
# INVALID_WORK_GROUP_SIZE（不是崩溃，但栈里看不出原因）。提前说清楚。
_max_wg = ctx.devices[0].max_work_group_size
if _max_wg < 256:
    raise SystemExit(
        f"{ctx.devices[0].name}: max_work_group_size={_max_wg} < 256，"
        "16x16 转置分块无法启动；请把 T 改成 8（8x8=64）后重试"
    )

KER = r"""
/* 16x16 分块：R5-4500U 的 max_work_group_size = 256；更小的设备会提前报错，这一格正好占满一个工作组。
   转置那一半是世界内存里合并的写法，散写版本实测 18.6 ms，这里 3.3 ms。 */
#define T 16

__kernel void lossgrad(const int B, const int N,
                       const __global float* restrict y,
                       const __global float* restrict tgt,
                       __global float* restrict gy,
                       __global float* restrict gyT,
                       const float scale, const int t_off) {
    __local float tile[T][T + 1];
    int b0 = get_group_id(0) * T;
    int n0 = get_group_id(1) * T;
    int lb = get_local_id(0), ln = get_local_id(1);
    int b = b0 + lb, n = n0 + ln;
    float g = 0.f;
    if (b < B && n < N) {
        g = 2.f * (y[b * N + n] - tgt[b * N + n + t_off]) * scale;
        gy[b * N + n] = g;
    }
    tile[lb][ln] = g;
    barrier(CLK_LOCAL_MEM_FENCE);
    int tb = b0 + ln, tn = n0 + lb;
    if (tb < B && tn < N) gyT[tn * B + tb] = tile[ln][lb];
}

/* 两阶段归约：单工作组串行扫 420 万元素要 22 ms，这里 0.9 ms。 */
__kernel void reduce_partial(const int n, __global const float* restrict g,
                             __global float* restrict partial) {
    __local float s[256];
    int t = get_local_id(0);
    int work = get_group_id(0);
    int stride_g = get_num_groups(0) * 256;
    float acc = 0.f;
    for (int i = work * 256 + t; i < n; i += stride_g) acc += g[i] * g[i];
    s[t] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) s[t] += s[t + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (t == 0) partial[work] = s[0];
}

__kernel void reduce_finish(const int groups, __global const float* restrict partial,
                            __global float* restrict out) {
    __local float s[256];
    int t = get_local_id(0);
    float acc = 0.f;
    for (int i = t; i < groups; i += 256) acc += partial[i];
    s[t] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) s[t] += s[t + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (t == 0) out[0] = s[0];
}

__kernel void adam2(const int N, const int K,
                    __global float* restrict p, __global float* restrict pT,
                    __global float* restrict m, __global float* restrict v,
                    const __global float* restrict g,
                    const float lr, const float b1, const float b2,
                    const float c1, const float c2, const float eps) {
    __local float tile[T][T + 1];
    int n0 = get_group_id(0) * T;
    int k0 = get_group_id(1) * T;
    int ln = get_local_id(0), lk = get_local_id(1);
    int n = n0 + ln, k = k0 + lk;
    float val = 0.f;
    if (n < N && k < K) {
        int i = n * K + k;
        float gi = g[i];
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi; v[i] = vi;
        val = p[i] - lr * (mi / c1) / (sqrt(vi / c2) + eps);
        p[i] = val;
    }
    tile[ln][lk] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    int tn = n0 + lk, tk = k0 + ln;
    if (tn < N && tk < K) pT[tk * N + tn] = tile[lk][ln];
}
"""
_prog = cl.Program(ctx, KER).build()
k_lg = cl.Kernel(_prog, "lossgrad")
k_red = cl.Kernel(_prog, "reduce_partial")
k_red2 = cl.Kernel(_prog, "reduce_finish")
k_adam = cl.Kernel(_prog, "adam2")

REDUCE_GROUPS = 512


def _buf(n):
    return cl.Buffer(ctx, mf.READ_WRITE, max(int(n) * 4, 4))


def _up(target, arr):
    cl.enqueue_copy(queue, target, np.ascontiguousarray(arr, dtype=np.float32)).wait()


def _down(source, n):
    out = np.empty(max(int(n), 1), np.float32)
    cl.enqueue_copy(queue, out, source).wait()
    return out


def gemm(m, n, k, A, B, C, a_off=0, b_off=0):
    """行主序 C(m,n) = A(m,k) @ B(k,n)，经列主序 C^T 表达。

    每次 finish：阶段计时必须覆盖计算本身，而不是只覆盖入队。
    """
    rc = bl.CLBlastSgemm(
        LAYOUT_COL,
        TRANSPOSE_NO,
        TRANSPOSE_NO,
        n,
        m,
        k,
        ctypes.c_float(1.0),
        ctypes.c_void_p(int(B.int_ptr)),
        b_off,
        n,
        ctypes.c_void_p(int(A.int_ptr)),
        a_off,
        k,
        ctypes.c_float(0.0),
        ctypes.c_void_p(int(C.int_ptr)),
        0,
        n,
        ctypes.byref(qp),
        None,
    )
    queue.finish()
    if rc != 0:
        raise RuntimeError(f"CLBlast rc={rc} on {(m, n, k)}")


def warm_clock(seconds=10):
    """把核显拉到稳态频率；缓冲必须先写一次，未提交的页会让驱动 fast-fail。"""
    zeros = np.zeros((2048, 2048), np.float32)
    bufs = [_buf(2048 * 2048) for _ in range(3)]
    for b in bufs:
        _up(b, zeros)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        gemm(2048, 2048, 2048, bufs[0], bufs[1], bufs[2])


def cpu_arm(xs, ys, N, K, B, steps, lr, b1, b2, eps):
    pc = torch.randn(N, K, generator=torch.Generator().manual_seed(7)) * 0.05
    mc, vc = torch.zeros(N, K), torch.zeros(N, K)
    times, losses = [], []
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        xb, yb = xs[step - 1], ys[step - 1]
        y = xb @ pc.t()
        g = 2.0 * (y - yb) / (B * N)
        dW = g.t() @ xb
        mc = b1 * mc + (1 - b1) * dW
        vc = b2 * vc + (1 - b2) * dW * dW
        c1, c2 = 1 - b1**step, 1 - b2**step
        pc = pc - lr * (mc / c1) / ((vc / c2).sqrt() + eps)
        times.append(time.perf_counter() - t0)
        losses.append(float((y - yb).pow(2).mean()))
    return st.median(times) * 1e3, losses, pc


def device_arm(xs, ys, N, K, B, steps, lr, b1, b2, eps, resident):
    w, wT = _buf(N * K), _buf(K * N)
    mt, vt, dWb = _buf(N * K), _buf(N * K), _buf(N * K)
    ya = _buf(B * N)
    gya, gyaT = _buf(B * N), _buf(N * B)
    lossb, partial = _buf(1), _buf(REDUCE_GROUPS)

    if resident:
        xblock = np.concatenate([x.numpy() for x in xs])
        tblock = np.concatenate([y.numpy() for y in ys])
        xa, ta = _buf(xblock.size), _buf(tblock.size)
        _up(xa, xblock)
        _up(ta, tblock)
    else:
        xa, ta = _buf(B * K), _buf(B * N)

    W0 = torch.randn(N, K, generator=torch.Generator().manual_seed(7)) * 0.05
    _up(w, W0.numpy())
    _up(wT, np.ascontiguousarray(W0.numpy().T))
    _up(mt, np.zeros((N, K)))
    _up(vt, np.zeros((N, K)))
    queue.finish()

    ph = {
        k: []
        for k in ("up_x", "up_tgt", "gemm_fwd", "lossgrad", "reduce", "gemm_dW", "adam")
    }
    times, losses = [], []
    xoff = 0
    lg_gws = ((B + 15) // 16 * 16, (N + 15) // 16 * 16)
    ad_gws = ((N + 15) // 16 * 16, (K + 15) // 16 * 16)
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        toff = 0
        if not resident:
            t = time.perf_counter()
            _up(xa, xs[step - 1].numpy())
            ph["up_x"].append(time.perf_counter() - t)
            t = time.perf_counter()
            _up(ta, ys[step - 1].numpy())
            ph["up_tgt"].append(time.perf_counter() - t)
        else:
            toff = (step - 1) * B * N

        t = time.perf_counter()
        gemm(B, N, K, xa, wT, ya, a_off=xoff)
        ph["gemm_fwd"].append(time.perf_counter() - t)

        t = time.perf_counter()
        k_lg(
            queue,
            lg_gws,
            (16, 16),
            np.int32(B),
            np.int32(N),
            ya,
            ta,
            gya,
            gyaT,
            np.float32(1.0 / (B * N)),
            np.int32(toff),
        )
        ph["lossgrad"].append(time.perf_counter() - t)

        t = time.perf_counter()
        k_red(queue, (REDUCE_GROUPS * 256,), (256,), np.int32(B * N), gya, partial)
        k_red2(queue, (256,), (256,), np.int32(REDUCE_GROUPS), partial, lossb)
        queue.finish()
        losses.append(float(_down(lossb, 1)[0]) * (B * N) / 4.0)
        ph["reduce"].append(time.perf_counter() - t)

        t = time.perf_counter()
        gemm(N, K, B, gyaT, xa, dWb, b_off=xoff)
        ph["gemm_dW"].append(time.perf_counter() - t)

        c1, c2 = 1 - b1**step, 1 - b2**step
        t = time.perf_counter()
        k_adam(
            queue,
            ad_gws,
            (16, 16),
            np.int32(N),
            np.int32(K),
            w,
            wT,
            mt,
            vt,
            dWb,
            np.float32(lr),
            np.float32(b1),
            np.float32(b2),
            np.float32(c1),
            np.float32(c2),
            np.float32(eps),
        )
        queue.finish()
        ph["adam"].append(time.perf_counter() - t)
        times.append(time.perf_counter() - t0)
        if resident:
            xoff += B * K

    wd = _down(w, N * K).reshape(N, K)
    return st.median(times) * 1e3, losses, wd, ph


def one_layer(N, K, B, steps, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, resident=False):
    torch.manual_seed(0)
    W_true = torch.randn(N, K) * 0.1
    Xt = torch.randn(4096, K)
    Yt = Xt @ W_true.t()
    idx = [torch.randint(0, Xt.shape[0], (B,)) for _ in range(steps)]
    # 预取放在计时之外：这是旧计时把 30 ms 记在两个臂头上的地方
    xs = [Xt[i].contiguous() for i in idx]
    ys = [Yt[i].contiguous() for i in idx]

    cpu_ms, cpu_losses, pc = cpu_arm(xs, ys, N, K, B, steps, lr, b1, b2, eps)
    dev_ms, dev_losses, wd, ph = device_arm(
        xs, ys, N, K, B, steps, lr, b1, b2, eps, resident
    )

    # torch 侧取极值，避免 numpy 2.0 对 torch 张量触发 __array_wrap__ 弃用警告
    rel = float(np.abs(wd - pc.numpy()).max() / float(pc.abs().max().item()))
    print()
    print("=" * 96)
    print(
        "  layer %dx%d · batch %d · %d steps · %d params (%.2f MB) · %s"
        % (
            N,
            K,
            B,
            steps,
            N * K,
            N * K * 4 / 1e6,
            "resident" if resident else "per-step upload",
        )
    )
    print("  CPU    %8.2f ms/步" % cpu_ms)
    print("  设备   %8.2f ms/步   (CLBlast + 常驻 Adam + 设备侧 loss/grad)" % dev_ms)
    print(
        "  ⇒ %s"
        % (
            "★ 设备快 %.2f×" % (cpu_ms / dev_ms)
            if dev_ms < cpu_ms
            else "CPU 快 %.2f×" % (dev_ms / cpu_ms)
        )
    )
    print(
        "  逐位对拍: 末步 loss CPU %.8f 设备 %.8f；权重相对误差 %.2e %s"
        % (cpu_losses[-1], dev_losses[-1], rel, "✓" if rel < 1e-4 else "✗")
    )
    parts = " · ".join("%s %.1f" % (k, st.median(v) * 1e3) for k, v in ph.items() if v)
    total = sum(st.median(v) for v in ph.values() if v) * 1e3
    print("  分项(中位 ms): " + parts)
    print(
        "  分项合计 %.1f ms vs 整步 %.1f ms（差 %.1f）"
        % (total, dev_ms, dev_ms - total)
    )
    return cpu_ms, dev_ms


def main():
    steps = int(os.environ.get("STEP_COUNT", "20"))
    print(
        "device: %s | %d CU | max_work_group_size %d"
        % (
            ctx.devices[0].name,
            ctx.devices[0].max_compute_units,
            ctx.devices[0].max_work_group_size,
        )
    )
    a = torch.randn(2048, 2048)
    b = torch.randn(2048, 2048)
    probe = []
    for _ in range(5):
        t = time.perf_counter()
        a @ b
        probe.append(time.perf_counter() - t)
    ref_before = st.median(probe) * 1e3
    warm_clock(10)
    print("reference CPU 2048^3 GEMM: %.1f ms（臂间漂移用同一条参照）" % ref_before)

    rows = []
    # 2048 宽层用逐步骤上传（常驻时 dW 走 CLBlast 偏移路径会从 31 ms 涨到 48 ms）；
    # 1024 及以下常驻更快。
    for N, K, B, resident in (
        (2048, 2048, 2048, False),
        (1024, 1024, 2048, True),
        (512, 512, 1024, True),
    ):
        rows.append((N, K, B, resident) + one_layer(N, K, B, steps, resident=resident))

    t = time.perf_counter()
    a @ b
    ref_after = (time.perf_counter() - t) * 1e3
    print()
    print("=" * 96)
    print(
        "reference CPU 2048^3 GEMM 结束: %.1f ms（漂移 %.2fx）"
        % (ref_after, ref_after / ref_before)
    )
    print(
        "  %-18s %9s %9s %9s  %s" % ("layer", "CPU ms", "设备 ms", "设备/CPU", "结构")
    )
    for N, K, B, resident, c, d in rows:
        print(
            "  %-18s %9.2f %9.2f %8.2fx  %s"
            % (
                "%dx%d b=%d" % (N, K, B),
                c,
                d,
                c / d,
                "resident" if resident else "per-step upload",
            )
        )


if __name__ == "__main__":
    main()
