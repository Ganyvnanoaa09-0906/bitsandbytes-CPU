# -*- coding: utf-8 -*-
"""llama_halfstore.py — 把常驻引擎的 fp32 权重换成 **fp16 存储 + 按需 cast 到 fp32**（§7.122 下一步）。

动机（A.17.71 已论证精度安全）：
  24 层 fp32 权重 4.85 GB + lm_head 0.26 GB 超出本机可用显存；fp16 存储直接减半到 ~2.5 GB。
  精度侧：|w| 最大 153（离 fp16 上溢 65504 两个数量级），0.157% 落进 subnormal 但绝对步长 6e-8 可忽略。

设计（不改调用方语义）：
  * `store(name, fp32_dev_buf, n)`：建一块 half 缓冲，把 fp32 cast 进去，**然后释放 fp32 那块**（省显存）。
  * `fp32(name)`：返回一块可复用的 fp32 scratch（按元素数缓存、跨层复用），把 half cast 回来。
  * `bytes()` / `saved_bytes()`：记账，便于报告。

用法（接线点）：
  1. `hl = HalfStore(dev)`
  2. 原来 `self.wq = _alloc(ctx, array)` 之后加 `self.wq = hl.store('l0.wq', self.wq, n)`
  3. 原来 `sgemm(self.qw, X, ...)` → `sgemm(hl.fp32('l0.wq'), X, ...)`
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

SRC = r"""
__kernel void f2h(__global const float* src, __global half* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (half)src[i];
}
__kernel void h2f(__global const half* src, __global float* dst, int n) {
    int i = get_global_id(0);
    if (i < n) dst[i] = (float)src[i];
}
"""


def _grid(n):
    return ((int(n) + 255) // 256 * 256,)


class HalfStore(object):
    """fp16 权重的存取层。只依赖 pyopencl 队列与 `dev.buf(size)`。"""

    def __init__(self, dev):
        import pyopencl as cl
        self.dev = dev
        prog = cl.Program(dev.ctx, SRC).build()
        self.f2h = prog.f2h
        self.h2f = prog.h2f
        self._h = {}        # name -> (buf, n)
        self._scratch = {}  # n -> buf
        self._fp32_bytes = 0
        self._half_bytes = 0

    def store(self, name, fp32_buf, n):
        """把 fp32 缓冲转成 fp16 存储并**释放原 fp32 缓冲**。返回 half 缓冲。"""
        d = self.dev
        hb = d.buf(int(n) * 2)
        self.f2h(d.q, _grid(n), None, fp32_buf, hb, np.int32(n))
        d.q.finish()                      # ★ 必须先等 cast 完成再释放源缓冲
        d.release(fp32_buf)
        d.q.finish()
        self._h[name] = (hb, int(n))
        self._fp32_bytes += int(n) * 4
        self._half_bytes += int(n) * 2
        return hb

    def fp32(self, name):
        """把 half 权重 cast 到一块可复用的 fp32 scratch 并返回它。"""
        hb, n = self._h[name]
        d = self.dev
        sc = self._scratch.get(n)
        if sc is None:
            sc = d.buf(n * 4)
            self._scratch[n] = sc
        self.h2f(d.q, _grid(n), None, hb, sc, np.int32(n))
        return sc

    def bytes(self):
        return self._half_bytes

    def saved_bytes(self):
        return self._fp32_bytes - self._half_bytes

    def names(self):
        return list(self._h)


def selftest():
    """用小块张量验证：cast 精度、显存节省、scratch 复用。"""
    import gt1030.igpu_ctx as C
    dev = C.DevCtx(arena_mb=200, name="htest").activate()
    hl = HalfStore(dev)
    rng = np.random.default_rng(0)
    cases = [(1024, 2048), (2048, 512), (320, 256)]
    ref = {}
    for i, (r, c) in enumerate(cases):
        a = (rng.standard_normal((r, c)) * 0.02).astype(np.float32)
        buf = dev.up(a)
        hl.store('t%d' % i, buf, r * c)
        ref['t%d' % i] = a
    worst = 0.0
    for i, (r, c) in enumerate(cases):
        got = dev.down(hl.fp32('t%d' % i), (r, c), np.float32)
        a = ref['t%d' % i]
        rel = float(np.linalg.norm(got - a) / (np.linalg.norm(a) + 1e-12))
        worst = max(worst, rel)
        print("  张量 %d (%dx%d)：cast 相对误差 %.2e" % (i, r, c, rel))
    print("  保存 %.2f MB → %.2f MB（省 %.2f MB，%.0f%%）"
          % (hl._fp32_bytes / 1e6, hl.bytes() / 1e6, hl.saved_bytes() / 1e6,
             100 * hl.saved_bytes() / max(hl._fp32_bytes, 1)))
    print("  scratch 复用：%d 种尺寸, %d 块缓冲" % (len(hl._scratch), len(hl._scratch)))
    print("  最大相对误差 %.2e ⇒ %s" % (worst, "PASS" if worst < 1e-3 else "FAIL"))


if __name__ == '__main__':
    selftest()
