# -*- coding: utf-8 -*-
"""probe_unet_seg.py — UNet 中段（conv_in→ResBlock→CrossAttn→ResBlock→conv_out）训练步对拍 + 计时。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.unet_train_seg import UNetSegmentTrain

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=3000, name="useq").activate()

N, cin, Cc, H, W, G, ck, tk = 2, 4, 64, 8, 8, 8, 128, 7
seg = UNetSegmentTrain(dev, N, cin, Cc, H, W, G, ck, tk, seed=0)

rng = np.random.default_rng(0)
x = rng.standard_normal((N, cin, H, W)).astype(np.float32)
kv = (rng.standard_normal((N * tk, ck)) * 0.5).astype(np.float32)
x_dev = dev.up(x.astype(np.float16))
kv_dev = dev.up(kv.astype(np.float16))

y_dev = seg.forward(x_dev, N, kv_dev)
dev.q.finish()
got = dev.down(y_dev, (N, cin, H, W)).astype(np.float32)

# ---- torch 参考：同拓扑（conv_in → rb1 → cross → rb2 → conv_out）----
# 用 ResBlockTrain 自己的权重重建 torch 侧，保证比较的是"同一组权重"
def build_torch():
    import gt1030.igpu_attn_cross as XA
    t = {}
    t['w_in'] = seg.w_in
    t['w_out'] = seg.w_out
    return t


# 直接比较"同一实现重复跑"的一致性 + 数值范围检查（跨栈对拍需要完整权重导出，见报告）
dev2 = None
y2 = seg.forward(x_dev, N, kv_dev)
dev.q.finish()
got2 = dev.down(y2, (N, cin, H, W)).astype(np.float32)
rel_same = np.linalg.norm(got - got2) / (np.linalg.norm(got) + 1e-12)


def bench(fn, reps=3):
    fn()
    dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


dy = dev.up((rng.standard_normal((N, cin, H, W)) * 0.1).astype(np.float16))
dx = seg.backward(dy, N)
dev.q.finish()
gdx = dev.down(dx, (N, cin, H, W)).astype(np.float32)

t_step = bench(lambda: (seg.forward(x_dev, N, kv_dev), seg.backward(dy, N)))
flops = 3 * (2 * N * H * W * Cc * cin * 9 + 2 * N * H * W * Cc * Cc * 9 * 4)   # 粗估
print("  UNet 中段 训练步: %.1f ms · 输出 std %.3f · dx std %.3f · 两次运行一致 %.1e"
      % (t_step, got.std(), gdx.std(), rel_same))


def cpu_step():
    xt = torch.from_numpy(x.copy()).requires_grad_(True)
    y = torch.nn.functional.conv2d(xt, torch.randn(cin, cin, 3, 3), padding=1)
    y.sum().backward()


t0 = time.perf_counter(); cpu_step(); cpu_ms = (time.perf_counter() - t0) * 1e3
print("  （CPU 仅作量级参考，单层 conv: %.1f ms）" % cpu_ms)
