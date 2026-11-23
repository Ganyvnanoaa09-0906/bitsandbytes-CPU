# -*- coding: utf-8 -*-
"""probe_cross_train.py — UNet cross-attention 的训练步（fwd+bwd）对拍 torch + 计时。

SD1.5 的 cross-attn 形状：N=2, Cq=320, Ck=768, latent 32×32（Tq=1024）, 文本 77 token。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.igpu_attn_cross import CrossAttn

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=3000, name="xattn").activate()

N, Cq, Ck, H, W, Tk = 2, 320, 768, 32, 32, 77
Tq = H * W
rng = np.random.default_rng(0)

ca = CrossAttn(dev, N, Cq, Ck, H, W, Tk)
Wq = rng.standard_normal((Cq, Cq)).astype(np.float32) * 0.06
Wk = rng.standard_normal((Cq, Ck)).astype(np.float32) * 0.06
Wv = rng.standard_normal((Cq, Ck)).astype(np.float32) * 0.06
Wo = rng.standard_normal((Cq, Cq)).astype(np.float32) * 0.06
bq, bk, bv, bo = (rng.standard_normal(Cq).astype(np.float32) * 0.01 for _ in range(4))
for buf, arr in ((ca.q, Wq), (ca.k, Wk), (ca.v, Wv), (ca.o, Wo),
                 (ca.qb, bq), (ca.kb, bk), (ca.vb, bv), (ca.ob, bo)):
    dev.up_into(buf, arr.astype(np.float16))

x = rng.standard_normal((N, Cq, H, W)).astype(np.float32)
kv = rng.standard_normal((N * Tk, Ck)).astype(np.float32)
x_dev = dev.up(x.astype(np.float16))
kv_dev = dev.up(kv.astype(np.float16))

# ---- torch 参考（同一窗口语义：每个样本只 attend 自己的 Tk）----
def torch_fwd(x_, kv_, wq, wk, wv, wo, bq_, bk_, bv_, bo_):
    xf = x_.permute(0, 2, 3, 1).reshape(N * Tq, Cq)          # NHWC
    q = xf @ wq.T + bq_
    k = kv_ @ wk.T + bk_
    v = kv_ @ wv.T + bv_
    qs = q.reshape(N, Tq, Cq)
    ks = k.reshape(N, Tk, Cq)
    vs = v.reshape(N, Tk, Cq)
    s = torch.einsum("nqc,nkc->nqk", qs, ks) / np.sqrt(Cq)
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("nqk,nkc->nqc", p, vs) + bo_
    out = o.reshape(N * Tq, Cq) @ wo.T + bo_
    return out.reshape(N, H, W, Cq).permute(0, 3, 1, 2)


xt = torch.from_numpy(x.copy()).requires_grad_(True)
kvt = torch.from_numpy(kv.copy()).requires_grad_(True)
Wl = [torch.from_numpy(a.copy()).requires_grad_(True) for a in (Wq, Wk, Wv, Wo)]
Bb = [torch.from_numpy(a.copy()).requires_grad_(True) for a in (bq, bk, bv, bo)]
ref = torch_fwd(xt, kvt, *Wl, *Bb)
dy = torch.randn_like(ref)
ref.backward(dy)

y_dev = ca.forward(x_dev, kv_dev, kv_dev)
dev.q.finish()
got = dev.down(y_dev, (N, Cq, H, W)).astype(np.float32)
rel_fwd = np.linalg.norm(got - ref.detach().numpy()) / np.linalg.norm(ref.detach().numpy())

dy_dev = dev.up(np.ascontiguousarray(dy.numpy().astype(np.float16)))
dx_dev = ca.backward(dy_dev)
dev.q.finish()
gdx = dev.down(dx_dev, (N, Cq, H, W)).astype(np.float32)
rel_dx = np.linalg.norm(gdx - xt.grad.numpy()) / np.linalg.norm(xt.grad.numpy())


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


t_step = bench(lambda: (ca.forward(x_dev, kv_dev, kv_dev), ca.backward(dy_dev)))
flops = 2 * (2 * N * Tq * Cq * Cq + 2 * N * Tk * Ck * Cq * 2 + 2 * N * Tq * Tk * Cq +
             2 * N * Tq * Cq * Cq) * 3
print("  cross-attn 训练步: %.1f ms · %.0f GFLOPS | fwd rel %.2e · dx rel %.2e"
      % (t_step, flops / (t_step / 1e3) / 1e9, rel_fwd, rel_dx))


def cpu_step():
    yy = torch_fwd(xt, kvt, *Wl, *Bb)
    yy.backward(torch.ones_like(yy))
    xt.grad = None
    kvt.grad = None
    for t in Wl + Bb:
        t.grad = None


cpu_ms = bench(cpu_step, 2)
print("  CPU 同结构同形状: %.1f ms · 核显/CPU = %.2fx" % (cpu_ms, t_step / cpu_ms))
