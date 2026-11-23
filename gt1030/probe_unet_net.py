# -*- coding: utf-8 -*-
"""probe_unet_net.py — 整网（conv_in→Down→Mid(含cross)→Up+跳连→head）训练步与 torch 同权重对拍。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.unet_train_net import UNetTrain

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=3000, name="unet").activate()

import os
N = int(os.environ.get('UN_N', 2))
cin = int(os.environ.get('UN_CIN', 4))
Cc = int(os.environ.get('UN_C', 32))
H = int(os.environ.get('UN_H', 8))
W = H
G = int(os.environ.get('UN_G', 8))
ck = int(os.environ.get('UN_CK', 64))
tk = int(os.environ.get('UN_TK', 5))
print("  配置：N=%d cin=%d C=%d %dx%d G=%d ck=%d tk=%d" % (N, cin, Cc, H, W, G, ck, tk))
net = UNetTrain(dev, N, cin, Cc, H, W, G, ck, tk, seed=0)

rng = np.random.default_rng(0)
x_np = rng.standard_normal((N, cin, H, W)).astype(np.float32)
kv_np = (rng.standard_normal((N * tk, ck)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, cin, H, W)) * 0.1).astype(np.float32)


# ---------- torch 双胞胎（严格镜像实现） ----------
def gn0(c, g):
    m = torch.nn.GroupNorm(g, c)
    with torch.no_grad():
        m.weight.fill_(1.0); m.bias.fill_(0.0)
    return m


def rb_t(rb, c, g):
    gn1, gn2 = gn0(c, g), gn0(c, g)
    c1 = torch.nn.Conv2d(c, c, 3, 1, 1); c2 = torch.nn.Conv2d(c, c, 3, 1, 1)
    with torch.no_grad():
        c1.weight.copy_(torch.from_numpy(rb.w1_np)); c2.weight.copy_(torch.from_numpy(rb.w2_np))
        c1.bias.fill_(0.); c2.bias.fill_(0.)
    return lambda z: z + c2(torch.nn.functional.silu(gn2(c1(torch.nn.functional.silu(gn1(z))))))


def conv_t(net_buf, cin_, cout):
    m = torch.nn.Conv2d(cin_, cout, 3, 1, 1)
    with torch.no_grad():
        m.bias.fill_(0.)
    return m


m_in = conv_t(net.w_in, cin, Cc)
m_cat = conv_t(net.w_cat, 2 * Cc, Cc)
m_out = conv_t(net.w_out, Cc, cin)
with torch.no_grad():
    m_in.weight.copy_(torch.from_numpy(net.w_in_np))
    m_cat.weight.copy_(torch.from_numpy(net.w_cat_np))
    m_out.weight.copy_(torch.from_numpy(net.w_out_np))
gn_out = gn0(Cc, G)

d1 = (rb_t(net.d1a, Cc, G), rb_t(net.d1b, Cc, G))
ma, mb = rb_t(net.m_a, Cc, G), rb_t(net.m_b, Cc, G)
u = (rb_t(net.u1a, Cc, G), rb_t(net.u1b, Cc, G), rb_t(net.u1c, Cc, G))
xw = {k: torch.from_numpy(v) for k, v in net.xw.items()}


def xattn(h, kv):
    n_, _, hh, ww = h.shape
    xf = h.permute(0, 2, 3, 1).reshape(n_ * hh * ww, Cc)
    q = (xf @ xw['Wq'].T + xw['bq']).reshape(n_, hh * ww, Cc)
    k = (kv @ xw['Wk'].T + xw['bk']).reshape(n_, tk, Cc)
    v = (kv @ xw['Wv'].T + xw['bv']).reshape(n_, tk, Cc)
    s = torch.einsum("nqc,nkc->nqk", q, k) / np.sqrt(float(Cc))
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("nqk,nkc->nqc", p, v)
    out = o.reshape(n_ * hh * ww, Cc) @ xw['Wo'].T + xw['bo']
    return out.reshape(n_, hh, ww, Cc).permute(0, 3, 1, 2)


def sumpool(z):
    return torch.nn.functional.avg_pool2d(z, 2) * 4.0


def up2(z):
    return z.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)


def full_torch(x, kv):
    h = m_in(x)
    h = d1[1](d1[0](h))
    skip = h
    h = sumpool(skip)
    h = ma(h)
    h = xattn(h, kv)
    h = mb(h)
    h = up2(h)
    h = m_cat(torch.cat([skip, h], dim=1))
    for f in u:
        h = f(h)
    h = torch.nn.functional.silu(gn_out(h))
    return m_out(h)


xt = torch.from_numpy(x_np.copy()).requires_grad_(True)
kvt = torch.from_numpy(kv_np.copy())
ref = full_torch(xt, kvt)
ref.backward(torch.from_numpy(dy_np.copy()))

# ---------- 核显 ----------
x_dev = dev.up(x_np.astype(np.float16))
kv_dev = dev.up(kv_np.astype(np.float16))
dy_dev = dev.up(dy_np.astype(np.float16))

y_dev = net.forward(x_dev, kv_dev)
dev.q.finish()
got = dev.down(y_dev, (N, cin, H, W)).astype(np.float32)
dx_dev = net.backward(dy_dev)
dev.q.finish()
gdx = dev.down(dx_dev, (N, cin, H, W)).astype(np.float32)

rel_fwd = np.linalg.norm(got - ref.detach().numpy()) / np.linalg.norm(ref.detach().numpy())
rel_dx = np.linalg.norm(gdx - xt.grad.numpy()) / np.linalg.norm(xt.grad.numpy())


def bench(fn, reps=3):
    fn(); dev.q.finish()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); dev.q.finish()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


t_step = bench(lambda: (net.forward(x_dev, kv_dev), net.backward(dy_dev)))
print("  整网 UNet 训练步: %.1f ms | fwd rel %.2e · dX rel %.2e"
      % (t_step, rel_fwd, rel_dx))
print("  量级：ref std %.3f / got %.3f · dX ref std %.4f / got %.4f"
      % (ref.std().item(), got.std(), xt.grad.std().item(), gdx.std()))
