# -*- coding: utf-8 -*-
"""probe_unet_bisect.py — 整网逐级对拍：找出 down/up/cat 里到底是哪一级开始偏。

左边 torch 双胞胎（严格镜像实现），右边核显 forward 的 trace，
每一级打印 rel，第一级跳起来的位置就是问题所在。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.unet_train_net import UNetTrain

torch.set_num_threads(4)
dev = C.DevCtx(arena_mb=3000, name="bisect").activate()

N, cin, Cc, H, W, G, ck, tk = 2, 4, 32, 8, 8, 8, 64, 5
net = UNetTrain(dev, N, cin, Cc, H, W, G, ck, tk, seed=0)

rng = np.random.default_rng(0)
x_np = rng.standard_normal((N, cin, H, W)).astype(np.float32)
kv_np = (rng.standard_normal((N * tk, ck)) * 0.5).astype(np.float32)

x_dev = dev.up(x_np.astype(np.float16))
kv_dev = dev.up(kv_np.astype(np.float16))
y_dev = net.forward(x_dev, kv_dev)
dev.q.finish()
Tr = net.trace


# ---------- torch 双胞胎 ----------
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


def mkconv(wnp, cin_, cout):
    m = torch.nn.Conv2d(cin_, cout, 3, 1, 1)
    with torch.no_grad():
        m.weight.copy_(torch.from_numpy(wnp)); m.bias.fill_(0.)
    return m


m_in = mkconv(net.w_in_np, cin, Cc)
m_cat = mkconv(net.w_cat_np, 2 * Cc, Cc)
m_out = mkconv(net.w_out_np, Cc, cin)
gn_out = gn0(Cc, G)
d1a, d1b = rb_t(net.d1a, Cc, G), rb_t(net.d1b, Cc, G)
ma, mb = rb_t(net.m_a, Cc, G), rb_t(net.m_b, Cc, G)
u = [rb_t(b, Cc, G) for b in (net.u1a, net.u1b, net.u1c)]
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


def rel(snap, shape, ref):
    r = ref.detach().numpy()
    if isinstance(snap, tuple):                     # 该级缓冲已经被 arena 复用，读不回来
        return float('nan'), float('nan'), float(r.std())
    g = np.asarray(snap, dtype=np.float32)
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12)), float(g.std()), float(r.std())


xt = torch.from_numpy(x_np.copy())
kvt = torch.from_numpy(kv_np.copy())

lines = []
h = m_in(xt); lines.append(('conv_in', *rel(Tr['conv_in'], (N, Cc, H, W), h)))
h = d1a(h);    lines.append(('d1a', *rel(Tr['d1a'], (N, Cc, H, W), h)))
h = d1b(h);    lines.append(('d1b(skip)', *rel(Tr['d1b'], (N, Cc, H, W), h)))
skip_t = h
h = torch.nn.functional.avg_pool2d(h, 2) * 4.0
lines.append(('pool', *rel(Tr['pool'], (N, Cc, H // 2, W // 2), h)))
h = ma(h);     lines.append(('m_a', *rel(Tr['m_a'], (N, Cc, H // 2, W // 2), h)))
h = xattn(h, kvt); lines.append(('xattn', *rel(Tr['xattn'], (N, Cc, H // 2, W // 2), h)))
h = mb(h);     lines.append(('m_b', *rel(Tr['m_b'], (N, Cc, H // 2, W // 2), h)))
h = h.repeat_interleave(2, 2).repeat_interleave(2, 3)
lines.append(('up2', *rel(Tr['up2'], (N, Cc, H, W), h)))
cat_t = torch.cat([skip_t, h], dim=1)
lines.append(('cat', *rel(Tr['cat'], (N, 2 * Cc, H, W), cat_t)))
h = m_cat(cat_t); lines.append(('conv_cat', *rel(Tr['conv_cat'], (N, Cc, H, W), h)))
h = u[0](h);   lines.append(('u1a', *rel(Tr['u1a'], (N, Cc, H, W), h)))

print("  %-12s %10s %8s %8s" % ("级", "rel", "gpu std", "torch std"))
for name, r, gs, ts in lines:
    flag = '  <== 从这里开始偏' if r > 3e-2 else ''
    print("  %-12s %10.2e %8.3f %8.3f%s" % (name, r, gs, ts, flag))
