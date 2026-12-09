# -*- coding: utf-8 -*-
"""probe_unet_seg_parity.py — 组装段（conv_in→ResBlock→CrossAttn→ResBlock→conv_out）与 torch 同权重对拍。

这一步补上之前缺的"跨栈对拍"：用同一组权重在 torch 里重搭同拓扑，比较前向输出与 dX。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.unet_train_seg import UNetSegmentTrain

torch.set_num_threads(6)
dev = C.DevCtx(arena_mb=3000, name="parity").activate()

N, cin, Cc, H, W, G, ck, tk = 2, 4, 64, 8, 8, 8, 128, 7
seg = UNetSegmentTrain(dev, N, cin, Cc, H, W, G, ck, tk, seed=0)

rng = np.random.default_rng(0)
x_np = rng.standard_normal((N, cin, H, W)).astype(np.float32)
kv_np = (rng.standard_normal((N * tk, ck)) * 0.5).astype(np.float32)
dy_np = (rng.standard_normal((N, cin, H, W)) * 0.1).astype(np.float32)

# ---------- torch 双胞胎 ----------
def gn0(c, g):
    m = torch.nn.GroupNorm(g, c)
    with torch.no_grad():
        m.weight.fill_(1.0)
        m.bias.fill_(0.0)
    return m


def resblock_torch(rb, c, g):
    gn1, gn2 = gn0(c, g), gn0(c, g)
    c1 = torch.nn.Conv2d(c, c, 3, 1, 1)
    c2 = torch.nn.Conv2d(c, c, 3, 1, 1)
    with torch.no_grad():
        c1.weight.copy_(torch.from_numpy(rb.w1_np))
        c2.weight.copy_(torch.from_numpy(rb.w2_np))
        c1.bias.fill_(0.0)
        c2.bias.fill_(0.0)
    return lambda z: z + c2(torch.nn.functional.silu(gn2(c1(torch.nn.functional.silu(gn1(z))))))


cin_t = torch.nn.Conv2d(cin, Cc, 3, 1, 1)
cout_t = torch.nn.Conv2d(Cc, cin, 3, 1, 1)
with torch.no_grad():
    cin_t.weight.copy_(torch.from_numpy(seg.w_in_np))
    cout_t.weight.copy_(torch.from_numpy(seg.w_out_np))
    cin_t.bias.fill_(0.0)
    cout_t.bias.fill_(0.0)

Wq = torch.from_numpy(seg.xw['Wq']); Wk = torch.from_numpy(seg.xw['Wk'])
Wv = torch.from_numpy(seg.xw['Wv']); Wo = torch.from_numpy(seg.xw['Wo'])
bq = torch.from_numpy(seg.xw['bq']); bk = torch.from_numpy(seg.xw['bk'])
bv = torch.from_numpy(seg.xw['bv']); bo = torch.from_numpy(seg.xw['bo'])
rb1 = resblock_torch(seg.rb1, Cc, G)
rb2 = resblock_torch(seg.rb2, Cc, G)


def xattn(h, kv):
    xf = h.permute(0, 2, 3, 1).reshape(N * H * W, Cc)        # NHWC
    q = (xf @ Wq.T + bq).reshape(N, H * W, Cc)
    k = (kv @ Wk.T + bk).reshape(N, tk, Cc)
    v = (kv @ Wv.T + bv).reshape(N, tk, Cc)
    s = torch.einsum("nqc,nkc->nqk", q, k) / np.sqrt(float(Cc))
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("nqk,nkc->nqc", p, v)          # GPU 侧 bo 是加在 Wo 之后
    out = o.reshape(N * H * W, Cc) @ Wo.T + bo
    return out.reshape(N, H, W, Cc).permute(0, 3, 1, 2)


def full_torch(x, kv):
    h = cin_t(x)
    h = rb1(h)
    h = xattn(h, kv)
    h = rb2(h)
    return cout_t(h)


xt = torch.from_numpy(x_np.copy()).requires_grad_(True)
ref = full_torch(xt, torch.from_numpy(kv_np.copy()))
ref.backward(torch.from_numpy(dy_np.copy()))

# ---------- 核显 ----------
x_dev = dev.up(x_np.astype(np.float16))
kv_dev = dev.up(kv_np.astype(np.float16))
dy_dev = dev.up(dy_np.astype(np.float16))

y_dev = seg.forward(x_dev, N, kv_dev)
dev.q.finish()
got = dev.down(y_dev, (N, cin, H, W)).astype(np.float32)
dx_dev = seg.backward(dy_dev, N)
dev.q.finish()
gdx = dev.down(dx_dev, (N, cin, H, W)).astype(np.float32)

rel_fwd = np.linalg.norm(got - ref.detach().numpy()) / np.linalg.norm(ref.detach().numpy())
rel_dx = np.linalg.norm(gdx - xt.grad.numpy()) / np.linalg.norm(xt.grad.numpy())
print("  UNet 中段 同权重对拍：fwd rel %.2e · dX rel %.2e" % (rel_fwd, rel_dx))
print("  量级：ref std %.3f · got std %.3f · dX ref std %.4f · got std %.4f"
      % (ref.std().item(), got.std(), xt.grad.std().item(), gdx.std()))
