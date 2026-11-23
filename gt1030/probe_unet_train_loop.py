# -*- coding: utf-8 -*-
"""probe_unet_train_loop.py — 整网 UNet 真的**训练**起来：loss 是否下降。

做法（最小可信闭环）：
  1. 固定一张随机目标 y*
  2. loss = mean((net(x, ctx) - y*)^2)，梯度在 host 算（2*(y-y*)/numel），回传 device
  3. backward 得到各权重梯度
  4. host SGD 更新所有可训练权重（卷积 / ResBlock / cross-attn / GN 的 gamma,beta）
  5. 看 loss 是否单调下降

这一步才是"训练跑通"：前面只是"梯度对"，这里是"参数真的在学"。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.unet_train_net import UNetTrain

dev = C.DevCtx(arena_mb=3000, name="train").activate()

N, cin, Cc, H, W, G, ck, tk = 2, 4, 32, 8, 8, 8, 64, 5
net = UNetTrain(dev, N, cin, Cc, H, W, G, ck, tk, seed=0)

rng = np.random.default_rng(1)
x_np = rng.standard_normal((N, cin, H, W)).astype(np.float32)
kv_np = (rng.standard_normal((N * tk, ck)) * 0.5).astype(np.float32)
y_star = rng.standard_normal((N, cin, H, W)).astype(np.float32)

x_dev = dev.up(x_np.astype(np.float16))
kv_dev = dev.up(kv_np.astype(np.float16))


# ---------- 权重清单 ----------
def collect():
    """[(name, wbuf, gbuf, n_elem, dtype)]"""
    items = [
        ('conv_in', net.w_in, net.dw_in, net.w_in_np.size, np.float16),
        ('conv_cat', net.w_cat, net.dw_cat, net.w_cat_np.size, np.float16),
        ('conv_out', net.w_out, net.dw_out, net.w_out_np.size, np.float16),
    ]
    for tag, blk in (('d1a', net.d1a), ('d1b', net.d1b), ('ma', net.m_a), ('mb', net.m_b),
                     ('u1a', net.u1a), ('u1b', net.u1b), ('u1c', net.u1c)):
        items.append((tag + '.w1', blk.wT1, blk.dw1, blk.C * 9 * blk.C, np.float16))
        items.append((tag + '.w2', blk.wT2, blk.dw2, blk.C * 9 * blk.C, np.float16))
        for g_i, gn in enumerate((blk.gn1, blk.gn2)):
            items.append(('%s.gn%d.g' % (tag, g_i + 1), gn.gamma, gn.dgamma, blk.C, np.float16))
            items.append(('%s.gn%d.b' % (tag, g_i + 1), gn.beta, gn.dbeta, blk.C, np.float16))
    xa = net.xa
    for nm, wb, gb in (('q', xa.q, xa.dwq), ('k', xa.k, xa.dwk),
                       ('v', xa.v, xa.dwv), ('o', xa.o, xa.dwo)):
        items.append(('xa.' + nm, wb, gb, net.C * (net.C if nm in 'qo' else net.ck), np.float16))
    for i, (wb, gb) in enumerate(((xa.qb, xa.dbq), (xa.kb, xa.dbk),
                                  (xa.vb, xa.dbv), (xa.ob, xa.dbo))):
        items.append(('xa.b%d' % i, wb, gb, net.C, np.float16))
    return items


PARAMS = collect()          # 别叫 W：会遮蔽宽度 W（这坑踩第二次了）
print("  可训练张量 %d 个 · 合计 %.2f M 参数"
      % (len(PARAMS), sum(n for _, _, _, n, _ in PARAMS) / 1e6))

LR = 0.05


def sgd_update():
    for name, wb, gb, n, dt in PARAMS:
        # 梯度缓冲的 dtype 不统一（卷积/ResBlock 是 half，GN 的 dgamma/dbeta 是 float）
        # 用 buffer 字节数判定，避免按 n*4 读 half 缓冲导致 INVALID_VALUE
        gdt = np.float32 if gb.size >= n * 4 else np.float16
        g = dev.down(gb, (n,), gdt).astype(np.float32)
        w = dev.down(wb, (n,), dt).astype(np.float32)
        w -= LR * g
        dev.up_into(wb, w.astype(dt))


def loss_and_grad():
    y = net.forward(x_dev, kv_dev)
    dev.q.finish()
    y_np = dev.down(y, (N, cin, H, W)).astype(np.float32)
    diff = y_np - y_star
    loss = float((diff ** 2).mean())
    dy_np = (2.0 * diff / diff.size).astype(np.float16)
    dy = dev.up(dy_np)
    net.backward(dy)
    dev.q.finish()
    return loss, y


losses = []
t0 = time.perf_counter()
for it in range(41):
    loss, y = loss_and_grad()
    losses.append(loss)
    if it % 5 == 0 or it == 40:
        print("  step %2d  loss %.6f" % (it, loss))
    if it < 40:
        sgd_update()
dt = (time.perf_counter() - t0) / 41
print("  平均 %.1f ms/步（fwd+bwd+host SGD）" % (dt * 1e3))
print("  loss %.6f → %.6f（下降 %.1f%%）"
      % (losses[0], losses[-1], 100 * (1 - losses[-1] / losses[0])))
