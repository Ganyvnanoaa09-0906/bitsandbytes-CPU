# -*- coding: utf-8 -*-
"""unet_trainer.py — 给整网 UNet 配一个**device Adam** 的训练器。

为什么要有它：`probe_unet_train_loop.py` 里用 host SGD —— 53 个张量每步各一次往返，
把 36 ms 的 device 计算拖成 130 ms/步。这里把 Adam 全放进 device：
每个权重一份 fp32 master + m/v，每步只有若干次 kernel launch，没有 host 往返。

梯度 dtype 不统一（卷积/ResBlock/cross-attn 的权重梯度是 fp16，GN 的 dgamma/dbeta 与
cross-attn 的 bias 梯度是 fp32），所以分两条路：
  - fp16 梯度 → device Adam（大头）
  - fp32 梯度 → host Adam（小尾巴：GN gamma/beta、cross-attn bias，合计千级参数）
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

SRC = r"""
// fp32 master + m/v 常驻 device，输出 fp16 权重（conv/GEMM 直接吃）
__kernel void unet_adamw(__global float* w, __global float* m, __global float* v,
                         __global const half* g, __global half* wout, int n,
                         float lr, float b1, float b2, float eps, float bc1, float bc2) {
    int i = get_global_id(0);
    if (i >= n) return;
    float gi = (float)g[i];
    m[i] = b1 * m[i] + (1.f - b1) * gi;
    v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
    float upd = lr * (m[i] / bc1) / (sqrt(v[i] / bc2) + eps);
    w[i] -= upd;
    wout[i] = (half)w[i];
}
"""


def _kern(dev):
    if getattr(dev, "_unet_adam", None) is None:
        import pyopencl as cl
        prog = cl.Program(dev.ctx, SRC).build()
        dev._unet_adam = prog.unet_adamw
    return dev._unet_adam


class UNetTrainer(object):
    def __init__(self, net, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.net = net
        self.dev = dev = net.dev
        self.kern = _kern(dev)
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0
        self.dev_tensors = []      # (name, wbuf(fp16), gbuf(fp16), n, w_master, m, v)
        self.host_tensors = []     # (name, wbuf(fp16), gbuf, n, gdt, m, v)

        def add(name, wb, gb, n, host=False):
            n = int(n)
            if not host:
                w = dev.down(wb, (n,), np.float16).astype(np.float32)
                master = dev.up(w)
                m = dev.up(np.zeros(n, np.float32))
                v = dev.up(np.zeros(n, np.float32))
                self.dev_tensors.append((name, wb, gb, n, master, m, v))
            else:
                gdt = np.float32 if gb.size >= n * 4 else np.float16
                self.host_tensors.append((name, wb, gb, n, gdt,
                                          np.zeros(n, np.float32), np.zeros(n, np.float32)))

        add('conv_in', net.w_in, net.dw_in, net.w_in_np.size)
        add('conv_cat', net.w_cat, net.dw_cat, net.w_cat_np.size)
        add('conv_out', net.w_out, net.dw_out, net.w_out_np.size)
        for tag, blk in (('d1a', net.d1a), ('d1b', net.d1b), ('ma', net.m_a), ('mb', net.m_b),
                         ('u1a', net.u1a), ('u1b', net.u1b), ('u1c', net.u1c)):
            add(tag + '.w1', blk.wT1, blk.dw1, blk.C * 9 * blk.C)
            add(tag + '.w2', blk.wT2, blk.dw2, blk.C * 9 * blk.C)
            add(tag + '.gn1g', blk.gn1.gamma, blk.gn1.dgamma, blk.C, host=True)
            add(tag + '.gn1b', blk.gn1.beta, blk.gn1.dbeta, blk.C, host=True)
            add(tag + '.gn2g', blk.gn2.gamma, blk.gn2.dgamma, blk.C, host=True)
            add(tag + '.gn2b', blk.gn2.beta, blk.gn2.dbeta, blk.C, host=True)
        xa = net.xa
        add('xa.q', xa.q, xa.dwq, net.C * net.C)
        add('xa.k', xa.k, xa.dwk, net.C * net.ck)
        add('xa.v', xa.v, xa.dwv, net.C * net.ck)
        add('xa.o', xa.o, xa.dwo, net.C * net.C)
        for nm, wb, gb in (('bq', xa.qb, xa.dbq), ('bk', xa.kb, xa.dbk),
                           ('bv', xa.vb, xa.dbv), ('bo', xa.ob, xa.dbo)):
            add('xa.' + nm, wb, gb, net.C, host=True)
        add('gn_out.g', net.gn_out.gamma, net.gn_out.dgamma, net.C, host=True)
        add('gn_out.b', net.gn_out.beta, net.gn_out.dbeta, net.C, host=True)

    def step(self):
        dev = self.dev
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for name, wb, gb, n, master, m, v in self.dev_tensors:
            gsz = (n + 63) // 64 * 64
            self.kern(dev.q, (gsz,), None, master, m, v, gb, wb, np.int32(n),
                      np.float32(self.lr), np.float32(self.b1), np.float32(self.b2),
                      np.float32(self.eps), np.float32(bc1), np.float32(bc2))
        for name, wb, gb, n, gdt, m, v in self.host_tensors:
            g = dev.down(gb, (n,), gdt).astype(np.float32)
            w = dev.down(wb, (n,), np.float16).astype(np.float32)
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            w -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)
            dev.up_into(wb, w.astype(np.float16))
        return self.t
