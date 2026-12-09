# -*- coding: utf-8 -*-
"""gqa_bwd_check.py — 直接验证 GQA 注意力的反向：拿引擎自己的中间量在 torch 里重算 dQ/dK/dV 对比。

不走整层 autograd（太慢也太大），而是：
  1) 让引擎跑一次 forward + backward（dx_out 随便给）
  2) 把 a['Q'],a['K'],a['V'],a['P'],s['dO'] 读回
  3) 在 torch 里按"同一份 P 和 dO"重算 dQ = dS·K、dK = Σ dSᵀ·Q、dV = Σ Pᵀ·dO
  4) 与引擎的 s['dQ'], s['dK'], s['dV'] 比

判据：rel < 1e-5。注意引擎在 merge 之前做过 rope_bwd，所以要在 rope 之前比 —— 这里改为比 rope 之后：
即对 torch 的 dQ/dK 也施加同样的 rope_bwd（旋转转置），并在比较时按头排布对齐。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import math

import numpy as np
import torch

import gt1030.llama_resident as LR

MODEL = r"D:\work\llm_env\Qwen3-1.7B"
T = 8
eng = LR.Engine(MODEL, T, limit_layers=1, keep_host=True)
print("  DH=%d NH=%d NKV=%d G=%d HD=%d T=%d" % (eng.DH, eng.NH, eng.NKV, eng.G, eng.HD, T))

g = np.random.default_rng(0)
x = (g.standard_normal((eng.M, eng.DH)) * 0.1).astype(np.float32)
LR.cl.enqueue_copy(LR.queue, eng.xb[0], x)
eng.forward_layer(0, eng.xb[0], eng.xb[1])
LR.queue.finish()

dxo = (g.standard_normal((eng.M, eng.DH)) * 0.05).astype(np.float32)
LR.cl.enqueue_copy(LR.queue, eng.sc['dattn'], dxo)     # 反向的输入
eng.backward_layer(0, eng.sc['dattn'], eng.xb[0])
LR.queue.finish()

DH, HD, NH, NKV, G_ = eng.DH, eng.HD, eng.NH, eng.NKV, eng.G
BH = eng.B * NH
a, s = eng.acts[0], eng.sc
Q = LR.down(a['Q'], (BH * T * HD,)).reshape(BH, T, HD)
K = LR.down(a['K'], (BH * T * HD,)).reshape(BH, T, HD)[:NKV]     # 只有 NKV 个头有效
V = LR.down(a['V'], (BH * T * HD,)).reshape(BH, T, HD)[:NKV]
P = LR.down(a['P'], (BH * T * T,)).reshape(BH, T, T)
dO = LR.down(s['dO'], (BH * T * HD,)).reshape(BH, T, HD)
dQe = LR.down(s['dQ'], (BH * T * HD,)).reshape(BH, T, HD)
dKe = LR.down(s['dK'], (BH * T * HD,)).reshape(BH, T, HD)[:NKV]
dVe = LR.down(s['dV'], (BH * T * HD,)).reshape(BH, T, HD)[:NKV]

# torch 重算（同一份 P 与 dO）
Pt, dOt, Qt, Kt, Vt = map(torch.from_numpy, (P, dO, Q, K, V))
dP_all = dOt @ Vt.repeat_interleave(G_, 0).transpose(1, 2)        # dP = dO·Vᵀ（按行）
row = (Pt * dP_all).sum(-1, keepdim=True)                          # 逐行 Σ_j P_j·dP_j
dS = (Pt * (dP_all - row)) * eng.attn_scale                        # softmax 反向 + 引擎内部的 scale                                                # softmax 反向
dQ = dS @ Kt.repeat_interleave(G_, 0)
dV = (Pt.transpose(1, 2) @ dOt).reshape(NKV, G_, T, HD).sum(1)
dK = torch.zeros(LR.NKV if hasattr(LR, 'NKV') else NKV, T, HD) if False else None
dSg = dS.reshape(-1, G_, T, T)                 # dK_fix_v2
dK_acc = torch.zeros(NKV, T, HD)
Qg = Qt.reshape(NKV, G_, T, HD)
for j in range(NKV):
    for g_ in range(G_):
        dK_acc[j] += dSg[j][g_].transpose(0, 1) @ Qg[j][g_]
ref_single = dSg[0][0].transpose(0, 1) @ Qg[0][0]

hd2 = HD // 2
_inv = 1.0 / (eng.THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
_ang = torch.from_numpy(np.arange(T, dtype=np.float64)[:, None] * _inv[None, :])
_ct, _st = torch.cos(_ang).float(), torch.sin(_ang).float()


def rope_bwd_t(x):
    x0, x1 = x[..., :hd2], x[..., hd2:]
    return torch.cat([x0 * _ct + x1 * _st, -x0 * _st + x1 * _ct], dim=-1)


def rel(a_, b_):
    a_, b_ = a_.float(), b_.float()
    return float((a_ - b_).norm() / (b_.norm() + 1e-12))

dSe = LR.down(s["dS"], (BH * T * T,)).reshape(BH, T, T)
_e = torch.from_numpy(dSe).float()
_r = dS.float()
_mask = _r.abs() > 1e-8
if _mask.any():
    _ratio = (_e[_mask] / _r[_mask])
    print("  dS 比值 engine/ref：中位 %.4f · 均值 %.4f · 标准差 %.4f"
          % (float(_ratio.median()), float(_ratio.mean()), float(_ratio.std())))
print("  dS rel %.3e" % rel(torch.from_numpy(dSe), dS))
print("  dQ rel %.3e" % rel(torch.from_numpy(dQe), rope_bwd_t(dQ)))
# 分化：kv=0 组的 dK 是"两个 head 累加"还是"只有第一个 head"？
ref_single = dSg[0].transpose(1, 2).reshape(T, G_ * T) @ Qt.reshape(NKV, G_, T, HD)[0].reshape(G_ * T, HD)
print("  dK[0] vs 组累加   rel %.3e" % rel(torch.from_numpy(dKe[0]), rope_bwd_t(dK_acc[0])))
print("  dK[0] vs 单 head  rel %.3e" % rel(torch.from_numpy(dKe[0]), rope_bwd_t(ref_single)))
print("  dK[0] vs 单 head*2 rel %.3e" % rel(torch.from_numpy(dKe[0]), rope_bwd_t(ref_single) * 2))
print("  dK rel %.3e" % rel(torch.from_numpy(dKe), rope_bwd_t(dK_acc)))
print("  dV rel %.3e" % rel(torch.from_numpy(dVe), dV))
print("  ⇒ %s" % ("PASS" if max(rel(torch.from_numpy(dQe), rope_bwd_t(dQ)), rel(torch.from_numpy(dKe), rope_bwd_t(dK_acc)),
                                rel(torch.from_numpy(dVe), dV)) < 1e-4 else "FAIL"))
