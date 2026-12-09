# -*- coding: utf-8 -*-
"""gqa_ds_tiny.py — T=4、单 head，把 P/dP/dS(引擎)/dS(ref) 全部 4x4 打印，逐元素定位 GQA 反向的 dS 差异。

输出顺序：先验 dP 是否一致（若 dP 就错 ⇒ V 头索引/子区域偏移问题）；
dP 对而 dS 错 ⇒ softmax 反向或 scale 问题。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.llama_resident as LR

MODEL = r"D:\work\llm_env\Qwen3-1.7B"
T = 16
eng = LR.Engine(MODEL, T, limit_layers=1, keep_host=True)
DH, HD, NH, NKV, G = eng.DH, eng.HD, eng.NH, eng.NKV, eng.G
BH = eng.B * NH
print("  T=%d DH=%d NH=%d NKV=%d G=%d HD=%d" % (T, DH, NH, NKV, G, HD))

g = np.random.default_rng(0)
x = (g.standard_normal((eng.M, eng.DH)) * 0.1).astype(np.float32)
LR.cl.enqueue_copy(LR.queue, eng.xb[0], x)
eng.forward_layer(0, eng.xb[0], eng.xb[1])
LR.queue.finish()
dxo = (g.standard_normal((eng.M, eng.DH)) * 0.05).astype(np.float32)
LR.cl.enqueue_copy(LR.queue, eng.sc['dattn'], dxo)
eng.backward_layer(0, eng.sc['dattn'], eng.xb[0])
LR.queue.finish()

a, s = eng.acts[0], eng.sc
Q = LR.down(a['Q'], (BH * T * HD,)).reshape(BH, T, HD)
K = LR.down(a['K'], (BH * T * HD,)).reshape(BH, T, HD)
V = LR.down(a['V'], (BH * T * HD,)).reshape(BH, T, HD)
P = LR.down(a['P'], (BH * T * T,)).reshape(BH, T, T)
dP = LR.down(s['dP'], (BH * T * T,)).reshape(BH, T, T)
dS = LR.down(s['dS'], (BH * T * T,)).reshape(BH, T, T)
dO = LR.down(s['dO'], (BH * T * HD,)).reshape(BH, T, HD)

np.set_printoptions(precision=6, suppress=False, linewidth=200)
for h in (0, 1, 2):
    kv = h // G
    dO_h = torch.from_numpy(dO[h])
    V_kv = torch.from_numpy(V[kv])
    dP_ref = (dO_h @ V_kv.T).numpy()
    P_h = torch.from_numpy(P[h])
    # 按行求和（softmax 反向是逐行的），不是整矩阵求和
    ssum_row = (P_h * torch.from_numpy(dP_ref)).sum(-1, keepdim=True)   # (T,1) per-row
    dS_ref = (P_h * (torch.from_numpy(dP_ref) - ssum_row) * eng.attn_scale).numpy()
    print("\n  === head %d (kv=%d) ===" % (h, kv))
    print("  row0 P      ", np.round(P[h][0], 6))
    print("  row0 dP     ", np.round(dP[h][0], 6))
    print("  row0 dS 引擎", np.round(dS[h][0], 8))
    print("  row0 dS 参考", np.round(dS_ref[0], 8))
    print("  scale=%.6f" % eng.attn_scale)
    print("  dP 引擎/参考 rel %.3e" % (np.linalg.norm(dP[h] - dP_ref) / (np.linalg.norm(dP_ref) + 1e-12)))
    _e = dS[h]
    _r = dS_ref
    _sc = eng.attn_scale
    # 试三种系数：1 / scale / 1/scale
    for _nm, _f in (("1", 1.0), ("scale", _sc), ("1/scale", 1.0 / _sc)):
        print("  dS 引擎 vs 参考*%s : rel %.3e"
              % (_nm, np.linalg.norm(_e - _r * _f) / (np.linalg.norm(_r * _f) + 1e-12)))



