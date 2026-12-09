# -*- coding: utf-8 -*-
"""probe_opt_parts.py — 把一步的优化器拆开计时：grad_norm / clip / device Adam / 小向量 host / 嵌入 host。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.ar_v2_multi as MM

to3 = lambda t: (time.perf_counter() - t) * 1e3  # noqa: E731

toks = torch.load(r"F:\weibo_cos\tokens_32x32_weibo.pt", map_location="cpu", weights_only=False)
toks = toks.numpy() if torch.is_tensor(toks) else np.asarray(toks)
toks = np.ascontiguousarray(toks[:, : MM.T])
m = MM.Model(r"F:\weibo_cos\_from76000\ckpt_76400.pt")

tokens = np.ascontiguousarray(toks[0:MM.B].astype(np.int64))
m.forward(tokens)
m.backward(tokens)          # 填好梯度
m.dev.finish()

rows = []
for i in range(3):
    d = m.dev
    t = time.perf_counter(); gn = m.grad_norm(); d.q.finish(); t_gn = to3(t)
    t = time.perf_counter(); m.clip_grads(np.float32(1.0)); d.q.finish(); t_clip = to3(t)
    t = time.perf_counter()
    for blk in m.blocks:
        blk.opt_dev(5e-7, 0.9, 0.999, 1e-8, 0.01, 1e-3, 1e-3)
    m.head.opt_dev(5e-7, 0.9, 0.999, 1e-8, 0.01, 1e-3, 1e-3)
    d.q.finish(); t_dev = to3(t)
    t = time.perf_counter()
    grads = [blk.small_download() for blk in m.blocks]
    d.finish(); t_down = to3(t)
    t = time.perf_counter()
    for blk, g in zip(m.blocks, grads):
        blk.small_apply(g, 5e-7, 0.9, 0.999, 1e-8, 0.01, 1e-3, 1e-3)
    d.finish(); t_apply = to3(t)
    t = time.perf_counter()
    for tab, g, mm, vv in ((m.tok_tab, m.dtok, m.tok_m, m.tok_v),
                           (m.row_tab, m.drow, m.row_m, m.row_v),
                           (m.col_tab, m.dcol, m.col_m, m.col_v)):
        mm *= 0.9; mm += 0.1 * g
        vv *= 0.999; vv += 0.001 * g * g
        tab -= 5e-7 * mm / np.sqrt(vv + 1e-8)
    m.pos_tab = m.row_tab[m.row_idx] + m.col_tab[m.col_idx]
    t_emb = to3(t)
    rows.append((t_gn, t_clip, t_dev, t_down, t_apply, t_emb))

import statistics as st

names = ["grad_norm", "clip_grads", "device Adam", "小向量下载", "小向量上传", "嵌入 host"]
med = [st.median(r[i] for r in rows) for i in range(6)]
tot = sum(med)
print("  %-12s %8s %7s" % ("段", "ms", "占比"))
for n, v in zip(names, med):
    print("  %-12s %8.1f %6.1f%%" % (n, v, 100 * v / tot))
print("  %-12s %8.1f" % ("合计", tot))
print("  注：这是拆开单测（每段自带同步），整体 opt_step 实测约 127 ms")
