# -*- coding: utf-8 -*-
"""probe_mem_feasibility.py — 用实测把"860M 的 SD1.5 UNet 能不能在这块核显上常驻"钉死。

三件事：
  1. torch 侧建出**真实 SD1.5 UNet 结构**（4 级、每级 ResBlock×2、带 mid block），数参数；
  2. 按 fp32 权重 + Adam(m,v) 算常驻需求，并在设备上**真的去分配**，记录在哪一步撞墙
     （max_alloc 4.74 GB / global 6.08 GB）；
  3. 给出通道减半后的同构网络参数与需求，验证它确实放得下。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C

SD15 = dict(
    sample_size=64,
    in_channels=4,
    out_channels=4,
    layers_per_block=2,
    block_out_channels=(320, 640, 1280, 1280),
    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D"),
    cross_attention_dim=768,
    attention_head_dim=8,
)


def count(cfg):
    from diffusers import UNet2DConditionModel
    m = UNet2DConditionModel.from_config(cfg)
    return sum(p.numel() for p in m.parameters())


def halved(cfg, mult=0.5):
    c = dict(cfg)
    c['block_out_channels'] = tuple(max(32, int(int(v) * mult) // 32 * 32)
                                    for v in cfg['block_out_channels'])
    return c


n_full = count(SD15)
cfg_h = halved(SD15)
n_half = count(cfg_h)
print("  真实 SD1.5 UNet：            %6.1f M 参数 · 通道 %s" % (n_full / 1e6, SD15['block_out_channels']))
print("  通道减半（同构 4 级 + mid）： %6.1f M 参数 · 通道 %s" % (n_half / 1e6, cfg_h['block_out_channels']))

dev = C.DevCtx(arena_mb=64, name="memchk").activate()
info = dev.ctx.devices[0]
print("  设备：global %.2f GB · max_alloc %.2f GB"
      % (info.global_mem_size / 1e9, info.max_mem_alloc_size / 1e9))


def try_alloc(mb, tag):
    """真的分配一块，成功就留着，失败就报错。"""
    try:
        b = dev.buf(int(mb * 1e6))
        b.fill()
        dev.q.finish()
        return b, None
    except Exception as exc:                                        # noqa: BLE001
        return None, str(exc).split('\n')[0][:90]


for name, n in (("SD1.5 权重 fp32", n_full), ("SD1.5 Adam(m,v) fp32", 2 * n_full),
                ("减半 权重 fp32", n_half), ("减半 Adam(m,v) fp32", 2 * n_half)):
    print("  %-22s %6.2f GB" % (name, n * 4 / 1e9))

kept = []
print("  ── 真实 SD1.5 的分配尝试（权重 3.44 GB + Adam 6.88 GB）──")
for mb, tag in ((n_full * 4 / 1e6, "权重 3.44 GB"), (n_full * 8 / 1e6, "Adam m/v 6.88 GB")):
    b, err = try_alloc(mb, tag)
    if err:
        print("    %-14s 失败：%s" % (tag, err))
        break
    print("    %-14s 成功" % tag)
    kept.append(b)
for b in kept:
    dev.release(b)
kept.clear()

print("  ── 通道减半的分配尝试（权重 0.86 GB + Adam 1.72 GB）──")
ok = True
for mb, tag in ((n_half * 4 / 1e6, "权重 0.86 GB"), (n_half * 8 / 1e6, "Adam m/v 1.72 GB")):
    b, err = try_alloc(mb, tag)
    if err:
        print("    %-14s 失败：%s" % (tag, err))
        ok = False
        break
    print("    %-14s 成功" % tag)
    kept.append(b)
for b in kept:
    dev.release(b)
print("  减半方案结论：%s" % ("放得下" if ok else "也放不下"))
print("  剩余给激活的空间（减半）：%.2f GB" % ((info.global_mem_size - n_half * 12) / 1e9))
