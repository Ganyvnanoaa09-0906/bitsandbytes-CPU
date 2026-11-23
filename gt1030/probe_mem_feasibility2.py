# -*- coding: utf-8 -*-
"""probe_mem_feasibility2.py — 绕过 arena，直接用 cl.Buffer 探设备上限。

arena 是按块分配的（默认 64 MB），所以"超过分块"不是设备上限。
这里直接向 OpenCL 申请，才能看到 max_alloc / global 真正的墙。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C

SD15 = dict(
    sample_size=64, in_channels=4, out_channels=4, layers_per_block=2,
    block_out_channels=(320, 640, 1280, 1280),
    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D"),
    cross_attention_dim=768, attention_head_dim=8)


def count(cfg):
    from diffusers import UNet2DConditionModel
    return sum(p.numel() for p in UNet2DConditionModel.from_config(cfg).parameters())


cfg_h = dict(SD15)
cfg_h['block_out_channels'] = (160, 320, 640, 640)
n_full, n_half = count(SD15), count(cfg_h)

dev = C.DevCtx(arena_mb=64, name="memchk2").activate()
info = dev.ctx.devices[0]
G, MA = info.global_mem_size, info.max_mem_alloc_size
print("  设备：global %.2f GB · max_mem_alloc %.2f GB" % (G / 1e9, MA / 1e9))
print("  真实 SD1.5 UNet（4 级 + ResBlock×2 + mid）：**%.1f M** 参数 → fp32 权重 %.2f GB、Adam(m,v) %.2f GB、合计 %.2f GB"
      % (n_full / 1e6, n_full * 4 / 1e9, n_full * 8 / 1e9, n_full * 12 / 1e9))
print("  通道减半同构（160/320/640/640）：        **%.1f M** 参数 → fp32 权重 %.2f GB、Adam %.2f GB、合计 %.2f GB"
      % (n_half / 1e6, n_half * 4 / 1e9, n_half * 8 / 1e9, n_half * 12 / 1e9))

import pyopencl as cl


def try_alloc(nbytes, tag):
    try:
        b = cl.Buffer(dev.ctx, cl.mem_flags.READ_WRITE, int(nbytes))
        # 触碰一下，确保真的落地
        cl.enqueue_copy(dev.q, b, np.zeros(min(nbytes // 4, 65536), np.float32))
        dev.q.finish()
        return b, None
    except Exception as exc:                                        # noqa: BLE001
        return None, str(exc).split('\n')[0][:100]


print("  ── 真实 SD1.5：单独申请权重 3.44 GB ──")
b1, e1 = try_alloc(n_full * 4, "权重")
print("    %s" % ("成功（单块 3.44 GB 在 max_mem_alloc 之内）" if b1 else "失败：" + e1))
print("  ── 真实 SD1.5：再申请 Adam m/v 6.88 GB ──")
b2, e2 = try_alloc(n_full * 8, "adam")
print("    %s" % ("成功" if b2 else "失败：" + e2))
for b in (b1, b2):
    if b is not None:
        b.release()

print("  ── 真实 SD1.5：分块申请（每块 512 MB，模拟分级卸载）──")
got, chunks = 0, []
while True:
    b, e = try_alloc(512 * 1024 * 1024, "chunk")
    if b is None:
        print("    分块到 %d 块（%.2f GB）后失败：%s" % (len(chunks), got / 1e9, e))
        break
    chunks.append(b)
    got += 512 * 1024 * 1024
    if got >= n_full * 12:
        print("    分块累计 %.2f GB 成功（说明 12 GB 是单块限制而非总量限制的误判）" % (got / 1e9))
        break
for b in chunks:
    b.release()

print("  ── 通道减半：权重 0.88 GB + Adam 1.76 GB ──")
c1, e3 = try_alloc(n_half * 4, "h_w")
c2, e4 = try_alloc(n_half * 8, "h_adam")
print("    权重 %s · Adam %s" % ("成功" if c1 else "失败：" + e3,
                                "成功" if c2 else "失败：" + e4))
for b in (c1, c2):
    if b is not None:
        b.release()
print("    余给激活：%.2f GB" % ((G - n_half * 12) / 1e9))
