# -*- coding: utf-8 -*-
"""probe_flash_block.py — 在**训练循环的会话里**跑单个 Transformer2D 块：基线 vs 装 flash。

用于定位"整网输出全零"的根因：flash2 的单块对拍是在独立进程、独立 DevCtx、**没有 begin_session** 下做的。
这里刻意放在 begin_session/end_session 里，和真实训练一致。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_attn import Transformer2DF32

HS = [int(a) for a in sys.argv[1:]] or [32]   # 传的是空间边长，T = H*H
N, Cc = 1, 320
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
keys = [k for k in sd if k.startswith('down_blocks.0.attentions.0.')]
pre = 'down_blocks.0.attentions.0.'
sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}

for Hs in HS:
    T = Hs * Hs
    for mode in ('base', 'flash'):
        dev = C.DevCtx(arena_mb=2200, name="fb%d%s" % (T, mode)).activate()
        env = F32(dev)
        blk = Transformer2DF32(env, sub, '', N, Hs, Hs, heads=8)
        if mode == 'flash':
            from gt1030.sd_fp32_flash import install
            install(blk, tile=64)
        rng = np.random.default_rng(3)
        x = env.up((rng.standard_normal((N, Cc, Hs, Hs)) * 0.5).astype(np.float32))
        ctx = env.up(np.ascontiguousarray(
            (rng.standard_normal((N, 77, 768)) * 0.5).astype(np.float32).reshape(N * 77, 768)))
        dy = env.up((rng.standard_normal((N, Cc, Hs, Hs)) * 0.1).astype(np.float32))
        dev.begin_session()
        y = blk.forward(x, ctx)
        dev.q.finish()
        y_np = dev.down(y, (N, Cc, Hs, Hs), np.float32)
        dx = blk.backward(dy, ctx)
        dev.q.finish()
        dx_np = dev.down(dx, (N, Cc, Hs, Hs), np.float32)
        dev.end_session()
        dev.q.finish()
        print("  H=%-3d T=%-5d %-5s  out std %.5f mean %+.5f  dX std %.5f  峰值 %.0f MB"
              % (Hs, T, mode, y_np.std(), y_np.mean(), dx_np.std(), dev._peak / 1e6), flush=True)
        dev.deactivate() if hasattr(dev, 'deactivate') else None
