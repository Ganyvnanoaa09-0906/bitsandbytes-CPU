# -*- coding: utf-8 -*-
"""probe_flash_stage.py — 定位"装了 flash 后整网输出全零"是从哪一层开始的。

做法：包住每个 Transformer2DF32.forward，打印其 输入 std / 输出 std / T / C；
再包住 SDUNetF32.forward，逐步打印 NCHW 阶段的 std。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32
import gt1030.sd_fp32_attn as AT

H = int(sys.argv[1]) if len(sys.argv) > 1 else 64
MODE = sys.argv[2] if len(sys.argv) > 2 else 'all'
N, Tk = 1, 77
sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
dev = C.DevCtx(arena_mb=8500, name="fstage").activate()
env = F32(dev)

# 包住 Transformer2D.forward
_orig = AT.Transformer2DF32.forward
CALL = {'i': 0}


def patched(self, x, ctx):
    CALL['i'] += 1
    tag = "T2D#%d(T=%d,C=%d)" % (CALL['i'], self.T, self.C)
    try:
        si = float(dev.down(x, (x.size // 4,), np.float32).std())
    except Exception:
        si = -1.0
    out = _orig(self, x, ctx)
    dev.q.finish()
    try:
        so = float(dev.down(out, (out.size // 4,), np.float32).std())
        sm = float(dev.down(out, (out.size // 4,), np.float32).mean())
    except Exception:
        so, sm = -1.0, -1.0
    print("  %-22s 输入 std %8.5f → 输出 std %8.5f (mean %+.5f)" % (tag, si, so, sm), flush=True)
    return out


AT.Transformer2DF32.forward = patched

net = SDUNetF32(env, sd, N, H, H)
nb = net._install_flash(min_T=2048) if MODE != 'none' else 0
print("  H=%d 模式=%s，装了 %d 个注意力块" % (H, MODE, nb), flush=True)

rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
t_np = np.repeat(np.array([500.0], np.float32), N)
y = net.forward(x, ctx, t_np)
dev.q.finish()
y_np = dev.down(y, (N, 4, H, H), np.float32)
print("  整网 out std %.5f" % y_np.std())
