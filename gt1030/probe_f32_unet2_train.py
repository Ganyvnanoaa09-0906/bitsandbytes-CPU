# -*- coding: utf-8 -*-
"""probe_f32_unet2_train.py — 通道减半 SD1.5 同构网络在核显上的常驻训练（loss / 每步 / 驻留量）。"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet2 import SDUNetF32b
from gt1030.sd_fp32_adam import AdamF32

torch.set_num_threads(4)
torch.manual_seed(0)
CFG = dict(
    sample_size=64, in_channels=4, out_channels=4, layers_per_block=2,
    block_out_channels=(160, 320, 640, 640),
    down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
                      "CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D"),
    cross_attention_dim=768, attention_head_dim=8,
    mid_block_type='UNetMidBlock2DCrossAttn')
from diffusers import UNet2DConditionModel
unet = UNet2DConditionModel.from_config(CFG).float().eval()
sd = {k: v.detach().numpy().astype(np.float32) for k, v in unet.state_dict().items()}

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
N, H, W, Tk = 1, 8, 8, 77
dev = C.DevCtx(arena_mb=3600, name="u2train").activate()
env = F32(dev)
net = SDUNetF32b(env, sd, CFG, N, H, W)
params = net.param_list()
opt = AdamF32(dev, params, lr=3e-4)
print("  %d 张量 · %.1f M 参数 · Adam 状态 %.1f MB"
      % (len(params), sum(n for _a, _b, n in params) / 1e6, opt.state_bytes() / 1e6))

rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, 4, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32)
y_star = rng.standard_normal((N, 4, H, W)).astype(np.float32)
t_np = np.array([10.0], np.float32)
x_dev = env.up(x_np)
ctx_dev = env.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, 768)))

losses, times, marks = [], [], []
for it in range(STEPS + 1):
    dev.begin_session()
    t0 = time.perf_counter()
    y = net.forward(x_dev, ctx_dev, t_np)
    dev.q.finish()
    y_np = env.down(y, (N, 4, H, W))
    diff = y_np - y_star
    loss = float((diff ** 2).mean())
    dy = env.up((2.0 * diff / diff.size).astype(np.float32))
    net.backward(dy, ctx_dev)
    dev.q.finish()
    t1 = time.perf_counter()
    used = opt.step(net.grads) if it < STEPS else 0
    dev.q.finish()
    t2 = time.perf_counter()
    dev.end_session()
    dev.q.finish()
    losses.append(loss)
    times.append((t1 - t0, t2 - t1))
    if it % max(1, STEPS // 6) == 0 or it == STEPS:
        print("  step %3d  loss %.6f  (fwd+bwd %.2f s · adam %.2f s · 更新 %d)"
              % (it, loss, t1 - t0, t2 - t1, used))
    if it % max(1, STEPS // 3) == 0:
        marks.append((it, dev._off / 1e6))
avg = np.mean(times[1:], axis=0)
print("  平均 %.2f s/步（fwd+bwd %.2f + adam %.2f）" % (avg.sum(), avg[0], avg[1]))
print("  loss %.6f → %.6f（%.1f%%）" % (losses[0], losses[-1],
                                        100 * (1 - losses[-1] / losses[0])))
print("  驻留量：" + "  ".join("step%d %.0fMB" % m for m in marks) + " · 峰值 %.0f MB"
      % (dev._peak / 1e6))
