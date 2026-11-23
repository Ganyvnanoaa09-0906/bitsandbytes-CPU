# -*- coding: utf-8 -*-
"""bench_f32_unet.py — 最优配置的长训练基准（loss 曲线 + 每步耗时统计 + 驻留稳定性 + JSON 落盘）。

用法：python bench_f32_unet.py <steps> <N> <H> <out.json>
记录：每步 fwd+bwd / Adam 时间、loss、驻留量；结束输出 min/median/p95/mean 与分段 loss。
"""
from __future__ import annotations

import io
import json
import sys
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_fp32 import F32
from gt1030.sd_fp32_unet import SDUNetF32
from gt1030.sd_fp32_adam2 import AdamF32HalfMV, AdamF32MfullVhalf
from gt1030.sd_fp32_adam import AdamF32 as AdamF32Full

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
H = int(sys.argv[3]) if len(sys.argv) > 3 else 16
OUT = sys.argv[4] if len(sys.argv) > 4 else r"D:\work\bench_f32_n6h16.json"
Tk = 77

sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
ARENA = int(sys.argv[6]) if len(sys.argv) > 6 else 3600
dev = C.DevCtx(arena_mb=ARENA, name="bench").activate()
env = F32(dev)
t0 = time.time()
net = SDUNetF32(env, sd, N, H, H)
ADAM = sys.argv[5] if len(sys.argv) > 5 else 'half'
if ADAM == 'half':
    opt = AdamF32HalfMV(dev, net.param_list(), lr=3e-4)
elif ADAM == 'halfv':
    opt = AdamF32MfullVhalf(dev, net.param_list(), lr=3e-4)
else:
    opt = AdamF32Full(dev, net.param_list(), lr=3e-4)
print("  配置 N=%d H=%d · 组装 %.1f s · %d 张量 · Adam 状态 %.0f MB"
      % (N, H, time.time() - t0, len(opt.params), opt.state_bytes() / 1e6), flush=True)

rng = np.random.default_rng(0)
x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
ctx = env.up(np.ascontiguousarray(
    (rng.standard_normal((N, Tk, 768)) * 0.5).astype(np.float32).reshape(N * Tk, 768)))
y_star = rng.standard_normal((N, 4, H, H)).astype(np.float32)
t_np = np.repeat(np.array([500.0], np.float32), N)

losses, t_fb, t_opt, resid = [], [], [], []
t_start = time.time()
for it in range(STEPS + 1):
    dev.begin_session()
    t1 = time.perf_counter()
    y = net.forward(x, ctx, t_np)
    dev.q.finish()
    y_np = dev.down(y, (N, 4, H, H), np.float32)
    diff = y_np - y_star
    loss = float((diff ** 2).mean())
    dy = env.up((2.0 * diff / diff.size).astype(np.float32))
    net.backward(dy, ctx)
    dev.q.finish()
    t2 = time.perf_counter()
    if it < STEPS:
        opt.step(net.grads)
    dev.q.finish()
    t3 = time.perf_counter()
    dev.end_session()
    dev.q.finish()
    if it > 0:                      # 丢掉 warm-up 那步
        losses.append(loss)
        t_fb.append(t2 - t1)
        t_opt.append(t3 - t2)
        resid.append(dev._off / 1e6)
    if it % max(1, STEPS // 10) == 0:
        el = time.time() - t_start
        print("  step %4d  loss %.6f  fwd+bwd %.2f s  adam %.2f s  已用 %.0f s"
              % (it, loss, t2 - t1, t3 - t2, el), flush=True)

fb, op = np.array(t_fb), np.array(t_opt)
tot = fb + op
res = {}
res['config'] = dict(N=N, H=H, steps=STEPS, params_m=sum(t[2] for t in opt.params) / 1e6,
                     adam_state_mb=opt.state_bytes() / 1e6,
                     peak_mb=dev._peak / 1e6, resident_mb=float(np.mean(resid)))
res['loss'] = dict(first=losses[0], last=losses[-1],
                   drop_pct=100 * (1 - losses[-1] / losses[0]),
                   curve=[float(losses[i]) for i in range(0, len(losses), max(1, len(losses) // 20))])
res['step_s'] = dict(min=float(tot.min()), median=float(np.median(tot)),
                     p95=float(np.percentile(tot, 95)), mean=float(tot.mean()),
                     fwd_bwd_median=float(np.median(fb)), adam_median=float(np.median(op)))
res['per_pixel_ms'] = float(np.median(tot) * 1000 / (N * H * H))
print("  ── 汇总 ──", flush=True)
print("  loss %.6f → %.6f（−%.1f%%）" % (losses[0], losses[-1], res['loss']['drop_pct']))
print("  一步 min %.2f · median %.2f · p95 %.2f s（fwd+bwd 中位 %.2f + adam %.2f）"
      % (tot.min(), np.median(tot), np.percentile(tot, 95), np.median(fb), np.median(op)))
print("  %.3f ms/像素·样本 · 峰值 %.0f MB · 驻留 %.0f MB（波动 %.1f MB）"
      % (res['per_pixel_ms'], dev._peak / 1e6, np.mean(resid), np.ptp(resid)))
print("  平均 %.2f s/步 · 总时长 %.0f s" % (tot.mean(), time.time() - t_start))
io.open(OUT, "w", encoding="utf-8").write(json.dumps(res, indent=2, ensure_ascii=False))
print("  结果已写入 %s" % OUT)
