# -*- coding: utf-8 -*-
"""probe_opt_compare.py — 优化器对照：AdamW（现有）vs Muon(2D)+AdamW(1D)，按**到目标 loss 的墙钟时间**。

任务与 `probe_task3.py` **完全一致**（同一 denoising 任务、同一数据、同一随机种子、同一网络、
同一次运行内只换优化器）：
    x_t = √ᾱ·x0 + √(1-ᾱ)·ε,  target = ε（cosine 调度，t 每步均匀采样）
    4 个图案训练 / 4 个**没训过**的图案验证，latent H×H（默认 32×32），N=1
    pattern rng = default_rng(7)（前 4 个训练、后 4 个验证，顺序与 probe_task3 一致）
    训练噪声 rng = default_rng(11)；验证每个图案用 default_rng(100+k) —— 与训练流互不干扰，
    所以**换优化器/换评测频率都不会改变数据流**，两条曲线是同一条数据流上的两次训练。

计时口径（这是本探针的重点）：
  · `t_train` = 只累加**训练步**的墙钟（不含验证前向）。到达阈值的秒数用它作主口径。
  · `t_total` = 从第一步开始的总墙钟（含每 N 步的 4 次验证前向）——真实训练会付这笔钱，
    但如果两个优化器的评测频率相同、步数不同，它会把"便宜的那一个"惩罚得更重，
    所以两个都报，主结论用 `t_train`。
  · 每步都 `dev.q.finish()`，pyopencl 是异步的，不 finish 的计时是假的。

用法：
    python gt1030/probe_opt_compare.py --opt adam --lr 1e-5 --steps 150 --eval 10
    python gt1030/probe_opt_compare.py --opt muon --lr 3e-4 --adam-lr 1e-5 --steps 150 --eval 10
    python gt1030/probe_opt_compare.py --opt muon --lr 3e-4 --steps 30 --eval 10 --scan
"""
from __future__ import annotations

import argparse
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
from gt1030.sd_fp32_adam2 import AdamF32MfullVhalf as Adam
from gt1030.sd_fp32_muon import MuonF32, sd_unet_linear_shapes

THRESHOLDS = (0.13, 0.12, 0.11)


def pattern(rng, C_, H_, W_):
    """与 probe_task3.pattern 逐字相同（同一 rng 序列 ⇒ 同一图案）。"""
    ys, xs = np.mgrid[0:H_, 0:W_].astype(np.float32)
    out = np.zeros((C_, H_, W_), np.float32)
    for _ in range(3):
        fx, fy = rng.uniform(-0.35, 0.35, 2)
        out += rng.uniform(0.5, 1.5) * np.sin(
            2 * np.pi * (fx * xs + fy * ys) + rng.uniform(0, 2 * np.pi))
    for _ in range(2):
        cy, cx = rng.uniform(0, H_), rng.uniform(0, W_)
        sg = rng.uniform(H_ * 0.08, H_ * 0.25)
        out += rng.uniform(0.8, 1.6) * np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * sg ** 2))
    out -= out.mean(axis=(1, 2), keepdims=True)
    return out / (out.std(axis=(1, 2), keepdims=True) + 1e-6)


def abar(t):
    return float(np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2)   # cosine 调度


def reach(points, thr):
    """points=[(step, val, t_train, t_total)]；返回线性插值的 (step, t_train, t_total) 或 None。"""
    prev = None
    for (it, val, tt, ttot) in points:
        if val <= thr:
            if prev is None:
                return (it, tt, ttot)          # 第一个评测点就已经低于阈值
            pit, pval, ptt, ptot = prev
            f = (pval - thr) / max(pval - val, 1e-12)
            return (pit + f * (it - pit), ptt + f * (tt - ptt), ptot + f * (ttot - ptot))
        prev = (it, val, tt, ttot)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--opt', choices=['adam', 'muon'], default='adam')
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--adam-lr', type=float, default=1e-5, help='Muon 模式下 1D 参数的 AdamW lr')
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--eval', type=int, default=10)
    ap.add_argument('--H', type=int, default=32)
    ap.add_argument('--N', type=int, default=1)
    ap.add_argument('--arena', type=int, default=3600)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', default=None, help='结果 json 路径')
    ap.add_argument('--profile-muon', action='store_true', help='额外统计 NS / AdamW 的耗时拆分')
    ap.add_argument('--ns-steps', type=int, default=5, help='Newton-Schulz 迭代次数（论文=5）')
    ap.add_argument('--muon-min-side', type=int, default=None,
                    help='只把 min(out,in) ≤ 该值的 2D 矩阵交给 Muon（其余留 AdamW），测"部分矩阵"折中')
    ap.add_argument('--no-1x1', action='store_true', help='1x1 shortcut 不进 Muon（留在 AdamW）')
    ap.add_argument('--warmup', type=int, default=0, help='正式计时前跑几步热身（不计入）')
    a = ap.parse_args()
    Tk = 77

    lr = a.lr if a.lr is not None else (1e-5 if a.opt == 'adam' else 3e-4)

    t_load = time.perf_counter()
    sd = load_tensors(r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors")
    dev = C.DevCtx(arena_mb=a.arena, name="optcmp").activate()
    env = F32(dev)
    net = SDUNetF32(env, sd, a.N, a.H, a.H)
    plist = net.param_list()
    if a.opt == 'adam':
        opt = Adam(dev, plist, lr=lr)
        opt_desc = 'AdamW(全部参数) lr=%g' % lr
    else:
        shapes = sd_unet_linear_shapes(net, include_1x1=not a.no_1x1,
                                       max_min_side=a.muon_min_side)
        opt = MuonF32(dev, plist, lr=lr, lr_adam=a.adam_lr, shapes=shapes, env=env,
                      ns_steps=a.ns_steps, profile=True)
        opt_desc = ('Muon(2D%s, NS=%d) lr=%g + AdamW(1D) lr=%g · %d 个矩阵'
                    % ('' if a.muon_min_side is None else ' min≤%d' % a.muon_min_side,
                       a.ns_steps, lr, a.adam_lr, opt.n_muon))
    t_setup = time.perf_counter() - t_load
    print("  ── %s · %s · %d 步 · eval every %d · H=%d N=%d · setup %.1f s ──"
          % (a.opt, opt_desc, a.steps, a.eval, a.H, a.N, t_setup), flush=True)

    prng = np.random.default_rng(7)
    train_x0 = [np.stack([pattern(prng, 4, a.H, a.H) for _ in range(a.N)]) for _ in range(4)]
    val_x0 = [np.stack([pattern(prng, 4, a.H, a.H) for _ in range(a.N)]) for _ in range(4)]
    rng = np.random.default_rng(11)
    ctx_np = (rng.standard_normal((a.N, Tk, 768)) * 0.5).astype(np.float32)
    ctx = env.up(np.ascontiguousarray(ctx_np.reshape(a.N * Tk, 768)))
    x_buf = dev.buf(a.N * 4 * a.H * a.H * 4)

    val_eps = []
    for k, v0 in enumerate(val_x0):
        vr = np.random.default_rng(100 + k)
        tf = vr.uniform(0.05, 0.95)
        e = vr.standard_normal(v0.shape).astype(np.float32)
        ab2 = abar(tf)
        val_eps.append((np.sqrt(ab2) * v0 + np.sqrt(1 - ab2) * e, e, tf))

    def train_step(it):
        x0 = train_x0[it % len(train_x0)]
        t_frac = rng.uniform(0.05, 0.95)
        eps = rng.standard_normal(x0.shape).astype(np.float32)
        ab = abar(t_frac)
        xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
        dev.up_into(x_buf, xt.astype(np.float32))
        t_np = np.repeat(np.array([t_frac * 999.0], np.float32), a.N)
        dev.begin_session()
        y = net.forward(x_buf, ctx, t_np)
        dev.q.finish()
        y_np = dev.down(y, (a.N, 4, a.H, a.H), np.float32)
        d = y_np - eps
        loss = float((d ** 2).mean())
        dy = env.up((2.0 * d / d.size).astype(np.float32))
        net.backward(dy, ctx)
        dev.q.finish()
        opt.step(net.grads)
        dev.q.finish()
        dev.end_session()
        dev.q.finish()
        return loss, float(y_np.std())

    def validate():
        vs = []
        for (vxt, e, tf) in val_eps:
            dev.up_into(x_buf, vxt.astype(np.float32))
            tv = np.repeat(np.array([tf * 999.0], np.float32), a.N)
            dev.begin_session()
            yv = net.forward(x_buf, ctx, tv)
            dev.q.finish()
            yvn = dev.down(yv, (a.N, 4, a.H, a.H), np.float32)
            vs.append(float(((yvn - e) ** 2).mean()))
            dev.end_session()
            dev.q.finish()
        return float(np.mean(vs))

    # 热身：**会消耗训练 rng**，所以所有对比跑必须用同一个 --warmup（默认 0 就完全对齐 probe_task3）
    for w in range(a.warmup):
        train_step(w)

    points = []
    t_train = 0.0
    t_eval = 0.0
    t0 = time.perf_counter()
    last = None
    step_times = []
    for it in range(a.steps + 1):
        ts = time.perf_counter()
        loss, ystd = train_step(it)
        dt = time.perf_counter() - ts
        t_train += dt
        step_times.append(dt)
        if it % a.eval == 0 or it == a.steps:
            te = time.perf_counter()
            va = validate()
            t_eval += time.perf_counter() - te
            ttot = time.perf_counter() - t0
            points.append((it, va, t_train, ttot))
            print("  EVAL it=%3d train %.5f val %.5f std %.4f · t_train %7.1f s · t_total %7.1f s"
                  % (it, loss, va, ystd, t_train, ttot), flush=True)
            last = (loss, va, ystd)

    res = dict(opt=a.opt, lr=lr, adam_lr=a.adam_lr if a.opt == 'muon' else None,
               steps=a.steps, eval_every=a.eval, H=a.H, N=a.N, tag=a.tag,
               seed_pattern=7, seed_noise=11, seed_ctx=11,
               setup_s=round(t_setup, 2),
               t_train_s=round(t_train, 2), t_eval_s=round(t_eval, 2),
               t_total_s=round(time.perf_counter() - t0, 2),
               step_ms_mean=round(1000.0 * float(np.mean(step_times)), 1),
               step_ms_med=round(1000.0 * float(np.median(step_times)), 1),
               val0=points[0][1], val_last=last[1], train_last=last[0],
               peak_mb=round(dev._peak / 1e6, 0),
               points=[[p[0], round(p[1], 6), round(p[2], 2), round(p[3], 2)] for p in points],
               reach={})
    for thr in THRESHOLDS:
        r = reach(points, thr)
        res['reach']['%.2f' % thr] = None if r is None else [round(r[0], 2), round(r[1], 2), round(r[2], 2)]
    if a.opt == 'muon' and hasattr(opt, 'prof_str'):
        res['muon_prof'] = opt.prof_str()
        res['muon_ns_gflop'] = round(opt.ns_gflop, 1)
        res['n_muon'] = opt.n_muon
    print("  ── 汇总 ──")
    for thr in THRESHOLDS:
        r = res['reach']['%.2f' % thr]
        print("  到 val=%.2f：%s" % (thr, '未达到' if r is None else
                                    "step %.0f · t_train %.1f s · t_total %.1f s" % (r[0], r[1], r[2])))
    print("  步时 %.1f ms（中位 %.1f）· 训练共 %.1f s · 验证共 %.1f s · 峰值 %.0f MB"
          % (res['step_ms_mean'], res['step_ms_med'], t_train, t_eval, res['peak_mb']))
    if 'muon_prof' in res:
        print("  Muon 拆分：%s" % res['muon_prof'])
    print("SUMMARY " + json.dumps(res, ensure_ascii=False))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("  写 %s" % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
