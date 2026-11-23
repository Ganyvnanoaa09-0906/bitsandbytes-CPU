# -*- coding: utf-8 -*-
"""probe_flash_attn.py — 验证 gt1030/sd_fp32_flash.py 的 tile 化（flash 式）自注意力。

对拍基线 = `Transformer2DF32._attn` / `._attn_bwd`（A.17.36 / A.17.51 / A.17.56 已验证的实现）。
两者跑同一份随机输入，比 O / (dQ,dK,dV) 的相对误差；另报峰值内存与单块耗时。

子命令（每个 GPU 用例都在**独立进程**里建一个 DevCtx —— 同进程建多个会 access violation）：

    python gt1030/probe_flash_attn.py parity              # T=64/256/1024 + cross-attn(77) + N=2
    python gt1030/probe_flash_attn.py bench  --T 1024     # flash vs ref，5 次取 min/median
    python gt1030/probe_flash_attn.py mem    --T 4096 --impl flash
    python gt1030/probe_flash_attn.py all                 # 驱动：把 mem 用例逐个子进程跑完

测量纪律（A.17.52 / 本任务已知的坑）：
  · 每次 launch 后必须 `dev.q.finish()`，否则只测到入队（会被骗）；
  · GPU 独占窗口用 pool_acquire('igpu')，并报 min/median 两个数（min/median≈1.05 才是干净窗口）；
  · 回读 fp32 缓冲必须显式 `np.float32`（DevCtx.down 默认按 fp16 读，读了全 NaN）；
  · 用例之间用 `free_all()` 清空 arena（含 tmp 池）——`end_session()` 会回收池里的缓冲，
    池里却还留着引用，下一轮 `tmp()` 可能发出「已被回收」的缓冲（别名踩坏）。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np  # noqa: E402

import gt1030.igpu_ctx as C  # noqa: E402
from gt1030.sd_fp32 import F32  # noqa: E402
from gt1030.sd_fp32_attn import Transformer2DF32  # noqa: E402
from gt1030.sd_fp32_flash import FlashAttnF32  # noqa: E402

RAM_GATE_GB = float(os.environ.get('FLASH_RAM_GATE_GB', '8.0'))  # 跑 GPU 前的空闲内存门槛
ARENA_MB = 3900            # flash 用例其实只用几十 MB；ref 用例 T=4096 要大块
C_DEFAULT, HEADS_DEFAULT = 320, 8     # 真实 SD1.5 的通道/头数


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------
def free_gb():
    """当前可用物理内存（GlobalMemoryStatusEx，不依赖 psutil）。"""
    class _MSX(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.wintypes.DWORD),
                    ('dwMemoryLoad', ctypes.wintypes.DWORD),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    st = _MSX()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 2 ** 30


def gate(need=RAM_GATE_GB):
    avail = free_gb()
    if avail < need:
        print("  [gate] 空闲内存 %.1f GB < %.1f GB —— 不跑（本机还有别的会话在干活）"
              % (avail, need), flush=True)
        return False
    return True


def make_dev(tag, arena_mb=ARENA_MB):
    dev = C.DevCtx(arena_mb=arena_mb, name=tag).activate()
    return dev, F32(dev)


def free_all(dev, keep=()):
    """把 arena 里所有缓冲（含 tmp 池）还给空闲表，只留下 keep 里的。"""
    keep_ids = {id(b) for b in keep if b is not None}
    dev.q.finish()
    seen, todo = set(), []
    todo.extend(list(dev._tmp_live))
    for _k, lst in list(dev._pool.items()):
        todo.extend(lst)
    todo.extend(list(dev._map.keys()))
    for b in todo:
        if id(b) in seen or id(b) in keep_ids:
            continue
        seen.add(id(b))
        dev.release(b)
    dev._tmp_live.clear()
    dev._pool.clear()
    dev.q.finish()


def rel(a, b):
    """相对误差 ||a-b|| / ||b||（fp64 里算，形状不同就按连续展平比）。"""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size != b.size:
        raise ValueError('rel(): 尺寸不一致 %d vs %d' % (a.size, b.size))
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / den) if den else float(np.linalg.norm(a))


class RefStub(object):
    """只带 _attn/_attn_bwd 需要的那几个属性的壳（走的仍是已验证的真实代码路径）。"""

    def __init__(self, env, N, heads, dh, T):
        self.env, self.N, self.heads, self.dh, self.T = env, N, heads, dh, T
        self.scale = float(dh) ** -0.5
        self._attn_states = []

    def fwd(self, q, k, v, Tk, rows_q, rows_k):
        return Transformer2DF32._attn(self, q, k, v, Tk, rows_q, rows_k)

    def bwd(self, dO):
        return Transformer2DF32._attn_bwd(self, dO)


def uploads(env, rng, N, T, Tk, C):
    q_np = (rng.standard_normal((N * T, C)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((N * Tk, C)) * 0.5).astype(np.float32)
    v_np = (rng.standard_normal((N * Tk, C)) * 0.5).astype(np.float32)
    do_np = (rng.standard_normal((N * T, C)) * 0.05).astype(np.float32)
    bufs = [env.up(q_np), env.up(k_np), env.up(v_np), env.up(do_np)]
    return bufs, (q_np, k_np, v_np, do_np)


def readback(dev, bufs, shapes):
    """按**逻辑形状**回读（必须显式 np.float32；arena 会按 4096 B 上取整，
    所以不能用 buf.size 当元素数 —— 多出来的尾巴是垃圾，会把对拍结果污染成假的失败）。"""
    return [dev.down(b, sh, np.float32) for b, sh in zip(bufs, shapes)]


def torch_ref(np4, N, T, Tk, C, heads, dh):
    """独立第三方基线（只用 O/dO 的 MSE 式反向），确认「基线本身」也是对的。"""
    import torch
    torch.set_num_threads(4)
    q_np, k_np, v_np, do_np = np4
    qt = torch.from_numpy(q_np).requires_grad_(True)
    kt = torch.from_numpy(k_np).requires_grad_(True)
    vt = torch.from_numpy(v_np).requires_grad_(True)
    q3 = qt.reshape(N, T, heads, dh).permute(0, 2, 1, 3)
    k3 = kt.reshape(N, Tk, heads, dh).permute(0, 2, 1, 3)
    v3 = vt.reshape(N, Tk, heads, dh).permute(0, 2, 1, 3)
    s = torch.einsum('nhqd,nhkd->nhqk', q3, k3) * (dh ** -0.5)
    o = torch.einsum('nhqk,nhkd->nhqd', torch.softmax(s, -1), v3)
    o = o.permute(0, 2, 1, 3).reshape(N * T, C)
    (o * torch.from_numpy(do_np)).sum().backward()
    return o.detach().numpy(), qt.grad.numpy(), kt.grad.numpy(), vt.grad.numpy()


# ---------------------------------------------------------------------------
# 对拍
# ---------------------------------------------------------------------------
def parity_case(dev, env, N, T, Tk, tile, seed=0, with_torch=False):
    C, heads = C_DEFAULT, HEADS_DEFAULT
    dh = C // heads
    free_all(dev)                                    # 上一个用例的东西全还回去
    rng = np.random.default_rng(seed)
    bufs, np4 = uploads(env, rng, N, T, Tk, C)
    q, k, v, do = bufs
    rows_q, rows_k = N * T, N * Tk
    dev.q.finish()

    # --- 基线 ---
    ref = RefStub(env, N, heads, dh, T)
    o_ref = ref.fwd(q, k, v, Tk, rows_q, rows_k)
    gq_r, gk_r, gv_r = ref.bwd(do)
    dev.q.finish()
    shapes = [(rows_q, C), (rows_q, C), (rows_k, C), (rows_k, C)]
    o_ref_np, gq_r_np, gk_r_np, gv_r_np = readback(dev, [o_ref, gq_r, gk_r, gv_r], shapes)
    free_all(dev, keep=bufs)

    # --- flash ---
    fa = FlashAttnF32(env, N=N, heads=heads, dh=dh, tile=tile)
    fa.reset()
    dev._peak = dev._off                             # 从这里只记 flash 的增量
    base = dev._off
    o_f = fa.attn(q, k, v, Tk, rows_q, rows_k)
    gq_f, gk_f, gv_f = fa.bwd(do)
    dev.q.finish()
    o_f_np, gq_f_np, gk_f_np, gv_f_np = readback(dev, [o_f, gq_f, gk_f, gv_f], shapes)
    flash_peak = (dev._peak - base) / 2 ** 20
    fbuf = sum(b for _t, b in fa.alloc_log) / 2 ** 20

    r = dict(case='N=%d T=%d Tk=%d' % (N, T, Tk), N=N, T=T, Tk=Tk,
             O=rel(o_f_np, o_ref_np), dQ=rel(gq_f_np, gq_r_np),
             dK=rel(gk_f_np, gk_r_np), dV=rel(gv_f_np, gv_r_np),
             out_mean=float(np.abs(o_ref_np).mean()),
             fbuf_mb=fbuf, flash_peak_mb=flash_peak, tiles=fa.stats['fwd_tiles'])
    if with_torch:
        o_t, q_t, k_t, v_t = torch_ref(np4, N, T, Tk, C, heads, dh)
        r['t_O'] = rel(o_f_np, o_t)
        r['t_dQ'] = rel(gq_f_np, q_t)
        r['t_dK'] = rel(gk_f_np, k_t)
        r['t_dV'] = rel(gv_f_np, v_t)
        r['r_O'] = rel(o_ref_np, o_t)                # 基线自己对 torch 的误差
        r['r_dQ'] = rel(gq_r_np, q_t)
        r['r_dK'] = rel(gk_r_np, k_t)
        r['r_dV'] = rel(gv_r_np, v_t)
    free_all(dev)
    return r


def cmd_parity(args):
    if not gate():
        return 1
    dev, env = make_dev('flash-parity', arena_mb=args.arena)
    tile = args.tile
    print("  DevCtx/F32 就绪 · tile=%d · 基线 = Transformer2DF32._attn/_attn_bwd" % tile,
          flush=True)
    cases = [(1, 64, 64), (1, 256, 256), (1, 1024, 1024), (1, 256, 77), (2, 64, 64),
             (1, 70, 70),                    # T=70：T 不整除 TILE(64) 的 pad 路径
             (1, 4, 77), (1, 4, 4)]          # 最小分辨率块（down2 就是 T=4）
    if args.big:
        cases.append((1, 4096, 4096))       # 真实 64×64 latent 的目标形状
    allok = True
    print("  %-20s %8s %8s %8s %8s %8s  %9s %7s" % ('case', 'O', 'dQ', 'dK', 'dV',
                                                     '|O|mean', 'flash MB', 'tiles'))
    for (N, T, Tk) in cases:
        small = (N * T * Tk) <= 3_000_000
        r = parity_case(dev, env, N, T, Tk, tile, with_torch=small)
        ok = max(r['O'], r['dQ'], r['dK'], r['dV']) < 1e-5
        allok = allok and ok
        extra = ''
        if 't_O' in r:
            extra = ('   [torch: flash O %.1e dQ %.1e dK %.1e dV %.1e | 基线 O %.1e dQ %.1e dK %.1e dV %.1e]'
                     % (r['t_O'], r['t_dQ'], r['t_dK'], r['t_dV'],
                        r['r_O'], r['r_dQ'], r['r_dK'], r['r_dV']))
        print("  %-20s %8.2e %8.2e %8.2e %8.2e %8.3f  %9.1f %7d  %s%s"
              % (r['case'], r['O'], r['dQ'], r['dK'], r['dV'], r['out_mean'],
                 r['fbuf_mb'], r['tiles'], 'PASS' if ok else '**FAIL**', extra), flush=True)
    print("  RESULT " + ("PASS（全部 rel < 1e-5）" if allok else "FAIL"), flush=True)
    return 0 if allok else 1


# ---------------------------------------------------------------------------
# 耗时
# ---------------------------------------------------------------------------
def _timed(dev, fn, reps, keep):
    """跑 reps 次，每次之前把 arena 清干净（保留输入），每次之后 finish。

    注意：**不能**在计时里用 begin_session/end_session —— 基线实现的 tmp 池会把
    已回收的缓冲留在池里，下一轮 tmp() 再发出来就是别名。free_all 把池也清掉。
    """
    ts = []
    for _ in range(reps):
        free_all(dev, keep=keep)
        dev.q.finish()
        t0 = time.perf_counter()
        out = fn()
        dev.q.finish()
        ts.append(time.perf_counter() - t0)
        del out
    ts.sort()
    return ts


def cmd_bench(args):
    if not gate():
        return 1
    C, heads = C_DEFAULT, HEADS_DEFAULT
    dh = C // heads
    N, T, Tk = args.N, args.T, (args.Tk or args.T)
    dev, env = make_dev('flash-bench', arena_mb=2500)
    rng = np.random.default_rng(0)
    bufs, _ = uploads(env, rng, N, T, Tk, C)
    q, k, v, do = bufs
    rows_q, rows_k = N * T, N * Tk
    ref = RefStub(env, N, heads, dh, T)
    fa = FlashAttnF32(env, N=N, heads=heads, dh=dh, tile=args.tile)
    keep = list(bufs)
    print("  N=%d T=%d Tk=%d tile=%d · %d 次 · 每次都 dev.q.finish()"
          % (N, T, Tk, args.tile, args.reps), flush=True)

    def r_fwd():
        return ref.fwd(q, k, v, Tk, rows_q, rows_k)

    def r_step():
        o = ref.fwd(q, k, v, Tk, rows_q, rows_k)
        ref.bwd(do)
        return o

    def f_fwd():
        fa.reset()
        return fa.attn(q, k, v, Tk, rows_q, rows_k)

    def f_step():
        fa.reset()
        o = fa.attn(q, k, v, Tk, rows_q, rows_k)
        fa.bwd(do)
        return o

    out = {}
    plan = (('ref_fwd', r_fwd), ('ref_fwd_bwd', r_step),
            ('flash_fwd', f_fwd), ('flash_fwd_bwd', f_step))
    for name, fn in plan:
        if args.only != 'both' and not name.startswith(args.only):
            continue
        ts = _timed(dev, fn, args.reps, keep)
        out[name] = dict(min_ms=ts[0] * 1e3, median_ms=ts[len(ts) // 2] * 1e3,
                         all_ms=[t * 1e3 for t in ts])
        print("  %-14s min %9.1f ms · median %9.1f ms · all %s"
              % (name, ts[0] * 1e3, ts[len(ts) // 2] * 1e3,
                 ' '.join('%.0f' % (t * 1e3) for t in ts)), flush=True)
    print("BENCHJSON " + json.dumps(out), flush=True)
    return 0


# ---------------------------------------------------------------------------
# 峰值内存（独立进程，只跑一个用例）
# ---------------------------------------------------------------------------
def cmd_mem(args):
    if not gate():
        return 1
    C, heads = C_DEFAULT, HEADS_DEFAULT
    dh = C // heads
    N, T, Tk = args.N, args.T, (args.Tk or args.T)
    dev, env = make_dev('flash-mem', arena_mb=args.arena)
    rng = np.random.default_rng(0)
    bufs, _ = uploads(env, rng, N, T, Tk, C)
    q, k, v, do = bufs
    rows_q, rows_k = N * T, N * Tk
    dev.q.finish()
    in_mb = dev._off / 2 ** 20
    dev._peak = dev._off                    # 从「输入已就位」开始记增量
    info = dict(T=T, N=N, Tk=Tk, impl=args.impl, tile=args.tile,
                input_mb=in_mb,
                in_peak_mb=in_mb)
    t0 = time.perf_counter()
    if args.impl == 'flash':
        fa = FlashAttnF32(env, N=N, heads=heads, dh=dh, tile=args.tile)
        o = fa.attn(q, k, v, Tk, rows_q, rows_k)
        dev.q.finish()
        info['fwd_buf_mb'] = sum(b for _t, b in fa.alloc_log) / 2 ** 20
        info['fwd_count'] = len(fa.alloc_log)
        gq, gk, gv = fa.bwd(do)
        dev.q.finish()
        info['total_buf_mb'] = sum(b for _t, b in fa.alloc_log) / 2 ** 20
        info['buf_count'] = len(fa.alloc_log)
        del o, gq, gk, gv
    else:
        ref = RefStub(env, N, heads, dh, T)
        o = ref.fwd(q, k, v, Tk, rows_q, rows_k)
        dev.q.finish()
        info['fwd_half_s'] = time.perf_counter() - t0
        gq, gk, gv = ref.bwd(do)
        dev.q.finish()
        del o, gq, gk, gv
    info.update(peak_mb=dev._peak / 2 ** 20,
                incr_mb=(dev._peak - in_mb) / 2 ** 20,
                sec=time.perf_counter() - t0,
                chunks=len(dev.arenas), used_mb=dev._off / 2 ** 20)
    print("MEMJSON " + json.dumps(info), flush=True)
    if args.impl == 'flash':
        print("  flash T=%d tile=%d: 峰值 %.1f MB（输入 %.1f）· 缓冲合计 %.1f MB"
              "（前向 %.1f MB / %d 块）· %.1f s"
              % (T, args.tile, info['peak_mb'], in_mb, info['total_buf_mb'],
                 info['fwd_buf_mb'], info['buf_count'], info['sec']), flush=True)
    else:
        print("  ref   T=%d: 峰值 %.1f MB（输入 %.1f）· %.1f s"
              % (T, info['peak_mb'], in_mb, info['sec']), flush=True)
    return 0


# ---------------------------------------------------------------------------
# 驱动：mem 用例逐个子进程跑（一个进程只能建一个 DevCtx）
# ---------------------------------------------------------------------------
def cmd_all(args):
    cases = [(1024, 'flash'), (1024, 'ref'), (4096, 'flash')]
    if args.ref4096:
        cases.append((4096, 'ref'))
    print("  ── 峰值内存（每用例独立进程；T=4096 的 ref 默认跳过，可 --ref4096 打开）──",
          flush=True)
    rows = []
    for T, impl in cases:
        cmd = [sys.executable, '-u', os.path.abspath(__file__), 'mem',
               '--T', str(T), '--impl', impl, '--tile', str(args.tile), '--N', str(args.N)]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        line = ''
        for ln in p.stdout.splitlines():
            if ln.startswith('MEMJSON '):
                line = ln[len('MEMJSON '):]
        if not line:
            tail = (p.stdout + p.stderr).strip().replace('\n', ' | ')[-400:]
            print("  T=%-5d %-6s **失败**（exit %s）: %s" % (T, impl, p.returncode, tail),
                  flush=True)
            rows.append(dict(T=T, impl=impl, ok=False, rc=p.returncode, tail=tail))
            continue
        r = json.loads(line)
        r['ok'] = True
        rows.append(r)
        print("  T=%-5d %-6s 峰值 %8.1f MB · 增量 %8.1f MB · 缓冲 %s · %.1f s"
              % (T, impl, r['peak_mb'], r['incr_mb'],
                 ('%.1f MB' % r['total_buf_mb']) if 'total_buf_mb' in r else '—', r['sec']),
              flush=True)
    print("ALLJSON " + json.dumps(rows), flush=True)
    return 0


# ---------------------------------------------------------------------------
# 接线验证：在真实 Transformer2DF32 块上 install()，整块 fwd/bwd 对拍
# ---------------------------------------------------------------------------
CKPT = r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors"


def cmd_install(args):
    """用 tiny checkpoint 建真实 SD UNet，`install()` 前后各跑一遍 fwd+bwd，比整块输出。

    两个 phase 必须放在**两个进程**里：arena 一步一回收时，`self.grads` 里的句柄会变成
    「已回收区域」的别名（见下面 [注意] 那行），同进程跑第二遍会写到别人的内存上，
    得到的是垃圾对比结果（我第一版就是这么错的：梯度 max 4.7e8）。
    """
    if not gate():
        return 1
    if args.phase == 'both':
        # 400 项权重梯度 ≈ 600 MB，别写 C:（本机 C: 是满的）
        swroot = os.environ.get('FLASH_AB_DIR', r'D:\work\_flash_tmp')
        os.makedirs(swroot, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix='flash_ab_', dir=swroot)
        npz = os.path.join(tmp, 'base.npz')
        ok = True
        for phase in ('base', 'flash'):
            cmd = [sys.executable, '-u', os.path.abspath(__file__), 'install',
                   '--phase', phase, '--H', str(args.H), '--tile', str(args.tile),
                   '--out', npz]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            for ln in p.stdout.splitlines():
                if ln.strip():
                    print(ln.rstrip(), flush=True)
            if p.returncode != 0:
                print("  %s 阶段失败（exit %d）：%s"
                      % (phase, p.returncode, (p.stderr or '').strip()[-600:]), flush=True)
                ok = False
                break
        return 0 if ok else 1

    from gt1030.sd_blocks import load_tensors
    from gt1030.sd_fp32_unet import SDUNetF32
    from gt1030.sd_fp32_flash import install

    N, H, Tk = 1, args.H, 77
    print("  [%s] 载入 tiny checkpoint ..." % args.phase, flush=True)
    sd = load_tensors(CKPT)
    dev, env = make_dev('flash-install-' + args.phase, arena_mb=3000)
    net = SDUNetF32(env, sd, N, H, H)
    dev.q.finish()
    blocks = [blk['at'] for blk in net.down]
    blocks += [a for blk in net.up_blocks for a in blk['attns']]
    if args.phase == 'flash':
        for b in blocks:
            install(b, tile=args.tile)
    print("  [%s] UNet 就绪：%d 个 Transformer2D 块 · 驻留 %.0f MB"
          % (args.phase, len(blocks), dev._off / 2 ** 20), flush=True)

    rng = np.random.default_rng(3)
    x = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
    ctx = env.up(np.ascontiguousarray(
        (rng.standard_normal((N * Tk, 768)) * 0.5).astype(np.float32)))
    dy = env.up((rng.standard_normal((N, 4, H, H)) * 0.5).astype(np.float32))
    t_np = np.repeat(np.array([500.0], np.float32), N)

    def step():
        y = net.forward(x, ctx, t_np)
        dev.q.finish()
        y_np = env.down(y, (N, 4, H, H))              # F32.down 已强制 fp32
        dx = net.backward(dy, ctx)
        dev.q.finish()
        dx_np = env.down(dx, (N, 4, H, H))
        # net.grads 是 {名字: (缓冲, 元素数)}（sd_fp32_unet.backward 的约定）
        g = {}
        for k, v in net.grads.items():
            if v is None:
                continue
            b, n = (v[0], v[1]) if isinstance(v, tuple) else (v, int(v.size) // 4)
            g[k] = env.down(b, (int(n),))
        return y_np, dx_np, g

    step()                                   # 预热：把内核编译/首次分配的成本排除掉
    dev.q.finish()
    t0 = time.perf_counter()
    y_np, dx_np, g = step()
    dev.q.finish()
    step_s = time.perf_counter() - t0

    if args.phase == 'base':
        np.savez(args.out, y=y_np, dx=dx_np, step_s=np.float64(step_s),
                 peak_mb=np.float64(dev._peak / 2 ** 20),
                 **{'g|' + k: v for k, v in g.items()})
        print("  [base] y %.6f · dx %.6f · %d 项权重梯度 · 一步 %.2f s · 峰值 %.0f MB"
              % (float(np.abs(y_np).mean()), float(np.abs(dx_np).mean()), len(g), step_s,
                 dev._peak / 2 ** 20), flush=True)
        return 0

    ref = np.load(args.out)
    r = dict(H=H, tile=args.tile, blocks=len(blocks))
    r['y'] = rel(y_np, ref['y'])
    r['dx'] = rel(dx_np, ref['dx'])
    per = {}
    for k in g:
        key = 'g|' + k
        if key not in ref:
            continue
        per[k] = (rel(g[k], ref[key]), float(np.linalg.norm(ref[key])),
                  float(np.linalg.norm(g[k])))
    # 相对误差对「和接近 0」的缓冲没有意义（例如 to_k 的伪 bias 梯度，模型里根本没有它），
    # 所以同时给出量级：只把 ||base|| 不小于最大范数 1e-3 的那些算进判定线。
    nmax = max((v[1] for v in per.values()), default=0.0)
    sig = {k: v for k, v in per.items() if v[1] >= max(nmax * 1e-3, 1e-9)}
    worst_k = max(sig, key=lambda k: sig[k][0]) if sig else None
    worst = sig[worst_k][0] if worst_k else 0.0
    sig_vals = sorted(v[0] for v in sig.values())
    p50 = sig_vals[len(sig_vals) // 2] if sig_vals else 0.0
    p90 = sig_vals[int(len(sig_vals) * 0.9)] if sig_vals else 0.0
    top = sorted(sig.items(), key=lambda kv: -kv[1][0])[:3]
    print("  [flash] H=%d（T=%d）· %d 个块换心 · 对拍 %d 项权重梯度（显著 %d 项）"
          % (H, H * H, len(blocks), len(per), len(sig)), flush=True)
    print("  整块对拍：y %.3e · dx %.3e · 权重梯度 p50 %.1e / p90 %.1e / max %.1e (%s)"
          % (r['y'], r['dx'], p50, p90, worst, worst_k), flush=True)
    for k, (e, nb, nf) in top:
        print("    梯度 rel 最大项 %-26s rel %.2e  |base| %.2e" % (k, e, nb), flush=True)
    t_base = float(ref['step_s']) if 'step_s' in ref else 0.0
    p_base = float(ref['peak_mb']) if 'peak_mb' in ref else 0.0
    print("  一步：基线 %.2f s / %.0f MB · flash %.2f s / %.0f MB（T=%d，不含首次编译）"
          % (t_base, p_base, step_s, dev._peak / 2 ** 20, H * H), flush=True)
    # 判定线：张量级（y/dx）走 1e-5。权重梯度只能走「本仓库自己的水平」——
    # A.17.36 记录的整网权重梯度对拍是 1.33e-03 量级，所以这里取 p90 < 1e-4、max < 1e-3
    # （注意力本身的对拍是 1e-7~1.6e-6；到权重梯度这一段要经 9 个 Transformer 块的求和放大，
    #  dx 自己就已经从 1e-7 放大到 3.4e-6，档位一致）。
    ok = (r['y'] < 1e-5 and r['dx'] < 1e-5 and p90 < 1e-4 and worst < 1e-3)
    print("  判定线：y/dx < 1e-5 · 权重梯度 p90 < 1e-4 · max < 1e-3"
          "（本仓库 vs diffusers 的权重梯度对拍是 1.3e-3）", flush=True)
    print("  RESULT " + ("PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    p1 = sub.add_parser('parity')
    p1.add_argument('--tile', type=int, default=64)
    p1.add_argument('--arena', type=int, default=1200)
    p1.add_argument('--big', action='store_true', default=False,
                    help='额外加 T=4096（需要 ≥1024 MB 分块）')
    p1.add_argument('--no-big', dest='big', action='store_false')
    p2 = sub.add_parser('bench')
    p2.add_argument('--T', type=int, default=1024)
    p2.add_argument('--Tk', type=int, default=0)
    p2.add_argument('--N', type=int, default=1)
    p2.add_argument('--tile', type=int, default=64)
    p2.add_argument('--reps', type=int, default=5)
    p2.add_argument('--only', default='both', choices=('both', 'ref', 'flash'))
    p3 = sub.add_parser('mem')
    p3.add_argument('--T', type=int, default=1024)
    p3.add_argument('--Tk', type=int, default=0)
    p3.add_argument('--N', type=int, default=1)
    p3.add_argument('--tile', type=int, default=64)
    p3.add_argument('--impl', default='flash', choices=('flash', 'ref'))
    p3.add_argument('--arena', type=int, default=3900)
    p4 = sub.add_parser('all')
    p4.add_argument('--tile', type=int, default=64)
    p4.add_argument('--N', type=int, default=1)
    p4.add_argument('--ref4096', action='store_true', default=False)
    p5 = sub.add_parser('install')
    p5.add_argument('--tile', type=int, default=64)
    p5.add_argument('--H', type=int, default=8)
    p5.add_argument('--phase', default='both', choices=('both', 'base', 'flash'))
    p5.add_argument('--out', default='')
    args = ap.parse_args(argv)
    if args.cmd is None:
        ap.print_help()
        return 0
    return dict(parity=cmd_parity, bench=cmd_bench, mem=cmd_mem, all=cmd_all,
                install=cmd_install)[args.cmd](args)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
