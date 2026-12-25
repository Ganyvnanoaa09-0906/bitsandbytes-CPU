"""AdamW4bit — CPU-only 4-bit blockwise AdamW (restored in 0.50.2.dev8).

The dev2 release shipped this optimizer, but the kernel was dropped when the repository
vendored upstream bitsandbytes 0.50.2 (dev4) while the README/CLI kept documenting it.
This module restores the Python API and the scalar C kernel (``csrc/cpu_ops.cpp``,
``coptimizer_update_4bit_blockwise_cpu``); it falls back to a pure-torch implementation
when the loaded native library does not export that symbol (the Windows wheel).

Params may be float32, bfloat16 or float16 (kernel dtype 0/1/2); the optimizer state
is always the 4-bit layout. State cost: two 4-bit codes per byte for m and v plus one fp32 absmax per 256 elements
=> ~1.03 bytes/param instead of 8 for fp32 AdamW (~7.8x less). The C kernel has an AVX2
path for all families (AdamW4bit / AdEMAMix and the 1-state momentum / lion /
rmsprop / adagrad), with a scalar fallback for non-AVX2 CPUs. Measured at 1M params:
0.73 ms AVX2 vs 9.58 ms scalar (AdamW4bit).

Storage contract (must match csrc): state1/state2 are ceil(n/2) uint8 each, two 4-bit
codes per byte, HIGH nibble = even index; absmax1/absmax2 have ceil(n/256) fp32 each;
qmap is a 256-entry float table of which only the first 16 codes are used
(qmap[c] = c*2/15 - 1, i.e. 16 symmetric linear levels; code 8 is the closest to zero).
"""
# 平台注记（2026-11-18 实测，见报告 A.17.3）：
#   缺 `coptimizer_update_4bit_blockwise_cpu` 的构建（如 PyPI 0.50.2.dev0 的 Windows wheel）
#   会回退到 torch 路径（~4 GB/s），比 8-bit 的 AVX2 内核（~10.9 GB/s）慢 1.6–2.4×（256M 时 6×）。
#   注意这**不是"Windows 不支持"**：本地构建与 dist_windows/dev9+ 都有该符号，问题在发布版落后。
#   ⇒ 4-bit 在旧 wheel 上只有内存收益（1.03 B/param），速度是负的。

from __future__ import annotations

import ctypes
import os

import torch

__all__ = ["AdamW4bit", "native_available", "BLOCKSIZE"]

BLOCKSIZE = 256          # must equal kOptBlockSize in csrc/cpu_ops.cpp
BLOCK_SIZES = (64, 128, 256, 512, 1024)   # compiled instantiations
OPT_ADAM = 0

_NATIVE = None
_NATIVE_TRIED = False
_FORCED_OFF = False


def _native():
    """Return (lib) if it exports coptimizer_update_4bit_blockwise_cpu, else None."""
    global _NATIVE, _NATIVE_TRIED
    if _FORCED_OFF:
        return None
    if _NATIVE_TRIED:
        return _NATIVE
    _NATIVE_TRIED = True
    if os.environ.get("BNB_ADAMW4BIT_FORCE_TORCH", "").strip() in ("1", "true", "yes"):
        return None
    try:
        from ..gdn_cpu import load_native

        lib = load_native()
        lib.coptimizer_update_4bit_blockwise_cpu
    except Exception:  # noqa: BLE001 - no native library is a supported configuration
        return None
    _F = ctypes.c_float
    # all pointer arguments are c_void_p: the call site passes data_ptr() ints
    # directly, which avoids six ctypes.cast() calls per parameter per step.
    fn = lib.coptimizer_update_4bit_blockwise_cpu
    fn.restype = None
    fn.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        _F, _F, _F, _F, _F, ctypes.c_int, _F, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, _F, _F, ctypes.c_int, ctypes.c_longlong, ctypes.c_int,
    ]
    mfn = lib.coptimizer_update_4bit_blockwise_multi_cpu
    mfn.restype = None
    _PI = ctypes.POINTER(ctypes.c_int)
    _PP = ctypes.POINTER(ctypes.c_void_p)
    _PF = ctypes.POINTER(_F)
    mfn.argtypes = ([ctypes.c_int] * 3 + [_PP] * 8 + [_PI, ctypes.POINTER(ctypes.c_longlong)]
                    + [_F] * 8 + [ctypes.c_int, ctypes.c_int])
    bfn = lib.coptimizer_update_4bit_blockwise_cpu_bs
    bfn.restype = None
    bfn.argtypes = fn.argtypes + [ctypes.c_int]
    _NATIVE = lib
    return _NATIVE


def native_available() -> bool:
    return _native() is not None


def _set_force_torch(flag: bool) -> None:
    """Testing hook: force the pure-torch implementation."""
    global _FORCED_OFF, _NATIVE_TRIED, _NATIVE
    _FORCED_OFF = bool(flag)
    _NATIVE_TRIED = False
    _NATIVE = None


def _qmap() -> torch.Tensor:
    q = torch.empty(256, dtype=torch.float32)
    for i in range(256):
        q[i] = (i & 0x0F) * (2.0 / 15.0) - 1.0
    return q


_QMAP = _qmap()

# second moment v >= 0 uses the full 16-level *unsigned* map: code c -> c * float32(1/15).
_QMAP2 = (torch.arange(256, dtype=torch.float32) % 16) * torch.tensor(1.0 / 15.0, dtype=torch.float32)


def _unpack4(state: torch.Tensor, n: int) -> torch.Tensor:
    """uint8 packed nibbles -> int codes (length n)."""
    b = state[: (n + 1) // 2]
    codes = torch.empty(n, dtype=torch.uint8)
    codes[0::2] = b[: (n + 1) // 2] >> 4
    codes[1::2] = b[: n // 2] & 0x0F
    return codes.to(torch.long)   # uint8 indices are treated as deprecated bool masks


def _pack4(codes: torch.Tensor) -> torch.Tensor:
    """int codes (length n) -> uint8 packed nibbles (ceil(n/2)); high nibble = even."""
    n = codes.numel()
    even = codes[0::2].to(torch.uint8)
    odd = codes[1::2].to(torch.uint8)
    out = torch.empty((n + 1) // 2, dtype=torch.uint8)
    out[: even.numel()] = (even << 4) | odd
    return out


def _fallback_step(opt: "AdamW4bit", group: dict, p: torch.Tensor) -> None:
    """Pure-torch equivalent of the scalar C kernel (same arithmetic, same packing)."""
    BS = opt.blocksize
    g = p.grad
    n = p.numel()
    blocks = (n + BS - 1) // BS
    st = opt.state[p]
    if "state1" not in st:
        st["state1"] = torch.zeros((n + 1) // 2, dtype=torch.uint8)
        st["state2"] = torch.zeros((n + 1) // 2, dtype=torch.uint8)
        st["absmax1"] = torch.zeros(blocks, dtype=torch.float32)
        st["absmax2"] = torch.zeros(blocks, dtype=torch.float32)
        st["step"] = 0
    st["step"] += 1
    step = st["step"]
    beta1, beta2 = group["betas"]
    eps, lr, wd = group["eps"], group["lr"], group["weight_decay"]
    pad = blocks * BS - n
    gf = g.detach().float().reshape(-1)
    pf = p.detach().float().reshape(-1)
    if pad:
        gf = torch.cat([gf, torch.zeros(pad)])
        pf = torch.cat([pf, torch.zeros(pad)])
    s1 = _QMAP[_unpack4(st["state1"], n)].to(torch.float32)
    s2 = _QMAP2[_unpack4(st["state2"], n)].to(torch.float32)
    am1 = st["absmax1"].repeat_interleave(BS)[:n]
    am2 = st["absmax2"].repeat_interleave(BS)[:n]
    if pad:
        s1 = torch.cat([s1, torch.zeros(pad)])
        s2 = torch.cat([s2, torch.zeros(pad)])
        am1 = torch.cat([am1, torch.zeros(pad)])
        am2 = torch.cat([am2, torch.zeros(pad)])
    s1 = (s1 * am1).view(blocks, BS)
    s2 = (s2 * am2).view(blocks, BS)
    gv = gf.view(blocks, BS)
    pv = pf.view(blocks, BS)
    s2 = s2 * beta2 + (1.0 - beta2) * gv * gv
    s1 = s1 * beta1 + (1.0 - beta1) * gv
    c1 = 1.0 - beta1 ** step
    c2 = (1.0 - beta2 ** step) ** 0.5
    step_size = -lr * c2 / c1
    pn = pv + step_size * s1 / (torch.sqrt(s2) + c2 * eps)
    if wd > 0:
        pn = pn * (1.0 - lr * wd)
    # new block absmax + requantise (zero block -> code 8, exactly like the kernel)
    n1 = s1.abs().amax(dim=1)
    n2 = s2.abs().amax(dim=1)
    inv1 = torch.where(n1 > 0, 1.0 / n1, torch.zeros_like(n1))
    inv2 = torch.where(n2 > 0, 1.0 / n2, torch.zeros_like(n2))
    code1 = torch.round((s1 * inv1[:, None] + 1.0) * 7.5).clamp(0, 15)
    code2 = torch.round(s2 * inv2[:, None] * 15.0).clamp(1, 15)
    zero1 = (n1 == 0)[:, None]
    zero2 = (n2 == 0)[:, None]
    code1 = torch.where(zero1, torch.full_like(code1, 8), code1)
    code2 = torch.where(zero2, torch.full_like(code2, 0), code2)
    st["absmax1"] = n1.to(torch.float32)
    st["absmax2"] = n2.to(torch.float32)
    st["state1"] = _pack4(code1.reshape(-1).to(torch.uint8))
    st["state2"] = _pack4(code2.reshape(-1).to(torch.uint8))
    with torch.no_grad():
        p.copy_(pn.reshape(-1)[:n].reshape(p.shape).to(p.dtype))


class AdamW4bit(torch.optim.Optimizer):
    """CPU 4-bit blockwise AdamW; drop-in for ``torch.optim.AdamW`` on fp32/bf16/fp16 params.

    >>> opt = AdamW4bit(model.parameters(), lr=1e-4, weight_decay=0.01)
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, blocksize=BLOCKSIZE):
        if blocksize not in BLOCK_SIZES:
            raise ValueError("blocksize must be one of %s (compiled into cpu_ops.cpp)" % (BLOCK_SIZES,))
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay))
        self.blocksize = blocksize
        self._qmap = _QMAP.clone()
        self._qmap2 = _QMAP2.clone()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lib = _native()
        if lib is None:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.dtype not in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
                        raise TypeError("AdamW4bit supports fp32/bf16/fp16 params only; got %s" % p.dtype)
                    if p.grad.dtype != p.dtype:
                        raise TypeError("AdamW4bit: grad dtype %s != param dtype %s" % (p.grad.dtype, p.dtype))
                    if not p.is_contiguous():
                        p.data = p.data.contiguous()
                    if not p.grad.is_contiguous():
                        p.grad = p.grad.contiguous()
                    _fallback_step(self, group, p)
            return loss

        qmap_ptr = self._qmap.data_ptr()
        qmap2_ptr = self._qmap2.data_ptr()
        ci = ctypes.c_int
        cf = ctypes.c_float
        cv = ctypes.c_void_p
        cll = ctypes.c_longlong
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            gs = []
            ps = []
            s1s = []
            s2s = []
            am1s = []
            am2s = []
            ns = []
            steps = []
            dts = []
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if p.dtype is torch.float32:
                    dtype_id = 0
                elif p.dtype is torch.bfloat16:
                    dtype_id = 1
                elif p.dtype is torch.float16:
                    dtype_id = 2
                elif p.dtype is torch.float64:
                    dtype_id = 3
                else:
                    raise TypeError("AdamW4bit supports fp32/bf16/fp16 params only; got %s" % p.dtype)
                if g.dtype != p.dtype:
                    raise TypeError("AdamW4bit: grad dtype %s != param dtype %s" % (g.dtype, p.dtype))
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                if not g.is_contiguous():
                    g = g.contiguous()
                n = p.numel()
                st = self.state[p]
                if "state1" not in st:
                    st["state1"] = torch.zeros((n + 1) // 2, dtype=torch.uint8)
                    st["state2"] = torch.zeros((n + 1) // 2, dtype=torch.uint8)
                    st["absmax1"] = torch.zeros((n + self.blocksize - 1) // self.blocksize, dtype=torch.float32)
                    st["absmax2"] = torch.zeros((n + self.blocksize - 1) // self.blocksize, dtype=torch.float32)
                    st["step"] = 0
                st["step"] += 1
                gs.append(g.data_ptr())
                ps.append(p.data_ptr())
                s1s.append(st["state1"].data_ptr())
                s2s.append(st["state2"].data_ptr())
                am1s.append(st["absmax1"].data_ptr())
                am2s.append(st["absmax2"].data_ptr())
                ns.append(n)
                steps.append(st["step"])
                dts.append(dtype_id)
            k = len(gs)
            if k == 0:
                continue
            if k < 8 or len(set(dts)) != 1:
                for i in range(k):
                    lib.coptimizer_update_4bit_blockwise_cpu_bs(
                        OPT_ADAM, gs[i], ps[i], s1s[i], s2s[i],
                        b1, b2, 0.0, 0.0, eps, steps[i], lr,
                        qmap_ptr, qmap2_ptr, am1s[i], am2s[i], wd, 1.0, 0, ns[i], dts[i], self.blocksize,
                    )
                continue
            lib.coptimizer_update_4bit_blockwise_multi_cpu(
                k, OPT_ADAM, dts[0],
                (cv * k)(*gs), (cv * k)(*ps), (cv * k)(*s1s), (cv * k)(*s2s),
                (cv * k)(*([qmap_ptr] * k)), (cv * k)(*([qmap2_ptr] * k)),
                (cv * k)(*am1s), (cv * k)(*am2s),
                (ci * k)(*steps), (cll * k)(*ns),
                b1, b2, 0.0, 0.0, eps, lr, wd, 1.0, 0, self.blocksize,
            )
        return loss

    def state_bytes(self) -> int:
        """Actual optimizer-state bytes held (the metric this optimizer exists for)."""
        tot = 0
        for st in self.state.values():
            for k in ("state1", "state2", "absmax1", "absmax2"):
                if k in st:
                    tot += st[k].numel() * st[k].element_size()
        return tot
