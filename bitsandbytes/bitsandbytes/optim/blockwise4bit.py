# -*- coding: utf-8 -*-
"""blockwise4bit.py — 4-bit blockwise optimizer families beyond AdamW4bit (CPU).

The C kernel ``optimizer_update_4bit_blockwise_cpu(optimizer_id, ...)`` is generic
(0=adam, 1=momentum, 2=lion, 3=rmsprop, 4=adagrad, 5=ademamix) and its 4-bit scalar
path already handles one-state families (state2 == NULL), the 2-state Adam-like path
and AdEMAMix's third state.  This module wraps those families with the same 4-bit
packing / block-256 absmax contract as ``AdamW4bit``:

  * one-state (momentum/lion/rmsprop/adagrad): state1  ceil(n/2) uint8 + absmax1 blocks fp32
  * two-state (ademamix): state1 n bytes (s1 half | s3 half) + state2 ceil(n/2) uint8
                          + absmax1 2*blocks fp32 + absmax2 blocks fp32

Precision contract (same as AdamW4bit): fp32 params only; 16 symmetric linear levels
(code 8 is exact zero for an all-zero block); every 256 elements one fp32 absmax.
Each class falls back to a pure-torch equivalent when the native symbol is missing.
"""
from __future__ import annotations

import ctypes

import torch

from .adamw4bit import _QMAP, _pack4, _unpack4, _native, BLOCKSIZE

__all__ = ["Lion4bit", "SGD4bit", "RMSprop4bit", "Adagrad4bit", "AdEMAMix4bit"]

OPT_MOMENTUM = 1
OPT_LION = 2
OPT_RMSPROP = 3
OPT_ADAGRAD = 4
OPT_ADEMAMIX = 5


def _deq(codes_slice, absmax, n):
    v = _QMAP[_unpack4(codes_slice, n)].to(torch.float32)
    return v * absmax.repeat_interleave(BLOCKSIZE)[:n]


def _requant(v, n, blocks):
    pad = blocks * BLOCKSIZE - n
    if pad:
        v = torch.cat([v, torch.zeros(pad, dtype=v.dtype)])
    v = v.view(blocks, BLOCKSIZE)
    am = v.abs().amax(dim=1)
    inv = torch.where(am > 0, 1.0 / am.clamp_min(1e-30), torch.zeros_like(am))
    code = torch.round((v * inv[:, None] + 1.0) * 7.5).clamp(0, 15)
    code = torch.where((am == 0)[:, None], torch.full_like(code, 8), code)
    return code.reshape(-1).to(torch.uint8), am.to(torch.float32)


class _Blockwise4bit(torch.optim.Optimizer):
    OPT_ID = -1
    ONE_STATE = True

    def __init__(self, params, defaults, blocksize=BLOCKSIZE):
        if blocksize != BLOCKSIZE:
            raise ValueError("blocksize must be %d (compiled into csrc/cpu_ops.cpp)" % BLOCKSIZE)
        super().__init__(params, defaults)
        self._qmap = _QMAP.clone()

    # ---- family hooks -----------------------------------------------------
    def _kernel_params(self, group):
        """return (beta1, beta2, beta3, alpha, eps) in the kernel's sense."""
        raise NotImplementedError

    # ---- state setup ------------------------------------------------------
    def _init_state(self, p):
        st = self.state[p]
        if "state1" in st:
            return st
        n = p.numel()
        blocks = (n + BLOCKSIZE - 1) // BLOCKSIZE
        half = (n + 1) // 2
        if self.OPT_ID == OPT_ADEMAMIX:
            st["state1"] = torch.zeros(2 * half, dtype=torch.uint8)
            st["state2"] = torch.zeros(half, dtype=torch.uint8)
            st["absmax1"] = torch.zeros(2 * blocks, dtype=torch.float32)
            st["absmax2"] = torch.zeros(blocks, dtype=torch.float32)
        elif self.ONE_STATE:
            st["state1"] = torch.zeros(half, dtype=torch.uint8)
            st["absmax1"] = torch.zeros(blocks, dtype=torch.float32)
        else:
            st["state1"] = torch.zeros(half, dtype=torch.uint8)
            st["state2"] = torch.zeros(half, dtype=torch.uint8)
            st["absmax1"] = torch.zeros(blocks, dtype=torch.float32)
            st["absmax2"] = torch.zeros(blocks, dtype=torch.float32)
        st["step"] = 0
        return st

    def state_bytes(self) -> int:
        tot = 0
        for st in self.state.values():
            for k in ("state1", "state2", "absmax1", "absmax2"):
                if k in st:
                    tot += st[k].numel() * st[k].element_size()
        return tot

    # ---- main loop --------------------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lib = _native()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.float32:
                    raise TypeError("%s supports fp32 params only; got %s" % (type(self).__name__, p.dtype))
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                g = p.grad
                if not g.is_contiguous():
                    g = g.contiguous()
                st = self._init_state(p)
                st["step"] += 1
                if lib is None:
                    self._torch_step(group, p, g, st)
                else:
                    self._native_step(lib, group, p, g, st)
        return loss

    def _native_step(self, lib, group, p, g, st):
        b1, b2, b3, alpha, eps = self._kernel_params(group)
        n = p.numel()
        _U8P = ctypes.POINTER(ctypes.c_ubyte)
        _FP = ctypes.POINTER(ctypes.c_float)

        s2 = ctypes.cast(st["state2"].data_ptr(), _U8P) if "state2" in st else None
        a2 = ctypes.cast(st["absmax2"].data_ptr(), _FP) if "absmax2" in st else None
        lib.coptimizer_update_4bit_blockwise_cpu(
            self.OPT_ID, g.data_ptr(), p.data_ptr(),
            ctypes.cast(st["state1"].data_ptr(), _U8P), s2,
            float(b1), float(b2), float(b3), float(alpha), float(eps),
            st["step"], float(group["lr"]),
            ctypes.cast(self._qmap.data_ptr(), _FP),
            ctypes.cast(self._qmap.data_ptr(), _FP),
            ctypes.cast(st["absmax1"].data_ptr(), _FP), a2,
            float(group["weight_decay"]), 1.0, 0, n, 0,
        )

    # ---- pure torch fallback ---------------------------------------------
    def _torch_step(self, group, p, g, st):
        gf = g.detach().float().reshape(-1)
        pf = p.detach().float().reshape(-1)
        n = p.numel()
        step = st["step"]
        lr, wd = group["lr"], group["weight_decay"]
        b1, b2, b3, alpha, eps = self._kernel_params(group)
        blocks = (n + BLOCKSIZE - 1) // BLOCKSIZE
        half = (n + 1) // 2
        if self.ONE_STATE:
            s1 = _deq(st["state1"], st["absmax1"], n)
            gv = gf.clone()
            if wd > 0.0 and self.OPT_ID != OPT_LION:
                gv = gv + pf * wd
            if self.OPT_ID == OPT_MOMENTUM:
                s1 = gv if step == 1 else s1 * b1 + gv
                pn = pf - lr * s1
            elif self.OPT_ID == OPT_LION:
                upd = s1 * b1 + (1.0 - b1) * gv
                step_term = lr * torch.sign(upd)
                pn = (pf * (1.0 - lr * wd) if wd > 0.0 else pf.clone()) - step_term
                s1 = s1 * b2 + (1.0 - b2) * gv
            elif self.OPT_ID == OPT_RMSPROP:
                s1 = s1 * b1 + (1.0 - b1) * (gv * gv)
                pn = pf - lr * (gf / (torch.sqrt(s1) + eps))
            elif self.OPT_ID == OPT_ADAGRAD:
                s1 = s1 + gv * gv
                pn = pf - lr * (gf / (torch.sqrt(s1) + eps))
            else:
                raise RuntimeError("unknown one-state optimizer id %d" % self.OPT_ID)
            code, am = _requant(s1, n, blocks)
            st["state1"] = _pack4(code)[:half].clone()
            st["absmax1"] = am
        else:  # AdEMAMix: two-state Adam pair + slow EMA third state
            s1 = _deq(st["state1"][:half], st["absmax1"][:blocks], n)
            s3 = _deq(st["state1"][half:], st["absmax1"][blocks:2 * blocks], n)
            s2 = _deq(st["state2"], st["absmax2"], n)
            gv = gf
            s2 = s2 * b2 + (1.0 - b2) * gv * gv
            s1 = s1 * b1 + (1.0 - b1) * gv
            s3 = s3 * b3 + (1.0 - b3) * gv
            c1 = 1.0 - b1 ** step
            c2 = (1.0 - b2 ** step) ** 0.5
            pn = pf - lr * ((s1 / c1 + alpha * s3) / (torch.sqrt(s2) / c2 + eps))
            if wd > 0.0:
                pn = pn * (1.0 - lr * wd)
            code1, am1 = _requant(s1, n, blocks)
            code3, am3 = _requant(s3, n, blocks)
            code2, am2 = _requant(s2, n, blocks)
            st["state1"] = torch.cat([_pack4(code1)[:half], _pack4(code3)[:half]]).clone()
            st["state2"] = _pack4(code2)[:half].clone()
            st["absmax1"] = torch.cat([am1, am3]).clone()
            st["absmax2"] = am2
        with torch.no_grad():
            p.copy_(pn.reshape(p.shape).to(p.dtype))


class Lion4bit(_Blockwise4bit):
    """4-bit blockwise Lion (one state). Mirrors bnb Lion semantics:
    decay p first (if wd), p -= lr*sign(ema*beta1 + (1-beta1)*g); ema = ema*beta2 + (1-beta2)*g."""
    OPT_ID = OPT_LION
    ONE_STATE = True

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0, blocksize=BLOCKSIZE):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay), blocksize)

    def _kernel_params(self, group):
        b1, b2 = group["betas"]
        return b1, b2, 0.0, 0.0, 0.0


class SGD4bit(_Blockwise4bit):
    """4-bit blockwise SGD with (plain) momentum: m = m*mu + g (first step: m=g); p -= lr*m.
    weight_decay is added to g (decoupled=False, like the kernel's momentum path)."""
    OPT_ID = OPT_MOMENTUM
    ONE_STATE = True

    def __init__(self, params, lr=1e-3, momentum=0.0, weight_decay=0.0, blocksize=BLOCKSIZE):
        if momentum == 0:
            raise NotImplementedError("SGD4bit without momentum is not supported (use momentum>0)")
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay), blocksize)

    def _kernel_params(self, group):
        return group["momentum"], 0.0, 0.0, 0.0, 0.0


class RMSprop4bit(_Blockwise4bit):
    """4-bit blockwise RMSprop (one state): s = s*alpha + (1-alpha)*g^2; p -= lr*g/(sqrt(s)+eps).
    weight_decay is added to g for the state update; the numerator uses the raw grad (kernel behaviour)."""
    OPT_ID = OPT_RMSPROP
    ONE_STATE = True

    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0.0, blocksize=BLOCKSIZE):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay), blocksize)

    def _kernel_params(self, group):
        return group["alpha"], 0.0, 0.0, 0.0, group["eps"]


class Adagrad4bit(_Blockwise4bit):
    """4-bit blockwise Adagrad (one state): s += g^2; p -= lr*g/(sqrt(s)+eps)."""
    OPT_ID = OPT_ADAGRAD
    ONE_STATE = True

    def __init__(self, params, lr=1e-2, eps=1e-10, weight_decay=0.0, blocksize=BLOCKSIZE):
        super().__init__(params, dict(lr=lr, eps=eps, weight_decay=weight_decay), blocksize)

    def _kernel_params(self, group):
        return 0.0, 0.0, 0.0, 0.0, group["eps"]


class AdEMAMix4bit(_Blockwise4bit):
    """4-bit blockwise AdEMAMix (two states, three EMAs): s1/s2 as Adam, s3 the slow EMA.
    p -= lr*((s1/c1 + alpha*s3) / (sqrt(s2)/c2 + eps)); weight_decay is decoupled."""
    OPT_ID = OPT_ADEMAMIX
    ONE_STATE = False

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=5.0,
                 eps=1e-8, weight_decay=1e-2, blocksize=BLOCKSIZE):
        super().__init__(params, dict(lr=lr, betas=betas, alpha=alpha, eps=eps, weight_decay=weight_decay), blocksize)

    def _kernel_params(self, group):
        b1, b2, b3 = group["betas"]
        return b1, b2, b3, group["alpha"], group["eps"]
