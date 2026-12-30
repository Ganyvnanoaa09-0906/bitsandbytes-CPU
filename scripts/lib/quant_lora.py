# -*- coding: utf-8 -*-
"""8bit/4bit 量化冻结层 + LoRA（R5 优化版 v3）。

支持 7B 级模型：8bit 权重 7GB、4bit(NF4/FP4) 权重 3.5GB，16GB 机器可跑。
特性：
  - dequant 结果跨步缓存（base 冻结）：速度回 fp32 水平，峰值内存不随层数膨胀
  - quant_dtype: '8bit' | 'nf4' | 'fp4'
  - blocksize 可调（内存/精度权衡）
用法：
    from quant_lora import quantize_model_8bit_lora, QuantLinearLora
    model = quantize_model_8bit_lora(model, quant_dtype='nf4', cache_dequant=True)
"""
from __future__ import annotations
import os as _os, sys as _sys  # 归组 bootstrap：直接运行本文件时把仓库根加回 sys.path
_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _here
while _root and not _os.path.isdir(_os.path.join(_root, "bitsandbytes")):
    _parent = _os.path.dirname(_root)
    if _parent == _root:
        break
    _root = _parent
for _p in (_root, _here):
    if _p and _p not in _sys.path:
        _sys.path.insert(0, _p)

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from bitsandbytes.functional import (
    dequantize_4bit,
    dequantize_blockwise,
    quantize_4bit,
    quantize_blockwise,
)

# --- 2-bit 权重支持 ---------------------------------------------------------
# 格式与代价见报告 7.23：2 bit + NF 码表在验证 loss 上代价 +0.117（约 2%），
# 打包为每字节 4 个索引（字节内第 k 个权重占 [2k, 2k+1] 位），
# 每 64 个权重一个 fp32 absmax ⇒ 2.5 bit/权重 ⇒ 对 fp32 是 12.8x。
from dataclasses import dataclass  # noqa: E402

import quantnbit as _qn  # noqa: E402
from quant2bit import NF2 as _NF2_TABLE  # noqa: E402
from quant2bit import dequantize as _q2_dequantize  # noqa: E402
from quant2bit import quantize as _q2_quantize  # noqa: E402

# Generic narrow-width path: 'uniN' uses uniform levels, 'nfN' normal mid-quantiles.
# quantnbit packs any width with one code path and self-tests the round trip at 2, 3, 4
# and 5 bits, including the byte-spanning layout that 3 bits needs.
_NARROW = {}
for _bits in (2, 3, 4, 5):
    _NARROW['uni%d' % _bits] = (_bits, _qn.uniform_table(_bits))
    _NARROW['nf%d' % _bits] = (_bits, _qn.nf_table(_bits))


def _is_narrow(name: str) -> bool:
    return name in _NARROW


@dataclass
class NF2State:
    """The state a packed 2-bit weight needs. Mirrors QuantState's role."""
    absmax: object
    n: int
    pad: int
    table: object
    blocksize: int


class _QuantLinearFn(torch.autograd.Function):
    """无缓存版前向/反向：backward 重新 dequant（不保存 fp32 权重）。

    解决大模型（7B+）非缓存模式的内存爆炸：普通 F.linear 会把每层 dequant 的
    fp32 权重（253层 × 67MB ≈ 16GB）保存到 backward。这里 backward 重算，
    内存只留 nf4 权重 + 激活。
    """

    @staticmethod
    def forward(ctx, x, wq, stats, blocksize, quant_dtype, out_f, in_f, bias,
                lora_A, lora_B, scaling):
        w = _dequant_w(wq, stats, quant_dtype, blocksize, out_f, in_f)
        out = F.linear(x, w, bias)
        xa = x @ lora_A.t()
        out = out + (xa @ lora_B.t()) * scaling
        ctx.save_for_backward(x, lora_A, lora_B)
        ctx.wq = wq
        ctx.stats = stats          # QuantState 对象（非 tensor，存引用）
        ctx.blocksize = blocksize
        ctx.quant_dtype = quant_dtype
        ctx.out_f = out_f
        ctx.in_f = in_f
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, dout):
        x, lora_A, lora_B = ctx.saved_tensors
        w = _dequant_w(ctx.wq, ctx.stats, ctx.quant_dtype, ctx.blocksize, ctx.out_f, ctx.in_f)
        # x/dout 是 [B,T,K]/[B,T,O]；批量梯度累加转 2D matmul（oneDNN 最优路径，
        # einsum 的 bmm+归约慢 2-3 倍）
        dx = dout @ w                                    # [B,T,K] base 梯度
        dl = dout * ctx.scaling                          # [B,T,O]
        M = x.numel() // x.shape[-1]                     # B*T
        xa = x @ lora_A.t()                              # [B,T,r]
        dB = dl.reshape(M, -1).t() @ xa.reshape(M, -1)   # lora_B 梯度 [O,r]
        dlb = dl @ lora_B                                # [B,T,r]
        dA = dlb.reshape(M, -1).t() @ x.reshape(M, -1)   # lora_A 梯度 [r,K]
        dx = dx + dlb @ lora_A                           # LoRA 对 x 的梯度
        return dx, None, None, None, None, None, None, None, dA, dB, None


def _dequant_w(wq, stats, quant_dtype, blocksize, out_f, in_f) -> torch.Tensor:
    if quant_dtype in _NARROW:
        bits, table = _NARROW[quant_dtype]
        return _qn.dequantize(wq, stats.absmax,
                              dict(n=stats.n, bits=bits, block=blocksize,
                                   table=table, shape=(out_f, in_f)))
    if quant_dtype == "nf2":
        return _q2_dequantize(wq, stats.absmax, stats.n, stats.pad,
                              (out_f, in_f), stats.table, blocksize)
    # nf4u/fp4u（unpacked uint8）走 8bit 标量查表快路径（pshufb 慢 ~4x）
    if quant_dtype in ("8bit", "nf4u", "fp4u"):
        return dequantize_blockwise(wq, stats, blocksize=blocksize).reshape(out_f, in_f)
    return dequantize_4bit(wq, stats, blocksize=blocksize, quant_type=quant_dtype)


class QuantLinearLora(nn.Module):
    """量化基座权重 + fp32 LoRA（8bit / 4bit-NF4 / 4bit-FP4）。

    cache_dequant=True：首次 forward 时 dequant 并缓存 fp32 权重（base 冻结，
    结果不变），之后每步直接 GEMM——速度同 fp32，内存=量化权重+fp32 缓存双份。
    cache_dequant=False：每步重新 dequant（省内存，适合长序列内存紧）。
    """

    def __init__(self, weight: torch.Tensor, bias, lora_r: int = 8, lora_alpha: int = 16,
                 cache_dequant: bool = True, quant_dtype: str = "8bit",
                 blocksize: int | None = None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.quant_dtype = quant_dtype
        if quant_dtype in _NARROW and quant_dtype != "nf2":
            self.blocksize = blocksize or 64
            bits, table = _NARROW[quant_dtype]
            w = weight.detach().float()
            packed, absmax, meta = _qn.quantize(w, bits, table=table,
                                                block=self.blocksize)
            self.register_buffer("wq", packed)
            self.stats = type("NarrowState", (), {})()
            self.stats.absmax = absmax
            self.stats.n = meta['n']
            self.stats.blocksize = self.blocksize
        elif quant_dtype == "nf2":
            self.blocksize = blocksize or 64
            w = weight.detach().float()
            packed, absmax, n, pad, _shape = _q2_quantize(w, _NF2_TABLE, self.blocksize)
            self.register_buffer("wq", packed)
            self.stats = NF2State(absmax=absmax, n=n, pad=pad,
                                  table=_NF2_TABLE, blocksize=self.blocksize)
        elif quant_dtype == "8bit":
            self.blocksize = blocksize or 256
            w = weight.detach().float().reshape(-1)
            wq, stats = quantize_blockwise(w, blocksize=self.blocksize)
            self.register_buffer("wq", wq)
            self.stats = stats
        else:  # nf4 / fp4 / nf4u / fp4u
            self.blocksize = blocksize or 64
            w = weight.detach().float()
            qt = quant_dtype[:3]
            q, state = quantize_4bit(w, quant_type=qt, blocksize=self.blocksize)
            if quant_dtype.endswith("u"):
                # 解包 nibble -> uint8（顺序 hi,lo 与 avx2_dequant_4bit 一致），走 8bit 快路径
                from bitsandbytes.functional import QuantState
                packed = q.reshape(-1)
                lo = (packed & 0x0F).to(torch.uint8)
                hi = (packed >> 4).to(torch.uint8)
                wq = torch.stack([hi, lo], dim=1).reshape(-1)
                self.register_buffer("wq", wq)
                self.stats = QuantState(absmax=state.absmax, code=state.code.to(torch.float32),
                                        blocksize=self.blocksize, dtype=torch.uint8)
            else:
                self.register_buffer("wq", q)      # uint8 打包
                self.stats = state
        if bias is not None:
            self.register_buffer("bias", bias.detach().float().clone())
        else:
            self.register_buffer("bias", None)
        self.cache_dequant = cache_dequant
        self._w_cache: torch.Tensor | None = None
        self.scaling = lora_alpha / lora_r
        self.lora_A = nn.Parameter(torch.randn(lora_r, self.in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, lora_r))
        self.t_dequant = 0.0
        self.t_gemm = 0.0
        self.dequant_calls = 0

    def _dequant_w(self) -> torch.Tensor:
        if self.cache_dequant and self._w_cache is not None:
            return self._w_cache
        t0 = time.perf_counter()
        with torch.no_grad():
            if self.quant_dtype == "8bit":
                w = dequantize_blockwise(self.wq, self.stats, blocksize=self.blocksize)
                w = w.reshape(self.out_features, self.in_features)
            else:
                w = dequantize_4bit(self.wq, self.stats, blocksize=self.blocksize,
                                    quant_type=self.quant_dtype)
        self.t_dequant += time.perf_counter() - t0
        self.dequant_calls += 1
        if self.cache_dequant:
            self._w_cache = w
        return w

    @classmethod
    def from_quantized(cls, out_features: int, in_features: int,
                       wq: torch.Tensor, absmax: torch.Tensor, bias,
                       quant_dtype: str = "8bit", blocksize: int = 256,
                       lora_r: int = 8, lora_alpha: int = 16,
                       cache_dequant: bool = True,
                       code16: torch.Tensor | None = None) -> "QuantLinearLora":
        """从已量化权重直接构建（不经过 fp32），7B 级流式加载用。
        code16: nf4u/fp4u（unpacked）的 16 项 codebook（convert 时存进 meta）。"""
        from bitsandbytes.functional import QuantState
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.out_features, obj.in_features = out_features, in_features
        obj.quant_dtype = quant_dtype
        obj.blocksize = blocksize
        obj.register_buffer("wq", wq)
        if quant_dtype == "8bit":
            code = torch.arange(256, dtype=torch.float32) * (2 / 255) - 1
            obj.stats = QuantState(absmax=absmax, code=code, blocksize=blocksize, dtype=torch.uint8)
        elif quant_dtype in ("nf4u", "fp4u"):
            # unpacked 4bit：走 8bit 标量查表快路径（code 16 项）
            code16 = code16.to(torch.float32) if code16 is not None else torch.zeros(16)
            obj.stats = QuantState(absmax=absmax, code=code16, blocksize=blocksize, dtype=torch.uint8)
        else:
            # 打包 4bit：走 dequantize_4bit（pshufb 内核）
            obj.stats = QuantState(absmax=absmax, blocksize=blocksize, dtype=torch.float32,
                                   quant_type=quant_dtype, shape=(out_features, in_features))
        obj.register_buffer("bias", bias.detach().float().clone() if bias is not None else None)
        obj.cache_dequant = cache_dequant
        obj._w_cache = None
        obj.scaling = lora_alpha / lora_r
        obj.lora_A = nn.Parameter(torch.randn(lora_r, in_features) * 0.02)
        obj.lora_B = nn.Parameter(torch.zeros(out_features, lora_r))
        obj.t_dequant = 0.0
        obj.t_gemm = 0.0
        obj.dequant_calls = 0
        return obj

    def clear_cache(self):
        self._w_cache = None

    def forward(self, x):
        if self.cache_dequant:
            # 缓存版：首次 dequant 存 fp32 权重，之后每步直接 GEMM（快；8B+ 慎用，缓存占内存大）
            if self._w_cache is None:
                with torch.no_grad():
                    self._w_cache = _dequant_w(self.wq, self.stats, self.quant_dtype,
                                               self.blocksize, self.out_features, self.in_features)
            return (F.linear(x, self._w_cache, self.bias)
                    + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling)
        # 无缓存版：走自定义 Function，backward 重算 dequant（省内存，8B+ 用这个）
        return _QuantLinearFn.apply(
            x, self.wq, self.stats, self.blocksize, self.quant_dtype,
            self.out_features, self.in_features, self.bias,
            self.lora_A, self.lora_B, self.scaling)

    def extra_repr(self) -> str:
        return (f"out={self.out_features}, in={self.in_features}, "
                f"quant={self.quant_dtype}, bs={self.blocksize}, "
                f"cache={self.cache_dequant}")


class _Q3DequantFn(torch.autograd.Function):
    """q3 反量化 + 解析反向（训练真实大模型时省内存）。

    普通 autograd 写法 ``codes*(am/3.5)-am``（am = scale.repeat_interleave(block)）会保存
    codes.float()/am/am/3.5 等整层大小的中间量（1.3B 模型约 20 GB）→ 真实模型训练第一步 OOM。
    这里前向公式不变（逐位一致），反向只对 scale 求解析梯度：
        ∂L/∂scale_b = Σ_{i∈block b} grad_i * (code_i/3.5 - 1)
    只保存 wq（uint8 打包码）+ scale。
    """

    @staticmethod
    def forward(ctx, wq, scale, block, out_f, in_f):
        from bitsandbytes import q3bit
        n = out_f * in_f
        codes = q3bit.unpack_3bit(wq, block).reshape(-1)[:n].float()
        am = scale.reshape(-1).repeat_interleave(block)[:n]
        ctx.save_for_backward(wq, scale)
        ctx.block = block
        ctx.out_f = out_f
        ctx.in_f = in_f
        ctx.n = n
        return (codes * (am / 3.5) - am).reshape(out_f, in_f)

    @staticmethod
    def backward(ctx, grad_w):
        from bitsandbytes import q3bit
        wq, scale = ctx.saved_tensors
        n, b = ctx.n, ctx.block
        nb = int(scale.numel())
        codes = q3bit.unpack_3bit(wq, b).reshape(-1)[:n].float()
        g = grad_w.reshape(-1)
        m = nb * b
        if m > n:
            pad = m - n
            codes = torch.cat([codes, codes.new_zeros(pad)])
            g = torch.cat([g, g.new_zeros(pad)])
        coeff = codes.view(nb, b) / 3.5 - 1.0
        gs = (g.view(nb, b) * coeff).sum(dim=1)
        return None, gs.reshape(scale.shape).to(scale.dtype), None, None, None


class _Q3TrainLinearFn(torch.autograd.Function):
    """q3 (LSQ, ste_mode=None) linear: dequantise in fwd and bwd, analytic scale gradient.

    F.linear(x, self._dequant(), bias) makes autograd retain the fp32 dequantised weight of
    every layer for dX (4 B/param per layer; Qwen3-8B ~28 GB -> OOM).  This saves only
    x / wq / scale and rebuilds the weight in backward.
    """

    @staticmethod
    def forward(ctx, x, wq, scale, bias, block, out_f, in_f):
        from bitsandbytes import q3bit
        lead = x.shape[:-1]
        x2 = x.reshape(-1, in_f)
        if in_f <= 4096 and q3bit.native_available():
            # fused dequant+GEMM, no fp32 weight materialisation (native kernel is faster
            # for K=in_f<=4096; for down_proj K=12288 the torch path wins)
            y = q3bit.gemm_3bit(x2.contiguous(), wq, scale.reshape(-1), block=block)
            y = y.reshape(*lead, out_f)
        else:
            w = q3bit.dequantize_3bit(wq, scale.reshape(-1), (out_f, in_f), block=block)
            y = x @ w.t()
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(x, wq, scale)
        ctx.block = block
        ctx.out_f = out_f
        ctx.in_f = in_f
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, dy):
        from bitsandbytes import q3bit
        x, wq, scale = ctx.saved_tensors
        n = ctx.out_f * ctx.in_f
        b = ctx.block
        nb = int(scale.numel())
        w = q3bit.dequantize_3bit(wq, scale.reshape(-1),
                                  (ctx.out_f, ctx.in_f), block=b)
        dy2 = dy.reshape(-1, ctx.out_f)
        x2 = x.reshape(-1, ctx.in_f)
        gx = (dy2 @ w).reshape(x.shape)
        gw = dy2.t() @ x2
        # w = am*(code/3.5 - 1)  =>  dw/dam = w/am, so  dL/dam_b = sum_{i in b} gw_i*w_i / am_b
        wv = w.reshape(-1)
        gwv = gw.reshape(-1)
        m = nb * b
        if m > n:
            wv = torch.cat([wv, wv.new_zeros(m - n)])
            gwv = torch.cat([gwv, gwv.new_zeros(m - n)])
        prod = (gwv.view(nb, b) * wv.view(nb, b)).sum(dim=1)
        # signed division (scale may be negative after an AdamW step -- w = am*(code/3.5-1)
        # is linear in am, so dw/dam = w/am holds for any sign); am == 0 -> 0
        am = scale.reshape(-1).float()
        nz = am != 0
        gsf = torch.where(nz, prod / torch.where(nz, am, torch.ones_like(am)),
                          torch.zeros_like(prod))
        if bool((~nz).any()):
            # am == 0: w/am gives nothing; fall back to the code formula for those blocks
            codes = q3bit.unpack_3bit(wq, b).reshape(-1)[:n].float()
            if m > n:
                codes = torch.cat([codes, codes.new_zeros(m - n)])
            coeff = codes.view(nb, b) / 3.5 - 1.0
            gs_zero = (gwv.view(nb, b) * coeff).sum(dim=1)
            gsf = torch.where(nz, gsf, gs_zero)
        gs = gsf.reshape(scale.shape).to(scale.dtype)
        gb = dy2.sum(dim=0) if ctx.has_bias else None
        return gx, None, gs, gb, None, None, None


class _Q3SteFn(torch.autograd.Function):
    """latent 影子 → q3 量化码字 → 反量化；STE 反向（真实大模型省内存）。

    前向：q = round(clamp(latent/(scale/3.5)+3.5, 0, 7)); dq = q*(scale/3.5) − scale。
    反向：∂L/∂latent = ∂L/∂w（恒等直通）；∂L/∂scale_b = Σ_{i∈block b} grad_i·(q_i/3.5 − 1)。
    只保存 latent + scale（不保存 q/step/dq 等整层中间量）。
    """

    @staticmethod
    def forward(ctx, latent, scale, block, out_f, in_f):
        n = out_f * in_f
        nb = int(scale.numel())
        lat = latent.detach().float().reshape(-1)
        pad = nb * block - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        am = scale.reshape(-1).float()
        step = (am / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, block) / step.unsqueeze(1) + 3.5).clamp(0, 7)
        dq = (q * step.unsqueeze(1) - am.unsqueeze(1)).reshape(-1)[:n].reshape(out_f, in_f)
        ctx.save_for_backward(latent, scale)
        ctx.block = block
        ctx.n = n
        ctx.nb = nb
        return dq

    @staticmethod
    def backward(ctx, grad_w):
        latent, scale = ctx.saved_tensors
        n, b, nb = ctx.n, ctx.block, ctx.nb
        lat = latent.detach().float().reshape(-1)
        pad = nb * b - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        am = scale.reshape(-1).float()
        step = (am / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, b) / step.unsqueeze(1) + 3.5).clamp(0, 7)
        g = grad_w.reshape(-1)
        if pad:
            g = torch.cat([g, g.new_zeros(pad)])
        gs = (g.view(nb, b) * (q / 3.5 - 1.0)).sum(dim=1)
        return grad_w.to(latent.dtype), gs.reshape(scale.shape).to(scale.dtype), None, None, None


class QuantLinearTrainable(nn.Module):
    """量化基座直接训练 —— 真量化存储 + LSQ 可学习标度（R7）。

    与旧伪量化（fp32 master 驻留、不减内存）不同，本版把基座权重真正存成
    8bit/NF4/FP4/q3 码字，fp32 master 权重不再驻留：

      - 8bit：权重 1 B/元素，省 75%
      - 4bit(nf4/fp4)：权重 0.5 B/元素，省 87.5%
      - q3：3 bit/元素 + 每 64 个一个 fp32 absmax ≈ 0.44 B/元素，省 89%

    q3 用的是 bitsandbytes.q3bit 的块对称 3-bit 布局（3 字节/8 权重，无码本）：
    ``w = code * (absmax/3.5) - absmax``，code ∈ [0,7]。梯度只流进 absmax（LSQ），
    而 absmax 同时出现在一次项和常数项里，所以它对 loss 的导数是 ``Σ(∂L/∂w)·(code/3.5 - 1)``。

    训练时仅学习 per-block 标度 ``scale``（LSQ，Learned Step-size Quantization）：

      - forward：w = code[wq] * scale（纯 PyTorch 查表 + 广播，梯度直通 scale）
      - backward：梯度自然流回 scale，无需对离散码字做 STE
      - 优化器只维护 scale（每 block 一个标量，量级极小）

    收益：权重内存显著压缩（8bit 省 75%，4bit 省 87.5%）。基座码字本身不更新；
    若需同时更新基座与低秩增量，请改用 qlora（量化冻结基座 + fp32 LoRA）。
    """

    def __init__(self, weight: torch.Tensor, bias, quant_dtype: str = "nf4",
                 blocksize: int | None = None, ste_mode: str | None = None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.quant_dtype = quant_dtype
        # q3 码字可学模式（默认 None = 旧行为：只学 scale）：
        #   "latent"        fp32 影子权重 + STE（前向量化码字，反向直通 latent）
        #   "latent_fp16"   fp16 影子权重 + STE
        #   "codes"         无影子：按梯度对 3-bit 码字做随机舍入更新
        #   "codes_ef"      无影子：按梯度更新码字 + fp16 误差反馈（error feedback）
        # 非 q3 量化档仅支持 None。
        self.ste_mode = None if ste_mode in (None, "", "none") else ste_mode
        self._gw = None

        w = weight.detach().float()
        if quant_dtype in ("q2", "q2bit"):
            from quant2bit import quantize as _q2_quantize, nf_table

            self.blocksize = blocksize or 64
            packed, absmax, _n0, _pad0, _shape0 = _q2_quantize(w, block=self.blocksize)
            self.register_buffer("wq", packed)                              # 2-bit 打包码（4 个/字节，冻结）
            self.register_buffer("code", torch.from_numpy(nf_table(2)).float())  # NF2 四级电平
            self.scale = nn.Parameter(absmax.detach().float().clone())      # per-block absmax（LSQ）
        elif quant_dtype in ("q3", "q3bit"):
            from bitsandbytes import q3bit

            self.blocksize = blocksize or 64
            wq, absmax = q3bit.quantize_3bit(w, block=self.blocksize)
            if self.ste_mode is None:
                self.register_buffer("wq", wq)                              # 3-bit 打包码（冻结）
                self.register_buffer("code", None)                          # 3-bit 无码本
                self.scale = nn.Parameter(absmax.detach().float().clone())  # per-block absmax（LSQ）
            elif self.ste_mode in ("latent", "latent_fp16", "codes", "codes_ef"):
                n = self.out_features * self.in_features
                nb = (n + self.blocksize - 1) // self.blocksize
                self.register_buffer("wq", wq.reshape(-1).reshape(nb, -1).contiguous())
                self.register_buffer("code", None)
                self.scale = nn.Parameter(absmax.detach().float().reshape(-1).clone())
                if self.ste_mode == "latent":
                    self.latent = nn.Parameter(w.clone())                   # fp32 影子（STE）
                elif self.ste_mode == "latent_fp16":
                    self.latent = nn.Parameter(w.to(torch.float16).clone())  # fp16 影子（STE）
                elif self.ste_mode == "codes_ef":
                    self.register_buffer("res", torch.zeros(nb * self.blocksize,
                                                           dtype=torch.float16))  # 码字单位残差
            else:
                raise ValueError(f"unsupported ste_mode: {self.ste_mode!r}")
        elif quant_dtype in ("8bit", "int8"):
            self.blocksize = blocksize or 256
            wq, state = quantize_blockwise(w.reshape(-1), blocksize=self.blocksize)
        elif quant_dtype.startswith(("nf4", "fp4")):
            self.blocksize = blocksize or 64
            wq, state = quantize_4bit(w, quant_type=quant_dtype[:3],
                                      blocksize=self.blocksize)
        else:
            raise ValueError(f"unsupported quant_dtype: {quant_dtype!r}")

        if self.ste_mode is not None and quant_dtype not in ("q3", "q3bit"):
            raise ValueError("ste_mode 目前只支持 quant_dtype='q3'")

        if quant_dtype not in ("q3", "q3bit", "q2", "q2bit"):
            self.register_buffer("wq", wq)                              # uint8 码字（冻结）
            self.register_buffer("code", state.code.float().clone())    # 码本（与量化内核一致）
            self.scale = nn.Parameter(state.absmax.detach().float().clone())  # LSQ 可学习标度

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float().clone())
        else:
            self.register_buffer("bias", None)

    def _dequant(self) -> torch.Tensor:
        n = self.out_features * self.in_features
        if self.quant_dtype in ("q2", "q2bit"):
            # 4 个 2-bit 索引/字节（最低位在前，与 quant2bit 一致）；w = NF2[idx] * absmax
            p = self.wq.reshape(-1).long()
            idx = torch.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3],
                              dim=1).reshape(-1)[:n]
            codes = self.code[idx]
            am = self.scale.repeat_interleave(self.blocksize)[:n]
            return (codes * am).reshape(self.out_features, self.in_features)
        if self.quant_dtype in ("q3", "q3bit"):
            # code∈[0,7]，中心 3.5：w = code*(absmax/3.5) - absmax（与 q3bit._dequantize_torch 一致）
            # 不能走 q3bit.dequantize_3bit（native kernel，autograd 断在 ctypes）；
            # 自定义 Function 前向同式、反向解析（只保存 wq+scale，避免整层中间量）。
            return _Q3DequantFn.apply(self.wq, self.scale, self.blocksize,
                                      self.out_features, self.in_features)
        if self.quant_dtype in ("8bit", "int8"):
            codes = self.code[self.wq.reshape(-1).long()]               # [n]
        else:
            packed = self.wq.reshape(-1)
            lo = (packed & 0x0F).long()
            hi = (packed >> 4).long()
            nibbles = torch.stack([hi, lo], dim=1).reshape(-1)[:n]      # [n]
            codes = self.code[nibbles]
        scale = self.scale.repeat_interleave(self.blocksize)[:n]        # [n]
        return (codes * scale).reshape(self.out_features, self.in_features)

    def _dequant_ste(self) -> torch.Tensor:
        """latent 影子权重 → 用当前（可学）scale 重新量化成 q3 码字 → 反量化。

        前向值 = 量化重构值；反向 ∂L/∂latent = ∂L/∂w（straight-through）。
        scale 的梯度走 LSQ 公式（码字在该步视为常数）。
        """
        return _Q3SteFn.apply(self.latent, self.scale, self.blocksize,
                              self.out_features, self.in_features)

    def _gw_hook(self, g: torch.Tensor) -> None:
        self._gw = g.detach()

    @torch.no_grad()
    def step_codes(self, lr: float) -> int:
        """低内存码字更新（无影子权重）。按最新捕获的 ∂L/∂w 直接改 3-bit 码字。

        codes/步：u = -(lr * g) / (scale/3.5) 是"码字单位"的期望连续位移；
          - ste_mode="codes"    : 随机舍入 round(u)（无额外状态，无偏）
          - ste_mode="codes_ef" : 确定性误差反馈 round(u + res)，res 存 fp16
        更新后重新 pack 回 wq；返回本次翻转的码字数。
        """
        if self.ste_mode not in ("codes", "codes_ef") or self._gw is None:
            return 0
        from bitsandbytes import q3bit

        n = self.out_features * self.in_features
        nb = self.scale.numel()
        block = self.blocksize
        m = nb * block
        g = self._gw.reshape(-1)[:n].float()
        if m > n:
            g = torch.cat([g, g.new_zeros(m - n)])
        am = self.scale.detach().reshape(-1).float()
        step = (am / 3.5).clamp_min(1e-12).repeat_interleave(block)
        u = -(float(lr) * g) / step
        codes = q3bit.unpack_3bit(self.wq, block).reshape(-1).long()
        if self.ste_mode == "codes":
            # 每步每元素最多翻 1 个码：梯度重尾（|u|>1）时一次翻多个码 = 权重跳 2-3σ，
            # 真实预训练模型上会立刻打坏（见 Q3_FULLPARAM_STE_TEST.md §8）。clamp 后仍无偏
            # 之外只对 |u|>1 的极端元素有饱和，短步训练里可接受。
            u = u.clamp(-1.0, 1.0)
            fl = torch.floor(u)
            dc = fl + (torch.rand_like(u) < (u - fl)).float()
        else:
            tot = u + self.res.float()
            dc = torch.round(tot).clamp(-1.0, 1.0)   # 每步最多 1 码；超额留在 res 里
            self.res.copy_((tot - dc).to(self.res.dtype))
        new = (codes + dc.long()).clamp_(0, 7).to(torch.uint8)
        nchg = int((new != codes.to(torch.uint8)).sum().item())
        self.wq = q3bit.pack_3bit(new.reshape(nb, block))
        self._gw = None
        return nchg

    @torch.no_grad()
    def refresh_codes(self) -> int:
        """latent 模式：把当前 latent 量化后的码字写回打包缓冲 wq（训练后/导出用）。"""
        if self.ste_mode not in ("latent", "latent_fp16"):
            return 0
        from bitsandbytes import q3bit

        n = self.out_features * self.in_features
        nb = self.scale.numel()
        block = self.blocksize
        lat = self.latent.detach().float().reshape(-1)
        pad = nb * block - n
        if pad:
            lat = torch.cat([lat, lat.new_zeros(pad)])
        step = (self.scale.detach().float().reshape(-1) / 3.5).clamp_min(1e-12)
        q = torch.round(lat.view(nb, block) / step.unsqueeze(1) + 3.5).clamp(0, 7).to(torch.uint8)
        self.wq = q3bit.pack_3bit(q)
        return int(q.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ste_mode in ("latent", "latent_fp16"):
            return F.linear(x, self._dequant_ste(), self.bias)
        if self.ste_mode in ("codes", "codes_ef"):
            w = self._dequant()
            self._gw = None
            if torch.is_grad_enabled() and w.requires_grad:
                w.register_hook(self._gw_hook)
            return F.linear(x, w, self.bias)
        if self.quant_dtype in ("q3", "q3bit"):
            return _Q3TrainLinearFn.apply(x, self.wq, self.scale, self.bias,
                                          self.blocksize, self.out_features,
                                          self.in_features)
        return F.linear(x, self._dequant(), self.bias)

    def quant_weight_bytes(self) -> int:
        """本层量化基座实际占用的内存字节（码字 + 标度 + 码本；q3 无码本）。"""
        code_bytes = 0 if self.code is None else self.code.numel() * self.code.element_size()
        return (self.wq.numel() * self.wq.element_size()
                + self.scale.numel() * self.scale.element_size()
                + code_bytes)

    def training_state_bytes(self) -> int:
        """为训练码字额外驻留的字节：latent 影子（若有）+ 误差反馈残差（若有）。"""
        extra = 0
        if self.ste_mode in ("latent", "latent_fp16"):
            extra += self.latent.numel() * self.latent.element_size()
        if self.ste_mode == "codes_ef":
            extra += self.res.numel() * self.res.element_size()
        return extra

    def extra_repr(self) -> str:
        s = (f"out={self.out_features}, in={self.in_features}, "
             f"quant={self.quant_dtype}, bs={self.blocksize}, LSQ")
        if self.ste_mode is not None:
            s += f", ste={self.ste_mode}"
        return s


def quantize_model_8bit_lora(model, lora_r: int = 8, lora_alpha: int = 16,
                             cache_dequant: bool = True, quant_dtype: str = "8bit",
                             blocksize: int | None = None,
                             target: type = nn.Linear) -> tuple[int, int]:
    """把模型里所有 nn.Linear 换成量化 + LoRA。

    返回 (替换层数, 权重内存节省字节数)。只替换尚未量化的 nn.Linear。
    """
    n = 0
    saved = 0
    for name, m in list(model.named_children()):
        if isinstance(m, target) and not isinstance(m, QuantLinearLora):
            q = QuantLinearLora(m.weight, m.bias, lora_r=lora_r, lora_alpha=lora_alpha,
                                cache_dequant=cache_dequant, quant_dtype=quant_dtype,
                                blocksize=blocksize)
            wbytes = m.weight.numel() * 4
            qbytes = q.wq.numel() * q.wq.element_size() + q.stats.absmax.numel() * 4
            saved += wbytes - qbytes
            setattr(model, name, q)
            n += 1
        elif not isinstance(m, QuantLinearLora):
            sn, sb = quantize_model_8bit_lora(m, lora_r, lora_alpha, cache_dequant,
                                              quant_dtype, blocksize, target)
            n += sn
            saved += sb
    return n, saved
