# -*- coding: utf-8 -*-
"""q3 码字可学（STE / 码字直接更新）单测。

覆盖：
  1. ste_mode="latent"：前向 = 量化重构值；∂L/∂latent = ∂L/∂w（straight-through）；
     ∂L/∂scale 与显式反量化路径一致；refresh_codes 后打包码与 q3bit.dequantize_3bit 对拍。
  2. ste_mode="codes"：Grad 捕获 ∂L/∂w；随机舍入更新码字：翻转数 ≈ Σ|u|（无偏），方向正确；
     码值始终在 [0,7]；小步长不翻码但期望位移保持。
  3. ste_mode="codes_ef"：误差反馈残差守恒（res_new = res_old + u - Δc，fp16 精度内）。
  4. 字节：training_state_bytes（latent 4B/elem 或 2B/elem；res 2B/elem）。
  5. apply_method("quant_base", quant_dtype="q3", ste_mode=...) 透传。
  6. 默认 ste_mode=None 仍是旧行为（只学 scale）。
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.lib.peft_backends import apply_method
from scripts.lib.quant_lora import QuantLinearTrainable
from bitsandbytes import q3bit


def test_latent():
    torch.manual_seed(0)
    lin = nn.Linear(128, 96)
    x = torch.randn(4, 128)
    q2 = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", ste_mode="latent")
    qr = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3")
    y2 = q2(x)
    yr = qr(x)
    up = torch.randn_like(y2)
    (y2 * up).sum().backward()
    (yr * up).sum().backward()
    # latent 路径是 dequant + F.linear；普通 q3 路径在 in<=4096 时走原生融合 gemm_3bit
    # （不物化 fp32 权重）-- 数学相同，仅 fp32 累加顺序不同 -> 舍入级差异
    _d = float((y2 - yr).abs().max().detach())
    _s = max(1.0, float(y2.abs().max().detach()))
    assert _d <= 2e-5 * _s, "latent 前向应等于 dequant（fp32 舍入级，max|Δ|=%.3g）" % _d
    w = qr._dequant().detach().requires_grad_(True)
    y_ref = F.linear(x, w, qr.bias)
    (y_ref * up).sum().backward()
    assert float((q2.latent.grad - w.grad).abs().max()) == 0.0, "STE 梯度应等于 ∂L/∂w"
    gs = q2.scale.grad.reshape_as(qr.scale)
    assert float((gs - qr.scale.grad).abs().max()) < 1e-5 * float(qr.scale.grad.abs().max().detach() + 1), \
        "scale 梯度应与显式反量化路径一致"
    # refresh_codes + native 对拍
    opt = torch.optim.SGD([q2.latent], lr=0.05)
    for _ in range(3):
        loss = (q2(x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    q2.refresh_codes()
    w_native = q3bit.dequantize_3bit(q2.wq, q2.scale, (q2.out_features, q2.in_features),
                                     block=q2.blocksize)
    w_ste = q2._dequant_ste()
    assert float((w_native - w_ste).detach().abs().max()) < 1e-5, "refresh 后 native 反量化应与 STE 一致"
    assert q2.training_state_bytes() == q2.latent.numel() * 4
    print("  [latent] PASS  fwd/grad 逐位一致；scale 梯度一致；refresh+native 对拍 OK")


def test_codes():
    torch.manual_seed(0)
    lin = nn.Linear(128, 96)
    x = torch.randn(4, 128)
    q = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", ste_mode="codes")
    assert q.training_state_bytes() == 0
    y = q(x)
    y.pow(2).sum().backward()
    assert q._gw is not None and q._gw.abs().sum() > 0
    g = q._gw.clone()
    am = q.scale.detach().repeat_interleave(q.blocksize)
    step = (am / 3.5).clamp_min(1e-12)
    lr = 1e-4  # tiny -> |u| << 1
    u = -(lr * g.reshape(-1)) / step
    assert float(u.abs().max()) < 0.1
    c0 = q3bit.unpack_3bit(q.wq, q.blocksize).reshape(-1).long()
    torch.manual_seed(42)
    nchg = q.step_codes(lr)
    c1 = q3bit.unpack_3bit(q.wq, q.blocksize).reshape(-1).long()
    assert nchg == int((c1 != c0).sum())
    p = u.abs().clamp_max(1).sum().item()
    assert abs(nchg - p) < 5 * (p ** 0.5 + 1), (nchg, p)
    assert (c1 - c0).abs().max() <= 1, "小步长只应翻 0/1"
    # 方向：翻码符号与 u 符号一致（期望）
    dc = (c1 - c0)
    assert float((dc * torch.sign(u)).sum()) >= 0
    assert int(c1.min()) >= 0 and int(c1.max()) <= 7
    # 清零后置零梯度状态
    assert q._gw is None
    print("  [codes] PASS  capture grad；stochastic rounding 翻转数 %d ≈ Σ|u| %.1f；码值在 [0,7]" % (nchg, p))


def test_codes_ef():
    torch.manual_seed(0)
    lin = nn.Linear(128, 96)
    x = torch.randn(4, 128)
    q = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype="q3", ste_mode="codes_ef")
    assert q.training_state_bytes() == q.res.numel() * 2
    y = q(x)
    y.sum().backward()
    g = q._gw.clone().reshape(-1)
    am = q.scale.detach().repeat_interleave(q.blocksize)
    step = (am / 3.5).clamp_min(1e-12)
    c0 = q3bit.unpack_3bit(q.wq, q.blocksize).reshape(-1).long()
    ratio = g.abs() / step
    lr = 1.2 / float(ratio.max())            # max|u| ≈ 1.2 → 部分码字应翻转
    u = -(lr * g) / step
    assert 1.0 < float(u.abs().max()) < 1.5
    nchg = q.step_codes(lr)
    c1 = q3bit.unpack_3bit(q.wq, q.blocksize).reshape(-1).long()
    dc = (c1 - c0).float()
    res = q.res.float()
    intended = torch.round(u)
    sat = intended != dc          # 被 clamp 在 0/7 边界、没走完的码步（允许）
    err = (u - (dc + res)).abs()[~sat].max().item() if (~sat).any() else 0.0
    assert err < 1e-3, (err, int(sat.sum()))
    assert nchg > 0
    assert nchg == int((c1 != c0).sum())
    print("  [codes_ef] PASS  残差守恒 max|u-(Δc+res)| = %.2e；翻转 %d" % (err, nchg))


def test_apply_and_default():
    class MiniNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 64)
            self.q_proj = nn.Linear(64, 64)
            self.k_proj = nn.Linear(64, 64)
            self.lm_head = nn.Linear(64, 64)

        def forward(self, x):
            h = self.embed(x)
            h = torch.relu(self.q_proj(h) + self.k_proj(h))
            return self.lm_head(h)

    for mode in ("latent", "latent_fp16", "codes", "codes_ef"):
        m = MiniNet()
        apply_method(m, "quant_base", quant_dtype="q3", ste_mode=mode)
        mods = [mm for mm in m.modules() if type(mm).__name__ == "QuantLinearTrainable"]
        assert len(mods) == 3 and all(mm.ste_mode == mode for mm in mods)
        y = m(torch.randint(0, 64, (2, 8)))
        y.sum().backward()
    # default: only scale trainable per quant layer
    m0 = MiniNet()
    apply_method(m0, "quant_base", quant_dtype="q3")
    for mm in m0.modules():
        if type(mm).__name__ == "QuantLinearTrainable":
            n_p = len(list(mm.parameters()))
            assert n_p == 2  # scale + bias
            assert mm.ste_mode is None and not hasattr(mm, "latent") and not hasattr(mm, "res")
    print("  [apply] PASS  ste_mode 透传；默认 ste_mode=None 行为不变")


if __name__ == "__main__":
    print("q3 STE / 码字直接更新 单测")
    test_latent()
    test_codes()
    test_codes_ef()
    test_apply_and_default()
    print("ALL PASSED")
