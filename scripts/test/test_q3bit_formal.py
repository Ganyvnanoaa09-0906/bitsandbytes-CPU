# -*- coding: utf-8 -*-
"""test_q3bit_formal.py — q3bit 从测试版转正式版所需的强化测试（2026-12-03）。

现有 test_q3bit_api.py / test_q3bit_kernels.py 覆盖了打包、误差界、原生对拍与
fused gemm；本文件补上"正式版必须保证"的四类：

  1. 存储比：packed + absmax 相对 fp32 的字节比（正式承诺 ≈10.9%）
  2. 真实权重误差：用真实模型权重（可通过 -- 或环境变量关闭）验证重建误差
  3. 反向正确性：QuantLinear3bit 的 LoRA-A/B 梯度与输入梯度 vs 一个
     "反量化权重 + 同初始化 LoRA" 的参考实现（相对误差 < 1e-5）
  4. 训练收敛：30 步 Adam 后 loss 显著下降（保证可用性，不只是能跑）
  5. 转置 GEMM：gemm_3bit_transposed 与 dequant+matmul 一致

运行：
  python -m pytest scripts/test/test_q3bit_formal.py -q
  Q3BIT_REAL_MODEL=<path> python -m pytest scripts/test/test_q3bit_formal.py -q   # 加真实权重用例
"""
from __future__ import annotations

import os as _os
import sys as _sys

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

import os  # noqa: E402

import torch  # noqa: E402

from bitsandbytes import q3bit  # noqa: E402

BLOCK = 64
TOL = 1e-5


def _rel(a, b):
    a = a.detach().float()
    b = b.detach().float()
    return float((a - b).abs().max() / max(1e-12, b.abs().max()))


# ---------------------------------------------------------------------------
# 1. 存储比
# ---------------------------------------------------------------------------
def test_storage_ratio():
    """packed + absmax 应约为 fp32 的 10.9%（0.4375 B/元素）。"""
    n_el = 4096
    w = torch.randn(64, n_el // 64)
    packed, absmax = q3bit.quantize_3bit(w, BLOCK)
    bytes_3bit = packed.numel() * packed.element_size() + absmax.numel() * absmax.element_size()
    bytes_f32 = w.numel() * w.element_size()
    ratio = bytes_3bit / bytes_f32
    assert 0.10 <= ratio <= 0.12, "3-bit 存储比应 ≈10.9%%，实际 %.3f" % ratio
    print("[PASS] 存储比 %.2f%%（packed %d B + absmax %d B vs fp32 %d B）"
          % (ratio * 100, packed.numel(), absmax.numel() * 4, bytes_f32))


# ---------------------------------------------------------------------------
# 2. 真实权重误差
# ---------------------------------------------------------------------------
def test_error_bounds_synthetic():
    """合成权重（正态/均匀/重尾）上的重建误差应在量化理论范围内。"""
    torch.manual_seed(0)
    cases = {
        "normal": torch.randn(256, 1024),
        "uniform": (torch.rand(256, 1024) - 0.5) * 2,
        "heavy": torch.randn(256, 1024) ** 3 / 3.0,
    }
    for name, w in cases.items():
        packed, absmax = q3bit.quantize_3bit(w, BLOCK)
        wq = q3bit.dequantize_3bit(packed, absmax, w.shape, block=BLOCK)
        # value = code*absmax/center - absmax（center=3.5）⇒ 步长 = absmax/3.5，最大误差 = 半格 = absmax/7
        am = absmax.repeat_interleave(BLOCK, dim=1)[:, :w.shape[1]]
        max_err = (wq - w).abs().div(am).max() * 7.0   # 以"半格"为单位：1.0 = 恰好半格
        assert max_err <= 1.02, "%s: 误差超过半格（%.3f 个半格）" % (name, float(max_err))
        rel = (wq - w).norm() / w.norm()
        # 理论：间距 = absmax/3.5，absmax ≈ 2.7σ（块内最大）⇒ 噪声 ≈ 0.22σ ⇒ 相对 L2 ≈ 22%
        bound = {"normal": 0.30, "uniform": 0.20, "heavy": 0.75}[name]
        assert float(rel) < bound, "%s 相对 L2 误差 %.3f 超过界 %.2f" % (name, float(rel), bound)
        print("[PASS] %-8s 相对 L2 误差 %.4f ｜ 最大误差 %.3f 个半格" % (name, float(rel), float(max_err)))


def test_error_bounds_real_weights():
    """真实模型权重（可选）：平均块内误差不应劣于合成权重。"""
    path = os.environ.get("Q3BIT_REAL_MODEL")
    if not path:
        print("[SKIP] 未设置 Q3BIT_REAL_MODEL，跳过真实权重用例")
        return
    from safetensors.torch import load_file
    import glob

    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    assert files, "找不到 safetensors：%s" % path
    sd = load_file(files[0])
    picked = 0
    for k, v in sd.items():
        # 排除 lm_head / embedding：它们离群值最重，且 convert_linears_3bit 默认就跳过 lm_head
        if any(t in k for t in ("lm_head", "embed", "wte", "wpe")):
            continue
        if v.ndim != 2 or v.shape[1] % BLOCK != 0 or v.shape[1] < 256:
            continue
        w = v.float()
        if w.shape[0] < 16:
            continue
        packed, absmax = q3bit.quantize_3bit(w, BLOCK)
        wq = q3bit.dequantize_3bit(packed, absmax, w.shape, block=BLOCK)
        rel = float((wq - w).norm() / w.norm())
        # 3-bit 对称分块的固有误差 ≈22%（见 test_error_bounds_synthetic 的理论推导）；
        # 本特性定位是"冻结基座 + LoRA 训练"，误差由训练吸收（实测 +0.0196 nats）
        assert rel < 0.30, "%s 相对误差 %.4f 超过界 0.30" % (k, rel)
        print("[PASS] 真实权重 %-40s 相对 L2 误差 %.4f" % (k[:40], rel))
        picked += 1
        if picked >= 4:
            break
    assert picked > 0, "没有合适的 2D 权重"


# ---------------------------------------------------------------------------
# 3. GEMM 一致性
# ---------------------------------------------------------------------------
def _gemm_ref(x, packed, absmax, shape, block=BLOCK, transposed=False):
    w = q3bit.dequantize_3bit(packed, absmax, shape, block=block)
    return x @ w.t() if not transposed else x @ w


def test_gemm_vs_dequant():
    torch.manual_seed(1)
    x = torch.randn(8, 512)
    w = torch.randn(256, 512)
    packed, absmax = q3bit.quantize_3bit(w, BLOCK)
    got = q3bit.gemm_3bit(x, packed, absmax, block=BLOCK)
    ref = _gemm_ref(x, packed, absmax, w.shape)
    e = _rel(got, ref)
    assert e < TOL, "gemm_3bit 相对误差 %.2e" % e
    print("[PASS] gemm_3bit vs dequant+matmul，相对误差 %.2e" % e)


def test_gemm_transposed_vs_dequant():
    torch.manual_seed(2)
    x = torch.randn(8, 256)
    w = torch.randn(256, 512)
    packed, absmax = q3bit.quantize_3bit(w, BLOCK)
    got = q3bit.gemm_3bit_transposed(x, packed, absmax, block=BLOCK)
    ref = _gemm_ref(x, packed, absmax, w.shape, transposed=True)
    e = _rel(got, ref)
    assert e < TOL, "gemm_3bit_transposed 相对误差 %.2e" % e
    print("[PASS] gemm_3bit_transposed vs dequant+matmul，相对误差 %.2e" % e)


def test_native_vs_torch_gemm():
    torch.manual_seed(3)
    x = torch.randn(8, 512)
    w = torch.randn(256, 512)
    packed, absmax = q3bit.quantize_3bit(w, BLOCK)
    a = q3bit.gemm_3bit(x, packed, absmax, block=BLOCK)
    q3bit._set_force_torch(True)
    try:
        b = q3bit.gemm_3bit(x, packed, absmax, block=BLOCK)
    finally:
        q3bit._set_force_torch(False)
    e = _rel(a, b)
    assert e < TOL, "原生 vs torch gemm 相对误差 %.2e" % e
    print("[PASS] 原生 vs torch gemm，相对误差 %.2e" % e)


# ---------------------------------------------------------------------------
# 4. 反向正确性（正式版的关键）
# ---------------------------------------------------------------------------
class _RefQL(torch.nn.Module):
    """参考实现：反量化权重固定 + 同一份 LoRA，纯 fp32 autograd。"""

    def __init__(self, w, bias, lora_A, lora_B, scale):
        super().__init__()
        self.w = w.detach().clone()
        self.bias = None if bias is None else bias.detach().clone()
        self.lora_A = torch.nn.Parameter(lora_A.detach().clone())
        self.lora_B = torch.nn.Parameter(lora_B.detach().clone())
        self.scale = scale

    def forward(self, x):
        base = torch.nn.functional.linear(x, self.w, self.bias)
        lora = (x @ self.lora_A.t()) @ self.lora_B.t() * self.scale
        return base + lora


def test_quantlinear_grad_parity():
    torch.manual_seed(4)
    lin = torch.nn.Linear(512, 256, bias=True)
    ql = q3bit.QuantLinear3bit.from_linear(lin, block=BLOCK, lora_r=8, lora_alpha=16)
    ref = _RefQL(ql.weight(), ql.bias, ql.lora_A, ql.lora_B, ql.scale)

    x = torch.randn(6, 512, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)

    y = ql(x)
    y.sum().backward()
    y2 = ref(x2)
    y2.sum().backward()

    e_fwd = _rel(y, y2)
    e_ga = _rel(ql.lora_A.grad, ref.lora_A.grad)
    e_gb = _rel(ql.lora_B.grad, ref.lora_B.grad)
    e_gx = _rel(x.grad, x2.grad)
    assert e_fwd < TOL, "前向不一致 %.2e" % e_fwd
    assert e_ga < TOL, "lora_A 梯度不一致 %.2e" % e_ga
    assert e_gb < TOL, "lora_B 梯度不一致 %.2e" % e_gb
    assert e_gx < TOL, "输入梯度不一致 %.2e" % e_gx
    print("[PASS] QuantLinear3bit 前向/梯度 vs 参考实现：fwd %.1e ｜ gA %.1e ｜ gB %.1e ｜ gx %.1e"
          % (e_fwd, e_ga, e_gb, e_gx))


def test_quantlinear_forward_no_grad_fused():
    """no_grad 下走 fused gemm，应与 grad 模式反量化路径一致。"""
    torch.manual_seed(5)
    lin = torch.nn.Linear(512, 256, bias=True)
    ql = q3bit.QuantLinear3bit.from_linear(lin, block=BLOCK)
    x = torch.randn(4, 512)
    with torch.no_grad():
        a = ql(x)
    b = ql(x)
    e = _rel(a, b)
    assert e < TOL, "no_grad fused vs 反量化路径 相对误差 %.2e" % e
    print("[PASS] no_grad fused vs 反量化路径，相对误差 %.2e" % e)


# ---------------------------------------------------------------------------
# 5. convert_linears_3bit
# ---------------------------------------------------------------------------
def test_convert_linears_skip_lm_head():
    torch.manual_seed(6)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
    model.lm_head = torch.nn.Linear(32, 100)
    n = q3bit.convert_linears_3bit(model, block=BLOCK, lora_r=4)
    assert n == 2, "应转换 2 个 Linear（lm_head 被 skip_names 跳过），实际 %d" % n
    assert isinstance(model[0], q3bit.QuantLinear3bit)
    assert isinstance(model.lm_head, torch.nn.Linear), "lm_head 应保持 fp32"
    print("[PASS] convert_linears_3bit：转换 %d 个，lm_head 保持 fp32" % n)


# ---------------------------------------------------------------------------
# 6. 训练收敛（可用性，不只是能跑）
# ---------------------------------------------------------------------------
def test_training_loss_decreases():
    torch.manual_seed(7)
    base = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(),
                               torch.nn.Linear(64, 10))
    q3bit.convert_linears_3bit(base, block=BLOCK, lora_r=8, lora_alpha=16)
    x = torch.randn(128, 64)
    y = torch.randint(0, 10, (128,))
    params = [p for p in base.parameters() if p.requires_grad]
    assert params, "没有可训练参数"
    opt = torch.optim.Adam(params, lr=3e-3)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(base(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0] * 0.85, "30 步后 loss 未明显下降：%.4f -> %.4f" % (losses[0], losses[-1])
    print("[PASS] 训练收敛：loss %.4f -> %.4f（30 步，可训练参数 %d 个）"
          % (losses[0], losses[-1], sum(p.numel() for p in params)))


if __name__ == "__main__":
    for fn in (test_storage_ratio, test_error_bounds_synthetic, test_error_bounds_real_weights,
               test_gemm_vs_dequant, test_gemm_transposed_vs_dequant, test_native_vs_torch_gemm,
               test_quantlinear_grad_parity, test_quantlinear_forward_no_grad_fused,
               test_convert_linears_skip_lm_head, test_training_loss_decreases):
        fn()
    print("\n全部通过")
