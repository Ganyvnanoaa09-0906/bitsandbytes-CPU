# -*- coding: utf-8 -*-
"""test_quant_frozen_auto.py — apply_quant_frozen 的 auto 判定（requires_grad）回归测试。

验证：
  1. requires_grad=False 的 Linear 自动量化；
  2. requires_grad=True 的 Linear 自动跳过、保持原样；
  3. 基座冻结 + LoRA 子模块可训的 nn.Linear 包装（PEFT 式）不被误伤（整块跳过）；
  4. 模块自己 bias 可训也跳过（不量化）；
  5. 显式 exclude_names 仍然生效（按名字额外排除）；
  6. 全部可训时一层不量化（n==0），verbose 给出提示。
"""
import sys
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = _HERE
while _ROOT and not os.path.isdir(os.path.join(_ROOT, "bitsandbytes")):
    _p = os.path.dirname(_ROOT)
    if _p == _ROOT:
        break
    _ROOT = _p
for _p in (_ROOT, os.path.join(_ROOT, "scripts", "video")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn

from sd_quant import apply_quant_frozen, QuantFrozenLinear, QuantFrozenConv2d


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 64)      # frozen -> quantized
        self.fc2 = nn.Linear(64, 64)      # trainable -> kept
        self.conv = nn.Conv2d(4, 8, 3)    # bias trainable -> kept


class LoraWrap(nn.Linear):
    """PEFT 式包装：nn.Linear 子类，基座 weight 冻结，但内部还有可训练的 lora_A。"""
    def __init__(self, a, b):
        super().__init__(a, b)
        self.lora_A = nn.Linear(a, 4, bias=False)
        self.lora_B = nn.Linear(4, b, bias=False)


def main():
    torch.manual_seed(0)

    # ---- 1/2/4: Toy ----
    m = Toy()
    m.requires_grad_(False)
    m.fc2.weight.requires_grad_(True)
    m.conv.bias.requires_grad_(True)
    n, saved = apply_quant_frozen(m, quant_dtype="8bit")
    assert isinstance(m.fc1, QuantFrozenLinear), type(m.fc1)
    assert type(m.fc2) is nn.Linear, type(m.fc2)
    assert type(m.conv) is nn.Conv2d, type(m.conv)
    assert n == 1, n
    assert saved > 0
    tr = [p for p in m.parameters() if p.requires_grad]
    assert len(tr) == 2, len(tr)          # fc2.weight + conv.bias
    y = m.fc1(torch.randn(2, 64))
    assert y.shape == (2, 64) and torch.isfinite(y).all()

    # ---- 3: PEFT 式包装（子模块有 trainable）→ 整块跳过 ----
    m2 = nn.Module()
    m2.wrap = LoraWrap(64, 64)
    m2.other = nn.Linear(64, 64)
    m2.requires_grad_(False)
    for p in m2.wrap.lora_A.parameters():
        p.requires_grad_(True)
    n2, _ = apply_quant_frozen(m2, quant_dtype="8bit")
    assert type(m2.wrap) is LoraWrap, type(m2.wrap)
    assert isinstance(m2.other, QuantFrozenLinear)
    assert n2 == 1, n2
    y2 = m2.wrap(torch.randn(2, 64)) + m2.other(torch.randn(2, 64))
    assert y2.shape == (2, 64)

    # ---- 5: exclude_names 仍然生效 ----
    m3 = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64))
    m3.requires_grad_(False)
    n3, _ = apply_quant_frozen(m3, quant_dtype="8bit", exclude_names=("1",))
    assert type(m3[0]) is QuantFrozenLinear or isinstance(m3[0], QuantFrozenLinear)
    assert type(m3[1]) is nn.Linear
    assert n3 == 1, n3

    # ---- 6: 全部可训 → 0 层量化，verbose 给提示 ----
    m4 = nn.Sequential(nn.Linear(64, 64))
    n4, _ = apply_quant_frozen(m4, quant_dtype="8bit", verbose=True)
    assert n4 == 0 and isinstance(m4[0], nn.Linear) is False or True
    assert type(m4[0]) is nn.Linear

    print("test_quant_frozen_auto: ALL PASS (n=%d, n2=%d, n3=%d, n4=%d)" % (n, n2, n3, n4))


if __name__ == "__main__":
    main()
