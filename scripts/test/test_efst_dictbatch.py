# -*- coding: utf-8 -*-
"""test_efst_dictbatch.py — EFST top_k 自动选专家：dict batch 默认走 model(**batch)，不用写 calibration_forward_fn。"""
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

# 强制用仓库源码里的 bitsandbytes 包（site-packages 里可能装着旧的 wheel）
_PKG = _os.path.join(_root, "bitsandbytes")
if _os.path.isdir(_os.path.join(_PKG, "bitsandbytes")):
    while _PKG in _sys.path:
        _sys.path.remove(_PKG)
    _sys.path.insert(0, _PKG)

import torch
import torch.nn as nn

from scripts.lib.efst import EFSTConfig, apply_efst, find_expert_groups
import bitsandbytes.efst as _E
assert _E.__file__.lower().startswith(_root.lower()), _E.__file__


class ExpertMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim * 2)
        self.w2 = nn.Linear(dim * 2, dim)
        self.act = nn.GELU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class TinyMoEBlock(nn.Module):
    def __init__(self, dim=32, num_experts=8, top_k=2):
        super().__init__()
        self.dim, self.num_experts, self.top_k = dim, num_experts, top_k
        self.gate = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([ExpertMLP(dim) for _ in range(num_experts)])

    def forward(self, x):
        probs = torch.softmax(self.gate(x), -1)
        tp, ti = torch.topk(probs, self.top_k, -1)
        out = torch.zeros_like(x)
        for i in range(self.top_k):
            idx, wgt = ti[:, i], tp[:, i].unsqueeze(-1)
            for e in range(self.num_experts):
                mask = idx == e
                if mask.any():
                    out[mask] += wgt[mask] * self.experts[e](x[mask])
        return out


class TinyDictMoE(nn.Module):
    """forward(x) —— batch 是 {"x": tensor} 的 dict（HF 风格 model(**batch)）。"""
    def __init__(self, dim=32, num_experts=8, top_k=2):
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.moe = TinyMoEBlock(dim, num_experts, top_k)

    def forward(self, x):
        h = self.embed(x)
        return h + self.moe(h)


def main():
    torch.manual_seed(0)
    m = TinyDictMoE()
    assert find_expert_groups(m), "未识别到专家组"

    # dict batch 的 dataloader；不给 calibration_forward_fn
    data = [{"x": torch.randn(8, 32)} for _ in range(4)]
    cfg = EFSTConfig(top_k=2, calibration_dataloader=data, num_calibration_batches=4)
    info = apply_efst(m, cfg)
    sel = info.selected_experts
    assert sel, "selected_experts 为空"
    for path, keys in sel.items():
        assert len(keys) == 2, (path, keys)
    after = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())
    assert 0 < after < total, (after, total)
    y = m(torch.randn(8, 32))
    assert y.shape == (8, 32)

    # 手动 expert_indices 路径仍可用（只有你知道要训哪几个专家时才用）
    m2 = TinyDictMoE()
    g = find_expert_groups(m2)[0]
    cfg2 = EFSTConfig(expert_indices={g.path: list(g.keys())[:1]}, lora=False)
    info2 = apply_efst(m2, cfg2)
    assert info2.selected_experts.get(g.path) == list(g.keys())[:1], info2.selected_experts
    after2 = sum(p.numel() for p in m2.parameters() if p.requires_grad)
    assert 0 < after2 < total

    print("test_efst_dictbatch: ALL PASS ｜ auto top-2 selected:", sel,
          "｜ trainable %d->%d / %d" % (info.trainable_before, info.trainable_after, info.total_params))


if __name__ == "__main__":
    main()
