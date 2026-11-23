# -*- coding: utf-8 -*-
"""sd_fp32_ckpt.py — 激活检查点（重算）：前向不保留中间量，反向时按需重算。

用法：`blk = CkptBlock(ResBlockF32(...))`，其余接口不变（forward(x, temb) / backward(dy, temb)）。
代价：反向每个块多一次前向（约 +50% 前向时间）；收益：峰值只留一份块的中间量，而不是全部块同时留。
"""
from __future__ import annotations

import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")


class CkptBlock(object):
    def __init__(self, blk):
        self.blk = blk
        self.C = blk.C
        self.Cin = getattr(blk, 'Cin', None)
        self.temb_dim = getattr(blk, 'temb_dim', None)
        self._in = None
        self.recompute_count = 0

    def forward(self, x, temb):
        out = self.blk.forward(x, temb)
        self._in = (x, temb)
        self.blk.saved = None          # ★ 丢掉这一块的中间量
        return out

    def backward(self, dy, temb):
        x, tb = self._in
        self.blk.forward(x, tb)        # 重算（输出丢弃，只为重建 saved）
        self.recompute_count += 1
        res = self.blk.backward(dy, temb)
        self.blk.saved = None
        return res

    # 参数表/权重直接透传，供 Adam 使用
    def param_map(self):
        return self.blk.param_map()

    def __getattr__(self, name):
        return getattr(self.blk, name)
