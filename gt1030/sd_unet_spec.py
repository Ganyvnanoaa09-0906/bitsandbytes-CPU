# -*- coding: utf-8 -*-
"""sd_unet_spec.py — 把真实 SD 家族 UNet 的权重表解析成结构化 spec。

目标不是"能加载"，而是**知道每一块要算什么**：
    conv_in → down_blocks[i](resnets×k + attentions×k + downsampler?)
            → mid_block(resnets×2 + attentions)
            → up_blocks[i](resnets×k+1 + attentions×k + upsampler?)
            → conv_norm_out/conv_act → conv_out

输出 `spec.json`（供后面的实现逐块对拍），并打印摘要。
"""
from __future__ import annotations

import json
import re
import sys

from safetensors import safe_open


def parse(path):
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in keys}
    return keys, shapes


def group(keys, shapes):
    """把 358 个张量按块归类。"""
    out = {"top": {}, "down": {}, "mid": {}, "up": {}}
    pat_top = re.compile(r"^(conv_in|conv_out|conv_norm_out|time_embedding)\.")
    pat_down = re.compile(r"^down_blocks\.(\d+)\.(resnets|attentions|downsamplers)\.(\d+)\.") 
    pat_mid = re.compile(r"^mid_block\.(resnets|attentions)\.(\d+)\.")
    pat_up = re.compile(r"^up_blocks\.(\d+)\.(resnets|attentions|upsamplers)\.(\d+)\.")
    for k in keys:
        if pat_top.match(k):
            out["top"][k] = shapes[k]
            continue
        m = pat_down.match(k)
        if m:
            i, kind, j = int(m.group(1)), m.group(2), int(m.group(3))
            out["down"].setdefault("%d.%s.%d" % (i, kind, j), {})[k] = shapes[k]
            continue
        m = pat_mid.match(k)
        if m:
            out["mid"].setdefault("%s.%d" % (m.group(1), int(m.group(2))), {})[k] = shapes[k]
            continue
        m = pat_up.match(k)
        if m:
            i, kind, j = int(m.group(1)), m.group(2), int(m.group(3))
            out["up"].setdefault("%d.%s.%d" % (i, kind, j), {})[k] = shapes[k]
            continue
        out["top"].setdefault("_other", {})[k] = shapes[k]
    return out


def summarise(path):
    keys, shapes = parse(path)
    n_par = sum(int(__import__("math").prod(shapes[k])) for k in keys)
    g = group(keys, shapes)
    print("  张量 %d · 参数 %.1f M" % (len(keys), n_par / 1e6))
    print("  --- down blocks ---")
    for name in sorted(g["down"], key=lambda s: (int(s.split('.')[0]), s)):
        tens = g["down"][name]
        print("    %-22s %3d 张量" % (name, len(tens)))
    print("  --- mid ---")
    for name in sorted(g["mid"]):
        print("    %-22s %3d 张量" % (name, len(g["mid"][name])))
    print("  --- up blocks ---")
    for name in sorted(g["up"], key=lambda s: (int(s.split('.')[0]), s)):
        print("    %-22s %3d 张量" % (name, len(g["up"][name])))
    print("  --- top ---")
    for name in sorted(g["top"]):
        if name == "_other":
            continue
        print("    %-22s %3d 张量" % (name, len(g["top"][name])))
    if "_other" in g["top"]:
        print("    _other（未归类）      %d 张量：%s"
              % (len(g["top"]["_other"]), list(g["top"]["_other"])[:4]))
    return g


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else \
        r"D:\models\models\bk-sdm-tiny\unet\diffusion_pytorch_model.fp16.safetensors"
    g = summarise(p)
    with open(r"D:\work\bitsandbytes-CPU\gt1030\sd_unet_spec.json", "w", encoding="utf-8") as fh:
        json.dump({k: {kk: list(vv) for kk, vv in v.items()} for k, v in g.items()
                   if isinstance(v, dict)}, fh, ensure_ascii=False, indent=1)
    print("  spec 已写入 gt1030/sd_unet_spec.json")
