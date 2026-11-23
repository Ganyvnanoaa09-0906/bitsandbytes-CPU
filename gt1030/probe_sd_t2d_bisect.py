# -*- coding: utf-8 -*-
"""probe_sd_t2d_bisect.py — Transformer2D 逐级对拍（真实权重，fp32 参考）。"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, r"D:\work\bitsandbytes-CPU")
sys.path.insert(0, r"D:\work\bitsandbytes-CPU\gt1030")
import numpy as np
import torch

import gt1030.igpu_ctx as C
from gt1030.sd_blocks import load_tensors
from gt1030.sd_transformer_t2d import Transformer2D

torch.set_num_threads(4)
CKPT = r"D:\models\models\bk-sdm-tiny\unet"
sd = load_tensors(CKPT + r"\diffusion_pytorch_model.fp16.safetensors")
from diffusers import UNet2DConditionModel
cfg = json.load(open(CKPT + r"\config.json", encoding="utf-8"))
unet = UNet2DConditionModel.from_config(cfg).float()
unet.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in sd.items()})
ref = unet.down_blocks[0].attentions[0].eval()
tb = ref.transformer_blocks[0]

dev = C.DevCtx(arena_mb=2500, name="t2db").activate()
N, H, W, Cc, Tk = 2, 8, 8, 320, 77
blk = Transformer2D(dev, sd, 'down_blocks.0.attentions.0.', N, H, W)
rng = np.random.default_rng(0)
x_np = (rng.standard_normal((N, Cc, H, W)) * 0.5).astype(np.float32)
ctx_np = (rng.standard_normal((N, Tk, blk.ck)) * 0.5).astype(np.float32)
x_dev = dev.up(x_np.astype(np.float16))
ctx_dev = dev.up(np.ascontiguousarray(ctx_np.reshape(N * Tk, blk.ck).astype(np.float16)))
y = blk.forward(x_dev, ctx_dev)
dev.q.finish()
S = blk.saved
T = H * W


def rel_tok(buf, ref_t):
    K = int(ref_t.shape[-1])
    g = dev.down(buf, (N * T, K)).astype(np.float32)
    r = ref_t.detach().numpy().reshape(N * T, K)
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


def rel_img(buf, ref_t):
    g = dev.down(buf, (N, Cc, H, W)).astype(np.float32)
    r = ref_t.detach().numpy()
    return float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-12))


with torch.no_grad():
    xt = torch.from_numpy(x_np)
    ctx = torch.from_numpy(ctx_np)
    g = ref.norm(xt)
    r_gn = rel_img(S['gn_out'], g)
    h = ref.proj_in(g).permute(0, 2, 3, 1).reshape(N, T, Cc)
    r_pin = rel_tok(S['h0'], h)
    # 逐级
    hh = h.clone()
    n1 = tb.norm1(hh)
    r_ln1 = rel_tok(S['a1'], n1)
    q = tb.attn1.to_q(n1)
    r_q = rel_tok(dev.down(blk.saved.get('q1'), (N * T, Cc)) if blk.saved.get('q1') is not None else S['a1'], q)
    attn_out = tb.attn1(n1, encoder_hidden_states=None)
    r_attn = rel_tok(S['p1'], attn_out)   # p1 是 to_out 之后
    hh = hh + attn_out
    r_h1 = rel_tok(S['h1'], hh)
    n2 = tb.norm2(hh)
    r_ln2 = rel_tok(S['a2'], n2)
    ca = tb.attn2(n2, encoder_hidden_states=ctx)
    # 交叉注意力的三段拆解：q/k/v 是否对，再看向量本身
    _q = tb.attn2.to_q(n2)
    _k = tb.attn2.to_k(ctx)
    _v = tb.attn2.to_v(ctx)
    r_q2 = rel_tok(S.get('q2'), _q)
    r_k2 = float(np.linalg.norm(
        dev.down(S.get('kr'), (N * Tk, Cc)).astype(np.float32)
        - _k.detach().numpy().reshape(N * Tk, Cc)) / np.linalg.norm(_k.detach().numpy()))
    r_v2 = float(np.linalg.norm(
        dev.down(S.get('vr'), (N * Tk, Cc)).astype(np.float32)
        - _v.detach().numpy().reshape(N * Tk, Cc)) / np.linalg.norm(_v.detach().numpy()))
    # 手工算一遍多头注意力（fp32），与我们 device 上的 o2 比
    hh_ = blk.heads
    dh_ = blk.dh
    qq = _q.reshape(N, T, hh_, dh_).permute(0, 2, 1, 3)
    kk = _k.reshape(N, Tk, hh_, dh_).permute(0, 2, 1, 3)
    vv = _v.reshape(N, Tk, hh_, dh_).permute(0, 2, 1, 3)
    sc = torch.einsum('nhqd,nhkd->nhqk', qq, kk) * (dh_ ** -0.5)
    pp = torch.softmax(sc, dim=-1)
    oo = torch.einsum('nhqk,nhkd->nhqd', pp, vv).permute(0, 2, 1, 3).reshape(N, T, Cc)
    r_o2 = rel_tok(S.get('o2'), oo)
    print("  [xattn] q %.2e · k %.2e · v %.2e · o2 %.2e" % (r_q2, r_k2, r_v2, r_o2))
    r_ca = rel_tok(S['p2'], ca)
    hh = hh + ca
    n3 = tb.norm3(hh)
    r_ln3 = rel_tok(S['a3'], n3)
    # GEGLU 的中间结果：proj 之后取两半相乘（与 net.2 之前一致）
    _p = tb.ff.net[0].proj(n3)
    _x1, _gate = _p.chunk(2, dim=-1)
    _geglu = _x1 * torch.nn.functional.gelu(_gate)
    r_ff = rel_tok(S['g2'], _geglu)
    ff = tb.ff(n3)
    hh = hh + ff
    out_img = hh.transpose(1, 2).reshape(N, Cc, H, W)
    out_img = ref.proj_out(out_img)
    r_out = rel_img(y, xt + out_img)

print("  GroupNorm      %.2e" % r_gn)
print("  proj_in        %.2e" % r_pin)
print("  LN1            %.2e" % r_ln1)
print("  after attn1    %.2e" % r_h1)
print("  attn1(+to_out) %.2e" % r_attn)
print("  LN2            %.2e" % r_ln2)
print("  cross-attn     %.2e" % r_ca)
print("  LN3            %.2e" % r_ln3)
print("  FFN(GEGLU)     %.2e" % r_ff)
print("  out            %.2e" % r_out)
