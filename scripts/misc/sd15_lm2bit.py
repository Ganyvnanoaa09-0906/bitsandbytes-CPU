"""sd15_lm2bit.py -- SD1.5 mixed-precision 2-bit weight study (sigma-Lloyd-Max).

Two subcommands:

  gen    generate an image with a chosen mixed-precision weight assignment
  proxy  one UNet forward (eps prediction) per config, relative error vs fp32

Measured (512x512, 20 steps, guidance 7.5, seed 1234, prompt apple; MAE vs fp32):

  config                          quantised          result    pixel MAE
  ------------------------------------------------------------------------
  fp32                            --                 apple      --
  ff2                             FFN 148.7M         2-bit     14.48   OK
  attn4_ff2                       attn 93.5M + FFN  4+2-bit    27.55   OK
  attn2                           attn 93.5M         2-bit     52.70   stripes
  all2                            UNet+TE 357.1M     2-bit     78.74   noise
  attn4_ff2_other4                +other 27.9M       4-bit     84.21   noise

So: FFN tolerates 2 bits, attention tolerates 4 bits but not 2, and the "other"
Linear group (time_emb_proj / time_embedding, 27.9M) must stay fp32.

The sigma-Lloyd-Max quantiser lives in scripts/lib/quant_lm.py.
Script-level research: no packed format / C kernel yet.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
_root = _here
while _root and not os.path.isdir(os.path.join(_root, "bitsandbytes")):
    _parent = os.path.dirname(_root)
    if _parent == _root:
        break
    _root = _parent
for _p in (_root, _here):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from scripts.lib.quant_lm import quantize as quantize_lm

MODEL = r"D:\work\textmodel\_sd15_combined"
OUT = r"D:\work\_sd15_lm2bit_out"
PROMPT = "a photograph of a red apple on a wooden table, detailed, 4k"
SEED = 1234

# spec: which UNet Linear group gets which bit width; te = text encoder bit width
MODES = {
    "ff2": {"unet": {"ff": 2}},
    "attn2": {"unet": {"attn": 2}},
    "attn4_ff2": {"unet": {"attn": 4, "ff": 2}},
    "attn4_ff2_other4": {"unet": {"attn": 4, "ff": 2, "other": 4}},
    "all2": {"unet": {"attn": 2, "ff": 2, "other": 2}, "te": 2},
}

PROXY_CONFIGS = [
    ("unet_all_2", {"unet": {"attn": 2, "ff": 2, "other": 2}}),
    ("all_2 (unet+te)", {"unet": {"attn": 2, "ff": 2, "other": 2}, "te": 2}),
    ("te_only_2", {"te": 2}),
    ("unet_attn_2", {"unet": {"attn": 2}}),
    ("unet_ff_2", {"unet": {"ff": 2}}),
    ("ff2_attn4", {"unet": {"attn": 4, "ff": 2, "other": 4}}),
    ("attn2_ff4", {"unet": {"attn": 2, "ff": 4, "other": 4}}),
    ("unet_all_3", {"unet": {"attn": 3, "ff": 3, "other": 3}}),
    ("unet_all_4", {"unet": {"attn": 4, "ff": 4, "other": 4}}),
]


def unet_kind(name):
    if ("attn" in name or "to_q" in name or "to_k" in name or "to_v" in name or "to_out" in name):
        return "attn"
    if "ff" in name:
        return "ff"
    return "other"


def apply_spec(pipe, spec):
    with torch.no_grad():
        for name, mod in pipe.unet.named_modules():
            if isinstance(mod, torch.nn.Linear):
                b = spec.get("unet", {}).get(unet_kind(name))
                if b:
                    mod.weight.data.copy_(quantize_lm(mod.weight.data, b))
        teb = spec.get("te")
        if teb:
            for mod in pipe.text_encoder.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.data.copy_(quantize_lm(mod.weight.data, teb))


def load():
    from diffusers import StableDiffusionPipeline
    p = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float32,
                                                safety_checker=None)
    p.set_progress_bar_config(disable=True)
    return p


def gen(args):
    os.makedirs(args.out, exist_ok=True)
    pipe = load()
    apply_spec(pipe, MODES[args.mode])
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    t = time.time()
    img = pipe(PROMPT, num_inference_steps=args.steps, guidance_scale=7.5,
               generator=g).images[0]
    path = os.path.join(args.out, args.name or ("sd15_" + args.mode) + ".png")
    img.save(path)
    print(f"{args.mode} -> {path} ({time.time() - t:.0f}s)", flush=True)


def proxy(args):
    pipe = load()
    with torch.no_grad():
        pe, ne = pipe.encode_prompt(PROMPT, "cpu", 1, True, negative_prompt="")
    emb = torch.cat([ne, pe])
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    lat = torch.randn((1, 4, 64, 64), generator=g)
    lat = torch.cat([lat, lat])      # CFG batch: [uncond, cond]
    t = 500
    with torch.no_grad():
        base = pipe.unet(lat, t, encoder_hidden_states=emb).sample
    del pipe
    for name, spec in PROXY_CONFIGS:
        p = load()
        apply_spec(p, spec)
        with torch.no_grad():
            if spec.get("te"):
                pe, ne = p.encode_prompt(PROMPT, "cpu", 1, True, negative_prompt="")
                em = torch.cat([ne, pe])
            else:
                em = emb
            e = p.unet(lat, t, encoder_hidden_states=em).sample
        rel = ((e - base).norm() / base.norm()).item()
        cos = (e.flatten() @ base.flatten() / (e.norm() * base.norm())).item()
        print(f"{name:<18} rel {rel:.3f}  cos {cos:.4f}", flush=True)
        del p, e


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--mode", choices=sorted(MODES), default="ff2")
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--steps", type=int, default=20)
    g.add_argument("--out", default=OUT)
    g.add_argument("--name", default=None)
    p = sub.add_parser("proxy")
    p.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    torch.set_num_threads(6)
    (gen if a.cmd == "gen" else proxy)(a)


if __name__ == "__main__":
    main()
