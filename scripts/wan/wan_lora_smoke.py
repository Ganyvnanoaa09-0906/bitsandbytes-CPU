# -*- coding: utf-8 -*-
"""Wan2.1-T2V-1.3B LoRA-on-4bit-base CPU smoke.

lean-load fp32 Wan transformer (meta + assign) -> replace 300 linears with
bnb Linear4bit NF4 -> PEFT LoRA r=4 (to_q/to_k/to_v/to_out.0) -> AdamW4bit steps.
It is a gradient-path smoke (random latent target), not real video training.

Usage: py -3.11 scripts/wan/wan_lora_smoke.py   (STEPS env default 3)
"""
import os, sys, time, json, gc
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bitsandbytes"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gt1030"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "lib"))
import torch, torch.nn as nn
import psutil
import bitsandbytes as bnb
from safetensors import safe_open
from peft import LoraConfig, get_peft_model
from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

torch.set_num_threads(6)
print("bnb", bnb.__version__, bnb.__file__, flush=True)
CKPT = os.environ.get("WAN_CKPT", r"D:\work\textmodel\Wan2.1-T2V-1.3B\diffusion_pytorch_model.safetensors")
TEXT = os.environ.get("WAN_TEXT", r"D:\work\textmodel\Wan2.1-T2V-1.3B\prompt_cat_hidden.pt")


def rss():
    return psutil.Process().memory_info().rss / 1e9


def load_lean():
    from wan21_convert import build_model, map_key
    with torch.device("meta"):
        model = build_model()
    f = safe_open(CKPT, framework="pt", device="cpu")
    sd = {}
    for k in f.keys():
        nk = map_key(k)
        if nk is not None:
            sd[nk] = f.get_tensor(k)
    model.load_state_dict(sd, assign=True, strict=True)
    model.rope = WanRotaryPosEmbed(model.config.attention_head_dim,
                                   tuple(model.config.patch_size),
                                   model.config.rope_max_seq_len)
    return model


def quantize_linears(module, prefix=""):
    n = 0
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and "condition_embedder" not in full and "proj_out" not in full:
            q = bnb.nn.Linear4bit(child.in_features, child.out_features,
                                  bias=child.bias is not None,
                                  compute_dtype=torch.float32,
                                  quant_type="nf4", compress_statistics=True)
            with torch.no_grad():
                q.weight = bnb.nn.Params4bit(child.weight.data.clone(), requires_grad=False,
                                             quant_type="nf4", compress_statistics=True)
                q.weight = q.weight.to("cpu")
                if child.bias is not None:
                    q.bias.data.copy_(child.bias.data)
            setattr(module, name, q)
            n += 1
        else:
            n += quantize_linears(child, full)
    return n


def main(steps=3, rank=4):
    t0 = time.perf_counter()
    model = load_lean()
    print("loaded lean %.1fs rss %.2fGB" % (time.perf_counter() - t0, rss()), flush=True)
    model.requires_grad_(False)
    t1 = time.perf_counter()
    n = quantize_linears(model)
    gc.collect()
    print("quantized %d linears %.1fs rss %.2fGB" % (n, time.perf_counter() - t1, rss()), flush=True)

    lcfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                      target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    model = get_peft_model(model, lcfg)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("peft ok trainable %.2fM params, %d tensors, rss %.2fGB" % (
        sum(p.numel() for p in trainable) / 1e6, len(trainable), rss()), flush=True)

    opt = bnb.optim.AdamW4bit(trainable, lr=1e-3)
    text = torch.load(TEXT, map_location="cpu").float()
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 16, 1, 8, 8, generator=gen)
    target = torch.randn(1, 16, 1, 8, 8, generator=gen)

    losses, times = [], []
    for step in range(1, steps + 1):
        t = time.perf_counter()
        ts = torch.tensor([500], dtype=torch.long)
        out = model(hidden_states=x0, timestep=ts, encoder_hidden_states=text, return_dict=False)[0]
        loss = torch.nn.functional.mse_loss(out.float(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = sum(float(p.grad.norm()) for p in trainable if p.grad is not None)
        opt.step()
        dt = time.perf_counter() - t
        losses.append(float(loss.detach())); times.append(dt)
        print("step %d loss %.6f gradnorm %.4f time %.1fs rss %.2fGB" % (
            step, losses[-1], gn, dt, rss()), flush=True)

    res = dict(kind="wan_lora_4bit_smoke", linears_quantized=n,
               trainable_params=sum(p.numel() for p in trainable), steps=steps,
               losses=losses, times=times, rss_gb=rss(), rank=rank,
               out_shape=list(out.shape))
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    steps = int(os.environ.get("STEPS", "3"))
    main(steps=steps)
