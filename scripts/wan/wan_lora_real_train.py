# -*- coding: utf-8 -*-
"""Wan2.1 LoRA-on-NF4-base: real dataset latents + real T5 caption embeddings, flow-matching steps.

Inputs (see bench_results/wan_lora_4bit_real.md):
  LAT (WAN_LAT): (16,16,3,16,16) official Wan VAE-encoded latents (first 9 frames of
                 `D:\\work\\video_mvp\\data\\data_S128_T16_caps.pt`)
  TXT (WAN_TXT): (16,512,4096) T5 hidden states of the 16 captions (official ref_wan t5.py,
                 block-streamed with mmap weights)
Flow matching: sigma ~ U(0,1); xt=(1-s)x0+s*eps; target=eps-x0; timestep=round(s*1000).
"""
import os, sys, time, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bitsandbytes"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "wan"))
import torch
import torch.nn.functional as F
import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model
from wan_lora_smoke import load_lean, quantize_linears, rss

torch.set_num_threads(6)
SEED = int(os.environ.get("SEED", "1234"))
torch.manual_seed(SEED)
LAT = os.environ.get("WAN_LAT", r"D:\work\_wan_real_latents.pt")
TXT = os.environ.get("WAN_TXT", r"D:\work\_wan_caption_hidden.pt")
STEPS = int(os.environ.get("STEPS", "30"))
RANK = int(os.environ.get("RANK", "4"))
LR = float(os.environ.get("LR", "1e-4"))
SAVE = os.environ.get("WAN_ADAPTER_OUT", r"D:\work\_wan_lora_adapter")

t0 = time.time()
latents = torch.load(LAT, map_location="cpu").float()
texts = torch.load(TXT, map_location="cpu").float()
print("latents", tuple(latents.shape), "texts", tuple(texts.shape), flush=True)

model = load_lean()
print("loaded %.1fs rss %.2fGB" % (time.time() - t0, rss()), flush=True)
model.requires_grad_(False)
t1 = time.time()
n = quantize_linears(model)
print("quantized %d %.1fs rss %.2fGB" % (n, time.time() - t1, rss()), flush=True)

model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0,
                                         bias="none",
                                         target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
model.train()
trainable = [p for p in model.parameters() if p.requires_grad]
print("trainable %.2fM" % (sum(p.numel() for p in trainable) / 1e6), flush=True)
opt = bnb.optim.AdamW4bit(trainable, lr=LR)

gen = torch.Generator().manual_seed(1234)
losses, times = [], []
for step in range(1, STEPS + 1):
    i = (step - 1) % latents.shape[0]
    x0 = latents[i:i + 1]
    te = texts[i:i + 1]
    sigma = torch.rand(1, generator=gen)
    noise = torch.randn(x0.shape, generator=gen)
    xt = (1 - sigma) * x0 + sigma * noise
    target = noise - x0
    ts = (sigma * 1000).round().long()
    t = time.perf_counter()
    out = model(hidden_states=xt, timestep=ts, encoder_hidden_states=te, return_dict=False)[0]
    loss = F.mse_loss(out.float(), target)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = sum(float(p.grad.norm()) for p in trainable if p.grad is not None)
    opt.step()
    dt = time.perf_counter() - t
    losses.append(float(loss.detach())); times.append(dt)
    if step <= 3 or step % 5 == 0 or step == STEPS:
        print("step %d clip %d sigma %.3f loss %.5f gradnorm %.3f time %.1fs rss %.2fGB" % (
            step, i, float(sigma), losses[-1], gn, dt, rss()), flush=True)

os.makedirs(SAVE, exist_ok=True)
model.save_pretrained(SAVE)
print("saved adapter -> %s" % SAVE, flush=True)

print("RESULT " + json.dumps(dict(kind="wan_lora_4bit_real_smoke", steps=STEPS, rank=RANK,
                                  lr=LR, linears=n, trainable=sum(p.numel() for p in trainable),
                                  losses=losses, times=times, final_rss_gb=rss())), flush=True)
