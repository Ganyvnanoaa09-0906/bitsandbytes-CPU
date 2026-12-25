# -*- coding: utf-8 -*-
"""Sample Wan2.1 NF4 with the freshly trained LoRA adapter vs adapter-disabled baseline (same seed)."""
import os, sys, time, json
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bitsandbytes"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gt1030"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "wan"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "lib"))

from wan_lora_smoke import load_lean, quantize_linears
from peft import PeftModel
from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline
import wan_vae_profile as VP

torch.set_num_threads(6)
ADAPTER = os.environ.get("WAN_ADAPTER", r"D:\work\_wan_lora_adapter")
PROMPT_IDX = int(os.environ.get("WAN_PROMPT_IDX", "0"))
STEPS = int(os.environ.get("STEPS", "8"))
OUT = os.environ.get("WAN_EVAL_OUT", r"D:\work\_wan_lora_eval")

text_all = torch.load(r"D:\work\_wan_caption_hidden.pt", map_location="cpu").float()
text = text_all[PROMPT_IDX:PROMPT_IDX + 1]
neg = torch.load(r"D:\work\textmodel\Wan2.1-T2V-1.3B\prompt_empty_hidden.pt", map_location="cpu").float()

model = load_lean()
model.requires_grad_(False)
n = quantize_linears(model)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
print("peft loaded; quantized", n, "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)

vae = VP.load_decoder()
sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
pipe = WanPipeline(vae=vae, text_encoder=None, tokenizer=None, transformer=model, scheduler=sched)


def run(tag, use_lora):
    os.makedirs(OUT, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(1234)
    t0 = time.perf_counter()
    if use_lora:
        out = pipe(prompt_embeds=text, negative_prompt_embeds=neg, num_inference_steps=STEPS,
                   height=256, width=256, num_frames=9, guidance_scale=5.0,
                   generator=g, output_type="np")
    else:
        with model.disable_adapter():
            out = pipe(prompt_embeds=text, negative_prompt_embeds=neg, num_inference_steps=STEPS,
                       height=256, width=256, num_frames=9, guidance_scale=5.0,
                       generator=g, output_type="np")
    dt = time.perf_counter() - t0
    frames = out.frames[0] if hasattr(out, "frames") else out[0]
    vid = np.asarray(frames)
    if vid.ndim == 4 and vid.shape[-1] == 3:
        if np.issubdtype(vid.dtype, np.floating) and float(np.nanmax(vid)) <= 1.5:
            vids = (vid * 255.0).clip(0, 255).round().astype(np.uint8)
        else:
            vids = vid.astype(np.uint8)
    else:
        vids = (vid * 255).clip(0, 255).astype(np.uint8)
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    imgs = [Image.fromarray(vids[i]) for i in range(vids.shape[0])]
    for i in range(3):
        imgs[i].save(os.path.join(d, "frame_%03d.png" % i))
    imgs[0].save(os.path.join(d, "anim.gif"), save_all=True, append_images=imgs[1:], duration=125, loop=0)
    print("RESULT " + json.dumps(dict(tag=tag, lora=use_lora, steps=STEPS, sec=dt,
                                      frames=list(vids.shape), outdir=d)), flush=True)
    np.save(os.path.join(d, "frames.npy"), vids)
    return vids


base = run("base", False)
lora = run("lora", True)
print("MAE base-vs-lora %.2f /255" % float(np.abs(base.astype(np.float32) - lora.astype(np.float32)).mean()), flush=True)
