# -*- coding: utf-8 -*-
"""TurboWan2.1-T2V-1.3B-480P (TurboDiffusion rCM distill) on CPU.

Loads the Turbo .pth (bf16, original Wan keys + SLA proj_l extras dropped) into the
diffusers WanTransformer3DModel used elsewhere in this repo, NF4-quantizes the 300
linears, then runs the official TurboDiffusion rCM sampler:
  t_steps = atan(sigma_max), mid_t=[1.5,1.4,1.0][:steps-1], 0 -> trig -> rectified
  x = (1-t_next)*(x - t_cur*v) + t_next*noise
"""
import os, sys, time, math, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bitsandbytes"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gt1030"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "wan"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "lib"))

from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
import wan_vae_profile as VP

torch.set_num_threads(6)
TURBO = r"D:\work\textmodel\turbowan-1.3b-480p\TurboWan2.1-T2V-1.3B-480P.pth"
TXT = r"D:\work\_wan_caption_hidden.pt"
OUT = r"D:\work\_turbowan_out"

STEPS = int(os.environ.get("STEPS", "4"))
H = int(os.environ.get("H", "256"))
W = int(os.environ.get("W", "256"))
FRAMES = int(os.environ.get("FRAMES", "9"))
SIGMA_MAX = float(os.environ.get("SIGMA_MAX", "80"))
SEED = int(os.environ.get("SEED", "1234"))
PROMPT_IDX = int(os.environ.get("PROMPT_IDX", "0"))
TAG = os.environ.get("TAG", "%dx%d_%df_%dst" % (W, H, FRAMES, STEPS))


def load_turbo():
    from wan21_convert import build_model, map_key
    with torch.device("meta"):
        model = build_model()
    msd = model.state_dict()
    sd0 = torch.load(TURBO, map_location="cpu", mmap=True, weights_only=False)
    sd, skipped = {}, 0
    for k, v in sd0.items():
        nk = map_key(k)
        if nk is None or nk not in msd:
            skipped += 1
            continue
        t = v.float()
        if tuple(t.shape) != tuple(msd[nk].shape):
            if nk == "patch_embedding.weight":
                t = t.reshape(msd[nk].shape)
            else:
                raise RuntimeError("shape mismatch %s %s %s" % (k, t.shape, msd[nk].shape))
        sd[nk] = t
    del sd0
    model.load_state_dict(sd, assign=True, strict=True)
    model.rope = WanRotaryPosEmbed(model.config.attention_head_dim,
                                   tuple(model.config.patch_size),
                                   model.config.rope_max_seq_len)
    print("loaded turbo: %d mapped, %d skipped (SLA proj_l)" % (len(sd), skipped), flush=True)
    return model


def main():
    torch.manual_seed(SEED)
    model = load_turbo()
    model.requires_grad_(False)
    from wan_lora_smoke import quantize_linears
    n = quantize_linears(model)
    model.eval()
    print("quantized %d linears" % n, flush=True)

    texts = torch.load(TXT, map_location="cpu").float()
    text = texts[PROMPT_IDX:PROMPT_IDX + 1]
    vae = VP.load_decoder()

    Tlat = (FRAMES - 1) // 4 + 1
    Hlat, Wlat = H // 8, W // 8   # VAE 8x spatial latent (patched 2x2 inside the transformer)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    mid_t = [1.5, 1.4, 1.0][:STEPS - 1]
    t_steps = torch.tensor([math.atan(SIGMA_MAX), *mid_t, 0], dtype=torch.float64)
    t_steps = torch.sin(t_steps) / (torch.cos(t_steps) + torch.sin(t_steps))
    if STEPS == 1:
        t_steps = torch.tensor([math.atan(SIGMA_MAX), 0], dtype=torch.float64)
        t_steps = torch.sin(t_steps) / (torch.cos(t_steps) + torch.sin(t_steps))
    print("t_steps", [round(float(v), 4) for v in t_steps], "latent", (1, 16, Tlat, Hlat, Wlat), flush=True)

    x = torch.randn(1, 16, Tlat, Hlat, Wlat, generator=gen).float() * float(t_steps[0])
    os.makedirs(OUT, exist_ok=True)
    torch.save({"text_hidden_shape": list(text.shape), "prompt_idx": PROMPT_IDX}, os.path.join(OUT, TAG + "_cfg.json"))
    t0 = time.time()
    with torch.no_grad():
        for i, (tc, tn) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            ts = torch.tensor([float(tc * 1000)], dtype=torch.float32)
            t1 = time.time()
            v = model(hidden_states=x, timestep=ts, encoder_hidden_states=text, return_dict=False)[0].float()
            x = (1 - tn) * (x - tc * v) + tn * torch.randn(x.shape, generator=gen)
            print("step %d/%d t=%.4f->%.4f %.1fs total %.0fs"
                  % (i + 1, STEPS, float(tc), float(tn), time.time() - t1, time.time() - t0), flush=True)

    print("sampling done %.1fs; decoding..." % (time.time() - t0), flush=True)
    np.save(os.path.join(OUT, TAG + "_latent_pre_decode.npy"), x.float().numpy())
    if os.environ.get("SKIP_DECODE", "0") == "1":
        print("SKIP_DECODE=1 -> latent saved, exiting before VAE decode", flush=True)
        return
    t1 = time.time()
    mean = vae.config.latents_mean if hasattr(vae.config, "latents_mean") else None
    lat = x * torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1) + torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1)
    with torch.no_grad():
        vid = vae.decode(lat, return_dict=False)[0]
    print("decoded %s in %.1fs" % (tuple(vid.shape), time.time() - t1), flush=True)
    v = ((vid.clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 3, 0).cpu().numpy()
    np.save(os.path.join(OUT, TAG + "_frames.npy"), v)
    from PIL import Image
    for i in (0, len(v) // 2, len(v) - 1):
        Image.fromarray(v[i]).save(os.path.join(OUT, TAG + "_f%03d.png" % i))
    np.save(os.path.join(OUT, TAG + "_latent.npy"), x.float().numpy())
    print("RESULT " + json.dumps(dict(tag=TAG, frames=list(v.shape), steps=STEPS, sec=time.time() - t0, out=OUT)), flush=True)


if __name__ == "__main__":
    main()
