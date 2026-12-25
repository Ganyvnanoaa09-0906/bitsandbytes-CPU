# -*- coding: utf-8 -*-
"""Decode a saved Wan latent (e.g. TurboWan 480p x 81f) in a fresh process (VAE only, no transformer)."""
import os, sys, time
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "wan"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "lib"))
import wan_vae_profile as VP

torch.set_num_threads(6)
LATENT = os.environ.get("WAN_LATENT", r"D:\work\_turbowan_out\480p_81f_latent_pre_decode.npy")
OUT = os.environ.get("WAN_DECODE_OUT", os.path.dirname(LATENT))
TAG = os.environ.get("WAN_DECODE_TAG", os.path.basename(LATENT).replace("_latent_pre_decode.npy", ""))

t0 = time.time()
x = torch.from_numpy(np.load(LATENT)).float()
vae = VP.load_decoder()
std = torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1)
mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1)
with torch.no_grad():
    vid = vae.decode(x * std + mean, return_dict=False)[0]
print("decoded", tuple(vid.shape), "%.1fs" % (time.time() - t0), flush=True)
v = ((vid.clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 3, 0).cpu().numpy()
np.save(os.path.join(OUT, TAG + "_frames.npy"), v)
for i in (0, len(v) // 2, len(v) - 1):
    Image.fromarray(v[i]).save(os.path.join(OUT, TAG + "_f%03d.png" % i))
imgs = [Image.fromarray(v[i]) for i in range(len(v))]
imgs[0].save(os.path.join(OUT, TAG + "_anim.gif"), save_all=True, append_images=imgs[1:], duration=62, loop=0)
print("saved", tuple(v.shape), "%.1fs total" % (time.time() - t0), flush=True)
