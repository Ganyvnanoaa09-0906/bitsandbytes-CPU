# bitsandbytes CPU fork — English summary

This is the CPU fork of bitsandbytes, published on PyPI as **`bitsandbytes-cpu-fork`**
(import name unchanged: `import bitsandbytes as bnb`). Current release: **`0.50.2.dev17`** (2027-01-01).
The full README is [`README.md`](README.md); this file is a short English mirror.

PyPI: https://pypi.org/project/bitsandbytes-cpu-fork/

## What it is

A pure-CPU training backend for laptops/Mini-PCs with no NVIDIA GPU — x86-64 AVX2 or ARM64 NEON,
with the CPU build of PyTorch and 12–16 GB RAM. The CUDA kernels are removed and replaced by
AVX2/NEON C kernels: 8-bit blockwise optimizers (≈2.3 B state/param; 4-bit optimizer ≈1.03 B),
4/8-bit layers that run on CPU tensors, fused Gated DeltaNet fwd/bwd for Qwen3-Next/3.5 linear
attention, fused `gemm_8bit`, fused RMSNorm/SwiGLU, fused 4-bit GEMV, plus the `torch_cpu_kit`,
`disk_balancer` and `efst` tooling.

## What's new in 0.50.2.dev17

- **q3 training fits 15 GB and is ~1.5× faster**: memory-lean autograd (save only x/wq/scale,
  recompute dequant in backward), native `dequantize_3bit` backward + fused `gemm_3bit` forward,
  and the signed scale-gradient fix (`dw/dam = w/am` for any sign; no NaN at negative scales).
- **4-bit optimizers**: `optim_bits=4` on all unified `bnb.optim` families, blocksize 64–1024,
  bf16/fp16 params, foreach multi-tensor path, unsigned 16-level second-moment map (old 4-bit
  state dicts are incompatible); **fix** for the 4-bit AdEMAMix AVX2 path ignoring alpha/slow EMA.
- **2-bit weights**: σ-Lloyd–Max block quantiser and SD1.5 mixed precision (FFN 2-bit works;
  attention 4-bit + FFN 2-bit works); script level.
- **CPU 4-bit M=1 GEMV**: opt-in v4/v5 kernels via `BNB_NF4_M1_V4=1` / `BNB_NF4_M1_V5=1`;
  default remains v3 (end-to-end A/B within noise).
- **Wan2.1 / TurboWan on CPU (experimental)**: NF4 4-bit base LoRA, TurboWan-1.3B-480P 4-step rCM
  (480p 5 s / 81 frames ≈ 1h44m incl. fresh-process VAE decode), VAE `post_quant_conv` fix.
- **dev16 recap**: iGPU resident-step re-measure (2.47× single layer), q3/q2 trainable LSQ path,
  4-bit optimizer families + Muon4bit, OOBE, DirectML removal.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install bitsandbytes-cpu-fork            # Windows wheel on PyPI
```

`torch` is not a dependency on purpose (the PyPI `torch` name would pull the CUDA build).

**Linux prebuilt archive** (`bitsandbytes-cpu-linux_0.50.2.dev17.tar.gz` on the GitHub Release):
extract it and run with its directory on `PYTHONPATH`:

```bash
tar xzf bitsandbytes-cpu-linux_0.50.2.dev17.tar.gz
PYTHONPATH=$PWD/bitsandbytes-cpu-linux_0.50.2.dev17 python -c 'import bitsandbytes; print(bitsandbytes.__version__)'
```

Build from source on Linux with `bash build_linux.sh` (AVX2 x86-64 / ARM64 NEON; see `docs_cpu/`).
The Windows wheel/zip carries a vendor-neutral MSVC-AVX2 `libbitsandbytes_cpu.dll` + bundled
`vcomp140.dll` (only `VCOMP140.DLL` + `KERNEL32.dll` imports).

## Try it

```python
import torch, bitsandbytes as bnb
p = torch.nn.Parameter(torch.randn(1024, 1024))
opt = bnb.optim.AdamW8bit([p], lr=1e-4)
p.grad = torch.randn_like(p)
opt.step()

from bitsandbytes.gdn_cpu import patch_transformers   # fused GDN for hybrid attention models
patch_transformers()

from bitsandbytes import torch_cpu_kit as tck          # concurrency planner / thread calibration
plan = tck.plan_concurrency_for_training(800_000_000, mode="lora",
                                         trainable_fraction=0.005, activation_gb=0.5)
```

CLI: `bitsandbytes-cpu detect | doctor | selftest | help`.

## Tests

```bash
bash build_linux.sh --selftest        # C kernels: 9 checks (incl. 2/3-bit dequant + fused GEMM)
bash arm64_selftest.sh                # aarch64 static selftest under qemu-aarch64
python scripts/test/test_efst_regressions.py
python scripts/test/test_q3bit_kernels.py
python scripts/test/test_quant_base.py
python scripts/test/test_optimizer_4bit_optim_bits.py
python scripts/test/test_concurrency_plan.py
python scripts/test/test_disk_balancer_safety.py
```

## Notes / limitations

- CPU only; no CUDA/ROCm/XPU kernels. The iGPU/OpenCL path is experimental for narrow workloads.
- 3-bit quantisation (`bitsandbytes.q3bit`, `quant_base` q3 LSQ) is stable since dev14 with a
  Python API; 2-bit remains experimental (no long-run quality study).
- 4-bit blockwise quantization is lossy; q3 (3-bit, 8 levels per block) is much coarser — expect
  real quality loss on generative models unless trained/calibrated appropriately.
- Documentation (Chinese + English) is in [`docs_cpu/`](docs_cpu/).

## Changelog

dev1 CPU-fork release · dev2 AdamW4bit · dev3 docs for the 4-bit optimizer · dev4 Linux wheels +
AVX-512 BF16 loader safety · dev5 disk balancer + concurrency planner · dev6 OpenMP manylinux_2_17
wheel + csrc 2/3-bit kernels · dev7 docs rewrite · dev8 `AdamW4bit` + `q3bit` API · dev9 MSVC DLL
exports + Qwen3-1.7B q3bit validation · dev10 NTFS toolkit + video E2E + AVX2 GEMV fixes · dev11
NT-store fast paths + reproducible sdist + docs gate · dev12 description sync + CPU audit fixes ·
dev13 optimizer symbol gate + iGPU envelopes · dev14 q3bit stable · dev15 Termux/Android ARM64 ·
dev16 iGPU re-measure + q3/q2 LSQ + 4-bit optimizer families + OOBE + DML removal · dev17 q3
memory-lean/native kernels + 4-bit optimizer expansion + AdEMAMix AVX2 fix + GEMV v4/v5 +
Wan/TurboWan CPU video.

MIT, same as upstream bitsandbytes (based on upstream 0.50.2). See `NOTICE.md`.
