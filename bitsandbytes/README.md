# bitsandbytes CPU fork — `bitsandbytes-cpu-fork`

> **Not upstream `bitsandbytes`.** This is the CPU fork: the CUDA kernels are replaced by a
> pure-CPU backend, so it runs on ordinary laptops and Mini-PCs with **no NVIDIA GPU, no CUDA
> toolkit and no driver** — just an AVX2 x86-64 CPU (or ARM64 NEON), the CPU build of PyTorch,
> and 12–16 GB of RAM.

**Version: `0.50.2.dev17`** · import name is unchanged (`import bitsandbytes as bnb`) · MIT.

What the CPU backend provides: 8-bit blockwise optimizers (≈2.3 bytes of state per parameter
instead of 8; the 4-bit optimizer ≈1.03), 4/8-bit layers that run on CPU tensors, the fused
Gated DeltaNet kernel for Qwen3-Next / Qwen3.5 linear attention, fused `gemm_8bit`, fused
RMSNorm/SwiGLU (with NT-store fast paths for large outputs), an SSD cold-memory balancer, and a CPU training/concurrency toolbox.

## What's new in `0.50.2.dev17`

**q3 training fits 15 GB and is ~1.5× faster; 4-bit optimizer expansion; CPU video on Wan/TurboWan.**

- **q3 training, memory-lean autograd**: `_Q3BaseLinearFn` (q3bit LoRA) and `_Q3TrainLinearFn`
  (quant_base LSQ) save only x/wq/scale and recompute the dequant in backward. Qwen3-8B q3bit LoRA:
  peak 9.2 GB, 41 s/step; q3 full-param fits 15 GB. Backward uses native `q3bit.dequantize_3bit` with
  analytic scale gradient `dw/dam = w/am` (now correct for negative scales too); forward uses fused
  native `gemm_3bit` for in<=4096 (step 657 → 375 s, then 54 → 46 s).
- **4-bit optimizers**: `optim_bits=4` on all unified `bnb.optim` families, blocksize 64–1024,
  bf16/fp16 parameters, foreach multi-tensor path, unsigned 16-level second-moment map (~12% better
  relL2; **old 4-bit optimizer state dicts are incompatible**). Fix: the 4-bit AdEMAMix AVX2 vector
  path now honours `alpha` and the slow EMA (previously it applied the plain Adam update).
- **2-bit weights**: σ-Lloyd–Max block quantiser (RMS σ scale + Gaussian Lloyd–Max levels) and SD1.5
  mixed precision — FFN 2-bit works; attention 4-bit + FFN 2-bit works (attention-only 2-bit and
  all-linear 2-bit break). Script level; see the changelog and `bench_results/2bit_lm.md`.
- **CPU 4-bit M=1 GEMV**: opt-in v4 (7-bit per-64 activation × byte-LUT integer dot) and v5
  (Q12 weight LUT × Q15 activation, vpmaddwd) kernels via `BNB_NF4_M1_V4=1` / `BNB_NF4_M1_V5=1`;
  default remains v3 (A/B differences were within noise end-to-end).
- **Video on CPU (experimental)**: Wan2.1-1.3B NF4 base with real-data flow-matching LoRA (120 steps
  loss 0.550 → 0.320), TurboWan2.1-1.3B-480P 4-step rCM on CPU (480p 5 s / 81 frames: sampling
  ~4700–4850 s + fresh-process VAE decode ~1355 s ≈ 1h44m, coherent video), Wan VAE
  `post_quant_conv` fix. See `VIDEO_GUIDE.md`.
- **dev16 recap**: iGPU resident-step re-measure (2.47× single layer), q3/q2 trainable LSQ path,
  4-bit optimizer families (Lion/SGD/RMSprop/Adagrad/AdEMAMix/Muon4bit), OOBE, DirectML removal.

## What's new in `0.50.2.dev15`

**Termux / Android ARM64 is now a verified target — including the new 3-bit kernels.**

`build_termux.sh` was built **on a phone** (Huawei nova 5i Pro, Kirin 810, 8 cores, Android 10,
Termux, clang 21.1.8) and the torch-free C self-test passes 9/9 there:

| check | result on device |
|---|---|
| NEON path selection | `-mcpu=native` probe passes |
| OpenMP | `libomp` available, parallel enabled |
| `libbitsandbytes_cpu.so` | 1.2 MB, 24 CPU symbols, 5/5 required exports present |
| 8-bit quantize / `gemm_8bit` / `gemv_4bit` / `AdamW8bit` | PASS |
| vector-vs-scalar bit parity (bs 64 vs 32) | PASS |
| 3-bit + 2-bit dequant, **fused 3-bit GEMM**, **transposed fused 3-bit GEMM** | PASS |

The self-test list grew from 5 to 9 checks on this pass, so the Termux build is now held to the
same kernel coverage as the Linux build — nothing is stubbed out on Android.

**Two constraints the script now spells out** (they cost real debugging time):

- Termux has **no official aarch64 PyTorch wheel**; the community port (2.11.0, ~35 MB download /
  ~266 MB installed) works.
- `build_termux.sh` links **libomp statically**, PyTorch ships its own OpenMP, and loading both in
  one process aborts with OpenMP `Error #15` → run the `.so` check and the `import torch` check in
  **separate processes**. (`KMP_DUPLICATE_LIB_OK=TRUE` silences the abort but OpenMP explicitly
  allows silently wrong results under it, so it must never be used for correctness tests.)

**Not in this release:** CPU-side cross-machine **Rivet** link (pipeline stage transport; previously "CPU NVLink") is still under
test on the two-machine bench and is deliberately held back; nothing here depends on it.

## What's new in `0.50.2.dev14`

`bitsandbytes.q3bit` (3-bit frozen base + LoRA) is **stable**: frozen public API, formal
regression suite, 10.94% of fp32 storage, native-vs-torch parity ≤ 4e-7, bit-identical LoRA
gradients, 30-step convergence test, real-weight reconstruction 0.218–0.272 relative L2.
2-bit stays experimental. (Full detail in `CHANGELOG.md`.)

## What's new in `0.50.2.dev13`

**The 4-bit optimizer symbol is back, and the build now refuses to ship without it.**
`0.50.2.dev12` on PyPI shipped a `libbitsandbytes_cpu.dll` that did **not** export
`coptimizer_update_4bit_blockwise_cpu`, so `AdamW4bit` silently fell back to the pure-torch path
(≈4 GB/s vs ≈10.9 GB/s for the AVX2 8-bit kernel — 1.6–2.4× slower, ≈6× at 256M parameters).
Two changes:

- `build_wheel.ps1` runs `dumpbin /exports` and **fails the build** when either optimizer symbol is
  missing, so this class of regression cannot reach PyPI again;
- `AdamW4bit` raises a `RuntimeWarning` instead of falling back silently.

Verify on your machine:

```bash
bitsandbytes-cpu doctor    # should list coptimizer_update_4bit_blockwise_cpu
```

**iGPU (OpenCL) work, all measured on AMD Vega 6 / Radeon with CLBlast:**

- the arena chunk is now clamped to 0.9× `CL_DEVICE_MAX_MEM_ALLOC_SIZE`, so devices that cap a single
  allocation below 3.9 GB (e.g. Intel UHD 730 at 3.47 GB) no longer fail on the first allocation;
- SD1.5 VAE decode envelope: the iGPU is worth it only for **a single frame at ≤256×256** (128×128 is
  39% faster); at 512×512 the gain is 11%, at 1024×1024 parity breaks, and batch > 1 breaks parity too;
- UNet convolution sweep: the iGPU wins on **high channel × low resolution** (0.40× on 1920→640 at
  32×32) and loses on low channel × high resolution (1.62×), with `conv_out` 320→4 the worst case
  (10.4×);
- **segmented hybrid execution 0.82×** (all-CPU 1672.8 ms → 1368.4 ms), which is better than either
  extreme (all-iGPU 0.91×).

**UNet device chain verified (dev13 + this fix).** The whole SD1.5 UNet now runs on the iGPU in fp16 with weights resident, and matches `diffusers` on the same weights:

| latent | rel L2 vs diffusers | peak arena |
|---|---|---|
| 32x32 | 1.81e-02 | 1.8 GB |
| 64x64 | 1.11e-02 | 2.29 GB |

**Performance caveat:** correctness is not speed. A naive per-operator device chain runs the 64x64 UNet in ~31.7 s against ~4.5 s for the CPU path (7.1x slower) - the iGPU wins only when you offload the high-channel, low-resolution blocks and leave the rest on the CPU.

Two bugs had to be fixed for this, both worth knowing if you extend the chain:
the timestep must be uploaded as float32 (the sinusoidal kernel reads `float*`, and the generic upload helper converts to fp16), and `attn_chunked_heads` needs an explicit `queue.finish()` between its per-head `enqueue_copy` and the CLBlast GEMM — an in-order queue is not enough when pyopencl copies and CLBlast launches are mixed.

---

---

## Install

`torch` is **deliberately not a dependency**: on PyPI the name `torch` resolves to the CUDA
build, which pulls ~2.5 GB of `nvidia-*` wheels onto machines with no NVIDIA device. Install
the CPU build first, then this fork:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install bitsandbytes-cpu-fork
python -m bitsandbytes          # prints version / platform / library info
```

If upstream `bitsandbytes` is already installed, **uninstall bitsandbytes first**: this fork
deliberately keeps the `bitsandbytes` import name (so transformers / peft / diffusers integrations
need no change), and pip will let the two distributions overwrite each other's files.

```bash
pip uninstall -y bitsandbytes
pip install bitsandbytes-cpu-fork
```

Requirements: Python ≥ 3.10 (64-bit), PyTorch ≥ 2.6 CPU build (2.4/2.5 import and run but are
untested — the package emits a `RuntimeWarning` below 2.6; upstream raised its own floor to 2.6 on
2026-12-03), x86-64 with AVX2 (a generic
SSE2 fallback is shipped) or ARM64 with NEON, Windows 10/11 or Linux glibc ≥ 2.17.

### Wheels and platform support (dev7)

| Artifact | Platform | Parallel | Notes |
|---|---|---|---|
| `win_amd64.whl` | Windows 10/11 x64 | MSVC OpenMP (bundled) | prebuilt DLL, no compiler needed |
| `manylinux_2_17_x86_64.whl` | Linux, glibc ≥ 2.17 | **OpenMP (bundled libgomp)** | portable wheel: AVX2 + generic `.so`; the bundled AVX-512 `.so` is single-threaded — set `BNB_CPU_DISABLE_AVX512=1` to use the AVX2 OpenMP path |
| `manylinux_2_39_x86_64.whl` | Linux, glibc ≥ 2.39 | OpenMP (native build) | native wheel incl. AVX-512/BF16 kernels |
| `sdist` | any platform with a C++ compiler + OpenMP | OpenMP | builds `csrc` locally (aarch64 Linux / Android Termux supported this way) |

pip picks the best matching wheel automatically. If your glibc is older than 2.17 (or the
platform is not x86-64), install the sdist: `pip install --no-binary bitsandbytes-cpu-fork
bitsandbytes-cpu-fork`.

### Verify the install

```bash
python -m bitsandbytes          # version, platform, which native library loads
bitsandbytes-cpu detect         # CPU model, cores, SIMD, RAM, recommended thread count
bitsandbytes-cpu doctor         # which .dll/.so will load and which kernel symbols it has
bitsandbytes-cpu selftest       # 4-bit layer + 8-bit optimizer step + GDN kernel
bitsandbytes-cpu help           # full feature reference with runnable examples
bitsandbytes-cpu help 8bitopt   # one section: 8-bit optimizers
bitsandbytes-cpu help 4bit      # one section: 4-bit layers on a CPU
bitsandbytes-cpu help kernels   # one section: fused kernels, called directly
```

`bitsandbytes-cpu` is also installed as `bnb-cpu`.

---

## Quick start

### 8-bit optimizer (≈2.3 B of state per parameter)

```python
import torch, bitsandbytes as bnb

p = torch.nn.Parameter(torch.randn(1024, 1024))
opt = bnb.optim.AdamW8bit([p], lr=1e-4)
p.grad = torch.randn_like(p)
opt.step()
```

### 4-bit optimizer (half the state of 8-bit, ~1.03 B/param)

```python
import torch, bitsandbytes as bnb

p = torch.nn.Parameter(torch.randn(1024, 1024))
opt = bnb.optim.AdamW4bit([p], lr=1e-4)     # fp32 parameters only
p.grad = torch.randn_like(p)
opt.step()
print(opt.state_bytes())                    # ~1.031 bytes per parameter
```

The 4-bit optimizer kernel has an AVX2 path for all families: 2-state (AdamW4bit /
AdEMAMix) and 1-state (momentum / lion / rmsprop / adagrad). Non-AVX2 CPUs use the
scalar fallback. On AVX2 it beats the scalar kernel by an order of magnitude (1M params:
0.73 ms vs 9.58 ms for AdamW4bit; momentum 0.19 ms vs 4.74 ms) — use it to save state
memory without giving up speed.
On wheels without the kernel symbol (Windows) it falls back to torch with the same
numbers.

### 4-bit layer on CPU

```python
import torch, bitsandbytes as bnb

layer = bnb.nn.Linear4bit(1024, 1024, quant_type="nf4", compute_dtype=torch.float32)
layer = layer.to("cpu")      # .to() is what quantises the weights
y = layer(torch.randn(2, 1024))
```

Quantising an **existing** fp32/bf16 layer (the usual case) means moving the weights in first:

```python
orig = torch.nn.Linear(1024, 1024)
layer = bnb.nn.Linear4bit(orig.in_features, orig.out_features,
                          quant_type="nf4", compute_dtype=torch.float32)
layer.weight = bnb.nn.Params4bit(orig.weight.detach().clone(), quant_type="nf4", blocksize=64)
layer = layer.to("cpu")      # quantisation happens here; calling forward() before this raises
out = layer(torch.randn(2, 1024))
```

Checkpoints round-trip through the ordinary API -- the 4-bit payload and the quantization state are
saved together and restored by `load_state_dict()`:

```python
sd = layer.state_dict()
fresh = bnb.nn.Linear4bit(1024, 1024, quant_type="nf4", compute_dtype=torch.float32)
fresh.load_state_dict(sd)
fresh = fresh.to("cpu")      # already quantized: this keeps the loaded state
assert torch.equal(layer(x), fresh(x))
```

Only if you split the state dict by hand do you need the low-level form:
`bnb.nn.Params4bit.from_prequantized(quantized_stats=sd, data=sd.pop("weight"), device="cpu")`.

### Fused Gated DeltaNet (Qwen3-Next / Qwen3.5 linear attention)

```python
from bitsandbytes.gdn_cpu import patch_transformers

patched = patch_transformers()   # routes the transformers torch fallback to the fused CPU kernel
# patched == True means the hybrid-attention models now use the fused fwd/bwd kernel
# (transformers 5.x and older models both supported; see docs_cpu/EPYC_VALIDATION.md for HW notes)
```

### EFST — frozen experts + expert LoRA for MoE training

```python
from bitsandbytes.efst import EFSTConfig, apply_efst

cfg = EFSTConfig(
    top_k=2,                                   # keep the 2 hottest experts per layer
    calibration_dataloader=calib_batches,
    calibration_forward_fn=lambda batch: model(**batch),
    lora=True, lora_r=8, lora_alpha=16,        # train LoRA adapters inside the selected experts
)
info = apply_efst(model, cfg)
print(info.summary())                          # expert groups, trainable before/after
```

Works with classic `ModuleList` experts and with the fused 3-D tensor experts used by HF
transformers 5.x Mixtral / Qwen3-Next (routing-usage calibration included).

### Disk load balancer — spill cold tensors to SSD when RAM is tight

```python
import torch
from bitsandbytes.disk_balancer import DiskLoadBalancer, DiskBalancerConfig

bal = DiskLoadBalancer(DiskBalancerConfig(mode="auto"))
bal.start()                                    # picks a safe local SSD cache dir
t = torch.arange(2 * 1024 * 1024, dtype=torch.float32)
bal.put_cold("cold_embeddings", t, tier="ssd")
bal.wait_writes()
back = bal.get_cold_shape("cold_embeddings", t.shape)
bal.cleanup()                                  # deletes only its own cache dir
```

Safety rules: on Linux/WSL only native ext4/xfs/btrfs are used — 9P host drives (`/mnt/[drive]`),
network filesystems, read-only mounts, tmpfs and `/` are rejected; explicit unsafe
`--flash_paths` raise. In-flight write bytes are capped (`max_inflight_bytes`) so offload cannot
silently pin source tensors; quota and free-space limits are enforced.

### CPU concurrency planner / thread calibration (`torch_cpu_kit`)

```python
from bitsandbytes import torch_cpu_kit as tck

plan = tck.plan_concurrency_for_training(
    800_000_000, mode="lora", trainable_fraction=0.005, activation_gb=0.5)
print(plan["advice"])        # e.g. "3 job(s) x 2 thread(s) each ..."
print(plan["env"])           # OMP/MKL env for each job

# Measured on a real step, not guessed (hybrid-attention models often prefer fewer threads):
best = tck.tune_threads(lambda: train_step(model, batch))
```

Also: `estimate_training_memory_gb()`, `spawn_training_jobs(cmds, plan)` (logs prefixed
`[jobN]`), `apply_env()`, `init()`, `mem_report()`.

---

## Threading: which knob actually controls the CPU kernels

The CPU kernels parallelise with **OpenMP**. `torch.set_num_threads()` only affects PyTorch's own
operators; it does **not** change how many threads a bnb kernel uses. Use the environment, set
before the process starts (it is read at import time):

```bash
OMP_NUM_THREADS=4 python train.py
```

Measured on the 6-core reference laptop (4-bit dequantize, 2048x4096, one process at a time):

| setting | time |
|---|---|
| `torch.set_num_threads(1)` | 4.5 ms |
| `torch.set_num_threads(6)` | 5.2 ms -- not the knob |
| `OMP_NUM_THREADS=1` | 6.7 ms |
| `OMP_NUM_THREADS=6` | 4.4 ms |

Two consequences for training loops:

- **Match the two settings.** `torch.set_num_threads(6)` on a 6-thread CPU plus the default
  OpenMP pool oversubscribes the machine; set `OMP_NUM_THREADS` to the same value.
- **DataLoader workers inherit the environment.** Set `OMP_NUM_THREADS` before workers are forked,
  otherwise every worker starts a full OpenMP pool.

`torch_cpu_kit.tune_threads()` (above) calibrates a real step instead of guessing.

---

## What is inside the CPU backend

| Area | What it does |
|---|---|
| 8-bit optimizers | AdamW/Adam/AdEMAMix/LAMB/LARS/Lion + paged variants, blockwise 8-bit state with single-pass dequant→update→requant kernels (AVX2/NEON) |
| 4-bit optimizer | `AdamW4bit`: ≈1.03 bytes of state per parameter (AVX2 kernel, scalar fallback; native on Linux and, since dev9, Windows) |
| Quantisation | blockwise 8-bit, NF4/FP4 4-bit quantize/dequantize; 4-bit GEMV inference kernel |
| `gemm_8bit` | `out = A @ dequant8(B)` with weights kept uint8 (¼ DRAM traffic), no fp32 temporary (`bnb.functional.fused_dequant_linear_8bit`) |
| GDN | fused Gated DeltaNet forward + chunk-checkpointed backward (`gdn_fwd_cpu` / `gdn_bwd_cpu`), plus `patch_transformers()` / `patch_fla()` |
| Fused elementwise | RMSNorm fwd/bwd, SwiGLU, add-scale, NT-store variants |
| CPU detection | CPUID/XCR0 probe with OS-state checks; the AVX-512 library is only loaded when AVX-512 **and** BF16 are present, otherwise AVX2 (or the generic zero-AVX artifact) |
| Tooling | `torch_cpu_kit`, `disk_balancer`, `efst`, `bitsandbytes-cpu` CLI |

The library never loads a CUDA/ROCm/XPU library: `bnb.cuda`/`bnb.optim` CPU paths work, and
`import bitsandbytes` succeeds on a CPU-only host with no CUDA anywhere.

---

## Full fine-tuning vs LoRA

`--mode full` (and `bnb.optim.*` directly) fine-tunes **every parameter**; measured on
Qwen3.5-0.8B (752 M, 100% trainable, fp32 + AdamW8bit, seq 64, batch 1): **peak RSS
10.4 GB, 8.8 s/step**, versus LoRA (5.4 M trainable) at **5.9 GB / 2.65 s/step**. On a
15.4 GB machine ~0.8 B full fine-tuning is comfortable; ~1 B is tight (estimator:
10.7 GB weights+grads+8-bit state before activations), and above that use LoRA / EFST /
q3bit, or add activation checkpointing (not yet wired into the generic trainer).

## iGPU image inference (experimental, OpenCL)

The fp16 device-resident building blocks are in `gt1030/opencl_fp16_ops.py` +
`gt1030/kernels_attention.cl` (im2col + CLBlast Hgemm conv, GroupNorm+SiLU, LayerNorm,
GEGLU, multi-head attention, nearest-2x upsample, add). Clean measurements on the
Vega 6 (no CPU contention), parity 0.02-1.1% relL2:
  ResNetBlock2D 0.61-0.77x, VAE up-block 0.40x, FFN 0.16-0.23x, attention 0.42-0.99x,
  full Transformer block 0.51-0.71x of CPU time -- i.e. 1.3-6x faster for most blocks.
The **VAE decoder is now end-to-end on the iGPU** (`gt1030/opencl_vae.py`): fp16 parity
2.7-3.7% vs CPU, 1.81 s vs 2.07 s at 256 (0.87x), 7.93 s vs 8.34 s at 512 (0.95x, warm).
The remaining step is assembling the full 256px UNet graph (fp16 weights ~1.7 GB,
under the 5,090 MB single-allocation limit; 512px needs activation tiling).

## 3-bit frozen base + LoRA (`bitsandbytes.q3bit`, experimental)

A frozen weight can be stored as blockwise **3-bit** codes (≈11% of fp32 memory) and
trained through LoRA; the native Linux wheels contain the C dequant / fused-GEMM
kernels, other platforms fall back to a pure-torch implementation with identical
numbers (slower):

```python
import torch, torch.nn as nn
from bitsandbytes import q3bit

w = torch.randn(1024, 1024)
packed, absmax = q3bit.quantize_3bit(w, block=64)       # 3 bytes per 8 weights
back = q3bit.dequantize_3bit(packed, absmax, w.shape)   # native kernel when available

layer = nn.Linear(1024, 1024)
ql = q3bit.QuantLinear3bit.from_linear(layer, lora_r=8)  # frozen 3-bit base + LoRA
y = ql(torch.randn(2, 1024))                             # only lora_A/lora_B train
print([n for n, p in ql.named_parameters() if p.requires_grad])  # ['lora_A', 'lora_B']

# freeze every Linear in a model at 3 bits (lm_head stays fp32):
q3bit.convert_linears_3bit(model, lora_r=8)
```

Functions: `quantize_3bit` / `dequantize_3bit` / `gemm_3bit` (A @ dequant(B).T without
materialising B) / `gemm_3bit_transposed`; 2-bit variants are available as
`quantize_2bit` / `dequantize_2bit` (dequant only). `Bits` are blockwise symmetric
(block=64, one absmax per block) and match the C kernel layout exactly.

## Performance notes (measured on this fork's target laptops)

All numbers are from the repodata in `bench_results/` and the technical report; hardware:
R5-4500U (6C/6T, AVX2, 15.4 GB) / i5-10400 (6C/12T, AVX2, 12 GB), no NVIDIA GPU.

| Scenario | Result |
|---|---|
| 17M-parameter AdamW8bit step | ≈34.7 ms (6 threads) / ≈38.6 ms (1 thread); 7–10 GB/s effective |
| 8-bit vs fp32 optimizer traffic | ≈16 B/element vs ≈28 B/element (1.7× less bandwidth) |
| Concurrency packing (synthetic jobs) | 6 jobs × 1 thread **5619 tok/s** vs 1 job × 6 threads **3843 tok/s** (+46%) |
| Real model (Qwen3.5-0.8B LoRA, seq 64) | 4 threads beat 6 by **7–10%** — measure with `tune_threads()` |
| Fused lm_head 3-bit GEMM (research) | 14–22% faster than fp32 matmul, 89% less weight memory |
| 3-bit frozen base + LoRA (Qwen3-1.7B, CPU) | 80 steps: eval loss 4.34 → **4.03**; RSS **2.9 GB vs 8.7 GB** fp32; step 7.7 s vs 5.5 s (native Windows) |
| Full-parameter fine-tune (Qwen3.5-0.8B, 752 M, fp32 + AdamW8bit, CPU) | **10.4 GB peak RSS**, 8.8 s/step; LoRA on the same model: 5.9 GB, 2.65 s/step |
| AdamW4bit step (1M params) | 0.73 ms on the AVX2 path (scalar fallback 9.58 ms); state 1.031 vs 2.062 B/param |

Not every workload is faster than fp32: 4-bit/8-bit kernels trade compute for memory traffic,
and small per-layer matmuls are better left to oneDNN. See `bench_results/` and the report for
the full trade-off tables, including negative results.

---

### What the quantized paths cost

Numbers from one 6-core reference laptop (R5-4500U, AVX2, no GPU), one process at a time. Read them
as the shape of the trade-off, not as universal constants.

**4-bit layer inference on CPU is a memory win, not a speed win.** Weight memory drops ~20x
(a 2048x2048 layer: 4.0 MB fp32 -> 0.2 MB) but every forward pass dequantizes, so it is slower than
the fp32 layer:

| batch | fp32 | 4-bit | 4-bit / fp32 |
|---|---|---|---|
| 1 | 1.33 ms | 5.32 ms | 4.00x slower |
| 8 | 4.34 ms | 7.66 ms | 1.76x slower |
| 64 | 5.67 ms | 9.57 ms | 1.69x slower |

**8-bit optimizer: the win depends on the tensor size, not only on the parameter count.** The same
32M parameters, arranged differently (`optimizer.step()` only):

| layout | fp32 | 8-bit | ratio |
|---|---|---|---|
| 1 tensor x 32M | 177.1 ms | 93.6 ms | 0.53x (faster) |
| 32 tensors x 1M | 155.8 ms | 127.0 ms | 0.82x |
| 128 tensors x 250k | 126.9 ms | 154.7 ms | 1.22x (slower) |

There is a fixed **per-tensor** cost, so 8-bit pays off once a tensor holds roughly **1M elements**
or more; on many tiny tensors it can be slower than fp32. Real transformer layouts are dominated by
large matrices, which is why full-model numbers still favour it (GPT2-124M, 148 tensors: 445 ms vs
688 ms fp32).

**8-bit vs 4-bit vs fp32, three-way** (`optimizer.step()`, real GPT-2 architectures):

| model | fp32 | 8-bit | 4-bit | state per parameter |
|---|---|---|---|---|
| GPT2-124M (148 tensors) | 688 ms | **445 ms** | 1151 ms | 8.00 / 2.04 / 1.03 B |
| GPT2-345M (292 tensors) | 1962 ms | **1304 ms** | 3995 ms | 8.00 / 2.04 / 1.03 B |

Default to 8-bit. Reach for 4-bit only when the optimizer state has to be smaller than the 4x
reduction 8-bit already gives, and accept the ~2x slower step.

---

## Platform limitations

- **CPU only.** CUDA/ROCm/XPU kernels are not built; a GPU is never required or used.
- **Windows wheel**: from dev9 on it ships the MSVC DLL built by CI from the current
  `csrc`, which exports the 2/3-bit dequant/GEMM and 4-bit optimizer kernels; they run
  natively on Windows (verified: dequant maxdiff 1.2e-6, 4-bit native vs torch 1.2e-7).
  Wheels older than dev9 fall back to pure torch for those symbols.
- **manylinux_2_17 wheel**: the AVX-512 library inside it is single-threaded (the parallel
  build is only for the native `manylinux_2_39` wheel). On AVX-512 machines set
  `BNB_CPU_DISABLE_AVX512=1` to run the AVX2 OpenMP path.
- **aarch64**: there is no PyPI wheel yet; build from the sdist (`build_linux.sh`) or follow the
  Termux guide [`TERMUX_GUIDE.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/TERMUX_GUIDE.md).
  Android/Termux is verified on-device since dev15 (`bash build_termux.sh --selftest`, 9/9).
- **macOS**: no wheel is published and the CPU backend is not tested there; the sdist build may
  work with clang + OpenMP, but treat it as unsupported.
- 3-bit (`bitsandbytes.q3bit`) is **stable** since dev14 (frozen API + regression suite).
  2-bit remains **experimental** (dequant-only): kernels are tested, but there is no long-run
  quality study yet; treat it as a research feature.
- `torch` must be installed separately as the CPU build (see above).

## Build from source

```bash
# Linux (x86-64 AVX2 or aarch64 NEON; g++/clang + OpenMP)
sudo apt install g++ libomp-dev           # Debian/Ubuntu
bash build_linux.sh                       # -> bitsandbytes/libbitsandbytes_cpu.so
bash build_linux.sh --selftest            # also build + run the torch-free C self-test

# Windows (MSVC, manual build, no CMake)
build_manual\build_manual.bat amd         # run inside "x64 Native Tools Command Prompt"
```

### Termux (Android / ARM64)

**Verified on real hardware (dev15):** Huawei nova 5i Pro / Kirin 810 / Android 10 / Termux /
clang 21.1.8 → `libbitsandbytes_cpu.so` 1.2 MB, 24 CPU symbols, and the torch-free C self-test
passes **9/9** (including the 3-bit dequant and both fused 3-bit GEMM paths). On-device builds
work; there is no aarch64 PyPI wheel, so build from the sdist:

```bash
pkg update && pkg install -y clang libomp make python
bash build_termux.sh                 # -> bitsandbytes/libbitsandbytes_cpu.so
bash build_termux.sh --selftest      # also build + run the torch-free C self-test
```

Three Termux-specific traps the script already handles: the compiler is `clang++` (there is no
`g++`), OpenMP needs `pkg install libomp`, and `-march=native` is unsafe under Android's clang.
The script is also what the automated flow uses to build on a phone **driven from a PC over ADB**
— see [`TERMUX_GUIDE.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/TERMUX_GUIDE.md)
for the phone-side preparation, the ADB/wireless-debugging path, the ARM64 kernel notes and the
verification matrix.

**Python-side warning (dev15):** `build_termux.sh` links **libomp statically** while the
community PyTorch port (2.11.0) ships its own OpenMP; loading both in one process aborts with
OpenMP `Error #15`. Run the `.so` check and the `import torch` check in **separate processes**
(`termux_check.py` / `torch_part.py`). `KMP_DUPLICATE_LIB_OK=TRUE` suppresses the abort but
OpenMP explicitly allows silently wrong results under it — do not use it for correctness tests.

Two special wheel builds used by this project are documented in
[`docs_cpu/WHEEL_PLATFORM_NOTES.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/WHEEL_PLATFORM_NOTES.md):
the zig manylinux_2_17 portable build and the devtoolset-8 manylinux_2_17 **OpenMP** build
(`build_oldgomp_linux.sh`, bundles libgomp).

## Tests

```bash
bash build_linux.sh --selftest          # C kernels: 9 checks (quantize/gemm_8bit/gemv_4bit/
                                        # AdamW8bit/vector-vs-scalar/2-3bit dequant/fused GEMM)
python scripts/test/test_efst_regressions.py         # EFST: nested blocks, 3-D tensor experts, routing usage
python scripts/test/test_q3bit_kernels.py            # 2/3-bit research prototype (old DLL-based tests)
python scripts/test/test_q3bit_api.py                # public q3bit API: pack/dequant/gemm, QuantLinear3bit, fallback
python scripts/test/test_adamw4bit.py                # restored 4-bit optimizer: state bytes, native vs torch, fp32 tracking
python scripts/test/test_concurrency_plan.py         # planner / memory estimate / tune_threads / launcher
python scripts/test/test_disk_balancer_safety.py     # data-safety rules for the disk balancer
```

## Documentation

The long-form docs live in the repository (`bitsandbytes/docs_cpu/`, Chinese and English):

- [`QUICKSTART.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/QUICKSTART.md) / `QUICKSTART_EN.md` — commands, features, disaster recovery
- [`API_REFERENCE.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/API_REFERENCE.md) / `API_REFERENCE_EN.md` — every public API
- [`TECHNICAL_GUIDE.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/TECHNICAL_GUIDE.md) — kernel architecture (AVX2/NEON paths, layouts, sync rules)
- [`EPYC_VALIDATION.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/EPYC_VALIDATION.md) — real AVX-512/BF16 machine validation
- [`ISA_MATRIX.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/ISA_MATRIX.md) — x86 AVX2/generic/AVX-512 + aarch64 test matrix
- [`TERMUX.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/TERMUX.md) / `TERMUX_EN.md` — Android/ARM64 build, on-device verification matrix (9/9), what not to expect
- [`WHEEL_PLATFORM_NOTES.md`](https://github.com/Ganyvnanoaa09-0906/bitsandbytes-CPU/blob/HEAD/bitsandbytes/docs_cpu/WHEEL_PLATFORM_NOTES.md) — which wheel runs where, and why

## Video on CPU (verified)

Inference is verified: LCM-LoRA 3.7–4.4× (512² / 192²-6f), ONNX Runtime fp32 UNet + async VAE
**43 frames 257.0 s vs 280.9 s (1.09×)** with per-frame PSNR **73.2 dB** vs torch fp32 (18-frame
control run: 71.95 dB); int8 UNet is unusable (11.04 dB). Training (AnimateDiff 5D LoRA) runs
end-to-end on CPU (~11.2 s/step, 5.9 GB, loss/checkpoint/sample produced) but **learned motion
is not demonstrated** — all seven demo runs report `has_global_motion=False`; temporal-only LoRA
measured harmful, spatial rank4/151 steps is the usable recipe so far. Details and negative
results: `VIDEO_GUIDE.md`.

## Project extras (outside the library API)

The repository also ships the tooling used to build and verify the releases; none of it is
imported by the library:

- **Audio capability benches** — `scripts/bench/audio/`: ASR `faster-whisper-small` int8
  **5.8x realtime / WER 0**, Piper TTS **15-18x**, Kokoro-82M **1.9-2.1x**, training-cost tiers
  (tiny CNN / 19M VITS-proxy / 185M Whisper-proxy) and a real KWS training demo. Weights are
  never committed; bad input exits 2.
- **Video E2E pipeline** — `scripts/video/` + `VIDEO_GUIDE.md`: stage-wise generation/training,
  motion diagnostics, and the six dev11 perf fixes (all six cores, no grad checkpointing,
  flush denormals, 5-thread training default).
- **NTFS recovery toolkit** — `bitsandbytes/tools/`: `sector_mirror` (bad-sector mirror with
  resume), `mft_recover` (deleted files straight from `$MFT`), `sector_carve` (PNG/JPEG/GIF/
  ZIP incl. docx-xlsx-pptx/PDF/MP4); each has a CLI + GUI and a byte-for-byte selftest.
- **Release engineering** — `tools/`: `normalize_sdist.py` + `check_sdist_identity.py` audit the
  **uploaded bytes** (2-DLL policy, sha256-only; 16 selftest + 20 adversarial cases), plus the
  normalize-limit and docs-gate suites. dev11's sdist was rebuilt twice from `git archive` and
  matched on the normalized tar sha.
- **AR experiments** — `gt1030/ar_*`, `scripts/lib/small_image_model_v2.py` (documented in the
  devlog; not part of the library API).

## Changelog

| Version | Changes |
|---|---|
| `0.50.2.dev1` | First CPU-fork release: AVX2/NEON CPU backend (8-bit optimizers, fused GDN, `gemm_8bit`, 4/8-bit quantisation) |
| `0.50.2.dev2` | AdamW4bit packaged; PyPI release |
| `0.50.2.dev3` | README / API reference / summary document the 4-bit optimizer |
| `0.50.2.dev4` | Linux wheels (manylinux_2_17 portable + manylinux_2_39 OpenMP); libgcc-free CPUID detection; AVX-512 BF16 loader safety; portability and data-safety fixes |
| `0.50.2.dev5` | WSL/Linux disk balancer (ext4-only, 9P rejected, in-flight byte cap); `torch_cpu_kit` concurrency planner / memory estimator / `tune_threads`; optional `kernels` warning fix; EPYC validation docs |
| `0.50.2.dev6` | manylinux_2_17 wheel is now **OpenMP** (devtoolset-8, bundled libgomp → 3–4× optimizer-kernel speedup on old glibc); csrc 2/3-bit dequant + fused GEMM kernels with 9-item C self-test; EFST fused tensor-expert routing fix; GCC 8 `<cpuid.h>` portability fix |
| `0.50.2.dev7` | documentation release: README rewritten for the CPU fork (install/wheels/platform matrix, feature table, measured performance, limitations, tests, full dev1→dev7 changelog, EFST/disk-balancer/toolbox examples) |
| `0.50.2.dev8` | **restored `AdamW4bit`** (the kernel was dropped when dev4 vendored upstream; now scalar C kernel + torch fallback, 1.031 B/param); **new `bitsandbytes.q3bit` API** — `quantize_3bit`/`dequantize_3bit`/`gemm_3bit`/`gemm_3bit_transposed`, `QuantLinear3bit` (frozen 3-bit base + LoRA), `convert_linears_3bit`, native kernels on Linux with identical pure-torch fallback; CLI reference now includes 4bitopt/q3bit and all 43 examples execute in CI-style verification |
| `0.50.2.dev9` | **Windows native kernels**: CI now compiles the MSVC DLL from the current csrc and the export list includes the 4-bit optimizer and 2/3-bit symbols (they were silently missing before); **q3bit real-model validation** on Qwen3-1.7B (frozen 3-bit base + LoRA, eval 4.34→4.03 over 80 steps, RSS −67%, native step 7.7 s vs fp32 5.5 s); fixed the causal-LM **double-shift** label bug in the iGPU training kit (Windows package v0.1.2) |
| `0.50.2.dev10` | **NTFS recovery toolkit** (`sector_carve`, `mft_recover`, CLI + GUI, selftests) and the **video E2E pipeline** (generation/training, LCM and motion diagnostics); AVX2 4-bit GEMV fixes (wrong FP4 codebook, lazy-init race, non-divisible blocksize); gt1030 probe scripts and docs |
| `0.50.2.dev13` | **4-bit optimizer symbol restored in the Windows build** + export-symbol gate in `build_wheel.ps1`; arena clamped to the device allocation limit; VAE/UNet iGPU envelope measured (hybrid segmented offload 0.82×) |
| `0.50.2.dev12` | description sync with the verified video results (43 frames 257.0 vs 280.9 s, per-frame PSNR 73.2 dB; training is loop-verified only), 4-bit CPU usability audit fixes (9 issues), `exp/ue8m0/` negative-result archive |
| `0.50.2.dev11` | **NT-store fast paths**: 4-bit dequant writes bypass the cache above 16 MiB (1.7–2.0× at 32–64 MB) and RMSNorm chooses NT by total footprint (x+res+out vs per-CCX L3); CPUID L3-sharing mask fix and the NT threshold wired to one macro; **byte-reproducible sdist** with an identity gate that audits the uploaded bytes (`--sdist`, 2-DLL policy, 20 adversarial cases) plus a docs gate requiring all six ZH/EN docs; repo regrouping into `scripts/*`; UTF-8 BOM strip; 5 reproducible CPU audio benches; 6 video perf fixes and 3 AR fixes |

## License and attribution

`bitsandbytes-cpu-fork` is MIT licensed, like upstream
[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) (this fork is based on
upstream `0.50.2`); the CUDA kernels were removed and replaced by the CPU backend described
above. See `NOTICE.md` for details and upstream attribution.
