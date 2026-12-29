# Technical Report: bitsandbytes Modification & Training Acceleration on Pure CPU

**Scope**: engineering acceleration of LLM fine-tuning and image-generation
training on machines **without an NVIDIA GPU** (CPU only, AVX2 / ARM64 NEON,
12–16 GB RAM).

---

## Abstract

This report documents a systematic modification of the bitsandbytes **CPU backend**
for machines with **no discrete GPU, only AVX2 CPU** (AMD Ryzen 5 4500U 6C6T 16GB /
Intel i5-10400 6C12T 12GB), bringing LoRA fine-tuning, quantized frozen layers,
alignment training (DPO/KTO/…), and SD image-generation training to a usable level.

Core contributions:
1. **Gated DeltaNet fused kernel** (Qwen3-Next/3.5 linear attention): **~35×** faster
   than the naive per-timestep implementation;
2. **8-bit optimizer fused kernel**: single-pass dequant→update→requant; optimizer
   state memory compressed to **1/3.8 of fp32**;
3. **8-bit fused dequant GEMM** (gemm_8bit): weights stay uint8 (¼ DRAM traffic),
   no fp32 temporary;
4. AVX2-targeted Windows no-CUDA build pipeline + **Linux (x86_64/aarch64)
   cross-platform build + torch-free self-test**;
5. Clear **negative findings**: bf16 GEMM hangs on AVX2; lowering base-weight
   precision for **full training** is counterproductive (but true quantized storage
   + LSQ scale-only learning achieves memory reduction, see §3.5).

---

## 1. Problem Background

Both target machines have no NVIDIA GPU (only integrated graphics that share system
memory — not usable as a weight-offload target); instruction set capped at AVX2:

- 1.7B model fp32 weights = 6.8 GB; plus gradients & optimizer state → 12/16 GB
  machines easily swap;
- the official PyTorch CPU wheel (oneDNN backend) is AVX2-optimized, but **bf16 GEMM
  on machines without AVX512-BF16 is software-emulated by oneDNN — a single matmul
  is >90 s (effectively hangs)**;
- Qwen3-Next/3.5 Gated DeltaNet on CPU without Triton / per-timestep → one backward
  = 728 s;
- SD image generation (diffusers 0.40) removed the built-in Trainer → need a
  hand-written training loop.

---

## 2. Hardware & Method

| Machine | CPU | Cores | RAM | ISA |
|---|---|---|---|---|
| A | AMD Ryzen 5 4500U | 6C6T | 16 GB | AVX2 |
| B | Intel i5-10400 | 6C12T | 12 GB | AVX2 |

PyTorch 2.13.0+cpu (oneDNN), transformers 5.15, peft 0.18.1, trl 1.12,
diffusers 0.40. All fp32 (bf16 disabled on AVX2).

---

## 3. Key Changes & Results

### 3.1 GDN fused kernel (csrc/cpu_gdn.cpp)

| Metric | Naive per-step | Fused | Speedup |
|---|---|---|---|
| Single layer fwd+bwd (T=1024,B=2,H=4,K=V=64) | 1813 ms | **51.6 ms** | **≈35×** |
| Backward accuracy (vs double reference, fp32/bf16/fp16) | — | 1e-7 / 1e-3 / 1e-4 | OK |
| Checkpoint memory (T=8192, 8 layers, auto C) | 1074 MB | **134 MB** | **≈8×** |

**0.8B-level Qwen3Next backward measured** (`scripts/verify/verify_qwen3next_patch.py`, CPU):
a real Qwen3Next decoder layer (with Gated DeltaNet linear attention), with
`patch_transformers()` applied:

| Metric | Value |
|---|---|
| forward before patch | 59.9 ms |
| forward after patch | **11.1 ms (5.4× faster)** |
| training backward | 75.1 ms, loss 5.5785 (finite, converges) |
| result | QWEN3-NEXT PATCH VERIFY **PASSED** |

> This verifies the GDN fused kernel's **forward + backward** on a real Qwen3Next
> structure — exactly the bottleneck for 0.8B-level Qwen3Next/Qwen3.5 fine-tuning.

### 3.2 8-bit optimizer (coptimizer_update_8bit_blockwise_cpu)

| Metric | Value |
|---|---|
| 8-bit AdamW converge endpoint vs fp32 | diff < 0.01 |
| Optimizer state memory | **1/3.8 of fp32** |
| 210-combo stress (7 optimizers × 10 sizes × 3 dtype) | **0 failures**, determinism diff=0 |
| AdamW8bit 4M params single step | 13.1 ms |

### 3.3 gemm_8bit fused dequant GEMM

| Metric | Value |
|---|---|
| Weight memory | uint8 (¼ of fp32) |
| Forward accuracy (vs dequant+F.linear) | relative error ≤ 4.7e-7 |
| DRAM traffic | weights uint8 throughout, no fp32 temp |

Shapes tested: M∈[1,8], K,N∈[320,1280], blocksize∈[64,256] — all relative error ≤ 4.7e-7.

**Measured speed on R5-4500U (important negative finding)**: the `gemm_8bit` CPU kernel
(`cgemm_8bit_inference_cpu_fp32`) is a **single-thread / not-optimized** naive implementation,
measured **clearly slower than oneDNN multithreaded fp32 BLAS**:

| GEMM (M=256) | fp32 oneDNN | gemm_8bit | 8bit-store + dequant + fp32 BLAS |
|---|---|---|---|
| 2048×2048 | 11.6ms | 29.4ms | 19.0ms |
| 2048×10944 | 81ms | 134ms | 90ms |
| 10944×2048 | 54ms | **500ms** | 72ms |
| 4096×2048 | 19ms | 76ms | 29ms |

→ **8bit kernel 0.2–0.6×, 8bit-store+dequant 0.7–0.9×, both slower than fp32 (1.0×, ~200 GFLOP/s)**.
**Conclusion: quantized GEMM does NOT save time on pure CPU** (DRAM bandwidth is not the
bottleneck; the dequant / unoptimized kernel is the overhead instead). Quantization's real value
on CPU is **memory saving** (8bit weight storage + 8bit optimizer avoids swap) — see §3.5 — not speed.
The fastest CPU GEMM remains **oneDNN multithreaded fp32** (train in fp32 with physical-core threads).

### 3.3.1 gemm_4bit: M-dependent dispatch — the table above holds only for **LARGE M**

Every shape in §3.3 starts at 2048×2048. The **training-path** 4-bit linear (`gemm_4bit`,
which is what `autograd/_functions.py:324/334/462/472` calls) behaves the opposite way at **small M**:

| M | fused kernel ms | default (oneDNN dense) ms | winner |
|---|---|---|---|
| 1 | **1.20** | ~14.5 | fused **12×** |
| 8 | **4.71** | 25.14 | fused 5.3× |
| 32 | **16.20** | 28.41 | fused 1.75× |
| 64 | **28.79** | 31.37 | fused 1.09× |
| 96 | 43.45 | **37.01** | default overtakes |
| 256 | 166.11 | **64.94** | default **2.56×** |

(K=N=4096, OMP=6)

→ Threshold `_GEMM_4BIT_FUSED_MAX_M = 64`: **M ≤ 64 uses this fork's fused kernel, M > 64 goes back to oneDNN dense**.
→ That threshold used to be **16**, so M=17–64 was misrouted to default and was up to **3.4× slower than necessary**.
→ The fused kernel loses at large M for a **structural** reason: its inner loop is `m0 += 4`, re-reading the whole
weight block every 4 rows ⇒ weight traffic is O(M/4).

**⇒ So §3.3's line "the fastest CPU GEMM remains oneDNN multithreaded fp32" needs a scope qualifier**:
it holds only for **M ≳ 96**; for **M ≤ 64 this fork's fused kernel is faster** (per-token inference is M=1,
exactly that range). The two do not contradict — it is a **dispatch by M**. Implementation and one easily
inverted polarity note: `TECHNICAL_GUIDE_EN.md §3.5.1` and `§6 item 9`.

### 3.4 Threads & precision

| Task | 6 threads | 8 threads | 12 threads |
|---|---|---|---|
| GEMM 512×2048×8192 (GFLOP/s) | 277 | **313** | 273 |
| 2D conv 256ch 3×3 64×64 (GFLOP/s) | 329 | 489 | **618** |
| latent self-attention (ms) | **123** | 138 | 147 |

- Text GEMM-heavy → 8 threads optimal; image conv-heavy → **12 threads**;
- R5-4500U (6C6T, no SMT) → **6 threads** (all physical cores);
- **bf16 unusable on AVX2** (software-emulated >90 s hang) — always fp32.

**Real gap between the two target machines (qwen3-1.7B LoRA, seq256, batch1, pure CPU fp32)**:

| Machine | Threads | Per step | Note |
|---|---|---|---|
| **i5-10400** | 6C12T (SMT) | ~4s | Desktop, stronger AVX2, 12 threads |
| **R5-4500U** | 6C6T (no SMT) | **12–17s** | Low-power laptop U, 6 threads |

Measured (R5) with fp32 / 8bit-quantized base / Trainer+use_cache=False / torch_cpu_kit(lm) —
all 12–17 s/step (no real gain). **Conclusion: 12s (R5) vs 4s (i5) is a hardware gap
(threads 12 vs 6 + AVX2 single-core strength + power), NOT a bug and NOT fixable by
quantization/optimization.** i5 is the primary training machine; R5 (dev box) is at its ceiling.
Do not compare per-step time across the two machines directly.

### 3.5 Negative finding: lower-precision base-weight storage (important)

| Scheme | Weight memory | 5-step time (1.7B + i5) | vs fp32 |
|---|---|---|---|
| fp32 | 6.8 GB | 36.8 s | 1.0× |
| 8-bit quant + forward dequant | ~1.8 GB | 375 s | **10.2×** |
| bf16 storage + `.float()` | ~3.4 GB | 1058 s | **28.7×** |

**Conclusion**: on AVX2, storing base weights at lower precision (8-bit/bf16) is
**10–29× slower** due to per-layer conversion cost + quant-peak memory; not usable
for **fully updating base weights** (only for pure inference). Optimize memory via
"bounded activations + 8-bit optimizer + frozen-layer quantization".

**Addition (quantized base direct training, quant_base / LSQ)**: the conclusion above
applies to the case where base weights must still be fully updated. If codebook
updates are dropped and only the quantization scale is learned (LSQ), weights can be
truly stored as 8bit/NF4/FP4 codes (no fp32 master), saving ~75% (8-bit) / ~87.5%
(4-bit) weight memory — thereby achieving "memory reduction"; the trade-off is that
only per-block scales adapt, not the base codes. This is implemented by the upper
layer `quant_lora.QuantLinearTrainable`, reusing this repo's `quantize_blockwise` /
`quantize_4bit` / codebook (`create_dynamic_map` / `get_4bit_type`).

### 3.5.1 Fused elementwise kernel family: the only block left in a training step (+5~8%)

**Where it comes from** (`scripts/probe/probe_step_breakdown.py`, R5-4500U pure CPU, ~30M model):
```
one step = 2.819 s:
    GEMM        63.6%   already at 92% of a same-shape pure-GEMM baseline => no room
    elementwise 20.8%   the only block with room left
    attention    7.6%
```
In eager mode `RMSNorm` expands into 6 aten operators (`pow -> mean -> add -> rsqrt -> mul -> mul`),
so the activation is fully read and written 6 times => pure bandwidth waste. This family collapses
those 6 passes into 1, i.e. the 12 `cfused_*` exports.

**Measured gain** (6 alternating rounds, paired-ratio median; `enable_fused.py`):
```
RMSNorm only                +5.0% (conservative) ~ +8.0% (median)
RMSNorm + SwiGLU + residual +5.5% (conservative) ~ +7.1% (median)
=> the two are close => default is RMSNorm only
```
**Numerics**: `max|delta| ~1e-7` vs eager (fp32 accumulation order); `state_dict` keys are
unchanged, so checkpoints interload.

**NT store measured (the bandwidth optimisation inside the same kernels)**:

A normal store triggers write-allocate (RFO: the target cache line is read in before being
written back), adding a gratuitous third of the memory traffic; NT store
(`_mm256_stream_ps`) bypasses the cache and writes the line without reading it.

| kernel | normal store | NT store | ratio |
|---|---|---|---|
| copy | 13.40 GB/s | **25.40** | 1.90x |
| triad | 16.09 | **23.86** | 1.48x |

The threshold derives from the **runtime L3 size**: outputs >= 4.2 MB win (2.0~3.1x),
<= 1.0 MB lose (0.69~0.73x). Note the optimizer's `p` write must **not** use NT
(read-modify-write: the line is already resident, so NT forces an eviction; measured 21% regression).

**Boundary**: this family saves **bandwidth, not FLOPs**.
On the same machine, **convolution-dominated** UNet training has elementwise at only 9.4% with
an arithmetic intensity of 394 FLOP/byte (far above the crossover of 9) => fusing elementwise
gains ~0 there; different work is needed (see `TECHNICAL_GUIDE_EN.md` section 3.5.2).
The "elementwise 20.8%" figure comes from a **Transformer-shaped** load and must not be
extrapolated to convolutional ones.

**One export is not yet wired up**: `gemv_fp16w_inference_cpu_{fp32,bf16,fp16}` (fp16-weight
GEMV/GEMM — halve weight traffic while fp32 FMA throughput is unchanged) is implemented,
exported and compiled into the DLL, but there is **no Python call site** — exported is not the
same as wired up; see `TECHNICAL_GUIDE_EN.md` section 3.5.2.

Usage (`fused_cpu` explicit calls and the `enable_fused` one-liner), the argument contract and
the full boundary table: [`QUICKSTART_EN.md`](QUICKSTART_EN.md) section 4.9. C-side signatures and
implementation details: [`TECHNICAL_GUIDE_EN.md`](TECHNICAL_GUIDE_EN.md) section 3.5.2.

### 3.6 EFST: MoE expert-specific fine-tuning (efst.py)

**Goal**: low-memory MoE fine-tuning — train only the selected experts (and optionally
the router), freeze the rest, significantly compressing trainable parameters and memory.

| Metric | Value |
|---|---|
| Model tested | randomly initialized 3-layer Qwen3Next hybrid (3 × 3D tensor expert groups × 8 experts) |
| After top-2 selection | trainable 725,712 → 143,600 (19.8%) |
| 60-step training | loss -23%, normal convergence |
| Self-test | `scripts/misc/efst_selftest.py` → **PASSED** (moe expert detection + LoRA injection + fwd/bwd) |

**Mechanism**: `freeze_all` + `unfreeze_experts` (manual `expert_indices` or auto-select
`top_k` via calibration data), `add_lora_to_experts` (LoRA into classic experts). For the
transformers 5.15+ Qwen3Next/Qwen3.5 **3D-tensor experts** (single `[num_experts,...]`
Parameter): `split_3d_expert_params` splits into a `ParameterList` for row-wise unfreeze,
and `lora=True` automatically falls back to row-wise unfreeze (tensor experts have no
`nn.Linear` child). Use with `bitsandbytes.gdn_cpu.patch_transformers()` + `AdamW8bit`
(the 8-bit optimizer allocates state only to trainable parameters).

### 3.7 Full conclusion on iGPU (DirectML) acceleration: per-op negative → block-level resident is viable

**Question**: on a machine with no discrete GPU (R5-4500U, AMD Radeon(TM) Graphics,
sharing DDR4-2667 with the CPU), can the iGPU speed up training?

**Phase 1: per-operator scheduling = negative**

The first `gpu_scheduler.py` dispatched large operators by the compute/transfer ratio
`M*N/(M+N)`. Same-machine 8-step measurement (8-layer BigLinear(2048²) LoRA-style):

| Config | Time per step | Peak RSS | Loss |
|---|---|---|---|
| Pure CPU | 0.069 s | 465 MB | 0.8955 |
| Per-op iGPU scheduling | 0.134 s (0.51x) | 499 MB | 0.9051 |

**Root-cause correction**: the 2x slowdown was not "transfer bandwidth" — every
`.to("cpu")/item()` in `torch_directml` is a **full queue drain (~10-15ms each)**;
8 layers × 2 round trips ≈ 20 drains ≈ 200ms+. Bandwidth measurement confirms it:
copy reaches ~25-26 GB/s both directions (~12.5-13.1 GB/s one way), streaming read ~25 GB/s
and NT store ~22 GB/s — the platform's bandwidth ceiling, with nothing to schedule. The
42.7 GB/s theoretical figure is a reference only, never a percentage denominator.

**Phase 2: block-level resident executor**

Form: all weights resident on the iGPU (moved once) + forward/backward of the whole
step on the iGPU + one sync per step; trainable parameters (LoRA adapters) make small
CPU<->iGPU round trips for gradients and updated weights.

| Experiment | Result |
|---|---|
| Pipelined 50× 2048² GEMMs (one sync at the end) | DML 294.5 GFLOPS vs CPU 226.7 = **1.30x** |
| Real Qwen-structure full chain (8×1024 hidden, weights resident, seq=128) | **1.35x** (206.0 vs 277.4 ms/step) |
| Same chain, seq=512 | 0.70x (1135.4 vs 796.7 ms/step) |
| DML `F.sdpa` (S=256/512/1024) | 4.2 / 27.2 / 158.1 ms vs CPU 1.4 / 5.8 / 22.9 ms (3-7x slower) |
| `multi_head_attention` specialized kernel | unsupported on driver 27.20.11032 (RuntimeError; decode-only anyway) |

**Conclusion**: iGPU acceleration on the R5-4500U is **viable but narrow** — GEMM-dense
short-sequence (seq≤256) workloads measure +30~35%; long sequences (seq≥512) are
dragged to -30% by the slow DML attention implementation, and the driver cannot use
the specialized kernel to fix it. Consistent with §3.5: "memory bandwidth is the
ceiling" still holds; the iGPU only pays off in the **few-syncs, few-bytes-moved**
form.

**Phase 3: CPU/iGPU asynchronous concurrency**

Question: while the resident executor runs, the CPU sits idle — can asynchrony put it
to work too?

| Experiment (`jiaoben/igpu_async_probe.py` / `igpu_async_drain_probe.py`) | Result |
|---|---|
| Single-GEMM output-column split (CPU half + DML half, one drain at the end) | 0.82-1.07x — worse than the faster single device |
| Micro-batch data parallel (half batch fully on CPU + half on DML, one grad merge per step) | 0.96-1.16x vs CPU, 0.59-0.71x vs resident ≈ strict serial sum of both devices |
| Lazy-execution root cause | enqueue takes only ~0.3ms; after 800ms of idle CPU the drain still needs the full execution time (563ms) — **DML starts executing only at the drain**, so "CPU works after enqueue" is inherently serial |
| Background drain thread (main thread enqueues + background thread `.cpu()` drains + main thread computes on CPU) | serial 1213ms → concurrent 921ms = **1.32x, true concurrency achieved** (shared DDR4 bandwidth degrades each side ~1.6x, yet the wall time still wins) |

But applying "background drain + data parallel" to training (BS=4 SL=128, 8-layer
Qwen-style block): 736.9ms vs resident 615.2ms = **0.83x** — on the R5-4500U the DML
is faster than the CPU (~1.6x), so any batch fraction given to the CPU lands on the
critical path together with bandwidth contention; the optimal assignment is "everything
on the DML" = the existing resident executor. **The async-concurrency technique works
(a background drain thread is the only form that triggers true parallelism under
torch-directml), but the training gain is negative — direction closed.** It would suit
workloads where CPU and GPU are comparable, or that mix CPU-favored and GPU-favored
operators — this training stack has neither. Also note: enqueueing from a non-main
thread is racy (once hit a bare RuntimeError, occasionally succeeds) and must not be
relied upon.

**Portable rule of thumb**: CPU/GPU concurrency is only a win when the two devices are
**comparable in throughput** or the workload is **naturally split into each device's
strength**. If one device is clearly faster than the other (here DML ≈ 1.6× CPU), the
optimal assignment is **everything on the fast device** (the resident executor) — any
"half CPU, half iGPU" split will put the slower half, plus shared-memory bandwidth
contention, on the critical path and end up slower. This applies to any "fast primary +
slow secondary" heterogeneous accelerator setup: measure the two-device throughput ratio
first; if it is clearly >1 (e.g. 1.2~1.5×), don't expect to gain by offloading to the
slow device. Only when the ratio is near 1, or a class of operators is inherently a
strength of the slow device, is async splitting worthwhile — and then it must be
block-level / one-sync-per-step, avoiding per-operator syncs that give the gain back to
queue draining.

**0.83x is not folklore, it is a computable criterion (dev16 note, not yet measured)**: let the
iGPU be r times the CPU, the whole batch take T on the CPU, and concurrency slow both sides by
a factor c. The optimal split gives the iGPU r/(r+1) and the wall time becomes c*T/(r+1), so
against "everything on the iGPU" (T/r) the gain is

```
gain = (r+1) / (r*c)        => concurrency only pays when c < 1 + 1/r
```

Here r ~ 2.4 (CLBlast, measured in dev16) requires c < 1.42; the DML run measured c ~ 1.6,
giving `(3+1)/(3*1.6) ~ 0.83` -- the same 0.83x as the table. **The faster the device, the
harder concurrency is to justify**: larger r leaves less room for c. That is also the
quantitative reason this direction gets less attractive as iGPUs (or upstream kernels) get
faster. Handoff cost is separate, additive, and **worse than estimated** (dev16 E1 on the
R5-4500U/gfx90c): one layer's 16.8 MB costs D2H 4.12 / H2D 3.67 ms, about **3.9 ms per layer**
-- not the 2.3 ms a 14.7 GB/s assumption gives, because a single copy only reaches ~4.3 GB/s
(pageable-host staging, not DDR4 bandwidth). Over 32 layers that is **119 ms per step**, larger
than the whole compute step (96.8 ms), so layer-by-layer hand-off is dead. One reusable lesson:
**the copy must use its own command queue** -- a D2H queued behind the compute stream measured
31.58 ms (waiting for the GEMM ahead of it) and dropped to 3.93 ms on a separate queue.

**Contention is not the main blocker (A.19 reconciliation)**: A.19 ran concurrency with
device-resident buffers and zero host round trips, and the iGPU lost only **1.5%** while the CPU
lost 4% -- 858 GFLOPS combined, about 2.8x the CPU alone. So a ceiling does exist; what stops
training from reaching it is the **dependency chain plus hand-off traffic** (E1's 3.9 ms/layer,
E2's effective r = 0.57), not L3. The historical c ~ 1.6 came from a memory-heavy mixed load and
is not a universal constant. The CPU baseline also has to be quoted per-process: a single process
with 6 BLAS threads gives 182 GFLOPS, while 6 processes x 1 thread reach 250-305.

**Microbatch data parallelism is now measured** (dev16 E2, 1024x1024 / batch 2048 / 10 steps):
6-thread CPU-only 75.9 ms/step (113 GFLOPS); 6-thread CPU plus an iGPU shard running truly
concurrently 74.0 ms/step (116 GFLOPS) = **1.03x**; 3-thread CPU plus iGPU 91.0 ms/step, i.e.
**17% slower** than 3-thread CPU alone (84.6). So splitting does not clear the 1.15 bar and is
**not worth it on this machine**. The reason is not GEMM throughput but transfer dominance: each
step uploads a 4.2 MB weight matrix and downloads 8.4 MB of activations while dW stays on the CPU,
so the effective end-to-end ratio is r = 0.57, far below the 2.4 of a pure GEMM -- the formula
below must use the effective r, never the GEMM peak.

WARNING: **that criterion holds on a 15 W APU and flips on a desktop part.** The same record's
A.95 round (i5-10400 + UHD 630, 65 W desktop) measured the iGPU keeping **0.80** of its
throughput while the CPU is saturated (the 4500U keeps only 0.25-0.37), and the CPU running
**1.10x faster** while the iGPU is busy -- but on that machine the CPU's fp32 is **2-3x** the
iGPU's fp16 (r ~ 0.4-0.5, the opposite of 2.4 here). Substituting c_gpu=1.25, c_cpu=0.91,
r=0.45 gives an optimal split of 25% to the iGPU and a wall time of about **0.68 T => 1.47x**.
So "concurrency does not pay for training" **must carry its platform**: false on a 15 W APU
with a shared power budget (0.83x), possibly true on a 65 W desktop (the record projects
1.3-1.5x, but **no end-to-end training re-measurement exists on the i5 yet**). The deciding
experiment belongs on the i5; repeating it on the 4500U only reproduces a known negative.

**Final form**: `scripts/misc/train.py --igpu` is now a **block-level resident executor** (off by
default): enabled when tokens per step ≤ `GPU_SCHED_MAX_TOKENS` (default 256), the fp32
base ≤ a RAM-adaptive limit (16GB→7000MB, 12GB→5250MB, 8GB→3500MB), the startup GEMM
calibration passes, and there are no quantized parameters; otherwise it prints a reason
and falls back to pure CPU. The per-operator interfaces (`big_gemm` / `patch_igpu`)
remain for experiments only and are not recommended for training.

**Machine-adaptive (R8, targeting Intel UHD 630 and other machines)**: iGPU compute
varies hugely across machines, so the executor no longer hard-codes per-model limits:
(1) the base-memory cap scales with total system RAM (`min(7000, RAM×7/16)`; the iGPU
shares system memory and the DML runtime adds ~0.5-1GB overhead, so small-RAM machines
tighten automatically); (2) at `prepare()` time `calibrate_gpu()` measures this
machine's "2048² pipelined GEMM iGPU/CPU throughput ratio" (best of two rounds with a
long warmup to let the iGPU reach clock — a single round measured ±0.1 jitter; the
same machine once read 1.20x and 1.06x). Below `GPU_SCHED_CALIB_MIN` (default 1.10;
`--igpu_min_gain` to change, 0 to skip) it falls back automatically and prints the
measured ratio. The R5-4500U (Vega 6) steadies at 1.2-1.5x → enabled; UHD 630 is
expected below the gate → automatic fallback — "enabling --igpu on a weak-iGPU machine
is harmless; it simply does not engage". On a new machine run `python gpu_scheduler.py`;
the last line prints the calibration value and verdict.

**Device applicability**: all measured data come from AMD Radeon(TM) Graphics
(R5-4500U); Intel UHD 630 (i5-10400 etc.) runs the same DirectML interface, and its
gain is decided automatically by the startup calibration — no manual pre-judgement
needed. When a software adapter (Basic Render Driver) is detected the executor refuses
to enable and advises installing the vendor graphics driver; `iGPU_name()` reports the
device name.

---

### 3.8 iGPU (OpenCL/CLBlast): 2.6-2.7x the CPU on real shapes, while concurrency loses to sequential

**The column-major root cause**: every CLBlast failure on non-cubic shapes (-1011/-1015/-1016) was
**row-major call style** violating its column-major API, not a kernel problem. After switching to the
zero-copy "column-major + transpose mapping" call, every real model shape works.

**Measured (Vega 6 / R5-4500U, fp32)**: MLP up 535.0, MLP down 512.5, QKV 531.5, o proj 371.5,
head 486.0, attn QK/AV 116.7/119.5 GFLOPS; the CPU on the same shapes gets 164-256. **Suite average
505-551 vs CPU 204 => 2.6-2.7x**; cube 2048^3 655.0 GFLOPS.

**GT 1030 equivalence**: fp16 pure compute 1290.1 GFLOPS = **1.14x** the GT 1030's theoretical 1127;
fp16 GEMM peaks at 1039.4 (0.92x); fp32 GEMM at 655 (0.58x). **"pure compute meets the target" does
not mean "GEMM meets the target"** -- the two numbers have to be reported separately.

**Device-resident single-layer step** (dev16 re-measurement, same machine, drift reference 0.96x): a
2048-wide layer measures CPU 239.2 ms vs device 96.8 ms = **2.47x** (per-step upload); 1024, 73.0 ->
31.3 ms = **2.33x** (x/target resident); 512, 8.45 -> 8.79 ms = 0.96x (resident, parity). Weights agree
to 6.7e-05 and the device returns only a 4-byte loss. The old 1.50x / 1.35x / "CPU ahead at 1.24x" came
from the old harness: it kept the fancy-index batch gather inside the timed region (about 30 ms paid by
both arms), wrote the transposes as scattered stores and reduced the loss with a single serial
workgroup (22 ms, untimed). After the fixes the 2048 phase breakdown is
`gemm_fwd 31.2 - gemm_dW 30.8 - adam 16.1 - loss+reduce 8.9 - upload 10.0 ms`.

**When to use the iGPU**: M=1 belongs to the CPU; **M>=64 belongs to the iGPU (about 2x)**.
**Concurrency is not the answer**: the iGPU retains 40-54% and the CPU 53-61% (shared L3 thrashed). **Caveat (2026-12-06 recheck):** retention is not a constant — the recorded run kept 54%/53% and projected 1.1-1.3x vs 1.51x sequential, but re-running `igpu_overlap_probe.py` measured 94%/80% (iGPU alone at only half the earlier throughput) and projected 1.73x > 1.11x. The recommendation stands (the gain is not robust), but the numbers must always carry the iGPU clock state they came from (see QUICKSTART §4.10), so
concurrency gives 1.1-1.3x against 1.51x sequential.

**Applicability**: experimental, script-level, not in the wheel; iGPU training pays only on layers with
parameters >=16 MB and a large K.

**The two iGPU routes must be read separately:**

| | DirectML executor (3.7) | OpenCL/CLBlast (this section) |
|---|---|---|
| Platform | Windows only (`torch_directml`, pinned to torch 2.4.1) | cross-platform (`pyopencl` + CLBlast) |
| Purpose | run the **whole step** on the iGPU (block-resident training) | measurement/verification (GEMM, resident single-layer step); not wired into training |
| Measured gain | training +30-35% (GEMM-heavy, seq<=256); SD generation +1.26x | real-shape suite 2.6-2.7x CPU; fp16 pure compute 1290 GFLOPS |
| Limit | seq>=512 becomes -30% (DML attention); video attention ops unsupported | not in the wheel; M=1 is not worth it |

**The M decision (same machine, ms)**:

| M | iGPU | CPU |
|---|---|---|
| 1 | 5.3 | **11.7** (CPU wins) |
| 64 | **356.8** | 56.7 |
| 2048 | **425.3** | 199.7 |

=> **M=1 goes to the CPU, M>=64 goes to the iGPU (about 2x)**; running both is only 7% above the
iGPU alone, because the shared L3 is a zero-sum split.

**Device-resident training (OpenCL variant, bit-identical to the CPU)**: gradients dX 1.3e-06 /
dW 1.0e-06, Adam 1.7e-07, the transposed copy exact bit-for-bit, end-to-end loss and weight deltas
**identical** to the CPU, and host traffic drops from O(NK) to O(BK+BN). Applicability:

| N x K x B | params | CPU ms | device ms | verdict |
|---|---|---|---|---|
| 512x512x1024 | 1.0 MB | 7.24 | 13.28 | CPU wins 1.84x |
| 1024x1024x1024 | 4.2 MB | 40.68 | 37.69 | flat |
| **2048x2048x1024** | 16.8 MB | 152.56 | **117.42** | device wins 1.30x |
| 4096x1024x4096 | 16.8 MB | 570.55 | 594.87 | flat |

=> **the applicability window is "parameters >= 16 MB and a large K"; batch barely matters**
(1.30 -> 1.31 when 1024 -> 4096).

WARNING: **the two numbers do not contradict each other, they are two harness generations**: the table
above belongs to the "OpenCL GEMM as a torch.autograd.Function" variant (1.30x); the later
device-resident step (loss/backward/Adam all on the device, the host sees a 4-byte loss) measures
**2.47x** on the same 2048-wide layer after the dev16 fixes (earlier in this section; the old harness's
1.50x is superseded). **Several generations of one thing -- always cite the version.**

### 3.9 The 4-bit optimizer: 1.031 B/parameter of state, 2.56x at 1M params and 1.74x at >=64M

| Quantity | Measured |
|---|---|
| State memory (1M params) | 1.031 B/param (8-bit 2.062, fp32 8.0) |
| 30.49M model | 232.6 MB -> 29.5 MB (7.9x) |
| Kernel step (1M params) | 0.658 ms vs 8-bit 1.682 ms = 2.56x |
| Kernel step (>=64M params) | **1.74x** (5 runs 1.69-1.81) -- the early "2.63x" was a 1M-parameter number and is retracted |
| Training trajectory (120 AR steps) | within 0.27% of fp32 |
| State codes | bit-identical to an independent numpy implementation over 50 steps |

**Verdict**: the 4-bit optimizer is a tool, not a toy -- memory is deterministically halved, the
trajectory stays on the same track, and the step is 74% faster at a large enough parameter count. It
only holds for fp32 parameters, blocksize=256 and a DLL that contains the 4-bit kernel; without the
kernel the import fails loudly.

### 3.10 2-bit/3-bit quantisation: the loss cost is known, and the end-to-end verdict splits in two

**Loss (32x32 AR model, 512-sample validation)**: fp32 5.5038; 4-bit +0.004; 3-bit +0.019;
2-bit nf +0.117 (2.1%). **At 2 bits NF beats uniform by 11%; at 3 bits NF differs by 0.0003 (noise).**

**Two end-to-end verdicts**:
- ⚠️ **SD1.5 full pipeline with 2-bit weights: does not work** (storage -39.5%, images destroyed)
- ✓ **Frozen 2-bit base + LoRA: works** (replace only `nn.Linear`; the initial validation loss 5.5538
  matches the format, LoRA trains and the loss drops)

**Storage**: 2-bit 2.5 bits/weight, 3-bit 3.5 bits/weight (block=64), against 4.5 for the 4-bit path and
32 for fp32. Script-level components, not in the wheel.

### 3.10.1 sigma-Lloyd-Max 2-bit weights and mixed precision (dev17)

**Quantiser** (`scripts/lib/quant_lm.py`): block 64, scale = block RMS **sigma** (not absmax),
levels = the Gaussian Lloyd-Max optimum: +-0.4528 sigma and +-1.5104 sigma (boundary +-0.9816 sigma).
Same 2.5 bits/weight; on Qwen3-1.7B the q/k/o/down linears drop from relL2 0.52-0.55 (uniform) to
**0.34-0.35**. Adding block-Hadamard only reaches 0.338 (not worth it); an 8-dim 256-codeword VQ
codebook is worse at 0.59. The same level family at 3/4 bits gives Gaussian-block relL2 0.183 / 0.096.

**End-to-end (32x32 AR, 512 samples)**: sigma-LM 2-bit val loss 6.8419 / 6.8660 vs fp32
6.9276 / 6.9562 (two checkpoints) -> **about 0.09 below fp32**; uniform +0.093/+0.117,
NF +0.015/+0.039. Quantised weight variance is x1.218 (not shrinkage) -- why it lands below fp32 is
not settled; do not call it free.

**SD1.5 (512^2, 20 steps, seed 1234) -- mixed-precision verdict**:

| config | quantised | result | MAE vs fp32 |
|---|---|---|---|
| ff2 | FFN 148.7M, 2-bit | OK apple | 14.48 |
| attn4_ff2 | attn 93.5M 4-bit + FFN 148.7M 2-bit | OK apple | 27.55 |
| attn2 | attn 93.5M, 2-bit | red stripes | 52.70 |
| all2 | UNet+TE+VAE 357.1M, 2-bit | colour noise | 78.74 |
| attn4_ff2_other4 | above + other 27.9M at 4-bit | colour noise | 84.21 |

=> **The 2-bit sensitive spots are attention and the time-embedding ("other": `time_emb_proj`,
27.9M).** FFN tolerates 2 bits, attention tolerates 4, other must stay fp32. Memory saved: FFN
2-bit -0.55 GB, attn4+FFN2 -0.87 GB. Scripts `scripts/lib/quant_lm.py`, `scripts/misc/eval_lm2bit_ar.py`,
`scripts/misc/sd15_lm2bit.py`; details in `bench_results/2bit_lm.md`. Still script level (no packing / kernel).

### 3.11 The AVX-512 backend measured: numerics correct, current kernels 0.97-1.02x, peak waits for new kernels

**First real-machine validation** (Ubuntu 22.04 / gcc 11.4 / full-width 512-bit CPU / 2-core container):

| Item | Result |
|---|---|
| Build | AVX2 baseline 256 KB, AVX-512 variant 284 KB (same sources, flags only) |
| Dispatch | `has_avx512f_cpu()=True`, `has_avx512bf16_cpu()=True` |
| Correctness | quantize8 / dequantize8 / gemm_8bit / gemm_8bit_M64 / gemv_4bit / adamw8bit **6/6 bit-identical** |
| Hardware ceiling (single thread) | fp32 FMA 113.7 -> **229.3 GFLOPS (2.02x)**; BF16 dot product **308.6 GFLOPS (2.71x AVX2-fp32)** |
| Real kernels | quantize8 0.99x, dequantize8 0.99x, gemm_8bit 0.97x, gemm_M64 1.02x, gemv_4bit 1.01x, adamw8bit 1.02x |

**Why the ceiling is 2x while the kernels stay at 1.0x**: all of these kernels move bytes
(dequantise, optimizer state, M=1 GEMV) and none reaches the FMA ceiling; even the deliberately
compute-heavy `gemm_8bit_M64` only reaches 1.02x, because the current implementation dequantises B block
by block and then runs a GEMM, so the time goes to LUT/gather and the fp32 scratch buffer.
**=> the AVX-512 payoff is not in "recompiling" but in "writing new compute-bound kernels"
(BF16 dot product / VNNI int8).**

**One more trap worth remembering**: forcing the AVX-512 build on the AVX2-only box yields 1861 zmm
instruction lines and SIGILLs immediately; attributing the zmm lines shows the crash sites are the
**ordinary** functions (dequantise/rmsnorm/optimizer), not the hand-written kernels -- `-mavx512f` is a
whole-TU switch, and that is the physical reason the build host itself must support AVX-512.

**Dual library landed (this round)**: the AVX-512 backend is a separate
`libbitsandbytes_cpu_avx512.*` artifact shipped next to the AVX2 one. Before loading,
`_cpu_caps.py` queries the CPU (torch `get_cpu_capability()` first, `/proc/cpuinfo` fallback on
Linux); `cextension` and `gdn_cpu` share the query and `doctor` prints it. Build side: on Linux
`build_linux.sh --avx512` emits both .so files (measured here: 293 KB / 330 KB, zmm line counts
**0 / 1856** -- the AVX2 artifact really contains no EVEX); on Windows `BNB_BUILD_AVX512=1` makes
`build_manual.bat` emit the second DLL (untested: no MSVC environment here; on the todo list).
Selection verified on this AVX2 box: a normal import loads the AVX2 library; dropping a dummy
AVX-512 DLL into the package and setting `BNB_CPU_FORCE_AVX512=1` makes `cextension` and `gdn_cpu`
both pick it and `doctor` agrees on all three fields; removing it restores AVX2. **The end-to-end
regression on real AVX-512 hardware is still pending** (the R5-4500U has none).

**Real-machine e2e (AVX-512 container, 2026-10-18)**: both artifacts built, `doctor` reported
`cpu supports AVX-512 yes` / `AVX-512 library present` / `will load ...avx512.so`;
`LOADED_NATIVE_LIB` was the AVX-512 artifact, `has_avx512f_cpu` / `has_avx512bf16_cpu` both
present; `BNB_CPU_DISABLE_AVX512=1` went back to the AVX2 artifact; the package selftest passed
with **0 failures** (4-bit layer / 8-bit optimizer / GDN). Loader-level timing: auto **4.296 ms**
vs forced AVX2 **4.294 ms** (**1.00x**) -- consistent with 7.113: the kernels are memory-bound,
so hitting the AVX-512 path does not speed them up.
WARNING: **the same run exposed a release-package bug**: the AVX2 artifact contained 1204 zmm
instructions, because `-march=native` on an AVX-512 build host turns the "AVX2 baseline" into an
AVX-512-only library. Fix and verification in 7.116.

**Third artifact: generic x86-64 (no AVX2)**: `build_linux.sh --generic` produces a 144 KB
`libbitsandbytes_cpu_generic.so` with all AVX2/FMA removed at compile time; disassembly shows
**0 AVX instructions** (asserted by the build, which fails otherwise). The portable selftest
(same sources + `-DBNB_CPU_PORTABLE=1`) passes **5/5**; with `BNB_CPU_FORCE_GENERIC=1` doctor and
`LOADED_NATIVE_LIB` pick the generic artifact, otherwise AVX-512/AVX2 per CPU capability. NOTE:
Windows ships only the AVX2 DLL. Details in 7.117.


**Dynamic validation on non-AVX2 (2026-10-18)**: qemu-user installed without root (download the
.deb, `dpkg-deb -x`), then `qemu-x86_64 -cpu Nehalem` (an emulated CPU without AVX/AVX2) ran the
portable selftest **5/5 PASS**; on Windows, a portable DLL cross-built with zig's clang (three TUs,
**0 AVX instructions**) loads through ctypes and round-trips a quantize kernel at **0.39%** error.
The MSVC entry point for the official DLL is `BNB_BUILD_GENERIC=1` in `build_manual.bat` (this
machine has no VS, so that build is not verified here).

## 4. Image-generation training measured (R5-4500U)

| Model | UNet | 256px step | Peak RSS | 500 steps | 512px step |
|---|---|---|---|---|---|
| tiny-sd | 323M | 2.18 s | 3.0 GB | 18 min | — |
| bk-sdm-tiny | 323M | 2.24 s | 2.6 GB | 19 min | — |
| bk-sdm-small | 482M | **2.10 s** | 3.2 GB | 18 min | 8.29 s (4.1 GB) |
| bk-sdm-small + 8bit frozen-layer quant | 482M | 3.16 s | 3.7 GB | 26 min | 12.59 s (4.5 GB) |

- **256px fp32 is the sweet spot** (never "an hour per step"); 512px works (8.3 s/step, no swap).
- Frozen-layer 8-bit quant is a negative at 256px (1.5× slower + RSS slightly higher
  due to page retention) — use only when memory is tight.
- Call distribution (profiler, one step): conv 43.6%, attention projection 20%,
  dropout (LoRA) 14%.
- **The iGPU (DML) is not used for image-generation training (R8, direction closed)**:
  every dominant UNet operator loses on DML — mainstream conv3×3 shapes 0.50-0.90x,
  S=1024 self-attention **0.14x** (head_dim=40, 7x slower), projection GEMMs
  0.38-0.65x; only the 320ch@64² conv and the 64×1280² GEMM break even. The full-chain
  DML backward additionally hits a GroupNorm-backward CPU fallback and a plugin
  RuntimeError with an empty message. Probes kept at `jiaoben/igpu_sd_probe.py` /
  `igpu_sd_fullchain.py`.
- **torch-directml version wall**: installing torch-directml downgrades torch to 2.4.1
  (a hard dependency), which is incompatible with diffusers 0.40 in three ways (string
  annotations in `infer_schema`, missing `flex_attention`, no `enable_gqa` in `sdpa`)
  — **on any machine with torch-directml installed, pure-CPU SD training crashes at
  import too**. Fix: the `scripts/misc/torch241_compat.py` runtime shim (idempotent, skipped
  automatically on torch≥2.5); `train_sd_lora.py` imports it before `diffusers`. Also
  note: on DML, changing `requires_grad` after `model.to(DML)` silently drops the
  autograd graph — set requires_grad before the move.

### 4.1 Advanced methods (ControlNet / iP-Adapter)

| Method | Injection | Trainable | Step | Measured |
|---|---|---|---|---|
| controlnet | ControlNetModel.from_unet | 123.2M (27.6%) | 2.94 s | 2 steps loss OK, save + sample pass |
| ip_adapter | 9 attn2 + ImageProjection | 10.32M (3.1%) | 2.01 s | 2 steps loss OK, save + sample pass |

Key pitfalls (resolved): old-config (`mid_block_type=None`) from_unet compatibility;
controlnet condition image is raw pixels (not VAE latents); iP-Adapter injects only
attn2 (cross-attention).

---

## 5. Disk load balancer (disk_balancer)

**Motivation**: Windows virtual memory (swap) thrashes the disk during training
(100% activity), damaging SSD lifespan.

**Design**: async write (queue.Queue) non-blocking to the training loop; on memory
pressure auto-detect frozen layers (cold params) and offload to disk (SSD hot / HDD
cold); mmap zero-copy read-back.

**Stress test** (8 steps 512px + 4×200MB dummy cold params, 50% threshold):
- 5 sequential offloads, memory 61%→52% (avail 6.1→7.4 GB);
- cold-param read-back **5/5 numerically intact**;
- **speed comparison** (same config, 6 steps): no balancer 39 s vs with balancer
  38 s — **essentially zero overhead**.

**Conclusion**: the balancer is zero-latency when memory is ample (`update_step`
returns immediately); it offloads on demand (one param/step, bounded) near the
threshold and does not slow training.

**Crash found on a real LLM**: §5's stress test used "self-supplied dummy cold
params" (`4×200MB dummy`), not a real model. On **Qwen3-1.7B LoRA training** (fp32 base
~7GB, memory near threshold triggering offload), `update_step()` iterates `named_parameters()`
and treats the `requires_grad=False` **`embed_tokens.embedding.weight` (1.24GB) as a cold
param**; `put_cold` does `tensor.data = torch.empty(0)`, so the embedding forward errors with
`'weight' must be 2-D`.

**Root cause**: the auto-offload is safe **only when a param is not used in forward** (needs a
manual `get_cold` read-back later). But `update_step()` auto-offloads frozen layers (LoRA
frozen base), which **participate in forward every step**; with no read-back they crash. And it's
not just embeddings from the day one — any frozen layer read in forward (incl. transformer
Linear, whose shape becomes `[0]`) will crash.

**Fix (`_is_cold_param`)**: skip embed/output/norm layers (`embed_tokens`/`lm_head`/
`word_embeddings`/`layernorm`/`layer_norm`, etc. — weights read directly in forward and most
prone to crashing). After the fix, `--flash` runs normally on real Qwen3-1.7B LoRA training.

**Applicability (important)**: auto-offload fits only "this layer is not in forward this round"
or with a manual `get_cold` read-back. If every frozen layer is in forward (ordinary LoRA frozen
base), auto-offload may still hit a transformer Linear and crash — in that case **do not enable
`--flash`** (quantized base saves memory more robustly), or use `offload_prefix` to restrict
offload to truly non-forward params.

---

## 6. Cross-platform build & self-test

| Platform | Command | Artifact | Verification |
|---|---|---|---|
| Windows x86/x64 | `build_manual\build_manual.bat amd` | `libbitsandbytes_cpu.dll` | `python -m bitsandbytes.gdn_cpu` → PASSED; gemm_8bit OK |
| Linux x86_64/aarch64 | `bash build_linux.sh` | `libbitsandbytes_cpu.so` | `--selftest` → C-level 4/4 PASS |

**torch-free C self-test** (`selftest_cpu.c`, shared by Linux/x86_64+aarch64 and Windows,
links kernel source directly):
quantize_blockwise 8-bit roundtrip / gemm_8bit forward / 4-bit GEMV (nf4) /
single AdamW8bit step — **4/4 PASS** (Windows side: `build_manual\selftest_win.bat`,
MSVC `/TP /we4556`, measured 4/4 PASS with exit code 0; Linux side:
`bash build_linux.sh --selftest`, differing only by toolchain).

---

## 7. Conclusions & Outlook

- **Pure-CPU training on AVX2 is usable**: 1.7B LoRA 7 s/step, 8B NF4 38 s/step
  (16 GB), SD 2.1 s/step — none "an hour per step". Key = GDN fusion (35×),
  8-bit optimizer (memory 1/3.8), fp32 + bounded activations — **not** lowering
  base-weight precision.
- **Clear negative findings**: bf16 disabled on AVX2; base-weight 8-bit/bf16 storage
  for **full training** is counterproductive (but true quantized storage + LSQ
  scale-only learning achieves memory reduction, see §3.5).
6. **A built-in data-recovery toolchain** (`sector_mirror` / `mft_recover` / `sector_carve`, each
   with a GUI): bad-sector mirroring with resume, deleted-file recovery from `$MFT` records
   (names, sizes, directory tree), and signature carving; three real-volume harnesses (7/7,
   4/4, end-to-end PASS) show the recovery is **byte-exact**, not merely "produces files".
- **Cross-platform**: Windows/Linux (x86_64/aarch64) build + torch-free self-test ready.

**Outlook (updated 2026-12-06)**:

Landed:
- ✓ 3-bit (`bitsandbytes.q3bit`) promoted to **stable** (dev14: frozen API + regression suite);
- ✓ Android/Termux is a supported target, verified on real hardware (dev15: Kirin 810,
  `.so` 1.2 MB, 24 CPU symbols, torch-free self-test **9/9** including both fused 3-bit GEMM
  paths — same kernel coverage as Linux);
- ✓ iGPU offload's negative result is settled empirically (R5 Vega 6 / i5 R5 M240 both lose to
  the same-generation CPU).

Still open (priority order):
1. Add an int8 GEMM **training** kernel for AVX2 (so 8-bit weight training is truly viable,
   not just dequant);
2. Systematic **long-training accuracy** evaluation for 8-bit / 3-bit quantization (q3bit only
   has a 30-step convergence test today; 2-bit remains experimental with no long-run study);
3. Video models (Wan/CogVideoX/…) LoRA training on pure CPU;
4. Cross-machine Rivet (pipeline stage transport; previously "CPU NVLink"): the two-machine experiment already
   works (**1.67× throughput** measured) but is **deliberately unreleased** until it has been
   validated over a longer window; nothing else in this report depends on it;
5. Offload to a real **discrete** low-end GPU needs separate hardware to validate (the
   shared-memory iGPU path is a settled negative — do not revisit it).

**Video generation (AnimateDiff) adaptation measured + high-res path + training support (this addendum)**

**Adaptation works (standard diffusers, no format mismatch)**: SD1.5 unet (3.2GB) + motion
adapter (v1-5-2) + standard SD1.5 vae/text_encoder + **vocab fix** (CLIP vocab = 49408; missing
vocab before made prompts meaningless / output abstract — after the fix 512x512 is sharp).
Measured video generation:

| Config | Speed (oneDNN+threads) | Peak memory |
|---|---|---|
| 256×8 frame×15 steps | 341–375s | ~9GB |
| 512×8 frame×3 steps | 369s | **11.56GB** (runs in 16GB) |
| 1080p×15s | **infeasible** | est. >90GB |

**Key honest conclusions**: `oneDNN + more threads` (visual conv-heavy optimal, R5 6-core) makes
CPU video ~31% faster (543→341s); `512×8 frame` peak 11.56GB is the **limit config that runs in 16GB**.

**1080p×15s hardware reality**: 512→1080p scales space by `(1920/512)×(1080/512)≈7.9×`; memory
est. >90GB (far beyond 16GB) and CPU takes minutes/frame/step. **16GB CPU cannot generate 1080p long
video** — this is a hardware (no dedicated VRAM) limit; 1080p long video is a GPU use case.

**1080p optimization path (if stronger hardware)**: (1) generate low-res then VAE upscale; (2) tiled
generation (infer tile-by-tile); (3) `attention/Vae slicing` (measured INEFFECTIVE on 16GB — slightly
increases, recorded as negative); (4) 8bit/4bit quantize + offload (saves memory, dequant overhead);
(5) activation checkpointing (for training). **Memory-squeeze conclusion**: `attention_slicing` is
ineffective here (11.84 vs 11.56GB, slightly up + slower); real memory savings come from lower
resolution/frames (lower quality) or stronger hardware.

**Training support (AnimateDiff motion fine-tune)**: data pipeline works — `facebook/PE-Video` (798MB)
downloaded + 500 video+json pairs extracted + PyAV 8-frame extraction (`.npy`). But **training** on 16GB
stalls on (1) video-latent layout (AnimateDiff internal temporal frame alignment, needs diffusers'
training implementation) and (2) 1.3G unet (fp32) + video latent + backward = 16GB segfault. **Plan**: use
`DDPMScheduler + video-latent handling` + **gradient checkpointing** (saves activation memory) + smaller
frames/resolution + CPU offload (adapt disk_balancer for device/memory offload). **Training motion on
16GB needs lower config or stronger hardware**; data + adaptation are ready, training is the next step
(incl. memory strategy).

**Low-res generation + super-resolution to 1080p/2K ("DLSS-like") — measured + trilemma conclusion**:

User workflow = generate at low res (256/512) then upscale to 1080p/2K. Measured (512/384 source):

| SR method | 512→2K speed | 4x quality | Video feasible |
|---|---|---|---|
| FSR 1.0 (spatial, official algo) | 0.55s/frame | ❌ **smear/grain** (real video 4x) | ✅ |
| Real-ESRGAN x4plus (AI, 16.7M) | 110s/frame | ✅ **sharp & natural** (learns real detail) | ❌ (582 frames = 18h) |
| Self-trained FSRCNN (light, 22.5k params) | 0.4s/frame | ⚠️ **no grain but color-shift/soft** (small-model limit) | ✅ |

**Key**: on 16GB CPU, SR is a **trilemma** — fast (video-feasible) requires a small model, but small
models are either slow (Real-ESRGAN) or color-shift/soft (self-trained FSRCNN); **natural quality +
lightweight + video-feasible** cannot all be had on pure CPU. A 64px source **still collapses on any
upscale** (only 4096 pixels, no detail to reconstruct — "garbage in, garbage out"). **Conclusion**: CPU
video SR reality = FSR (fast but 4x grain) or Real-ESRGAN (good but slow); "light + natural" needs an
official lightweight SR weight (not self-trained) or a GPU (Real-ESRGAN real-time video). Upstream
(AMD FSR 2/3 temporal, FSR 4.0 AI) and AI SR (Real-ESRGAN) measured and characterized as a hardware
boundary.

---

## 7.1 Full validation: image-gen + LLM, 500 real training steps each (R5, pure CPU)

> Goal: thoroughly verify the whole CPU training chain (DLL kernels + 8-bit optimizer +
> LoRA) in a real training environment, recording speed / memory / loss. Device: R5-4500U
> (6C6T / 16GB / AVX2), torch 2.13.0+cpu, transformers 5.15.0.

### 7.1.1 Issues found & fixed during the review

| Issue | Root cause | Fix |
|-------|-----------|-----|
| `build_manual.bat` errors `'??具' is not recognized` / `... was unexpected` | tool REM comments were Chinese (GBK non-ASCII); cmd's GBK codepage parses comment bytes as commands | rewrote as pure ASCII English |
| `gpu_scheduler.py` not in repo | iGPU machine-adaptive (calibrate_gpu / RAM-scaled limit / calibration threshold) was doc-only | committed the feature |
| 8 `.obj` artifacts + `build_release_tmp\` | leftover compile intermediates | removed |
| LLM real-text training blocked | `deepseek-coder-1.3b-base` **missing tokenizer** (only config/model) | switched to `qwen3.5-0.8B` (MoE) which has a full tokenizer |
| qwen3-series CPU backward segfault | transformers 5.6.0 Qwen3 backward bug (fails even with pure torch) | upgraded to 5.15.0 |

### 7.1.2 Image-gen LoRA 500 steps (bk-sdm-tiny)

- Model: bk-sdm-tiny (UNet ~324M), LoRA trainable 0.43M (rank=4); 256px, batch=1,
  grad_accum=4, fp32, opt=bnb.optim.AdamW8bit, 6 threads.
- **Result**: 500/500 ran; **~1.7 s/step** avg, ~19 min total; peak RSS **~2.15 GB**;
  loss ranged 0.002~0.80 (normal image-gen LoRA); sampled + saved LoRA every 100 steps.
- **Conclusion**: image-gen LoRA is fully workable on pure CPU + bnb 8-bit optimizer,
  at a "can retrain while editing without lag" level.

### 7.1.3 LLM LoRA 500 steps (qwen3.5-0.8B)

- Model: qwen3.5-0.8B (Qwen3_5ForCausalLM, hybrid-attention + MoE), 752.4M params;
  LoRA (q/k/v/o_proj, rank=16), trainable **1.08M** (753.5M base frozen); real jsonl
  text, seq=128, batch=1, pure-CPU fp32, opt=bnb.optim.AdamW8bit.
- **Result**: 500/500 ran; **0.25 step/s (~4s/step)**, **~33 min** total; loss
  **2.999 → 1.8315** (stable ~1.1-1.9 later); **no crash** (the earlier qwen-series
  backward segfault is fixed by 5.15.0).
- **Conclusion**: MoE hybrid-attention LLM LoRA training is fully workable on pure CPU +
  bnb AdamW8bit; 4s/step is reasonable for a same-gen CPU.

### 7.1.4 Summary

- Correctness: image-gen + LLM both ran 500 real CPU steps **successfully, loss
  converged, no crash** — the bnb CPU training chain is trustworthy on real data.
- Speed/memory (R5 6C6T 16GB): image-gen ~1.7s/step, ~2.1GB; LLM 0.8B MoE LoRA ~4s/step.
- Known limits: **AVX2 forbids bf16 (use fp32)**; `deepseek-coder-1.3b-base` is missing a
  tokenizer (add it locally or download).
- Note: 500 steps (not 1000) to keep CPU cost reasonable; double the steps for 1000.

---

## 7.2 Review: issues found & fixed

> A workflow stress-tested all fork-added components in 4 parallel groups (normal / edge /
> invalid-input / extreme values), finding 20+ issues, all fixed.

### Fixed (by severity)

**Numerical / functional (🔴)**
| Issue | Root cause | Fix commit |
|-------|-----------|-----------|
| `sector_carve` false-success on unwritable outdir (reports "recovered N", exit=0, but 0 files) | `CreateFileW` failure still did `g_carved++` + unconditional return 0 | only count/succeed on full write; else log "cannot create" (`1753c8b`) |
| `sector_carve` deadlock on a false header | extractFile returning 0 did not advance readPos | advance at least one sector (`1753c8b`) |
| `quant_lora` nf4u/fp4u + `from_quantized` broken (dtype mismatch crash) | QuantState used `dtype=torch.uint8`, so dequantize_blockwise returned uint8 not float32 | use `dtype=torch.float32` (`a5e10da`) |
| `gemm_8bit` silent wrong value for non-aligned K | fused kernel requires K % blocksize == 0 but no check | added K-alignment guard in `fused_dequant_linear_8bit` (`a5e10da`) |

**Robustness (🟡, missing validation)**
| Issue | Fix |
|-------|-----|
| disk_balancer `memory_threshold=1.5` silently disabled offload; `None` crashed; `min_free_ratio=1.5` gave negative cache | `__post_init__` validates range/non-None, raises on invalid (`d80777a`) |
| disk_balancer `parse_flash_args` dropped drive colon (`c`→should be `C:`), manual mode never matched | re-append `:` (`d80777a`) |
| efst `apply_efst(None)`/`freeze_all(None)` crashed; `top_k=-1` silently wrong | raise on None; require top_k>=1 (`5959855`) |
| sd_quant `apply_quant_frozen(None)` crashed; `_pick_bs(0)` returned 256 | raise on None; k<=0 returns 0 (`5959855`) |
| quant_lora `lora_r=0` ZeroDivisionError; `weight=None` crashed; fp16 input crashed | raise on None/lora_r; cast non-fp32 weight (`5959855`) |

**Training scripts (🟢)**
| Issue | Fix |
|-------|-----|
| verify_train_release / train_llm_sft `--steps 0` IndexError | validate steps>=1/batch>=1/non-empty data; guard empty losses (`0e19101`) |
| verify delta print sign wrong | `losses[-1]-losses[0]` (`0e19101`) |

### Passed (no fix needed)
- Kernel numerics: quant round-trip / gemm_8bit(aligned) / GDN / 8-bit optimizer all within
  tolerance (normRel ~3e-7, GDN selftest PASSED).
- disk_balancer normal path, efst/quant_lora/sd_quant normal calls, disaster tools normal
  recovery, gpu_scheduler CPU fallback path, doc integrity.

### Not measurable on R5 (needs specific env)
- GPU / DirectML (WSL 9P / physical disk / GPU) paths — no GPU, R5 WSL broken, physical
  disk missing; only the CPU-fallback/non-crash path was verified. `gpu_scheduler`'s actual
  iGPU scheduling needs a GPU machine.

---

## 8. Built-in data-recovery toolchain (sector_mirror / mft_recover / sector_carve)

> It started with a real problem: a USB stick whose files had been deleted / whose disk had
> dropped off. The goal was not "wrap winfr in a shell" but to be **safe on damaged hardware and
> able to prove the recovered bytes are exact**.

### 8.1 The three tools and the decision tree

| Tool | What it does | When to use it |
|---|---|---|
| `sector_mirror.exe` / `sector_mirror_gui.exe` | Raw-sector mirror of a whole disk: retry 3x, then shrink the granularity (1MB -> 64KB -> 4KB) and zero-fill what cannot be read; all-zero blocks become sparse holes; **both CLI and GUI support resume** (`<image>.progress`) | **Always first**: mirror, then work on the image; the damaged disk is only read |
| `mft_recover.exe` / `mft_recover_gui.exe` | Rebuild deleted files from `$MFT` records: original name, exact size, **original directory tree**; `--all` also exports live files, `--flat` for the legacy flat naming, `--include/--exclude` name filters, `--debug` per-record decisions | **MFT still readable** (the usual "oops I deleted it" case) |
| `sector_carve.exe` / `sector_carve_gui.exe` | Signature carving: PNG/JPEG/GIF/ZIP (auto-detects docx/xlsx/pptx)/PDF/MP4, streamed across blocks; `--ext` / `--min-size` filters | **MFT destroyed**, or the record was overwritten |

One-line rule: **MFT readable -> `mft_recover` (names + tree); MFT destroyed -> `sector_carve`
(content only). Run both and merge if unsure.**

### 8.2 Implementation notes (each one was a real bug)

- **`$MFT` is itself a non-resident file**: its own `$DATA` runlist has to be parsed before any
  record can be walked, and a fragmented MFT means accumulating record-number -> offset over runs.
- **A cluster holds `cluster/recSize` records** (4KB cluster + 1KB record = 4 per cluster): a
  cluster-wise walk must visit every record inside the cluster. The first version read only the
  first record of each cluster and therefore saw 18 of 76 records - **three quarters of the files
  were invisible, including all the deleted ones we cared about**.
- **`$FILE_NAME` is a resident attribute**: the name length lives at `attr + valueoff + 0x40`.
  Using `attr + 0x40` reads timestamp/size fields instead, which showed up as "records found,
  names are garbage, 0 files exported".
- **The fixup (update sequence) must be applied**: the last 2 bytes of every record sector are
  replaced by the USA value. The flip side is why **signature carving can never recover a resident
  file (< ~700B) exactly** - its content lives inside the record and those 2 bytes are gone.
- **The directory tree comes from the parent reference**: the first 8 bytes of a `$FILE_NAME` value
  are a file reference to the parent directory (low 48 bits = record number). Walking up rebuilds
  `deleted\<original dirs>\<name>`; unresolvable parents land in `_orphan\`, name collisions get
  a ` (2)` suffix.
- **ZIP/OOXML lengths must be walked structurally**: the old code took the *last* `PK\x05\x06` in
  its buffer, so with several zips/Office files in one image a 3KB docx was carved as a 461KB blob
  and swallowed the zip next to it.
- **GIF lengths come from a block walk**: the old "first 0x3B byte" ended real GIFs at the first
  0x3B that happened to appear in image data (4289B -> 608B).

### 8.3 Verifiability (this is what separates "it runs" from "it works")

| Harness | Coverage | Result |
|---|---|---|
| `tools/mft_selftest.py` | 5 real NTFS volumes (default / 8KB clusters / 1KB clusters / 4KB sectors / one zeroed record), a 96MB 500-file volume, and a volume whose **`$MFT` is forced into 2 runs**; every file compared by sha256; also drives the GUI build and the legacy `--flat` naming | **7/7 PASS** |
| `tools/carve_selftest.py` | real corpus (2 real JPEGs + PNG/GIF/PDF/ZIP) plus 4 corruption variants, scored by byte-identity; also asserts **GUI == CLI** and the exact `--ext/--min-size` counts | **4/4 + 4/4 + 3/3** |
| `tools/recovery_pipeline_selftest.py` | end-to-end decision tree: a 64MB volume with 9 real files (incl. docx/xlsx/pptx), all deleted -> branch A `mft_recover` 9/9 byte-exact; then the `$MFT` data area (77,824 bytes) is zeroed -> branch B `mft_recover` cleanly reports 0 and `sector_carve` returns 9/9 byte-exact | **PASS** |
| `sector_mirror_gui.exe --selftest` | resume logic only: offset detection, byte-identical continuation, oversized checkpoint rejected | **PASS** |

Performance reference: a 256MB volume with 5,084 records / 2,500 files is rebuilt tree-wise in
**3.56 s** (~1.4 ms per file; the cost is file creation, not record parsing).

### 8.4 Known limits

- **Compressed / encrypted streams** (`$DATA` non-resident flag 2/3) are skipped and counted; no
  LZNT1 and no EFS support.
- Files whose attributes were split into extension records via `$ATTRIBUTE_LIST` are skipped too.
- `mft_recover` does not scan `$I30` directory indexes, so a file whose **record was overwritten**
  cannot get its name back (carve its content instead).
- `sector_carve` has no names and does not rebuild directories (the metadata is gone), naming output
  `carved_%06d.<ext>`.
- Resident files (< ~700B): byte-exact through `mft_recover` while the MFT lives; after the MFT is
  destroyed, signature carving is structurally 2 bytes off.

### 8.5 Fixed in this round (recovery tools only)

| Problem | Root cause | Fix |
|---|---|---|
| `mft_recover` missed 3/4 of the records | cluster-wise walk read only the first record per cluster | iterate `cluster/recSize` records per cluster (regression: geom8k scenario) |
| garbage names, 0 files exported | `$FILE_NAME` name offset ignored the attribute's `valueoff` | `attr + valueoff + 0x40/0x41/0x42` |
| CLI silently exported 0 after the shared-core refactor | `mft_open` did `memset(ctx)`, wiping the caller's callbacks and output dir | only initialise the fields the core owns |
| 3KB docx carved as 461KB | ZIP end = **last** `PK\x05\x06` in the buffer | sequential zip walk (local -> central -> EOCD) |
| carve GUI still used the old GIF/ZIP logic | the GUI carries its own copy of the engine and both fixes had only touched the CLI | parsers ported byte-for-byte + `carve_selftest.py` now asserts GUI/CLI parity |
| carve output not greppable | unconditional `_O_U16TEXT` | UTF-16 on a console, UTF-8 when redirected |
| mirror GUI had no resume | only the CLI had `--resume` | GUI writes `<image>.progress` + checkbox; resume must use `OPEN_ALWAYS` (`CREATE_ALWAYS` truncates the half-written image first) |
| `sector_mirror_gui --selftest` crashed with 0xC0000005 | `__argv/__wargv` are NULL in a GUI-subsystem process | use `CommandLineToArgvW` |

---

## Appendix: Reproduction notes

- Machine A (R5-4500U): threads **6** (no SMT, all physical); fp32; `max_length ≤ 512`.
- Machine B (i5-10400): text **8** threads, image **12** threads; fp32.
- Rebuild DLL: VS x64 terminal `build_manual\build_manual.bat amd` (AMD) / `intel`
  (Intel); keep cpp/h as **CRLF** (LF + GBK comments are swallowed by `cl`).
- Self-test: `python -m bitsandbytes.gdn_cpu` (PASSED); `scripts/misc/stress_opt.py`
  (210 combos, 0 failures); `selftest_cpu.c` (4/4).

---

## 9. NT stores and release identity in dev11

**4-bit dequant NT gate**: the pure-write kernel uses `_mm256_stream_ps` when
`m*n*sizeof(T) > 16 MiB` and the output is 32 B aligned, with a per-row `_mm_sfence`.
16 MiB is the thread-independent conservative knee (8/16/32/64 MB all win; 4 MiB loses).
Measured 1.7–2.0× at 32 MB outputs. The threshold comes from the single
`BNB_NT_THRESHOLD_MB` macro, and `BNB_NT_FORCE_OFF` applies to this kernel as the A/B control.

**RMSNorm NT criterion**: a read+write kernel cannot reuse the pure-write threshold. The
decision compares the total footprint `out_bytes * (res ? 3 : 2)` against the per-CCX L3
(4 MiB here); out=1 MiB (3 MiB footprint) does not benefit, out=2 MiB (6 MiB) gives ~1.8×.
CPUID `l3_sharing` is EDX[25:14] (12 bits, mask `0xfff`), overridden on Windows by
`GetLogicalProcessorInformationEx`.

**Release identity**: raw sdist bytes vary with mtimes and member order, so they cannot be an
equality criterion. After normalization (sort by name, mtime=0, uid/gid=0, GNU tar, gzip
mtime=0) dev10's reproducible identities are gzip `b85cf8086d36fb94…` and the
**decompressed tar `7d5d95a1e6eb86f8…`**; the latter is zlib-independent and is the
cross-machine identity. The gate audits the **uploaded bytes**: DLLs must live under
`<top>/bitsandbytes/`, exactly one kernel plus the vcomp policy, and identity is sha256-only
(multiple distinct kernels share the same 403,968 B size, so size checks would accept a stale build).
