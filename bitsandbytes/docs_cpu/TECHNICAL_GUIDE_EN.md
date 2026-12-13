# Technical Guide: the Modified bitsandbytes CPU Backend

---

## 1. Background & Motivation

The upstream bitsandbytes CPU backend (`backends/cpu/`) is primarily
**inference-oriented**: `quantize_blockwise` / `dequantize_blockwise` / 4-bit GEMV
follow a "dequant to fp32 → oneDNN/MKL GEMM" default path. On pure-CPU machines
(no NVIDIA GPU, only AVX2 or ARM64 NEON) doing **training**, this has three
showstoppers:

| Problem | Consequence |
|---|---|
| Base weights stored in fp32 | 1.7B model = 6.8 GB; plus gradients & optimizer state → 12/16 GB machines **must swap** |
| dequant-then-GEMM | Every step dequantizes all weights to fp32 temporaries (1.7B ≈ 6.8 GB temp), doubling memory bandwidth |
| No training-grade 8-bit optimizer | Optimizer state = 4 bytes/param (Adam: m + v = 8 bytes), memory pressure |
| Gated DeltaNet (GDN) slow path | Qwen3-Next/3.5 linear attention falls back to a per-timestep Python loop on CPU; one backward = 728 s |

**This fork's goal:** on these AVX2 / NEON machines, move LoRA fine-tuning,
quantized frozen layers, alignment (DPO/KTO/…), and SD image generation training
from "unusable" to "usable" (seconds per step).

---

## 2. Change Overview (relative to upstream 0.50.2 / main)

```
csrc/
  cpu_gdn.cpp          [new] Gated DeltaNet fused forward/backward kernels (AVX2/FMA, OpenMP per head)
  cpu_ops.cpp          [extended] 8-bit/4-bit quant, macro-kernels, 8-bit optimizer fusion, gemm_8bit dequant GEMM
  cpu_ops.h            [extended] declarations for the new kernels (gemm_8bit etc.)
  pythonInterface.cpp  [extended] c* CPU symbol exports (extern "C")
bitsandbytes/
  gdn_cpu.py           [new] GDN Python wrapper + patch_transformers/patch_fla + native self-test
  _ops.py              [new] bitsandbytes::gemm_8bit op definition + fake
  backends/cpu/ops.py  [modified] gemm_8bit CPU registration + 4-bit GEMV fallback fix
  functional.py        [new] fused_dequant_linear_8bit API
build_manual/          [new] Windows MSVC manual build (no CMake) + export.def
build_linux.sh         [new] Linux g++/clang build
selftest_cpu.c         [new] torch-free C-level kernel self-test
tests/test_cpu_e2e.py  [new] CPU end-to-end checks
```

---

## 3. Kernel Details

### 3.1 GDN fused kernel (csrc/cpu_gdn.cpp)

**Problem solved:** Qwen3-Next/3.5 Gated DeltaNet linear attention, on a CPU
without Triton, goes through the Transformers slow path as a per-timestep Python
loop. The backward graph depth is O(T); at T=1024 a single-layer backward takes
728 s — unusable for training.

**Implementation:**
- AVX2/FMA vectorization: `beta_k`, `input_gate`, `output_gate`, and state update
  all in registers.
- OpenMP parallel over **independent heads** (batch×head) — no inter-head deps.
- Backward uses **chunk checkpointing**: memory complexity drops from O(T) to O(⌈T/C⌉).
- Any thread count → **bitwise-identical** output (fixed reduction order).

**Measured** (i5-10400, T=1024, B=2, H=4, K=V=64):
`fused 51.6 ms vs naive per-step 1813 ms` → **≈35×**;
backward accuracy (fp32) vs a double reference ~1e-7.

### 3.2 8-bit blockwise quant/dequant (cpu_ops.cpp)

- **Quant** (`cquantize_blockwise_cpu_*`): LUT-accelerated nearest-code search.
  8-bit uses a **linear code map** (`code[i]=2i/255-1`). Note: the default
  `create_dynamic_map()` is a **nonlinear** map (denser near zero) that **cannot be
  decoded with a scalar FMA fold** — `gemm_8bit` requires the linear map.
- **Dequant** (`cdequantize_blockwise_cpu_*`): AVX2 table expansion; 4096² measured
  at 10.6 ms (17.6 ms before the optimization, **+40%**); 4-bit NF4/FP4 go via
  pshufb / NEON LUT.

### 3.2.1 Direct quantization-base training (quant_lora.QuantLinearTrainable, R7)

**Goal**: rework the original "STE QAT pseudo-quantization (fp32 master stays resident,
no memory saving, known negative)" `quant_base` into **true quantized storage + LSQ
learnable scale**, achieving genuine weight-memory compression.

**Difference from the old approach**: the base weights are **truly stored as 8-bit /
NF4 / FP4 codes** (`register_buffer("wq")` + `register_buffer("code")`), and the
**fp32 master weights no longer stay resident**:

| Precision | Bytes per element | Weight memory | Note |
|---|---|---|---|
| 8-bit | 1 B | ~75% saved | blockwise quantize |
| NF4 / FP4 | 0.5 B | ~87.5% saved | packed 4-bit |

**Training mechanism (LSQ, Learned Step-size Quantization)**:
- only `scale` (one scalar per block) is a learnable `nn.Parameter` (initialized to the
  `state.absmax` at quant time);
- `forward`: `w = code[wq] * scale` — pure-PyTorch table lookup + broadcast, no C kernel;
- `backward`: gradients flow naturally back to `scale`, **no STE on the discrete codes**
  (the codes themselves are frozen);
- the optimizer maintains only `scale` (one scalar per block, tiny in size).

**Boundaries**:
- tunes the scale only, not the codes (the quant codes are frozen). To **update both the
  base weights and a low-rank delta**, use `qlora` instead (quantized frozen base + fp32 LoRA);
- `forward` is still "dequant to fp32 then GEMM", **not the gemm_8bit fused path** (pure
  PyTorch path; the main benefit is **weight-memory compression**). To speed the forward
  later, hook `_dequant` to the `gemm_8bit` fused kernel;
- provides `quant_weight_bytes()` to report the actual bytes (codes + scale + codebook).

**Entry point**: `from quant_lora import QuantLinearTrainable`; top-level entry is
`scripts/misc/train.py --method quant_base` (via `peft_backends._apply_quant_base`, replacing `nn.Linear`).

**Measured** (`jiaoben\scripts/test/test_quant_base.py`, PASSED): 8-bit weight 48.0 KB → 13.2 KB
(72.5% saved, rescale max|Δ|=0, scale grad 120.77); NF4/FP4 48.0 KB → 6.8 KB (85.8% saved,
scale grad 126.32 / 141.14).

### 3.3 8-bit optimizer fused kernel (coptimizer_update_8bit_blockwise_cpu)

Port of `kOptimizerStatic8bit{1,2}StateBlockwise` as a CPU single-pass fused
kernel: **dequant → update → p update → requant** in one memory sweep, covering
Adam/Lion/RMSProp/AdaGrad/Momentum/AdEMAMix (dispatched by `optimizer_id`).

- 8-bit state memory = **1/3.8 of fp32** (m, v each 1 byte/param + absmax);
- scalar and AVX2 paths are bit-identical; `skip_zeros` matches CUDA semantics;
- measured 4M params single step 13.1 ms; converges to within <0.01 of fp32.

### 3.4 8-bit fused dequant GEMM (gemm_8bit) — a fork highlight

```cpp
// out[M,N] = A[M,K] @ dequant8(B[N,K])^T
void cgemm_8bit_inference_cpu_fp32(A, B_uint8, absmax, out, M,N,K, lda,ldb,ldc, blocksize);
```

**Why not "dequant then GEMM":**
- dequant-then-GEMM needs an fp32 temporary for the whole weight block
  (e.g. 1.7B → 6.8 GB temp) and an extra full read+write of the weights;
- the fused kernel keeps weights **uint8 throughout** (DRAM traffic = ¼ of fp32),
  decoding floats in-register for FMA: `w = (code·(2/255) - 1)·s = code·(2s/255) - s`
  (a single FMA fold);
- each output column amortizes the B-row decode (M processed 4 rows at a time),
  AVX2 8-wide FMA.

**Precision:** relative error ~4e-7 vs dequant+F.linear (only fp32 summation order).
**Use cases:** frozen linear-layer forward with 8-bit storage; training `dx = dout @ dequant(w)`.

**Constraints:** `K % blocksize == 0` (else scalar fallback); quantize with the **linear code map**.

### 3.5 4-bit inference GEMV fallback fix

The upstream `backends/cpu/ops.py` fallback previously called symbols compiled only
in `AVX512+BF16` builds (`gemv_4bit_inference_cpu_fp4/nf4_bf16`) → AttributeError
on AVX2 machines; and the nf4 branch passed `data_type=0`, which hit the kernel's
`data_type != FP4 && != NF4` guard and returned silently (all-zero output, no error).
This fork:
- calls the always-exported `cgemv_4bit_inference_cpu_{fp32,bf16,fp16}`;
- uses the kernel constants **FP4=1 / NF4=2** for `data_type`;
- after the fix, nf4/fp4 are bit-identical to the reference (error 0).

### 3.5.1 `gemm_4bit`: CPU registration for the **training / batched-forward** 4-bit path

> §3.5 fixes the **inference** `gemv_4bit` (M=1, one token at a time); this section is a **different path**.

**Upstream problem**: `autograd/_functions.py:324/334/462/472` calls `gemm_4bit`, but the CPU backend
**never registered it** ⇒ it fell through to the default backend's "dequantize the whole block + dense linear"
⇒ **every batched 4-bit linear forward took the slow path**.

**Fix: dispatch by M** (not either/or). Measured at K=N=4096, OMP=6:

| M | fused kernel ms | default ms | winner |
|---|---|---|---|
| 1 | **1.20** | ~14.5 | fused **12×** |
| 32 | **16.20** | 28.41 | fused 1.75× |
| 64 | **28.79** | 31.37 | fused 1.09× |
| 96 | 43.45 | **37.01** | default overtakes |
| 256 | 166.11 | **64.94** | default **2.56×** |

⇒ `_GEMM_4BIT_FUSED_MAX_M = 64`: M ≤ 64 uses the fused kernel, M > 64 goes back to oneDNN dense.
⚠️ The threshold **used to be 16**, so M=17–64 was misrouted to default and was up to **3.4× slower than necessary**.
(Losing at large M is **structural**: the fused inner loop is `m0 += 4`, re-reading the whole weight block
every 4 rows ⇒ weight traffic O(M/4).)

**★ Polarity note (the easiest thing to read backwards)**: the first condition of `can_fuse` is
`gemm_4bit_forward_kernel is None` —
when AVX512-BF16 **is** present and the `kernels` package is installed it is non-None ⇒ `can_fuse=False`
⇒ the HuggingFace external kernel is used; on an **AVX2** machine it **is** None ⇒ which is what makes
`can_fuse` able to be True and lets this fork's own fused kernel run.
⇒ On AVX2, `= None` is the **precondition for using the fused kernel**, **not** "being forced onto a slow path".

**Relation to upstream**: upstream `main`'s `backends/cpu/ops.py` still has **no** `gemm_4bit` CPU registration,
no `cgemv_4bit_inference_cpu_*`, and no `_GEMM_4BIT_FUSED_MAX_M` (upstream 489 lines / this fork 679 lines).

### 3.5.2 Fused elementwise kernel family (new in this fork, 12 exports)

**Why it exists** (measured, `scripts/probe/probe_step_breakdown.py`, R5-4500U pure CPU, ~30M model):
```
one step = 2.819 s = GEMM 63.6% / elementwise 20.8% / attention 7.6% / other ~8%
GEMM is already at 92% of a same-shape pure-GEMM baseline => elementwise 20.8% is the only block left
```
In eager mode `RMSNorm` expands into **6 aten operators** (`pow/mean/add/rsqrt/mul/mul`), each
reading and writing the whole activation => **pure bandwidth waste** (the activation itself is
only `B x T x D x 4` bytes). Collapsing those 6 passes into 1 is the entire point of the family.
**Boundary**: it optimises **bandwidth**, not FLOPs, so it gives ~0 on loads whose arithmetic
intensity is already far above the crossover (e.g. convolution-dominated UNets); those need
different work (see section 3.5.1 and `TECH_REPORT_EN.md` section 3.5.1).

#### The 12 C-side exports

Wrappers exported from `csrc/pythonInterface.cpp` (note the `c` prefix on the export symbol):

```c
long long cfused_rmsnorm_fwd_cpu(const float* x, const float* res, const float* weight,
                                 float* out, float* xs, long long M, long long D, float eps);
long long cfused_rmsnorm_bwd_cpu(const float* x, const float* weight, const float* dout,
                                 const float* xs, float* dx, float* dw,
                                 long long M, long long D);
long long cfused_swiglu_fwd_cpu(const float* gate, const float* up, float* out, long long n);
long long cfused_swiglu_bwd_cpu(const float* gate, const float* up, const float* dout,
                                float* dgate, float* dup, long long n);
long long cfused_add_scale_cpu(const float* x, const float* y, const float* scale,
                               float* out, long long M, long long D);
long long cfused_add_scale_inplace_cpu(const float* x, const float* y, const float* scale,
                                       long long M, long long D);   /* in place, saves a pass */
long long cfused_add_scale_rmsnorm_cpu(const float* x, const float* y, const float* scale,
                                       const float* weight, float* out, float* xs,
                                       long long M, long long D, float eps);
/* strided variant: gate/up/out may have different row and column strides
   (consumes chunk views with zero copies) */
long long cfused_swiglu_strided_fwd_cpu(const float* gate, long long gs0, long long gs1,
                                        const float* up,  long long us0, long long us1,
                                        float* out, long long os0, long long M, long long D);
long long cfused_swiglu_strided_bwd_cpu(...);
/* fp16-weight GEMV/GEMM, three variants by output precision (see below) */
void gemv_fp16w_inference_cpu_fp32(const void* A, const void* W, void* out,
                                   long long M, long long N, long long K,
                                   long long lda, long long ldb, long long ldc);
```

| C symbol | Semantics |
|---|---|
| `cfused_rmsnorm_fwd_cpu` / `_bwd_cpu` | `(x+res)*rsqrt(mean((x+res)^2)+eps)*w`, fwd/bwd |
| `cfused_swiglu_fwd_cpu` / `_bwd_cpu` | `silu(gate)*up`, fwd/bwd |
| `cfused_add_scale_cpu` / `_inplace_cpu` | `x + scale*y` (in-place version saves another pass) |
| `cfused_add_scale_rmsnorm_cpu` | `RMSNorm(x + scale*y)` in one pass |
| `cfused_swiglu_strided_fwd_cpu` / `_bwd_cpu` | same, but row/col strides may differ => consumes chunk views, zero copies |
| `gemv_fp16w_inference_cpu_{fp32,bf16,fp16}` | fp16-weight GEMV/GEMM (**exported, not wired to Python** — see below) |

#### Argument contract (two easy traps)

- `M` is the **row count** (`B*T`) and `D` is the **last dimension**; `x` must be
  row-major with a contiguous `D`.
- `xs` is a **required** forward output of RMSNorm (`rsqrt(mean(x^2)+eps)`, length `M`)
  that the backward pass needs. Do not drop it, and do not store it again via
  `save_for_backward`.

**Why the strided variant exists**: in `F.silu(a) * b`, `a` and `b` are often chunks
viewed out of one larger tensor (e.g. after a fused QKV projection). The strided variant
consumes that view directly and copies nothing.

#### Two ways to use it from Python

```python
import fused_cpu                       # explicit calls; all four carry autograd
h = fused_cpu.fused_add_scale_rmsnorm(x, attn_out, self.ls1, self.ln1_w, eps=1e-6)

import enable_fused                    # one-liner monkey-patch onto model class methods
enable_fused.enable()                  # RMSNorm only: measured +5.0~8.0%
enable_fused.enable(block=True)        # plus residual+LayerScale: +5.5~7.1%
```
* The gain is **bandwidth**: ~0 on loads whose arithmetic intensity is far above the crossover
  (convolution-dominated UNets).
* `enable_fused` must run **before** model construction (it patches class methods); if the DLL
  lacks the `cfused_*` exports it raises `RuntimeError`, so rebuild first per
  `QUICKSTART_EN.md` section 2.
* Numerics: `max|delta| ~1e-7` against eager, `state_dict` keys unchanged => checkpoints interload.

#### NT store (non-temporal)

Wherever these kernels do a **large pure write** (8-bit dequantisation output,
`fused_add_scale`, `fused_swiglu`), they use `_mm256_stream_ps` when the conditions hold.

**Why**: a normal store triggers write-allocate (RFO — the target cache line is read in
before being written back), which adds a gratuitous third of the memory traffic. NT store
bypasses the cache and writes the line without reading it.

**Measured (`membw3.c`, pure AVX2, 48/192 MB footprint, 6 threads)**:

| kernel | normal store | NT store | ratio |
|---|---|---|---|
| copy | 13.40 GB/s | **25.40** | 1.90x |
| triad | 16.09 | **23.86** | 1.48x |

**The threshold is discovered at runtime — do not hard-code it**:

```c
use_nt = bnb_is_aligned_for_nt(out)                        /* 32-byte aligned */
      && (n * sizeof(T) >= bnb_nt_threshold_bytes());      /* output large enough */
```

```
output <= 1.0 MB : normal store wins (NT loses 0.69~0.73x) -- it evicts data still in use
output >= 4.2 MB : NT wins 2.0~3.1x
threshold derived from the RUNTIME L3 size (L3 varies between 8/12/32+ MB)
```

**Counter-example**: the optimizer's `p` write must **not** use NT.
That is a read-modify-write; the cache line was already read, so a normal store only marks
it dirty, while NT forces an eviction => **21% regression**.

#### `gemv_fp16w_inference_cpu_*`: exported, **not yet wired to Python**

**dev15 status**: still not wired to Python. Wiring it is three steps: ① define a `gemv_fp16w` op in `bitsandbytes/_ops.py` via `torch.library.define`; ② register a CPU kernel that calls `cgemv_fp16w_inference_cpu_{fp32,bf16,fp16}` through ctypes; ③ add the public API in `functional.py` plus a unit test. The C side (all three exports) is complete — only the Python wrapper is missing.

Three variants, one per output precision (`_fp32` / `_bf16` / `_fp16`).

**Purpose**: keep weights in fp16 and accumulate in fp32 — halve weight traffic while fp32
FMA throughput is unchanged. This is the **alternative** to the conclusion that "4-bit
inference is a net loss on AVX2-only CPUs": 4-bit needs unpack instructions, and with no
VNNI on AVX2 the unpack itself becomes the bottleneck. fp16 does not.

**Current status, stated plainly**:
```
C side      : implemented, exported (pythonInterface.cpp L886-904), compiled into the DLL.
Python side : NO call site (a repo-wide grep for `gemv_fp16w` hits only the C side)
=> today it is callable only from C/C++ or via ctypes; there is no `LinearFP16W`
   nn.Module wrapper yet. The minimal path to Python is a ctypes binding modelled on
   fused_cpu.py.
```
This note exists so nobody assumes it already works: **exported is not the same as wired up**.

#### Reproducing these numbers

```bat
py -3.11 scripts/test/test_fused_kernels.py        :: all four kernels checked against eager (fwd+bwd) + timing
py -3.11 scripts/bench/bench_fused_final.py         :: end to end (RMSNorm and residual both fused)
py -3.11 scripts/bench/bench_fused_e2e3.py          :: three wiring variants compared
py -3.11 scripts/bench/bench_l3_vs_swiglu.py        :: fused vs unfused, isolated
py -3.11 scripts/bench/bench_r5_threads.py          :: thread count (5 is optimal here; 6 is 5.9% SLOWER)
```

### 3.6 GDN integration into Transformers (gdn_cpu.py)

- In Transformers 5.15 the Qwen3-Next/3.5 GDN slow-path symbols are
  `torch_recurrent_gated_delta_rule` and `torch_chunk_gated_delta_rule`
  (not the older `fused_recurrent_gated_delta_rule`); the model forward queries
  these at runtime. `patch_transformers()` replaces all three.
- Semantics: the slow path multiplies query by `1/sqrt(K)` inside the function,
  while the fused kernel doesn't scale by default — the dispatch layer adds the
  scale; order changed to "L2 normalize first, then scale".
- Non-CPU tensors / non-GDN cases keep original behavior; varlen (`cu_seqlens`)
  unsupported → falls back to the original path.

### 3.7 EFST: MoE expert-specific fine-tuning (efst.py)

**Goal**: fine-tune MoE models on a pure-CPU / low-memory machine — train only the
selected experts (and optionally the router), freeze all other parameters. Frozen
parameters produce no gradients and use no optimizer state, directly compressing memory.

**Core mechanism**:
- `freeze_all` + `unfreeze_experts`: unfreeze only the experts in `expert_indices`
  (manually, or automatically via `collect_expert_usage` / `select_top_experts` using
  calibration data to pick the hottest `top_k`);
- `add_lora_to_experts`: inject LoRA into the selected experts, compressing trainable
  parameters to adapter level;
- auto-detects common expert structures (`experts` / `moe` / `block_sparse_moe`).

**Supported expert structures & note (measured)**:
- **Classic ModuleList/ModuleDict**: the expert container (e.g. `mlp.experts`) has its
  **children as the experts**, each an independent submodule → per-expert unfreeze + LoRA.
  Measured (8-expert model, top_k=3): `find_expert_groups` detects 8 experts, auto-selects
  the 3 hottest, **freezes the other 5**, trainable 34856→4872 (14%) with normal convergence.
- **3D-tensor experts**: see the dedicated section below (Qwen3Next/Qwen3.5).
- ⚠️ **Nested `gate`+`experts` custom block** (e.g. a `TinyMoEBlock` containing a `gate`
  and an `experts` ModuleList): `find_expert_groups` treats the **whole block** as the
  expert container and its `gate` + `experts` as **2 "experts"**, without expanding the
  `experts` ModuleList to its children. Standard MoE (`mlp.experts` = expert ModuleList)
  is unaffected; verified EFST works correctly on the standard structure.

**3D-tensor expert support (transformers 5.15+ Qwen3Next/Qwen3.5)**:
new-style MoE expert weights are a single `[num_experts, ...]` Parameter
(`Qwen3NextExperts`' `gate_up_proj` / `down_proj`), with no child submodules. EFST:
- **detect**: type name contains expert/moe and holds a 3D parameter → tensor expert group;
- **route usage**: count per token via the forward `top_k_index`, select hot experts by group;
- **row-wise unfreeze**: `split_3d_expert_params` splits the 3D tensor into a
  `ParameterList` (PyTorch requires_grad is per-parameter, so splitting is required to
  unfreeze per row), and swaps forward to a per-expert loop;
- **LoRA fallback**: tensor experts have no `nn.Linear` child module, so LoRA cannot be
  injected — with `lora=True`, tensor experts **fall back to directly unfreezing the
  selected rows** (classic experts still use LoRA);
- **note**: after splitting, `state_dict` keys change from `gate_up_proj` to
  `gate_up_proj.0`… — `apply_efst` first, then load the weights.

**Measured** (i5-10400, randomly initialized 3-layer Qwen3Next hybrid model):
3 tensor expert groups × 8 experts, top-2 selection → trainable 725,712 → 143,600
(19.8%), 60-step training loss -23% with normal convergence.

**Entry point**: `from efst import EFSTConfig, apply_efst`; use with
`bitsandbytes.gdn_cpu.patch_transformers()` + `bnb.optim.AdamW8bit(...)` (the 8-bit
optimizer allocates state only to trainable parameters).

### 3.8 iGPU (DirectML) block-level resident executor (gpu_scheduler.py, experimental)

**Motivation**: on machines with no dedicated VRAM (R5-4500U shares DDR4-2667 with the
CPU). Measured per access mode: streaming read ~25 GB/s, NT store ~22 GB/s, plain store
payload ~8.7 GB/s (~17 GB/s of real DRAM traffic once RFO is counted), copy ~25-26 GB/s both
directions (~12.5-13.1 GB/s one way). The 42.7 GB/s theoretical figure is a reference only and
is never used as a percentage denominator). There is no bandwidth slack to "schedule". The only viable form is
**fewer bytes moved + fewer syncs**: frozen base weights stay resident on the iGPU
(zero weight transfer per step), forward and backward run on the iGPU for the whole
step, and the device is synchronized once per step.

**Conclusion**:

| Form | Result |
|---|---|
| Per-operator scheduling (queue + drain per op) | ~2x slower — every `.to("cpu")/item()` in `torch_directml` is a **full queue drain (~10-15ms each)** |
| Pipelined 50× 2048² GEMMs (one sync at the end) | 294.5 GFLOPS vs CPU 226.7 = **1.30x** |
| Real Qwen-structure full chain, seq=128 (weights resident) | **1.35x** |
| Same chain, seq=512 | 0.70x (DML's `F.sdpa` is 3-7x slower than CPU at long sequences; the specialized `multi_head_attention` kernel needs a newer driver, unsupported on 27.20.11032) |

**Implementation notes** (`IgpuExecutor`, the engine behind `scripts/misc/train.py --igpu`):
- `prepare(tokens=)`: preconditions (DirectML available / all-fp32 / base memory within
  the adaptive cap / tokens per step ≤ `GPU_SCHED_MAX_TOKENS`, default 256 / a passing
  startup GEMM calibration); on success moves the whole model with `model.to(DML)` and
  builds CPU mirrors for trainable parameters; returns a reason on failure so the
  caller can fall back to pure CPU;
- `grad_to_cpu()`: copies trainable gradients to the CPU mirrors (for the bnb 8-bit
  optimizer) and clears the iGPU-side gradients — the only DML sync point in training;
- `weights_from_cpu()`: copies optimizer-updated weights back to the iGPU; both round
  trips are adapter-sized and negligible;
- the caller (scripts/misc/train.py) runs one `loss.item()` per step — the single queue drain point.

**Machine adaptivity (Intel UHD 630 etc., R8)**: iGPU compute varies hugely across
machines and fixed knobs cannot be reused as-is, so the executor adapts by default —
no per-machine tuning required:
- **the base-memory cap scales with total system RAM**: 16GB→7000MB, 12GB→5250MB,
  8GB→3500MB (`min(7000, RAM×7/16)`; the iGPU shares system memory and the DML runtime
  adds ~0.5-1GB, so small-RAM machines must tighten; explicit `--igpu_mem_mb` /
  `GPU_SCHED_MEM_MB` overrides);
- **a startup GEMM calibration** (`calibrate_gpu()`): a 2048² pipelined GEMM (best of
  two rounds, long warmup to let the iGPU reach clock — a single round measured ±0.1
  jitter) measures the iGPU/CPU throughput ratio; below `GPU_SCHED_CALIB_MIN`
  (default 1.10, `--igpu_min_gain 0` to skip) it falls back automatically and prints
  the measured value. The R5-4500U (Vega 6) steadies at 1.2-1.5x → enabled; UHD 630 is
  expected below the gate → automatic fallback, i.e. "turning on --igpu on a weak-iGPU
  machine is harmless; it simply does not engage". On a new machine run
  `python gpu_scheduler.py`: the last line prints the calibration value and verdict.

**CPU/iGPU asynchronous concurrency: technique works, training gain negative (R9,
closed)**: torch-directml uses a lazy execution model — kernels run only at the drain
(enqueue ~0.3ms; after 800ms of idle CPU the drain still needs the full execution
time), so plain "enqueue then compute on CPU" is inherently serial. The only form that
triggers true concurrency is a **background drain thread** (main thread enqueues +
background thread `.cpu()` drains + main thread computes on CPU concurrently; mixed
workload measured 1.32x, each side degraded ~1.6x by the shared DDR4 bandwidth). But
applied to training (micro-batch data parallel, half CPU half DML) it measured 0.83x
vs resident — on the R5-4500U the DML is faster than the CPU, so any batch fraction
given to the CPU lands on the critical path together with bandwidth contention; the
optimal assignment is everything on the DML (the resident executor). Enqueueing from
a non-main thread is racy (once hit a bare RuntimeError) and must not be relied on.
Probes: `jiaoben/igpu_async_probe.py` / `igpu_async_drain_probe.py`.

**Portable rule of thumb**: CPU/GPU concurrency only pays when the two devices are
**comparable in throughput** or the workload **naturally splits into each device's
strength**. If one is clearly faster (here DML ≈ 1.6× CPU), the optimal assignment is
**everything on the fast device** (the resident executor) — any "half CPU, half iGPU"
puts the slower half plus bandwidth contention on the critical path and is slower. For
any "fast primary + slow secondary" heterogeneous setup: measure the throughput ratio
first; if clearly >1 (e.g. 1.2~1.5×) don't offload to the slow device; only when ~1, or a
class of operators is naturally the slow device's strength, is async splitting worth it —
and then block-level / one-sync-per-step.

**Image-generation (SD) training does not use the iGPU (R8, direction closed)**: every
dominant SD UNet operator loses on DML — mainstream conv3×3 shapes 0.50-0.90x, S=1024
self-attention 0.14x (7x slower), projection GEMMs 0.38-0.65x (oneDNN's conv/small-GEMM
kernels are too strong on a 6-core AVX2 CPU for a weak iGPU to beat); torch-directml
and diffusers 0.40 additionally face a version wall (below), and the full-chain DML
backward crashes inside the plugin. Image-generation training stays pure-CPU (fp32).

**The torch-directml version wall (scripts/misc/torch241_compat.py)**: installing torch-directml
downgrades torch to 2.4.1 (its hard dependency), which breaks diffusers 0.40 at import
(string annotations in `infer_schema`, missing `flex_attention`, no `enable_gqa` in
`sdpa` — three incompatibilities). The project ships `scripts/misc/torch241_compat.py`, a runtime
shim (idempotent, skipped automatically on torch≥2.5); any environment with
torch-directml installed must import it before `diffusers` when running SD/image
scripts. Also note: on DML, changing `requires_grad` after `model.to(DML)` **silently
drops the autograd graph** — always set requires_grad before the move.

**Operator compatibility** (DML autograd matrix, each probe in its own process to avoid
queue-deadlock cascades): matmul / gelu / `F.softmax` / `F.rms_norm` / SDPA / causal
`masked_fill` / dropout / cat / slicing / RoPE / embedding lookup + backward — all fine;
- ⚠ `F.layer_norm` backward works only when the input is a leaf (fails when attached
  after a matmul) — hand-code `(x-μ)/√(σ²+ε)·γ+β` instead (relevant for GPT2-style
  models; Qwen-style RMSNorm is unaffected);
- ⚠ embedding backward falls back to CPU `index_add` (usable, with a perf warning);
- ⚠ a hand-rolled softmax using `max` backward hits the DML scatter limitation — use
  `F.softmax` instead.

**Limits**: quantized bases (QuantLinear etc.) and combinations with `--flash`
(disk_balancer) are unsupported; small models (H<1024) and long sequences (seq>256)
are in the negative-gain region — the executor refuses and falls back to pure CPU;
image-generation (SD) training is a proven negative-gain + environment-incompatible
direction and stays off the iGPU (see above).

**Device compatibility**: the executor uses the generic DirectML (D3D12) interface
and was measured on AMD Radeon(TM) Graphics (R5-4500U); Intel UHD 630 (i5-10400 etc.)
runs the same interface, but its iGPU is weaker relative to its CPU, so gains are
expected to be lower than the AMD machine. `prepare()` refuses to enable when it
detects a software adapter (Microsoft Basic Render Driver) and advises installing the
vendor graphics driver, and reports the device name via `iGPU_name()` (shown in
`description()`). Machine self-check entry: `py -3.11 gpu_scheduler.py` (prints the
device name and availability).

**The other route**: cross-platform OpenCL/CLBlast (3.9) does not use DirectML and exists to
measure what the iGPU can really do; the comparison of gains, limits and applicability windows
is in `TECH_REPORT_EN.md` 3.8 -- the two answer different questions.

---

### 3.9 iGPU backend (OpenCL/CLBlast): call convention, fp16, and the resident step

**Why a second path**: the DirectML executor (3.8) only runs on Windows and is limited by driver
operator coverage. OpenCL + CLBlast exists to measure what the iGPU can compute and how fast, without
depending on torch_directml.

**The column-major call convention (the core fix)**: CLBlast's C API interprets matrices column-major.
With a row-major mindset a cubic matrix accidentally works (transposing a cube leaves a cube), while
**non-cubic shapes return argument-validation errors** (-1011/-1015/-1016, not a crashing kernel). The
fix maps row-major "C = A @ B" onto one column-major Sgemm with zero copies -- only m/n and
lda/ldb/ldc change (the mapping is written out in QUICKSTART 4.11). This explains a whole round of
"CLBlast does not work on real shapes" that was really a wrong call.

**fp16 pure compute**: under the AMD driver the compiler does not emit packed f16 for `mad`, but the
ISA has `v_pk_add_f16`. An OpenCL kernel with unroll x4, 16-24 independent accumulators and worksize
98304 measures **1290 GFLOPS** (1.14x the GT 1030 theoretical 1127). GEMM is separate: fp16 GEMM peaks
at 1039 (0.92x), fp32 GEMM at 655 (0.58x) -- pure-compute peak is not GEMM peak.

**Device-resident training step**: the early version round-tripped per step (download y 47 ms, compute
the loss in torch 16 ms, transpose in numpy 32 ms, upload 4 ms) and the host glue ate the gain. The
resident version keeps y in its device buffer, one small kernel computes `d = y - target` and writes the
gradient together with its transpose, and a two-stage reduction sums `d^2`; the host sees a 4-byte loss
and the next batch.

**dev16 re-measurement (R5-4500U / gfx90c, same machine, drift reference 0.96x)**: 2048 wide,
CPU 239.2 ms -> device 96.8 ms (**2.47x**, per-step upload); 1024, 73.0 -> 31.3 ms (**2.33x**,
x/target resident); 512, 8.45 -> 8.79 ms (0.96x, resident, parity). Weights agree to 6.7e-05. The old
figures (1.50x / 1.35x / CPU ahead at 1.24x) came from the old harness, which had three problems:

1. **The batch gather sat inside the timed region but outside every phase**: `Xt[idx]` / `Yt[idx]` costs
   about 30 ms per step and both arms paid it, compressing the ratio towards 1. Gathering now happens
   before the timer starts.
2. **The transposes were scattered writes**: `gyT[n*B+b]` and `pT[k*N+n]` are one non-coalesced 4-byte
   store per element. `lossgrad` measured 21.8 ms, 2.4 ms without the transpose; a 16x16 tile brings it
   to 8.1 ms (bit-identical), and `adam` 27 -> 16.3 ms. The tile must be 16x16: this device reports
   **max_work_group_size = 256**, so 32x32 fails with `INVALID_WORK_GROUP_SIZE`.
3. **The loss reduction was a single serial workgroup**: 256 threads over 4.2M elements, about 22 ms,
   and it was not inside any phase timer. Two stages (512 partial sums, then one block) take 0.9 ms and
   the phases now add up to the step within 0.3 ms.

**Resident is not always faster**: at 2048 wide, per-step upload wins (96.8 ms vs 105.8-110.2 ms
resident) because CLBlast takes a slow path when `b_off` is non-zero -- that dW GEMM goes from 31 ms to
48 ms. At 1024 and below, resident wins.

**Three OpenCL traps that fast-fail the driver (`0xC0000409`, no exception, no stack)**: a buffer that was
never written and is then read by CLBlast (touch it with one `enqueue_copy` first); thousands of GEMMs
queued without `finish()` (one sync per phase is required); and a tile larger than
`max_work_group_size` (256 here).

**Why CPU+iGPU concurrency does not work**: the two share the 8 MB L3, and the CPU working set
evicts the iGPU's. Three CPU loads (single thread) against the idle-iGPU throughput: pure ALU spin
(working set 0) **1.03x**, `torch.mm` 256^3 (0.8 MB) **1.96x**, `torch.mm` 2048^3 (48 MB) **6.08x**.
=> a full-power, zero-memory load only costs the iGPU 3%, while a larger working set costs more --
**the mechanism is L3 sharing, not power arbitration** (power arbitration is a switch, cache
contention is a continuous knob).

**Limits**: script-level, not in the wheel; needs `pyopencl` and the CLBlast shared library; M=1 belongs
to the CPU, only M>=64 belongs to the iGPU.

### 3.10 The 4-bit optimizer kernel: block-wise 4-bit state + AVX2 packing

**Only the storage layer changes**: the 8-bit template already separates the AdamW math from the state
storage, so the 4-bit version replaces the storage only (`state1/state2` at 4 bits per element plus one
fp32 absmax per 256 elements). The code table is 16 symmetric levels, code 0 = -1, code 15 = +1.

**Two implementation details**: (1) packing must use `pshufb`, not saturating adds (`packus` saturates
negative values away and the state codes go silently wrong); (2) rounding is call-free -- two library
calls per parameter would eat the gain from moving half the bytes. The scalar reference is bit-identical
to an independent numpy implementation over 50 steps.

**Two speed regimes**: at 1M parameters 0.658 ms vs 1.682 ms for the 8-bit kernel (2.56x, the comparison
isolates state width); at >=64M parameters the gain drops to 1.74x (5 runs 1.69-1.81) -- the ratio of
state traffic to parameter/gradient traffic changes with size, so "2.63x" is a 1M-parameter number and
must not be extrapolated.

### 3.11 NF2/NF3: the packed N-bit format and choosing levels by measurement

**Packing**: n values of `bits` bits are written consecutively from the LSB into `ceil(n*bits/8)`
bytes; value k starts at bit `k*bits`, so **3-bit crosses byte boundaries** (2- and 4-bit do not).
Getting it wrong is silent, so the module ships a self-test that packs a known index sequence and reads
it back.

**Level choice comes from measurement**: on the 32x32 AR model NF beats uniform by 11% at 2 bits
(5.6206 vs 5.6354); at 3 bits NF leads by 0.0003 (inside noise), so 3-bit uses uniform and decoding
stays a multiply-add. Storage is `bits + 32/block`: at block=64 that is 2.5 bits/weight for 2-bit and
3.5 for 3-bit.

**Why not reuse the existing 8-bit index path**: the general path indexes an arbitrary code table with
8-bit indices, which **saves no storage**; saving storage requires narrowing the index width itself --
that is the reason both modules exist.

### 3.12 The AVX-512 backend: dispatch, guards, and why the build host must support it

**Code shape**: the hand-written AVX-512 kernels sit inside `#if defined(__AVX512F__)` and their entry
points are additionally guarded at run time by `if (has_avx512f())`; baseline functions are wrapped in
`#pragma GCC target("avx2,fma,no-avx512f")` so the compiler cannot emit EVEX-encoded instructions in
code that every CPU calls. `BNB_ENABLE_AVX512` in `CMakeLists.txt` defaults to OFF.

**Why the build host itself must be able to run AVX-512**: `-mavx512f` is a **per-translation-unit**
switch. Compiling it on the AVX2-only development machine produces a 330 KB library with 1861 zmm
instruction lines, and the self-test dies with `Illegal instruction (132)`; attributing the zmm lines
to functions shows the crash sites are not the hand-written kernels but the ordinary functions every
machine calls -- `dequantizeBlockwise4bit/8bitCpu`, `fused_rmsnorm_bwd_cpu`,
`optimizer_update_8bit_blockwise_cpu` -- all auto-vectorised. That is the physical reason the CMake
option requires a probe that actually runs on the build host.

**Numerics and dispatch are verified**: on a real AVX-512 machine five kernels are bit-identical to the
AVX2 build, and the AVX-512 library's own `has_avx512f_cpu()` returns True (the guard holds).

**Where the gain stops**: the hardware ceiling is real (on a full-width 512-bit CPU, fp32 2.02x and
BF16 dot product 2.71x), but today's AVX-512 kernels are all memory-bound (dequantise, optimizer state
update, 4-bit GEMV), so the measured kernel speedup is only 0.97-1.02x. **Capturing the peak requires
new compute-bound AVX-512 kernels (BF16 / VNNI / GEMM), not recompiling the existing ones with AVX-512
flags.**

**The dual library and its selection (implemented this round)**: the AVX-512 backend is built as a
separate `libbitsandbytes_cpu_avx512.*` artifact and shipped next to the AVX2 one. Before loading,
`bitsandbytes/_cpu_caps.py` asks torch (`get_cpu_capability()`), falling back to `/proc/cpuinfo` on
Linux; on Windows without torch the answer is "not supported" -- **refusing to load is always safe,
guessing wrong SIGILLs**. `cextension.LOADED_NATIVE_LIB` records the chosen path,
`gdn_cpu._candidate_paths()` uses the same query, and `bitsandbytes-cpu doctor` prints the decision.
`BNB_CPU_DISABLE_AVX512` / `BNB_CPU_FORCE_AVX512` are the override switches (the latter only on
hardware that really supports AVX-512). Build side: on Linux `build_linux.sh --avx512` emits both
.so files; on Windows `BNB_BUILD_AVX512=1` makes `build_manual.bat` emit the second DLL.

**The third artifact: generic (no AVX2)**. Runtime guards cannot substitute for "the binary
contains no AVX2 instructions": the regular build compiles the whole TU with `-mavx2 -mfma`, so the
compiler may emit AVX2/FMA anywhere, including in the scalar twins and the glue. `--generic` uses
`-march=x86-64 -DBNB_CPU_PORTABLE=1`: (1) the 31 `__AVX2__ || x86` guard regions become
`BNB_AVX2_CODE && ...` and are preprocessed out; (2) `has_avx2_cpu()` returns false; (3)
`cpu_gdn.cpp`'s `VO<true>` and `<true>` dispatch instantiations are not compiled, leaving the
scalar twins. The build asserts `objdump` shows 0 AVX instructions (measured here: 144 KB, **0
instructions**, portable selftest **5/5 PASS**). Selection is three-way: AVX-512 -> AVX2 -> generic
(`BNB_CPU_FORCE_GENERIC=1` forces generic).

**The build-flag portability contract (an incident found on real hardware, 2026-10-18)**: the AVX2
artifact must be built with **explicit** `-mavx2 -mfma -mf16c`, **never `-march=native`**. On an
AVX-512 build host, native means AVX-512, so the "AVX2 baseline" came out with **1204 zmm
instruction lines** -- that .so SIGILLs on AVX2 machines, and it is exactly the artifact shipped to
AVX2 users by default. Fix: `build_linux.sh` now pins explicit flags for code generation and
**asserts zmm == 0 after the build** (exit 3 otherwise); `avx512/dual_lib_e2e.sh` asserts the same.
Re-verified on this AVX2 build host: 0 / 1856 lines.

## 4. Memory strategy: why "quantized frozen layers" not "lower-precision weight storage"

| Scheme | Weight memory | 5-step time (1.7B + i5) | Verdict |
|---|---|---|---|
| fp32 (baseline) | 6.8 GB | 36.8 s | baseline |
| 8-bit quant + forward dequant | ~1.8 GB | 375 s (≈10×) | negative: per-layer conversion + quant peak memory → swap |
| bf16 storage + `.float()` | ~3.4 GB | 1058 s (≈29×) | negative: full-weight conversion every step |
| **fp32 + bounded activations + 8-bit optimizer** | — | baseline | **recommended** |

Conclusion: on AVX2 CPUs **do not** lower base-weight precision for training;
optimize via "bounded max_length/batch + 8-bit optimizer + (optional) frozen-layer
quantization". `gemm_8bit` enables "genuine 8-bit frozen layers with zero fp32
temporaries" (see §3.4).

---

## 5. Build & Testing

| Platform | Command | Artifact |
|---|---|---|
| Windows x86/x64 | `build_manual\build_manual.bat amd` (VS x64 terminal) | `bitsandbytes\bitsandbytes\libbitsandbytes_cpu.dll` |
| Linux x86_64/aarch64 | `bash build_linux.sh` | `bitsandbytes\libbitsandbytes_cpu.so` |

**Self-test** (no torch, kernel-level):
```
bash build_linux.sh --selftest
# or directly: clang/g++ -I csrc selftest_cpu.c csrc/cpu_ops.cpp csrc/cpu_gdn.cpp csrc/pythonInterface.cpp
# covers: quant roundtrip / gemm_8bit / 4-bit GEMV / 8-bit optimizer
```

Windows equivalent (MSVC has no `clang++ a.c` form -- see the script header):
```
build_manual\selftest_win.bat        REM run inside a VS x64 terminal; measured 4/4 PASS, exit code 0
```
It passes `/TP` (compile the `.c` as C++, matching what handing the file to `g++` does on
Linux) and `/we4556`, which promotes "intrinsic immediate out of range" from a warning to an
error -- exactly what GCC/Clang do by default. A clean build here is therefore real evidence
that the kernels port to gcc/clang, not a false pass.

**Full self-test** (requires torch):
```
python -m bitsandbytes.gdn_cpu    # should print "selftest PASSED"
python scripts/misc/stress_opt.py             # 210 combos, 0 failures (LLM-side regression)
```

---

## 6. Known Constraints & Issues

1. **bf16 disabled on AVX2**: bf16 GEMM is software-emulated by oneDNN; a single matmul
   >90 s (effectively hangs) — always use fp32 for training.
2. **gemm_8bit + linear code map**: the default `create_dynamic_map()` is nonlinear and
   can't be FMA-folded; for 8-bit quant pass `code=torch.arange(256)*(2/255)-1`.
3. **Line endings (LF vs CRLF) cross-compile**: `.gitattributes` forces **LF** for
   C/C++/sh (auto on clone). MSVC `cl` under the GBK codepage parsing LF sources with
   Chinese comments swallows the next line — **Windows build must add `/utf-8`** (already
   in `build_manual.bat`); Linux `g++` handles LF natively. LF + `/utf-8` = consistent &
   stable across platforms.
4. **8-bit optimizer state must be initialized**: before first use the state codes and
   absmax must be valid (zero state = absmax all 0), else NaN.
5. **4-bit GEMV ldb**: row stride of the packed B is `K/2`, not K.
6. **Non-AVX2 x86 (supported now: the generic artifact)**: `build_linux.sh --generic` emits
   `libbitsandbytes_cpu_generic.so` with all AVX2/FMA removed at compile time (the build asserts
   0 AVX instructions) and the loader is three-way: AVX-512 -> AVX2 -> generic; the portable
   selftest passes 5/5 and `BNB_CPU_FORCE_GENERIC=1` forces it. Dynamic validation on a real
   pre-AVX2 CPU is done with qemu-user (`-cpu Nehalem`, built into the e2e script, optional).
   NOTE: Windows ships only the AVX2 DLL for now. (History: the runtime half always existed --
   every AVX2 kernel is guarded by `has_avx2_cpu()` (CPUID+XGETBV), `cpu_gdn.cpp` has
   `VO<true>/VO<false>` twins, and `BNB_CPU_NO_AVX2=1` forces the scalar path (selftest 5/5).
   The binary-level guarantee did not exist because the regular build compiles the whole TU with
   `-mavx2 -mfma`; the generic artifact is what fixes that.)
7. **disk_balancer offloading host NTFS via 9P under WSL = serious risk (can disrupt the
   MFT — must exclude)**: on **WSL**, disk_balancer's **Linux branch (`detect_disks`)
   treats the host Windows **NTFS mounts (`/mnt/c`, `/mnt/d`, via the Microsoft **9P
   protocol**) as ordinary disks** and offloads cold params (SSD/HDD IO) to them. **9P
   (network-filesystem semantics) doing high-frequency read/write/delete against NTFS
   under high load / near memory exhaustion → the NTFS MFT metadata isn't flushed
   correctly through 9P → filesystem anomaly / data loss** (actual case: after i5 WSL
   image-gen high-load `--flash -a`, host D-drive had suspected MFT disruption, missing
   files, C-drive affected). **Root cause identified: disk_balancer's Linux branch did
   not exclude WSL's 9P/NTFS mounts.** **Fix: `detect_disks`/`_get_disk_io` must exclude
   `9p`/`fuse`/host-NTFS mounts** (fstype not `vfat`/`ntfs`/`9p`/`fuse`, mountpoint not
   `/mnt/[a-z]`), and **never offload cold params to host NTFS (`/mnt/c`, `/mnt/d`)**; in
   WSL, skip/degrade on 9P/fuse mounts (safer to do nothing). **If files already went
   missing**: ① stop all D-drive writes; ② run **read-only `chkdsk <drive>:` (without
   `/f`) first**; ③ **do not `chkdsk /f` or format** (marks recoverable data as lost);
   ④ back up any readable data first, run recovery tools (TestDisk/Recuva) from C-drive
   or another disk — never write to D.
8. **Qwen3 / Qwen3.5 training needs `transformers>=5.15.0` (otherwise CPU backward segfaults)**:
   measured: **`transformers 5.6.0` + torch 2.13+cpu on R5 (AVX2) causes `loss.backward()`
   on `Qwen3ForCausalLM` to hit `Windows fatal exception: access violation`** (forward is fine;
   **pure torch, not through bnb, segfaults the same way** — a transformers 5.6.0 Qwen3
   CPU-backward bug, **unrelated to the bnb DLL**). **Switching to `transformers==5.15.0`
   fixes backward.** → **Requirement: `pip install "transformers>=5.15.0"`.** Verification:
   `python tools/verify_train_release.py --model <local-model-dir>` (offline, tokenizer-free).
   Note: `llamafactory 0.9.5` conflicts with transformers>5.6.0; evaluate it separately if you
   also use llamafactory.
9. **AVX512 / AVX512-BF16 guards: all 5 sites are legitimate, 0 landmines — but one is very easy to read backwards.** Judged by reading the source itself, not the comments: ① `ops.py:20` `_has_avx512` is just a flag; ② `ops.py:29` registers `int8_linear_matmul` only under `if torch.__version__>=(2,6) and _has_avx512:` — this **avoids** falling into `torch._int_mm`'s **scalar fallback without AVX-512** (its own comment: much slower than fp32 matmul), so the guard points the right way; ③ `ops.py:153` `avx512_fallback = _has_avx512 and blocksize>=2048` is the **AVX512 implementation's own** precision fallback at large blocksizes ⇒ short-circuits on AVX2 and does not affect us; ④ `ops.py:253` `if has_avx512bf16():` now wraps **only the dynamic load of the HuggingFace `kernels-community` external kernel**, while `@register_kernel("bitsandbytes::gemv_4bit","cpu")` sits at `:268` at the **same indent as `:253` ⇒ registered unconditionally**; ⑤ `nn/modules.py:573`'s `support_avx512bf16_for_cpu` only decides whether `forward` performs `_convert_weight_packed_for_cpu` (an AVX512-BF16-specific packing), and **additionally requires `not self.training` and `x.requires_grad == False`** ⇒ **never triggers on the training path**. **★ The easiest one to invert**: in `backends/cpu/ops.py`, `gemm_4bit_forward_kernel = None` is the **first condition of `can_fuse`** (`gemm_4bit_forward_kernel is None`) ⇒ on an **AVX2 machine it IS None, which is what makes `can_fuse` able to be True and lets this fork's own fused kernel run** (see §3.5.1); with AVX512-BF16 plus the `kernels` package it is non-None and the external kernel is used instead. **⇒ that `= None` is the precondition for using the fused kernel, not "being forced onto a slow path".** **Also: two accidents that really happened but are NOT the same thing — do not conflate them**: ① §3.5's **fallback calling the wrong C symbols** (`gemv_4bit_inference_cpu_fp4/nf4_bf16` exist only in AVX512+BF16 builds ⇒ AttributeError on AVX2; and nf4 passing `data_type=0` ⇒ the kernel's early return ⇒ **all-zero output with no error**); ② `@register_kernel("bitsandbytes::gemv_4bit","cpu")` having been **wrapped entirely inside `if has_avx512bf16():`** ⇒ on AVX2 there was **no CPU registration at all**, silently falling through to the default backend's "dequantize + dense linear", measured at **12.3 ms vs 1.16 ms (10.6×)**. ② was fixed on **2026-09-22** (registration moved out of the guard, now unconditional); the pre-fix snapshot is kept at `backends/cpu/ops.py.bak_gemvfix`.
