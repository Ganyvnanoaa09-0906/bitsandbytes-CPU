## v0.50.2.dev17 (2027-01-01) — 2-bit σ-Lloyd–Max weights + mixed precision; 4-bit optimizer expansion; q3 training memory-lean; CPU 4-bit GEMV; Wan/TurboWan video

**2-bit weights: σ-Lloyd–Max quantiser + SD1.5 mixed precision** (script level, not in the wheel)

- `scripts/lib/quant_lm.py`: block=64 **RMS σ** scale + Gaussian Lloyd–Max levels
  (2-bit ±0.4528σ, ±1.5104σ; boundary ±0.9816σ), same 2.5 bits/weight; 3/4-bit tables included.
  Qwen3-1.7B linear relL2 0.55 → **0.35**; Hadamard adds only 0.338, an 8-dim VQ codebook is worse (0.59).
- 32×32 AR validation loss: σ-LM 2-bit 6.8419 vs fp32 6.9276 (**−0.086**, reproduced on a 2nd ckpt);
  uniform +0.093, NF +0.015. Quantised weight variance ×1.218 (not shrinkage) — why it lands below
  fp32 is not settled, don't call it free.
- SD1.5 512×512 mixed precision: **FFN 2-bit (148.7M) works** (MAE 14.48); **attention 4-bit +
  FFN 2-bit works** (MAE 27.55); attention 2-bit (stripes), all-linear 2-bit (noise) and the
  "other" time-embedding group (27.9M) at 4-bit (noise) break. Memory saved 0.55 GB / **0.87 GB**.
- `scripts/misc/eval_lm2bit_ar.py`, `scripts/misc/sd15_lm2bit.py`,
  `bench_results/2bit_lm.md`; TECH_REPORT §3.10.1, QUICKSTART §4.13 (ZH+EN).

**4-bit optimizer expansion** (CPU)

- `optim_bits=4` for the unified `bnb.optim` classes across all CPU families
  (AdamW/Adam, Lion, RMSprop, Adagrad, AdEMAMix, LAMB/LARS); state 1.031 B/param.
- AdamW4bit handles bf16/fp16 parameters.
- foreach C multi-tensor entry: 1000×1024 params 15.0 → 7.0 ms local (cloud A/B 1.18× over
  per-parameter); dropping 6 ctypes.cast per parameter took 15.0 → 9.7 ms first.
- configurable blocksize 64/128/256/512/1024 (`AdamW4bit(blocksize=...)`), state 1.125→1.008 B/param.
- state2 (v) now an unsigned 16-level map (code c → c/15, nonzero blocks clamped to 1..15):
  ~12% better relL2; **the on-disk state2 format changed — old 4-bit state dicts are incompatible**.
- Windows: export the 4-bit optimizer symbols in `export_avx512.def` / `export_generic.def`, and fix
  the unescaped `)` in the generic-build echo that made `BNB_BUILD_GENERIC=1` abort.

**q3 full-parameter training: codes become learnable — `quant_base` + `quant_dtype="q3"`, new `ste_mode`** (script level)

- Same q3 format as the stable `q3bit` (3 bytes / 8 weights + fp32 absmax per 64): `q3bit.QuantLinear3bit`
  stays "frozen base + LoRA"; `quant_base` + `quant_dtype="q3"` is the full-parameter training path
  (LSQ scales since dev16; dev17 adds learnable codes via `ste_mode`). Also brings the q3/q2
  `quant_base` support (`QuantLinearTrainable` q3/q2 branches, `train.py --quant_dtype q3|q2`,
  `test_quant_base_q3_train.py`) onto this branch.
- `QuantLinearTrainable(..., ste_mode=...)`: `latent` / `latent_fp16` (shadow weight + STE),
  `codes` (stochastic-rounding code steps from ∂L/∂w, no shadow), `codes_ef` (error feedback, fp16 residual).
  Default `None` = LSQ unchanged. One code step per element per call (clamped); `step_codes(lr)`,
  `refresh_codes()`, `training_state_bytes()`; `apply_method(..., skip_names=("lm_head",))` keeps lm_head fp32.
- q3 dequant now runs through a custom autograd Function (`_Q3DequantFn`, latent `_Q3SteFn`): analytic scale
  gradient, saves only wq+scale (without it a 1.3B model OOMs on the first training step, ~20 GB intermediates).
- ToyLM (296k, held-out eval, 3 seeds): 30 steps fp32 0.0055 / q3 LSQ 4.14 / **codes 0.0048** / codes_ef 0.0059 /
  latent 0.0065 / latent_fp16 0.0001; 100 steps fp32 0.0003 / codes 0.0010 / latent 0.0004 / LSQ 0.586.
  Second ToyLM (d=256, 3 layers, 1.64M, 50 steps): fp32 6.2e-6 / codes 7.5e-4 / codes_ef 1.1e-3 / LSQ 9.2e-2.
  Active bytes at 30 steps: fp32+AdamW 3.55 MB; codes 369 KB (1/9.6); codes_ef 926 KB; latent fp32 3.71 MB.
- Real models from models.7z (deepseek-coder-1.3b-base / qwen3.5-0.8B / qwen3-1.7B; fp32→q3, seq 32, 3 steps,
  AdamW 1e-4): q3 PTQ eval 5.5776 / 7.0369 / 10.6988 → **LSQ 3 steps 5.4777 / 6.7287 / 7.8372** (all improve).
  `codes`/`codes_ef` at code_lr 0.02 hurt pretrained models (deepseek eval 16.10 / 12.70; gradient-selected
  full-code-step flips overshoot — random flips of 39,502 codes only +0.004); `latent_fp16` with fp16 AdamW
  unstable on qwen3.5 (6.91→16.43); fp32 `latent` learns (train batch 7.30→0.29 in 3 steps) but needs fp32
  memory. → Use LSQ on pretrained models; codes modes are for from-scratch training.
- Tests/docs: `test_quant_base_q3_ste_unit.py`, `test_quant_base_q3_ste_train.py`, `q3_ste_matrix.py`,
  `test_q3_fullparam_real.py`, `q3_fullparam_scan.py`; `Q3_FULLPARAM_STE_TEST.md`, `Q3BIT_STABLE.md §9`.

**q3 training stability and speed (post-freeze follow-ups)**

- memory-lean autograd: `_Q3BaseLinearFn` (q3bit LoRA) and `_Q3TrainLinearFn` (quant_base LSQ) no longer
  save the dequantised fp32 weight for backward; they save only x/wq/scale and recompute the dequant in
  backward. Qwen3-8B q3bit LoRA: peak 9.2 GB, 41 s/step; q3 full-param now fits 15 GB.
- LSQ backward uses native `q3bit.dequantize_3bit` + analytic scale gradient `dw/dam = w/am`
  (Qwen3-8B full-param step 657 → 375 s); forward uses fused native `gemm_3bit` for in<=4096
  (8B 54 → 46 s/step, no fp32 weight materialisation).
- fix signed scale gradient: `w = am*(code/3.5 - 1)` is linear in `am`, so `dw/dam = w/am` for any sign;
  fall back to the code formula at `am == 0` (the old `clamp_min` broke negative am and could give NaN).
- q3bit GEMM: OpenMP thread pool + thread_local scratch, 4-accumulator dot + register-blocked transposed
  GEMM; ctypes-only GEMM smoke test. CPU fp16-weight GEMV wired to Python as `functional.gemv_fp16w`
  (with W dtype/rank/K validation); AVX2 one-state/two-state 4-bit optimizer kernels; AVX2 kernels drop
  their shape-guard scalar fallbacks; ARM64/gcc compile fixes.
- 4-bit AdEMAMix AVX2 fix (`1543bb75`): the 2-state vector path computed the plain Adam update and
  ignored `alpha` and the slow EMA `s3` (only the scalar tail was right). New regression test
  `test_optimizer_4bit_ademamix_avx2.py`; bf16 tolerance allows MSVC `/fp:fast` FMA-contraction
  boundary flips (500-step rel_rms plateaus 3.6e-3, state codes converge, no NaN; fp32 stays strict).
- CPU 4-bit M=1 GEMV: opt-in v4 (7-bit per-64 activation × byte-LUT integer dot; 1.05–2.1× per layer,
  ~10% end-to-end decode; per-layer rel RMS 1.2–1.5%) and v5 (Q12 weight LUT × Q15 activation,
  vpmaddwd; 1.6–1.8× on L3-friendly shapes; rel RMS ~1e-4) via `BNB_NF4_M1_V4=1` /
  `BNB_NF4_M1_V5=1`. Default stays v3 (A/B: v3 0.2946 / v4 0.2881 / v5 0.3090 s/token, within noise);
  kernel env is read per call for same-process A/B.

**Video on CPU: Wan2.1 / TurboWan (experimental, script level)**

- NF4 4-bit Wan2.1-1.3B base: CPU smoke of LoRA + AdamW4bit; real-data flow-matching LoRA steps
  (120 steps loss 0.550 → 0.320, 8-step MAE 4.51); save the LoRA adapter and compare sampling on/off
  (same seed); Wan2.1 VAE decoder `post_quant_conv` fix (the missing load made outputs blurry).
- TurboWan2.1-1.3B-480P 4-step rCM on CPU (NF4 base, no CFG): 480p 9f in 443 s; 5 s (81 frames)
  sampling 4703–4847 s + fresh-process VAE decode 1353–1357 s ≈ 1h44m → coherent elf video; seed
  stability over 3 seeds (content ok, style/motion vary); decode split from sampling (`SKIP_DECODE`,
  `wan_decode_latent.py`); 81f at 256² 1788.7 s (quality degrades at 256²). See `VIDEO_GUIDE.md`.

**Concurrency measurement (dev17, docs)**: independent-step CPU+iGPU measured 0.82–0.91× of iGPU alone —
CPU compute (not memory bandwidth) is the interference source (shared power budget); setting
`KMP_BLOCKTIME=0` / `OMP_WAIT_POLICY=PASSIVE` keeps CPU at ~0.12–0.17 cores during iGPU steps;
whole-model iGPU training smoke: 24 steps, median 1.127 s/step.

## v0.50.2.dev16 — the iGPU resident step, re-measured and made 1.6x faster (2026-12-13)

**The device-resident benchmark was measuring its own harness, and three kernels were
leaving 40 ms on the table.** Same machine (Ryzen 5 4500U / gfx90c / 6 CU), drift
reference 0.96x, correctness checked against the CPU arm every time (weights agree to
6.7e-05):

| layer | CPU | device | structure | speedup |
|---|---|---|---|---|
| 2048x2048, b=2048 | 239.2 ms | 96.8 ms | per-step upload | **2.47x** |
| 1024x1024, b=2048 | 73.0 ms | 31.3 ms | x/target resident | **2.33x** |
| 512x512, b=1024 | 8.45 ms | 8.79 ms | x/target resident | 0.96x (parity) |

The previously published figures were 1.50x / 1.35x / CPU-ahead-1.24x. What changed:

* **The batch gather moved out of the timed region.** `Xt[idx]` / `Yt[idx]` costs about
  30 ms per step at 2048 wide and sat inside the timer but outside every phase, so both
  arms paid it and the ratio collapsed towards 1.
* **The transposed writes became 16x16 tiles.** `gyT[n*B+b]` and `pT[k*N+n]` were one
  non-coalesced 4-byte store per element: `lossgrad` 21.8 ms -> 8.1 ms (bit-identical
  result), `adam` 27 ms -> 16.3 ms. The tile is 16x16 because this device reports
  `max_work_group_size = 256`; 32x32 fails with `INVALID_WORK_GROUP_SIZE`.
* **The loss reduction became two stages.** A single 256-thread workgroup over 4.2M
  elements took about 22 ms and was not inside any phase timer; 512 partial sums plus a
  finishing block take 0.9 ms, and the phase timers now add up to the step within 0.3 ms.

The resident path is not unconditionally better: at 2048 wide CLBlast's non-zero `b_off`
path turns that dW GEMM from 31 ms into 48 ms, so the script uses per-step upload for
wide layers and residency for narrow ones. `scripts/igpu/igpu_clblast_resident.py` now
runs both structures, prints the phase breakdown, and takes `STEP_COUNT` / `CLBLAST_DLL`
from the environment.

Also documented, because each one costs an afternoon: this AMD OpenCL driver **fast-fails
the process** (`0xC0000409`, no exception, no stack) on a buffer that was never written
before CLBlast reads it, and on thousands of GEMMs queued without `finish()`.

One candidate fix was measured and rejected: collapsing the four per-step host
synchronisations into one (enqueue everything, read the loss back a step later) came out
*slower* — 102.2 ms vs 99.9 ms at 2048 wide — so the step is not host-sync bound and the
per-phase sync stays.

**Also in dev16 (2026-12-16 .. 19): concurrency closed with numbers; q3 and q2 get a trainable path; OOBE fix.**

* **CPU + iGPU microbatch data-parallel: 1.03x -- not worth it on the R5-4500U.** 1024x1024 /
  batch 2048 / 10 steps, one process, 6 threads: CPU-only 75.9 ms/step (113 GFLOPS); CPU 6T
  plus an iGPU shard running concurrently 74.0 ms/step = **1.03x**; CPU 3T + iGPU 91.0 ms/step,
  17% slower than 3T CPU alone. The shard is transfer-dominated (4.2 MB of weights up, 8.4 MB
  out per step, dW still on the CPU), so the effective iGPU/CPU ratio is 0.57, not the 2.4x
  of a pure GEMM. The pure-GEMM ceiling does exist (A.19: the iGPU keeps 98.5% of its
  throughput under a 6-process CPU load), so the blocker is the dependency chain and the
  hand-off traffic, not L3.
* **The hand-off measurement that settles layer-by-layer pipelining.** One layer's 16.8 MB
  activation costs 4.12 ms down / 3.67 ms up (pageable host memory, ~4.3 GB/s); 32 layers is
  119 ms/step, more than the whole compute step (96.8 ms). And the copy **must** use its own
  command queue: queued behind the compute stream a D2H took 31.58 ms; on a separate queue
  3.93 ms. `scripts/igpu/igpu_handoff_cost.py` (E1) and `scripts/igpu/igpu_microbatch_split.py`
  (E2) reproduce both; `CONCURRENCY_DESIGN.md` has the derivations and the A.19 reconciliation
  (quote every GFLOPS with its shape, batch, whether transfers are included and the timing scope).
* **q3 gets a trainable path: `quant_dtype="q3"` in `QuantLinearTrainable`** (LSQ scales only,
  codes frozen): packed 3-bit blocks + per-block absmax, no codebook, no fp32 master.
  `train.py --method quant_base --quant_dtype q3`. Unit test: 48 KB -> 5.2 KB (89.1% saved),
  dequant matches q3bit to 1.5e-08, the scale gradient flows. 30-step smoke (ToyLM, 296K
  params): fp32 5.01 -> 0.008; q3 LSQ 5.01 -> 4.09 -- the memory win is real, but only the
  per-block scale learns (the codes are frozen), so quality is an open question.
  See Q3BIT_STABLE.md section 8.
* **`quant_base` also accepts `quant_dtype="q2"`** (NF2 2.5-bit codebook + LSQ absmax, the same
  QuantLinearTrainable path): 48 KB -> 3.8 KB (92.2% saved), dequant matches quant2bit to 0.
  ToyLM: 5.08 -> 3.97 at 30 steps, 0.0067 at 200 steps (q3 LSQ 0.0090, 8bit LSQ 0.0222, fp32 0.0002)
  -- so the "LSQ only learns the scale" limitation was a 30-step artefact. 2-bit stays experimental.
  On the real 32x32 AR (30.5M, val 4.25650): q2 PTQ 4.56842 (+0.3119), 4.45458 after 30 LSQ steps
  (recovers ~37% of the gap); 60 steps at bs 4 -> 4.44089 (+0.1844); weight memory -119.3 MB.

* **OOBE: quantize frozen layers by `requires_grad`, no layer names.** `sd_quant.apply_quant_frozen()`
  now quantizes only Linear/Conv2d whose parameters are frozen (`requires_grad=False`) and leaves
  trainable ones -- including PEFT-style `nn.Linear` wrappers with trainable LoRA params -- untouched
  in fp32. `exclude_names` remains optional for backward compatibility. A fully trainable model
  quantizes nothing and returns `(0, 0)`; `verbose=True` points at `AdamW8bit` / `AdamW4bit` instead.
  Docs: QUICKSTART section 4.1 (zh/en); stale path placeholders removed.
  Test: `scripts/test/test_quant_frozen_auto.py` (6 checks; ALL PASS n=1, n2=1, n3=1, n4=0).

* **OOBE (2): EFST no longer needs expert numbers or a forward lambda.** `collect_expert_usage()`
  now feeds a Mapping batch as `model(**batch)` when `calibration_forward_fn` is omitted, so the
  auto `top_k` path needs only `EFSTConfig(top_k=2, calibration_dataloader=loader, ...)`.
  QUICKSTART section 4.7 (zh/en) now leads with auto-selection and demotes manual `expert_indices`
  to advanced use. New test `scripts/test/test_efst_dictbatch.py` (auto top-2
  `{'moe.experts': ['0','3']}`, trainable 34856 -> 8384; manual path still works); existing
  `test_efst_full` 5/5 and `test_efst_regressions` PASSED; check_docs PASS.

* **The DirectML (DML) path is removed; OpenCL/CLBlast is the only iGPU route.** Deleted 13 files
  (scripts/lib/gpu_scheduler.py, scripts/lib/infer_backend.py, scripts/bench/bench_dml.py, the
  bench_igpu_* benches, ...) and the `--igpu*` / `--infer-device` branches in train.py and the
  latent-diffusion scripts. QUICKSTART section 4.8 is gone and later sections are renumbered;
  README / TECH_REPORT / TECHNICAL_GUIDE cross-references updated.

* **4-bit optimizer families beyond AdamW.** New `bitsandbytes/optim/blockwise4bit.py`:
  `Lion4bit`, `SGD4bit` (momentum), `RMSprop4bit`, `Adagrad4bit`, `AdEMAMix4bit`, sharing the 4-bit
  blockwise packing (16 levels, 256-absmax) and the native `coptimizer_update_4bit_blockwise_cpu`
  kernel (optimizer_id 1..5; torch fallback mirrors the kernel formula). State: one-state
  families ~0.52 B/param (n=1000 -> 516 B), AdEMAMix4bit ~1.54 B/param (1548 B). Test
  `scripts/test/test_optim4bit_families.py` (native == torch max|dp| = 0.0, 5 families, loss all
  decrease; AdamW4bit regression OK). QUICKSTART section 4.11 (zh/en) now leads with the family.

* **Muon4bit: a 4-bit momentum buffer for Muon.** New `bitsandbytes/optim/muon4bit.py` -- pure-torch
  `Muon4bit` (+ `zeropower_via_newtonschulz5`) mirroring the fp32 Muon semantics (lr .02, mom .95,
  ns 5, wd 0). Only the momentum buffer uses the 4-bit block layout: ~0.52 B/param (33792 vs
  262144 B = 7.76x less state). Newton-Schulz amplifies rounding: 20-step drift 11.7% vs fp32
  Muon, loss within 2.8% at 200 steps. `train_ar_v2.py --optimizer muon4bit`; test
  `scripts/test/test_muon4bit.py` ALL PASS; QUICKSTART section 4.11 (zh/en).

* **QUICKSTART gets a video-generation entry (section 4.14, zh/en).** AnimateDiff 5D inference
  (`python scripts/lib/video_e2e.py smoke --profile infer`) and the training smoke
  (`python scripts/train/train_diffusion.py --video_selftest --method animatediff_lora`), with the
  status labels (inference verified; training loop-verified only, no learned-motion evidence yet)
  and the three mandatory traps; points at VIDEO_GUIDE.md. Also closed the section-number gap left
  by the DML removal (AVX-512 is 4.13 again).

* **G3: can a video LoRA learn *motion*? Tested and (so far) no.** Training windows are 3x less
  dynamic than base AnimateDiff generation (pixel MAD 6.06 vs 18.11), so the old "motion must stay
  >=90% of base" criterion had no data basis. A hi/lo motion-subset dose-response (86 windows each,
  decoded MAD 8.56 vs 3.86; temporal rank4 LoRA, 150 steps each) gave hi-lo MAD = +1.63, +0.71,
  -0.82, -2.16 over 4 seeds (mean -0.16): no effect. Both LoRAs sit ~12% below base. See
  VIDEO_GUIDE.md section 2.4 and TECH_REPORT A.190.

* **iGPU single-layer speedups are load-sensitive: 2.47x is the best recorded run.** Two clean
  re-measures gave 1.77x / 2.08x / 0.68x and 2.06x / 1.96x / 0.78x for the 2048 / 1024 / 512 wide
  layers (the 512 case loses to CPU), with the CPU reference itself drifting up to 1.14x between
  runs. On battery the iGPU slows ~2x (2048-wide 1.21x) while CPU slows less, so **measure on AC
  only**. The QUICKSTART section 4.10 carries the caveat; do not compare single-layer numbers
  across machine states.

* **Not in dev16 (deferred to dev17): CPU+iGPU concurrent training, and whole-model device
  residency.** The microbatch split closed as a negative result (1.03x, see above); whole-model
  device residency (the iGPU running the whole step, not just one layer) has not been done.

## v0.50.2.dev15 — Termux / Android ARM64 is a supported target (2026-12-06)

**Termux support is now verified on real hardware, and it covers the new 3-bit kernels.**

`build_termux.sh` was previously written but only exercised on a desktop-class ARM
board. It has now been built **on a phone** (Huawei nova 5i Pro, Kirin 810, 8 cores,
Android 10, Termux, clang 21.1.8) and the full torch-free C self-test passes there:

```
[REFERENCE BUILD — nova 5i Pro / Kirin 810 / Android 10 / Termux / clang 21.1.8]
  [2/5] 探测编译器能力 ... [NEON] 采用 -mcpu=native（探测通过）  [OpenMP] 可用
  [3/5] 编译 libbitsandbytes_cpu.so ... -> bitsandbytes/libbitsandbytes_cpu.so (1.2M)
  [4/5] 导出符号抽查 ... 5/5 OK ｜ CPU 相关符号总数: 24
  [5/5] C 层自检 ...
    [PASS] quantize_blockwise 8bit 往返误差 <0.6%
    [PASS] gemm_8bit 前向误差 <1%
    [PASS] gemv_4bit nf4 输出有限且非全零
    [PASS] AdamW8bit 单步更新有限且有效
    [PASS] 向量分派(bs=64)与标量(bs=32)结果逐位一致
    [PASS] 3-bit dequant 向量路径与标量参考一致
    [PASS] 2-bit dequant 向量路径与标量参考一致
    [PASS] transposed fused 3-bit GEMM 与标量参考一致
    [PASS] fused 3-bit dequant+GEMM 与标量参考一致
  === 汇总: 0 失败 / 9 项 ===
```

#### What this release adds

* **Termux is a first-class build target for the *whole* kernel set**, including the
  3-bit (`q3bit`) and 2-bit kernels that were previously only exercised on x86-64 and
  aarch64 Linux. No kernel is disabled or stubbed out on Android.
* `build_termux.sh` self-test list grew from 5 to **9** checks on this pass (vector vs
  scalar bit-parity plus the four 3-bit/fused-GEMM paths), matching `build_linux.sh`.
* The script's post-run summary now states the two real constraints for Python-side work
  on Termux, so nobody re-discovers them the hard way:
  * Termux has **no official aarch64 PyTorch wheel**; the community port (2.11.0,
    ~35 MB download / ~266 MB installed) works;
  * `build_termux.sh` links **libomp statically** while PyTorch ships its own OpenMP,
    so loading both in one process aborts with OpenMP `Error #15`. **Run the `.so` check
    and the `import torch` check in separate processes** (`termux_check.py` /
    `torch_part.py`). `KMP_DUPLICATE_LIB_OK=TRUE` suppresses the abort but the OpenMP
    documentation explicitly allows silently wrong results under it, so it must not be
    used for numerical correctness tests.

#### Aligned with upstream (2026-12-03)

* **Minimum PyTorch raised to 2.6**, matching upstream bitsandbytes main (PR #2171), which
  removed its own `<2.6` compatibility paths on the same day. The package **warns instead of
  failing** on 2.4/2.5 — those versions still import and run, but they are no longer part of the
  tested matrix, and a pinned environment keeps working. Stated in the README, QUICKSTART
  (ZH/EN), the install section and `bitsandbytes-cpu help` (which regenerates `API_REFERENCE*`).
* **Positioning stated explicitly** in the repository README (§ *Why this fork*): upstream now
  optimises CPU *operators* (1.1–20× on blockwise quantise/dequantise since 0.50.0) and ships
  CPU optimizers, so "it runs on CPU" is no longer by itself a differentiator. This fork's
  moat is the *training stack* — fused GDN / RMSNorm / SwiGLU, **3-bit frozen base + LoRA
  (stable)**, the **4-bit optimizer** (1.031 B/param), the disk balancer and the concurrency
  planner — plus the experimental CPU-side cross-machine stage link and the Termux/Android
  target. Written down so the claim stays honest as upstream closes the operator gap.

#### Not in this release

* **Rivet** (cross-machine pipeline/stage transport; previously described as a CPU-side "NVLink", renamed because NVLink is NVIDIA hardware while this is a plain-NIC link) is still under test and
  is deliberately held back. It will land after validation on the two-machine bench
  (laptop + desktop). Nothing in this release depends on it.

#### Repository hygiene

The GitHub repository now ships only the product (package sources, long-form docs,
reproducible tools) instead of being mixed with working material:

* **89 process artifacts removed from git** (kept on disk): session reports and
  hand-off briefs (`SESSION_REPORT.md`, `FOR_DOUBAO.md`, `CURRENT_STATUS.md`,
  `PROJECT_CODE_REVIEW.md`, `REPORT_clean_ar_clip.md`, `PRETRAIN_RUN2.md`), findings
  memos (`SPEED_FINDINGS.md`, `LOOP_VERDICT.md`, `BOS_FIX.md`, `BNB_PATH_TRAP.md`,
  `DATA_REPORT.md`, `POOL_STATUS.md`, `EFST_README.md`), and one-off probe
  scripts/logs at the repository root (`*.ps1`, `*.cpp`, `*.cl`, `clean_*.txt`,
  `h3_*.txt`, `q[1-4]_*.txt`, `*.bak`, experiment JSON, …).
* The internal memos are **archived outside the repository** (`research/repo_notes/`)
  so nothing is lost; `.gitignore` gained named rules so they cannot silently return.
* **Missing files were added back to git** while reviewing the index — they were
  referenced by shipped material but not tracked: `scripts/test/test_q3bit_formal.py`
  (the "formal regression suite" this changelog cites), `scripts/test/_fqkv_child.py`
  (imported by the tracked `test_fuse_qkv.py`), and the docs `Q3BIT_STABLE.md`,
  `TERMUX.md`, `TERMUX_EN.md`.
* **A duplicate `docs_cpu/` directory was merged away.** The repository root carried a
  second, stale copy of the docs (dated 2026-10-28) next to the maintained
  `bitsandbytes/docs_cpu/`. Its three unique files — `DISASTER_RECOVERY.md`,
  `DISASTER_RECOVERY_EN.md`, `SCRIPT_MAP.md` — moved into `bitsandbytes/docs_cpu/`, the
  two tools that read `SCRIPT_MAP.md` were repointed, and the stale copies were archived
  outside the repository. Docs now have exactly one home, matching every link in the
  READMEs; the docs gate (`check_docs.py`) passes on the merged directory.
* No local file was deleted; only the index changed. Repository root now has 18
  tracked entries (product + docs + build/self-test scripts) instead of 103, and the
  tracked-file count went from 1927 to 1843.

## v0.50.2.dev14 — CPU backend — q3bit promoted to stable (2026-12-03)

#### Changes
* `bitsandbytes.q3bit` (3-bit frozen base + LoRA) is now **stable**: the public API is
  frozen and backed by a formal regression suite (`scripts/test/test_q3bit_formal.py`).
* Verification performed:
  * storage ratio **10.94%** of fp32 (0.4375 B/weight);
  * native vs pure-torch parity <= 4e-7; fused GEMM vs dequantise+matmul <= 4e-7;
  * LoRA-A / LoRA-B / input gradients **bit-identical** to a dequantised reference;
  * 30-step convergence test on a quantised model;
  * real-weight reconstruction error 0.218–0.272 relative L2 (theory: ~0.22);
  * Linux: `build_linux.sh` produces `libbitsandbytes_cpu.so` exporting all four 3-bit
    kernels, and the C-level selftest passes 9/9.
* 2-bit stays **experimental**.
* Docs: `docs_cpu/API_REFERENCE{,_EN}.md` section retitled from "(experimental)" to "(stable)".

### v0.45.1

#### Improvements:

* Compatibility for `triton>=3.2.0`
* Moved package configuration to `pyproject.toml`
* Build system: initial support for NVIDIA Blackwell B100 GPUs, RTX 50 Blackwell series GPUs and Jetson Thor Blackwell.
  * Note: Binaries built for these platforms are not included in this release. They will be included in future releases upon the availability of the upcoming CUDA Toolkit 12.7 and 12.8.

#### Bug Fixes:
* Packaging: wheels will no longer include unit tests. (#1478)

#### Dependencies:
* Sets the minimum PyTorch version to 2.0.0.

### 0.45.0

This is a significant release, bringing support for LLM.int8() to NVIDIA Hopper GPUs such as the H100.

As part of the compatibility enhancements, we've rebuilt much of the LLM.int8() code in order to simplify for future compatibility and maintenance. We no longer use the col32 or architecture-specific tensor layout formats while maintaining backwards compatibility. We additionally bring performance improvements targeted for inference scenarios.

#### Performance Improvements
This release includes broad performance improvements for a wide variety of inference scenarios. See [this X thread](https://x.com/Tim_Dettmers/status/1864706051171287069) for a detailed explanation.

#### Breaking Changes
🤗[PEFT](https://github.com/huggingface/peft) users wishing to merge adapters with 8-bit weights will need to upgrade to `peft>=0.14.0`.

#### Packaging Improvements
* The size of our wheel has been reduced by ~43.5% from 122.4 MB to 69.1 MB! This results in an on-disk size decrease from ~396MB to ~224MB.
* Binaries built with CUDA Toolkit 12.6.2 are now included in the PyPI distribution.
* The CUDA 12.5.0 build has been updated to CUDA Toolkit 12.5.1.


#### Deprecations
* A number of public API functions have been marked for deprecation and will emit `FutureWarning` when used. These functions will become unavailable in future releases. This should have minimal impact on most end-users.
* The k-bit quantization features are deprecated in favor of blockwise quantization. For all optimizers, using `block_wise=False` is not recommended and support will be removed in a future release.
* As part of the refactoring process, we've implemented many new 8bit operations. These operations no longer use specialized data layouts.

#### Full Changelog

* refine docs for multi-backend alpha release by @Titus-von-Koeller in #1380
* README: Replace special Unicode text symbols with regular characters by @akx in #1385
* Update CI tools & fix typos by @akx in #1386
* Fix invalid escape sequence warning in Python 3.12 by @oshiteku in #1420
* [Build] Add CUDA 12.6.2 build; update 12.5.0 to 12.5.1 by @matthewdouglas in #1431
* LLM.int8() Refactoring: Part 1 by @matthewdouglas in #1401

### 0.44.1

#### Bug fixes:
* Fix optimizer support for Python <= 3.9 by @matthewdouglas in #1379

### 0.44.0

#### New: AdEMAMix Optimizer
The [AdEMAMix](https://hf.co/papers/2409.03137) optimizer is a modification to AdamW which proposes tracking two EMAs to better leverage past gradients. This allows for faster convergence with less training data and improved resistance to forgetting.

We've implemented 8bit and paged variations: `AdEMAMix`, `AdEMAMix8bit`, `PagedAdEMAMix`, and `PagedAdEMAMix8bit`. These can be used with a similar API to existing optimizers.

#### Improvements:
* **8-bit Optimizers**: The block size for all 8-bit optimizers has been reduced from 2048 to 256 in this release. This is a change from the original implementation proposed in [the paper](https://hf.co/papers/2110.02861) which improves accuracy.
* **CUDA Graphs support**: A fix to enable [CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) capture of kernel functions was made in #1330. This allows for performance improvements with inference frameworks like vLLM. Thanks @jeejeelee!

#### Full Changelog:
* Embedding4bit and Embedding8bit implementation by @galqiwi in #1292
* Bugfix: Load correct nocublaslt library variant when BNB_CUDA_VERSION override is set by @matthewdouglas in #1318
* Enable certain CUDA kernels to accept specified cuda stream by @jeejeelee in #1330
* Initial support for ppc64le by @mgiessing in #1316
* Cuda source cleanup , refactor and fixes by @abhilash1910 in #1328
* Update for VS2022 17.11 compatibility with CUDA < 12.4 by @matthewdouglas in #1341
* Bump the minor-patch group with 3 updates by @dependabot in #1362
* Update matplotlib requirement from ~=3.9.1 to ~=3.9.2 in the major group by @dependabot in #1361
* docs: add internal reference to multi-backend guide by @Titus-von-Koeller in #1352
* Add move_to_device kwarg to the optimizer's load_state_dict by @koute in #1344
* Add AdEMAMix optimizer by @matthewdouglas in #1360
* Change 8bit optimizer blocksize 2048->256; additional bf16 support by @matthewdouglas in #1365

### 0.43.3

#### Improvements:

- FSDP: Enable loading prequantized weights with bf16/fp16/fp32 quant_storage
    - Background: This update, linked to [Transformer PR #32276](https://github.com/huggingface/transformers/pull/32276), allows loading prequantized weights with alternative storage formats. Metadata is tracked similarly to `Params4bit.__new__` post PR #970. It supports models exported with non-default `quant_storage`, such as [this NF4 model with BF16 storage](https://huggingface.co/hugging-quants/Meta-Llama-3.1-405B-BNB-NF4-BF16).
    - Special thanks to @winglian and @matthewdouglas for enabling FSDP+QLoRA finetuning of Llama 3.1 405B on a single 8xH100 or 8xA100 node with as little as 256GB system RAM.


### 0.43.2

This release is quite significant as the QLoRA bug fix big implications for higher `seqlen` and batch sizes.

For each sequence (i.e. batch size increase of one) we expect memory savings of:
- 405B: 39GB for `seqlen=1024`, and 4888GB for `seqlen=128,00`
- 70B: 10.1GB for `seqlen=1024` and  1258GB for `seqlen=128,00`

This was due to activations being unnecessary for frozen parameters, yet the memory for them was still erroneously allocated due to the now fixed bug.

#### Improvements:

- docs: FSDP+QLoRA and CPU install guide (#1211 #1227, thanks @stevhliu)
- Add CUDA 12.5 and update 12.4 builds (#1284)

#### Bug Fixes

- 4bit getstate and 8bit deepcopy (#1230 #1231, thanks @BenjaminBossan)
- missing optimizers in `str2optimizer32bit` (#1222, thanks @EtienneDosSantos)
- CUDA 12.5 build issue (#1273, thanks @HennerM)
- fix for min_8bit_size functionality in Optimizer base classes (#1286, thanks @Edenzzzz)
- QLoRA mem bug (#1270, thanks @Ther-nullptr)
- tests for cpu only platforms (#1259, thanks @galqiwi)
- restoration of quant_storage for CPU offloading (#1279)
- optim update error with non-contiguous grads/params (deepspeed) (#1187)

### 0.43.1

#### Improvements:

- Improved the serialization format for 8-bit weights; this change is fully backwards compatible. (#1164, thanks to @younesbelkada for the contributions and @akx for the review).
- Added CUDA 12.4 support to the Linux x86-64 build workflow, expanding the library's compatibility with the latest CUDA versions. (#1171, kudos to @matthewdouglas for this addition).
- Docs enhancement: Improved the instructions for installing the library from source. (#1149, special thanks to @stevhliu for the enhancements).

#### Bug Fixes

- Fix 4bit quantization with blocksize = 4096, where an illegal memory access was encountered. (#1160, thanks @matthewdouglas for fixing and @YLGH for reporting)

#### Internal Improvements:

- Tests: improve memory usage (#1147, thanks @matthewdouglas)
- Add CUDA 12.4 to docs/install helper (#1136, thanks @matthewdouglas)
- Minor type/doc fixes (#1128, thanks @akx)
- Reformat Python code with Ruff (#1081, thanks @akx)
- Rework of CUDA/native-library setup and diagnostics (#1041, thanks @akx)

### 0.43.0

#### Improvements and New Features:

- QLoRA + FSDP official support is now live! https://github.com/TimDettmers/bitsandbytes/pull/970 by @warner-benjamin and team - with FSDP you can train very large models (70b scale) on multiple 24GB consumer-type GPUs. See https://www.answer.ai/posts/2024-03-06-fsdp-qlora.html for more details.
- Introduced improvements to the CI process for enhanced performance and efficiency during builds, specifically enabling more effective cross-compilation on Linux platforms. This was accomplished by deprecating Make and migrating to Cmake, as well as implementing new corresponding workflows. Huge thanks go to @wkpark, @rickardp, @matthewdouglas and @younesbelkada; #1055, #1050, #1111.
- Windows should be officially supported in bitsandbytes if you install the library from source. See: https://huggingface.co/docs/bitsandbytes/main/en/index for more details
- Updated installation instructions to provide more comprehensive guidance for users. This includes clearer explanations and additional tips for various setup scenarios, making the library more accessible to a broader audience (@rickardp, #1047).
- Enhanced the library's compatibility and setup process, including fixes for CPU-only installations and improvements in CUDA setup error messaging. This effort aims to streamline the installation process and improve user experience across different platforms and setups (@wkpark, @akx, #1038, #996, #1012).
- Setup a new documentation at https://huggingface.co/docs/bitsandbytes/main with extensive new sections and content to help users better understand and utilize the library. Especially notable are the new API docs. (big thanks to @stevhliu and @mishig25 from HuggingFace #1012). The API docs have been also addressed in #1075.

#### Bug Fixes:

- Addressed a race condition in kEstimateQuantiles, enhancing the reliability of quantile estimation in concurrent environments (@pnunna93, #1061).
- Fixed various minor issues, including typos in code comments and documentation, to improve code clarity and prevent potential confusion (@Brian Vaughan, #1063).

#### Backwards Compatibility

- After upgrading from `v0.42` to `v0.43`, when using 4bit quantization, models may generate slightly different outputs (approximately up to the 2nd decimal place) due to a fix in the code. For anyone interested in the details, [see this comment](https://github.com/TimDettmers/bitsandbytes/discussions/1094#discussioncomment-8984069).

#### Internal and Build System Enhancements:

- Implemented several enhancements to the internal and build systems, including adjustments to the CI workflows, portability improvements, and build artifact management. These changes contribute to a more robust and flexible development process, ensuring the library's ongoing quality and maintainability (@rickardp, @akx, @wkpark, @matthewdouglas; #949, #1053, #1045, #1037).

#### Contributors:

This release is made possible thanks to the many active contributors that submitted PRs and many others who contributed to discussions, reviews, and testing. Your efforts greatly enhance the library's quality and user experience. It's truly inspiring to work with such a dedicated and competent group of volunteers and professionals!

We give a special thanks to @TimDettmers for managing to find a little bit of time for valuable consultations on critical topics, despite preparing for and touring the states applying for professor positions. We wish him the utmost success!

We also extend our gratitude to the broader community for your continued support, feedback, and engagement, which play a crucial role in driving the library's development forward.

### 0.42.0

Features:

- 4-bit serialization now supported. This enables 4-bit load/store. Thank you @poedator #753
- the bitsandbytes library now has a version attribute: `bitsandbytes.__version__` @rasbt #710

Bug fixes:

- Fixed bugs in dynamic exponent data type creation. Thank you @RossM, @KohakuBlueleaf, @ArrowM #659 #227 #262 #152
- Fixed an issue where 4-bit serialization would fail for layers without double quantization #868. Thank you, @poedator
- Fixed an issue where calling .to() or .cuda() on a 4-bit layer twice would result in an error #867. Thank you, @jph00
- Fixed a bug where a missing access permission in a path searched for CUDA would lead to an error @osma #677
- Fixed a bug where the GOOGLE_VM_CONFIG_LOCK_FILE variable could cause errors in colab environments @akrentsel @xaptronic #715 #883 #622
- Fixed a bug where kgetColRowStats (LLM.int8()) would fail for certain dimensions @LucQueen @905
- Fixed a bug where the adjusted regular Embedding layer was not available via bnb.nn.Embedding @neel04 #563
- Fixed added missing scipy requirement @dulalbert #525

### 0.41.3

Bug fixes:

- Fixed an issue where 4-bit serialization would fail for layers without double quantization #868. Thank you, @poedator
- Fixed an issue where calling .to() or .cuda() on a 4-bit layer twice would result in an error #867. Thank you, @jph00

### 0.41.2

Feature:

- 4-bit serialization now supported. This enables 4-bit load/store. Thank you @poedator #753

### 0.41.1

Bug fixes:

- Fixed bugs in dynamic exponent data type creation. Thank you @RossM, @KohakuBlueleaf, @ArrowM #659 #227 #262 #152

### 0.41.0

Features:

- Added precompiled CUDA 11.8 binaries to support H100 GPUs without compilation #571
- CUDA SETUP now no longer looks for libcuda and libcudart and relies PyTorch CUDA libraries. To manually override this behavior see: how_to_use_nonpytorch_cuda.md. Thank you @rapsealk

Bug fixes:

- Fixed a bug where the default type of absmax was undefined which leads to errors if the default type is different than torch.float32. # 553
- Fixed a missing scipy dependency in requirements.txt. #544
- Fixed a bug, where a view operation could cause an error in 8-bit layers.
- Fixed a bug where CPU bitsandbytes would during the import. #593 Thank you @bilelomrani
- Fixed a but where a non-existent LD_LIBRARY_PATH variable led to a failure in python -m bitsandbytes #588
- Removed outdated get_cuda_lib_handle calls that lead to errors. #595 Thank you @ihsanturk
- Fixed bug where read-permission was assumed for a file. #497
- Fixed a bug where prefetchAsync lead to errors on GPUs that do not support unified memory but not prefetching (Maxwell, SM52). #470 #451 #453 #477 Thank you @jllllll and @stoperro

Documentation:

- Improved documentation for GPUs that do not support 8-bit matmul. #529
- Added description and pointers for the NF4 data type. #543

User experience:

- Improved handling of default compute_dtype for Linear4bit Layers, so that compute_dtype = input_dtype if the input data type is stable enough (float32, bfloat16, but not float16).

Performance:

- improved 4-bit inference performance for A100 GPUs. This degraded performance for A40/RTX3090 and RTX 4090 GPUs slightly.

### 0.40.2

Bug fixes:

- Fixed a but where a non-existent LD_LIBRARY_PATH variable led to a failure in python -m bitsandbytes #588
- Removed outdated get_cuda_lib_handle calls that lead to errors. #595 Thank you @ihsanturk
- Fixed bug where read-permission was assumed for a file. #497
- Fixed a bug where prefetchAsync lead to errors on GPUs that do not support unified memory but not prefetching (Maxwell, SM52). #470 #451 #453 #477 Thank you @jllllll and @stoperro

### 0.40.1

Features:

- Added precompiled CUDA 11.8 binaries to support H100 GPUs without compilation #571
- CUDA SETUP now no longer looks for libcuda and libcudart and relies PyTorch CUDA libraries. To manually override this behavior see: how_to_use_nonpytorch_cuda.md. Thank you @rapsealk

Bug fixes:

- Fixed a bug where the default type of absmax was undefined which leads to errors if the default type is different than torch.float32. # 553
- Fixed a missing scipy dependency in requirements.txt. #544
- Fixed a bug, where a view operation could cause an error in 8-bit layers.
- Fixed a bug where CPU bitsandbytes would during the import. #593 Thank you @bilelomrani

Documentation:

- Improved documentation for GPUs that do not support 8-bit matmul. #529
- Added description and pointers for the NF4 data type. #543

### 0.40.0

Features:

- Added 4-bit inference kernels for batch size=1. Currently support are the NF4, FP4 data types.
- Added support for quantizations of bfloat16 input data.

Bug fixes:

- Added `device` variable for bitsandbytes layers to be compatible with PyTorch layers.

Deprecated:

- Binaries for CUDA 11.2, 11.6 no longer ship with `pip install bitsandbytes` and need to be compiled from source.

### 0.39.0

Features:

- 4-bit matrix multiplication for Float4 and NormalFloat4 data types.
- Added 4-bit quantization routines
- Doubled quantization routines for 4-bit quantization
- Paged optimizers for Adam and Lion.
- bfloat16 gradient / weight support for Adam and Lion with 8 or 32-bit states.

Bug fixes:

- Fixed a bug where 8-bit models consumed twice the memory as expected after serialization

Deprecated:

- Kepler binaries (GTX 700s and Tesla K40/K80) are not longer provided via pip and need to be compiled from source. Kepler support might be fully removed in the future.

### 0.38.1

Features:

- Added Int8 SwitchBack layers
- Added Fake FP8 layers for research purposes (available under `bnb.research.nn. ...`)

### 0.38.0

#### 8-bit Lion, Load/Store 8-bit Models directly from/to HF Hub

Features:

- Support for 32 and 8-bit Lion has been added. Thank you @lucidrains
- Support for serialization of Linear8bitLt layers (LLM.int8()). This allows to store and load 8-bit weights directly from the HuggingFace Hub. Thank you @myrab
- New bug report features `python -m bitsandbytes` now gives extensive debugging details to debug CUDA setup failures.

Bug fixes:

- Fixed a bug where some bitsandbytes methods failed in a model-parallel setup on multiple GPUs. Thank you @tonylins
- Fixed a bug where cudart.so libraries could not be found in newer PyTorch releases.

Improvements:

- Improved the CUDA Setup procedure by doing a more extensive search for CUDA libraries

Deprecated:

- Devices with compute capability 3.0 (GTX 700s, K10) and 3.2 (Tegra K1, Jetson TK1) are now deprecated and support will be removed in 0.39.0.
- Support for CUDA 10.0 and 10.2 will be removed in bitsandbytes 0.39.0

### 0.37.0

#### Int8 Matmul + backward support for all GPUs

Features:

- Int8 MatmulLt now supports backward through inversion of the ColTuring/ColAmpere format. Slow, but memory efficient. Big thanks to @borzunov
- Int8 now supported on all GPUs. On devices with compute capability \< 7.5, the Int weights are cast to 16/32-bit for the matrix multiplication. Contributed by @borzunov

Improvements:

- Improved logging for the CUDA detection mechanism.

### 0.36.0

#### Improvements, Ada/Hopper support, fake k-bit quantization.

Features:

- CUDA 11.8 and 12.0 support added
- support for Ada and Hopper GPUs added (compute capability 8.9 and 9.0)
- support for fake k-bit block-wise quantization for Int, Float, quantile quantization, and dynamic exponent data types added
- Added CUDA instruction generator to fix some installations.
- Added additional block sizes for quantization {64, 128, 256, 512, 1024}
- Added SRAM Quantile algorithm to quickly estimate less than 256 quantiles
- Added option to suppress the bitsandbytes welcome message (@Cyberes)

Regression:

- Compute capability 3.0 removed: GTX 600s and 700s series is no longer supported (except GTX 780 and GTX 780 Ti)

Bug fixes:

- fixed a bug where too long directory names would crash the CUDA SETUP #35 (@tomaarsen)
- fixed a bug where CPU installations on Colab would run into an error  #34 (@tomaarsen)
- fixed an issue where the default CUDA version with fast-DreamBooth was not supported #52
- fixed a bug where the CUDA setup failed due to a wrong function call.
- fixed a bug in the CUDA Setup which led to an incomprehensible error if no GPU was detected.
- fixed a bug in the CUDA Setup failed with the cuda runtime was found, but not the cuda library.
- fixed a bug where not finding the cuda runtime led to an incomprehensible error.
- fixed a bug where with missing CUDA the default was an error instead of the loading the CPU library
- fixed a bug where the CC version of the GPU was not detected appropriately (@BlackHC)
- fixed a bug in CPU quantization which lead to errors when the input buffer exceeded 2^31 elements

Improvements:

- multiple improvements in formatting, removal of unused imports, and slight performance improvements (@tomaarsen)
- StableEmbedding layer now has device and dtype parameters to make it 1:1 replaceable with regular Embedding layers (@lostmsu)
- runtime performance of block-wise quantization slightly improved
- added error message for the case multiple libcudart.so are installed and bitsandbytes picks the wrong one

### 0.35.4

Bug fixes:

- Fixed a bug in the CUDA Setup failed with the cuda runtime was found, but not the cuda library.
- Fixed a bug where not finding the cuda runtime led to an incomprehensible error.

### 0.35.3

Bug fixes:

- Fixed a bug in the CUDA Setup which led to an incomprehensible error if no GPU was detected.

### 0.35.2

Bug fixes:

- Fixed a bug where the CUDA setup failed due to a wrong function call.

### 0.35.1

Features:

- Added CUDA instruction generator to fix some installations.

Bug fixes:

- Fixed a problem where warning messages would be displayed even though everything worked correctly.

### 0.35.0

#### CUDA 11.8 support and bug fixes

Features:

- CUDA 11.8 support added and binaries added to the PyPI release.

Bug fixes:

- fixed a bug where too long directory names would crash the CUDA SETUP #35 (thank you @tomaarsen)
- fixed a bug where CPU installations on Colab would run into an error  #34 (thank you @tomaarsen)
- fixed an issue where the default CUDA version with fast-DreamBooth was not supported #52

### 0.34.0

#### Bug fixes and memory efficient backprop

Features:

- Linear8bitLt layer now supports `memory_efficient_backward=True` which enables backprop of gradients through frozen weights.

Bug fixes:

- fixed an issue where too many threads were created in blockwise quantization on the CPU for large tensors

### 0.33.0

#### Various bug fixes

Features:

- CPU quantization now supports a variable `blocksize` variable to enhance quantization speed or precision.

Bug fixes:

- fixed an issue in CPU quantization where tensors with more than 2^31 elements would fail 19a7adca7a6c9bf7061a384d7e9d9b13676a1a88
- fixed a bug where cpu binaries would fail if no GPU would be detected eab4d8232d558f2e6bd7f7cc3d00e2e6e94f4e80
- fixed an issue where cpu binaries cause additional stdout messages 92a3363096e10ad6a5c4e944af898bd1186d806a
- fixed an import of bnb.utils 2e630b55f51d454f3bd723dffda68a07ef93190c

We thank @mryab, @mbrukman, @chessgecko, @dbaranchuk for pull request with bug fixes and new features.

### 0.32.0

#### 8-bit Inference Performance Enhancements

We added performance enhancements for small models. This makes small models about 2x faster for LLM.int8() inference.

Features:

- Int32 dequantization now supports fused biases.
- Linear8bitLt now uses a fused bias implementation.
- Change `.data.storage().data_ptr()` to `.data.data_ptr()` to enhance inference performance.

Bug fixes:

- Now throws and error if LLM.int8() is used on a GPU that is not supported.
- Enhances error messaging if CUDA SETUP fails.

### 0.31.0

#### 8-bit Inference and Packaging Update

Features:

- added direct outlier extraction. This enables outlier extraction without fp16 weights without performance degradation.
- Added automatic CUDA SETUP procedure and packaging all binaries into a single bitsandbytes package.

### 0.30.0

#### 8-bit Inference Update

Features:

- Added 8-bit matrix multiplication form cuBLAS,  and cuBLASLt as well as multiple GEMM kernels (GEMM, GEMMEx, GEMMLt)
- Added 8-bit Linear layers with 8-bit Params that perform memory efficient inference with an option for 8-bit mixed precision matrix decomposition for inference without performance degradation
- Added quantization methods for "fake" quantization as well as optimized kernels vector-wise quantization and equalization as well as optimized cuBLASLt transformations
- CPU only build now available (Thank you, @mryab)

Deprecated:

- Pre-compiled release for CUDA 9.2, 10.0, 10.2 no longer available

### 0.26.0:

Features:

- Added Adagrad (without grad clipping) as 32-bit and 8-bit block-wise optimizer.
- Added AdamW (copy of Adam with weight decay init 1e-2). #10
- Introduced ModuleConfig overrides which can be seamlessly be used at initialization time of a module.
- Added `bnb.nn.Embedding` layer which runs at 32-bit but without the layernorm. This works well if you need to fine-tune pretrained models that do not have a embedding layer norm. #19

Bug fixes:

- Fixed a bug where weight decay was incorrectly applied to 32-bit Adam. #13
- Fixed an unsafe use of eval. #8
- Fixed a bug where the StableEmbedding layer 32-bit optimizer override would not work without registering the whole model first (`bnb.optim.GlobalOptimManager.get_instance().register_parameters(model.parameters())`).  #13 #15

Docs:

- Added instructions how to solve "\_\_fatbinwrap\_" errors.

### 0.0.25:

Features:

- Added `skip_zeros` for block-wise and 32-bit optimizers. This ensures correct updates for sparse gradients and sparse models.
- Added support for Kepler GPUs. (#4)
- Added Analysis Adam to track 8-bit vs 32-bit quantization errors over time.
- Make compilation more user friendly.

Bug fixes:

- fixed "undefined symbol: \_\_fatbinwrap_38" error for P100 GPUs on CUDA 10.1 (#5)

Docs:

- Added docs with instructions to compile from source.

### 0.0.24:

- Fixed a bug where a float/half conversion led to a compilation error for CUDA 11.1 on Turning GPUs.
- removed Apex dependency for bnb LAMB

### 0.0.23:

Bugs:

- Unified quantization API: each quantization function now returns `Q, S` where `Q` is the quantized tensor and `S` the quantization state which may hold absolute max values, a quantization map or more. For dequantization all functions now accept the inputs `Q, S` so that `Q` is dequantized with the quantization state `S`.
- Fixed an issue where the CUDA 11.1 binary was not compiled with the right headers

API changes:

- Block-wise quantization for optimizers now enabled by default

Features:

- Block-wise quantization routines now support CPU Tensors.

### 0.0.22:

- Fixed an error where a `reset_parameters()` call on the `StableEmbedding` would lead to an error in older PyTorch versions (from 1.7.0).

### 0.0.21

- Ampere, RTX 30 series GPUs now compatible with the library.


---

## Archived: earlier dev-release summaries (dev11 / dev12 / dev13-15)

> These used to be at the end of `QUICKSTART.md` / `QUICKSTART_EN.md` as sections 10-12.
> They are release notes, so they live in the changelog now; the quickstart is for using the library.
> Text is kept verbatim (headings demoted one level).

### From QUICKSTART.md (中文原文)

### 10. dev11 变更摘要（2026-11）

- **NT store 快路径**：4-bit dequant 的大输出（≥16 MiB）与 RMSNorm（按 `x + res + out` 总足迹 vs
  每 CCX L3）启用 non-temporal 写；本机 32/64 MB 输出实测 1.7–2.0×。
- **发布可复现**：`tools/normalize_sdist.py` 归一化 + `tools/check_sdist_identity.py --sdist`
  审计**上传字节**（2-DLL 策略；身份只认 sha256，禁止按 size/形状判定）；跨机器用归一化解压 tar 的 sha。
- **门禁收紧**：`check_docs.py` 要求 ZH+EN 六份齐全；门禁 `--selftest` 16 例、CLI 对抗 20 例、
  文档对抗 8 例，全部 fail closed。
- **音频能力基准**：`scripts/bench/audio/` 5 个可复现脚本（ASR / Piper / Kokoro / 训练成本 / KWS 真训），
  权重不入库、坏输入统一 `exit 2`。
- **视频 E2E**：`scripts/video/` + `VIDEO_GUIDE.md`；dev11 六项性能修复（六核默认、关 grad ckpt、
  flush denormals、训练线程回到 5），43 帧生成 257.0 s vs torch 280.9 s（1.09×；逐帧 vs torch fp32 **PSNR 73.2 dB**，
  18 帧对照 run 为 71.95 dB）。
- **恢复工具链**：`bitsandbytes/tools/`（`sector_mirror` / `mft_recover` / `sector_carve`，CLI + GUI +
  字节级 selftest；决策树与用法见 §9.2）。
- **发布工具**：`tools/check_sdist_identity.py`（`--selftest` 16 例 + 20 CLI 对抗）、
  `tools/test_normalize_limits.py`、`tools/test_check_docs_adversarial.py`。
- **工程整理**：脚本归入 `scripts/*`、去掉 14 个文件的 UTF-8 BOM；视频 6 项性能修复、AR 3 项修复。

---

### 11. dev12 变更摘要（2026-11）

- **文档与 PyPI 描述同步**：README / 包描述写入视频**已验证**结论（43 帧 257.0 vs 280.9 s、逐帧
  PSNR **73.2 dB**；18 帧对照 run 为 71.95 dB）与训练**仅环路验证**的边界。
- **4-bit CPU 路径**：9 项可用性审计修复（未量化层给出可操作的报错、prequantized/checkpoint 往返、
  OMP_NUM_THREADS 与 torch 线程的关系）。
- **实验归档**：`exp/ue8m0/` 记录 MX power-of-two 块缩放的负结果（CPU 上不划算）。

---

### 12. dev13 / dev14 / dev15 变更摘要（2026-12）

**dev13（2026-11 末）**

- **Windows 构建恢复 4-bit 优化器符号**，并把 `dumpbin /exports` 断言写进构建流程：缺任何一个必需符号直接让构建失败（dev12 曾静默缺失 `coptimizer_update_4bit_blockwise_cpu`，导致 `AdamW4bit` 退化为纯 torch 路径）。`AdamW4bit` 也不再静默回退，改为抛 `RuntimeWarning`。
- **iGPU/OpenCL**：arena 分块上限按 `CL_DEVICE_MAX_MEM_ALLOC_SIZE` 的 0.9 倍裁剪（单次分配上限低于 3.9 GB 的设备不再首次分配即失败）；SD1.5 VAE/UNet 收益边界实测（VAE 只在单帧 ≤256×256 划算；64×64 UNet 朴素整链 ~31.7 s vs CPU ~4.5 s）；**分段混合执行 0.82×**（全 CPU 1672.8 ms → 1368.4 ms），优于两端极值（全 iGPU 0.91×）。

**dev14（2026-12-03）**

- **`bitsandbytes.q3bit` 转正为 stable**：公开 API 冻结 + 正式回归套件；存储为 fp32 的 **10.94%**（0.4375 B/weight）；原生 vs 纯 torch 一致性 ≤ 4e-7；fused GEMM vs 反量化后 matmul ≤ 4e-7；LoRA-A / LoRA-B / 输入梯度与反量化参考**逐位一致**；30 步收敛测试；真实权重重建相对误差 0.218-0.272。2-bit 仍为 experimental。

**dev15（2026-12-06）**

- **Android/Termux 成为受支持目标并真机验证**：HUAWEI nova 5i Pro（Kirin 810 / Android 10 / Termux / clang 21.1.8）上 `bash build_termux.sh --selftest` 一次通过 —— `.so` 1.2 MB、24 个 CPU 符号、C 层自检 **9/9**（含 3-bit dequant 与两条 fused 3-bit GEMM）；自检项由 5 项扩到 9 项，与 `build_linux.sh` 对齐，Android 上没有被裁剪或 stub 掉的内核。
- **脚本尾部写明两个 Python 侧约束**：①Termux 无官方 aarch64 torch wheel（社区移植 2.11.0 可用）；②`build_termux.sh` 静态链接 libomp 而 PyTorch 自带 OpenMP，同进程加载触发 `Error #15` ⇒ 必须分进程；`KMP_DUPLICATE_LIB_OK=TRUE` 不得用于数值正确性测试。
- **跨机链路 Rivet 暂不发布**（流水线阶段传输，原表述 "CPU NVLink"）：两台机器上的实验已跑通（1.67× 吞吐），按计划延后到双机长期验证后再合并；本版其余能力不依赖它。


### From QUICKSTART_EN.md (English)

### 10. What changed in dev11 (2026-11)

- **NT-store fast paths**: large 4-bit dequant outputs (≥16 MiB) and RMSNorm (chosen by the
  `x + res + out` footprint vs per-CCX L3) now use non-temporal writes — measured 1.7–2.0× at
  32/64 MB outputs on this machine.
- **Reproducible releases**: `tools/normalize_sdist.py` plus `tools/check_sdist_identity.py --sdist`
  audit the **uploaded bytes** (2-DLL policy; identity is sha256-only — never size or shape);
  cross-machine equality uses the normalized *decompressed tar* sha.
- **Stricter gates**: `check_docs.py` requires all six ZH/EN docs; the identity gate ships 16
  selftest cases, 20 CLI adversarial cases and 8 docs adversarial cases, all failing closed.
- **Audio capability benches**: five reproducible scripts under `scripts/bench/audio/`
  (ASR / Piper / Kokoro / training cost / real KWS training); weights are never committed and
  bad input exits 2.
- **Video E2E**: `scripts/video/` + `VIDEO_GUIDE.md`; six dev11 perf fixes (all six cores, no grad
  checkpointing, flush denormals, training threads back to 5). 43 frames: 257.0 s vs torch 280.9 s
  (1.09x; per-frame PSNR **73.2 dB** on the 43-frame run, 71.95 dB on the 18-frame control run).
- **Recovery toolkit**: `bitsandbytes/tools/` (`sector_mirror` / `mft_recover` / `sector_carve`,
  CLI + GUI + byte-for-byte selftests; decision tree in §9.2).
- **Release tooling**: `tools/check_sdist_identity.py` (16 selftest + 20 CLI adversarial cases),
  `tools/test_normalize_limits.py`, `tools/test_check_docs_adversarial.py`.
- **Hygiene**: scripts regrouped under `scripts/*`, UTF-8 BOM stripped from 14 files;
  6 video perf fixes and 3 AR fixes.

---

### 11. What changed in dev12 (2026-11)

- **Description sync**: the README/package description now carry the **verified** video results
  (43 frames 257.0 vs 280.9 s, per-frame PSNR **73.2 dB**; the 18-frame control run is 71.95 dB)
  and the boundary that training is **loop-verified only**.
- **4-bit CPU path**: nine usability-audit fixes (actionable errors for never-quantized layers,
  prequantized/checkpoint round-trips, OMP_NUM_THREADS vs torch threads).
- **Experiment archive**: `exp/ue8m0/` records the negative result for MX power-of-two block scales.

---

### 12. What changed in dev13 / dev14 / dev15 (2026-12)

**dev13 (late 2026-11)**

- **The 4-bit optimizer symbol is back in the Windows build**, and `dumpbin /exports` is now a build gate: a missing required symbol fails the build (dev12 had silently shipped a DLL without `coptimizer_update_4bit_blockwise_cpu`, which degraded `AdamW4bit` to the pure-torch path). `AdamW4bit` also raises `RuntimeWarning` instead of falling back silently.
- **iGPU/OpenCL**: the arena chunk is clamped to 0.9x `CL_DEVICE_MAX_MEM_ALLOC_SIZE` (devices that cap one allocation below 3.9 GB no longer fail on the first allocation); measured SD1.5 VAE/UNet envelopes (VAE only pays off for a single <=256x256 frame; naive whole-chain 64x64 UNet is ~31.7 s vs ~4.5 s on CPU); **segmented hybrid execution 0.82x** (all-CPU 1672.8 ms -> 1368.4 ms), better than either extreme (all-iGPU 0.91x).

**dev14 (2026-12-03)**

- **`bitsandbytes.q3bit` promoted to stable**: frozen public API + formal regression suite; storage is **10.94%** of fp32 (0.4375 B/weight); native-vs-torch parity <= 4e-7; fused GEMM vs dequantise+matmul <= 4e-7; LoRA-A / LoRA-B / input gradients **bit-identical** to a dequantised reference; 30-step convergence test; real-weight reconstruction 0.218-0.272 relative L2. 2-bit (dequant only) stays experimental.

**dev15 (2026-12-06)**

- **Android/Termux is a supported target, verified on real hardware**: `bash build_termux.sh --selftest` passes first try on a HUAWEI nova 5i Pro (Kirin 810 / Android 10 / Termux / clang 21.1.8) - `.so` 1.2 MB, 24 CPU symbols, C self-test **9/9** (3-bit dequant and both fused 3-bit GEMM paths included). The self-test grew from 5 to 9 checks, matching `build_linux.sh`: nothing is trimmed or stubbed out on Android.
- **Two Python-side constraints are now stated in the script footer**: (1) Termux has no official aarch64 torch wheel (community port 2.11.0 works); (2) `build_termux.sh` links libomp statically while PyTorch ships its own OpenMP, so loading both in one process aborts with `Error #15` - use separate processes, and never use `KMP_DUPLICATE_LIB_OK=TRUE` for correctness tests.
- **Cross-machine Rivet is deliberately unreleased** (pipeline stage transport; previously "CPU NVLink"): the two-machine experiment works (1.67x throughput) but ships only after longer validation; nothing in this release depends on it.
