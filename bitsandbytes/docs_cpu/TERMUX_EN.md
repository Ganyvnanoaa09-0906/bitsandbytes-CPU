# Termux / Android (ARM64) build and verification

> **Status: supported** (verified on real hardware since `0.50.2.dev15`). This page expands
> [QUICKSTART_EN.md](QUICKSTART_EN.md) §2A.2; the repository-root `TERMUX_GUIDE.md` (Chinese)
> records the detailed ADB automation and the debugging history.
> Chinese version: [TERMUX.md](TERMUX.md).

---

## 1. Requirements

| Item | Requirement |
|---|---|
| OS | Android 10 or newer, aarch64 (`uname -m` prints `aarch64`) |
| Terminal | [Termux](https://f-droid.org/packages/com.termux/) (F-Droid build; the Play build is abandoned) |
| Toolchain | `pkg install -y clang libomp make python` |
| Disk | sdist build < 5 MB (the `.so` is only ~1.2 MB); a Python-side run needs ~266 MB more for the PyTorch community port |
| RAM | < 1 GB for the build |

**Why a dedicated script**: Termux differs from desktop Linux in four ways that matter — the
compiler is `clang++` (no `g++`), OpenMP needs a separate `pkg install libomp`, `-mcpu=native` is
unstable under Android's clang, and disk/RAM are small.

---

## 2. Build

```bash
pkg install -y clang libomp make python
cd ~/bitsandbytes

bash build_termux.sh               # -> bitsandbytes/libbitsandbytes_cpu.so
bash build_termux.sh --selftest    # also build + run the torch-free C self-test (recommended)
bash build_termux.sh --no-openmp   # force single-threaded when libomp cannot be installed
```

The script probes the compiler, test-compiles before enabling `-mcpu=native`, probes OpenMP,
builds the `.so`, spot-checks the required exports (`exit 1` if any is missing) and optionally
runs the C self-test.

---

## 3. On-device verification matrix (dev15)

| Item | Measured |
|---|---|
| Device | HUAWEI nova 5i Pro (SPN-AL00, SoC "orlando" = Kirin 810, 8 cores, 7.9 GB RAM) |
| OS / toolchain | Android 10 / Termux clang **21.1.8** (target `aarch64-unknown-linux-android24`) |
| Compiler probes | `-mcpu=native` passes; OpenMP (libomp) available |
| Artefact | `bitsandbytes/libbitsandbytes_cpu.so` **1.2 MB** |
| Exports | 5/5 required symbols present; **24** CPU-related symbols in total |
| C self-test | **9/9 PASS** |

The nine checks (same criteria as `build_linux.sh`):

```
[PASS] quantize_blockwise 8bit round-trip error < 0.6%
[PASS] gemm_8bit forward error < 1%
[PASS] gemv_4bit nf4 output finite and not all-zero
[PASS] AdamW8bit single-step update finite and effective
[PASS] vector dispatch (bs=64) bit-identical to scalar (bs=32)
[PASS] 3-bit dequant vector path matches the scalar reference
[PASS] 2-bit dequant vector path matches the scalar reference
[PASS] transposed fused 3-bit GEMM matches the scalar reference
[PASS] fused 3-bit dequant+GEMM matches the scalar reference
```

> dev15 grew this list from 5 to 9 checks. The original five **cannot** prove the vector path:
> the first four skip the NEON dispatch on ARM64 (the dispatch condition is
> `n % blocksize == 0 && blocksize % 16 == 0`), and only the vector-vs-scalar bit-parity check is
> architecture-independent. **No kernel is trimmed or stubbed out on Android.**

---

## 4. Two Python-side constraints

1. **There is no official aarch64 PyTorch wheel.** The community port 2.11.0 works (~35 MB
   download / ~266 MB installed).
2. **OpenMP conflict.** `build_termux.sh` links libomp **statically** into the `.so`, while
   PyTorch ships its own OpenMP, so loading both in one process aborts with OpenMP `Error #15`.
   Fix: **use separate processes** — one loads the `.so` and runs the kernel checks, the other only
   does `import torch` (see `termux_check.py` / `torch_part.py`).

> `KMP_DUPLICATE_LIB_OK=TRUE` silences the abort, but the OpenMP documentation explicitly allows
> silently wrong results under it. Numerical correctness tests must **not** run under that switch.

---

## 5. Measured performance: do not plan on training on a phone

Measured inside Termux (proot Ubuntu + conda Python 3.12 + PyTorch 2.6.0+cpu):

| Item | Value |
|---|---|
| 5.15M-parameter AR model, batch 32 | **0.302 steps/s (3.31 s/step)** |
| Reference: same model on a 6-core x86-64 laptop | 1.005 s/step ⇒ the phone is about **0.30×** |
| Threads 2 / 4 / 6 / 8 | 0.295–0.299 steps/s (**no difference**) |

Flat thread scaling shows the limit is not CPU parallelism (few big cores plus scheduling), and
with thermal / flash-wear / SoC-solder risks on top, the conclusion is: **a phone is fine for
verification and light inference, not as training compute.** See the risk note in
[QUICKSTART_EN.md](QUICKSTART_EN.md) §2A.2.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `g++: command not found` | Termux has no g++; the script defaults to `clang++` |
| `-fopenmp` link error | `pkg install libomp`, or pass `--no-openmp` |
| `-mcpu=native` compile failure | the script falls back automatically; you can also pass conservative flags |
| Out of disk (< 1.2 GB) | build only the `.so` (no PyTorch needed); `rm -rf ~/.cache/pip` |
| Termux process killed | enable Termux's wake-lock, keep it foreground, do not let the screen sleep mid-build |
| `Error #15` in one process | run the checks in separate processes (see §4) |

---

## 7. Automation (drive the phone from a PC)

The repository-root `termux_adb_test.ps1` supports:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\work\termux_adb_test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File D:\work\termux_adb_test.ps1 -ProbeOnly
```

Flow: `adb` connect → validate the Termux environment → push sources → build on device → verify
file sizes match → run the self-test → pull logs and the `.so` back. Details and historical issues
are in `TERMUX_GUIDE.md`.
