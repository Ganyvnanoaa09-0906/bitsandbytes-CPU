# ISA 兼容矩阵（2026-10-19 回归）

本文件由 `isa_matrix.sh` 的实测输出整理；原始日志见 `bench_results/isa_matrix_raw.log`，
构建脚本 `research/isa_build.py`（zig 交叉编译）。复现（x86 开发机 + WSL）：

```bash
python D:\work\research\isa_build.py                 # 编译全部变体（Windows，zig）
wsl -d Ubuntu -- bash /mnt/d/work/bitsandbytes-CPU/isa_matrix.sh   # 审计 + 运行时自检
```

## 构建矩阵

| 目标 | 工具链 | 产物 | glibc 需求 | 用途 |
|---|---|---|---|---|
| x86_64 AVX2 | zig 0.14 clang | `libbitsandbytes_cpu.so` | ≤2.16 | manylinux_2_17 wheel（serial，无 OpenMP） |
| x86_64 generic | zig 0.14 clang | `libbitsandbytes_cpu_generic.so` | ≤2.16 | 无 AVX2 x86 的 portable 回退 |
| x86_64 AVX-512 | zig 0.14 clang | `libbitsandbytes_cpu_avx512.so` | ≤2.16 | AVX-512/BF16 机器加速（EPYC 实测） |
| x86_64 原生 OpenMP | 本机 g++ 15 | manylinux_2_39 wheel | ≤2.39 | 新 glibc 的并行版（auditwheel 打包 libgomp） |
| aarch64 gnu | zig 0.14 clang | `build_arm64/libbitsandbytes_cpu.so` | ≤2.27 | 源码/自编 Linux ARM |
| aarch64 musl | zig 0.14 clang | `build_arm64/libbitsandbytes_cpu_musl.so` | 无 | Termux/静态 musl |
| aarch64 静态自检 | zig 0.14 clang | `build_arm64/selftest_arm64_musl` | 无 | qemu-aarch64 运行时验证 |

## 静态指令审计

| 变体 | AVX 类指令 | zmm（AVX-512） | BF16 指令 | 导出 `has_avx512bf16_cpu` |
|---|---|---|---|---|
| x86_64 AVX2 | 8,058 | 0 | 0 | 否 |
| x86_64 generic | **0** | 0 | 0 | 否 |
| x86_64 AVX-512 | 9,890 | 2,947 | **182** | 是 |
| aarch64 gnu/musl | —（ARM） | — | — | 否（NEON 类指令 674 条（含新增的 2/3-bit dequant NEON 路径），AArch64 机器码） |

结论：generic 库**零 AVX 指令**（可在任何 x86_64 上跑）；AVX2 库无 AVX-512/zmm；
AVX-512 库的 182 条 BF16 指令与 `_cpu_caps` 的 `avx512_bf16` 门控一致（不会在无 BF16
的机器上误载入）。

## 运行时自检（C 内核独立自检，7 项：quantize 往返 / gemm_8bit / gemv_4bit /
AdamW8bit / 向量-标量叉验证 / 3-bit dequant / 2-bit dequant）

| 变体 | 运行方式 | 结果 |
|---|---|---|
| x86_64 AVX2 | 本机（R5-4500U，AVX2） | **7/7 PASS** |
| x86_64 generic | 本机 | **7/7 PASS** |
| x86_64 AVX-512 | 本机无 AVX-512 → 静态审计；EPYC 9Y24 容器真机 | 静态 182 BF16 指令；EPYC 上 **5/5 PASS**、GDN 5/5（见 `EPYC_VALIDATION.md`） |
| aarch64 musl | qemu-aarch64（x86 开发机） | **7/7 PASS** |

## 边界

- aarch64 的**架构级**验证是 qemu + 静态 musl（见上表）；**Android/bionic 真机**另有独立验证：
  dev15 在 HUAWEI nova 5i Pro（Kirin 810 / Android 10 / Termux / clang 21.1.8）上用
  `build_termux.sh --selftest` 一次通过 —— `.so` 1.2 MB、24 个 CPU 符号、C 层自检 **9/9**
  （含 3-bit dequant 与两条 fused 3-bit GEMM），与 Linux 构建同一套内核覆盖。
  两者是**不同工具链/不同 libc** 的证据，不可互相替代。
- aarch64 gnu 库当前 zig 默认 glibc 目标为 2.27（若将来发 aarch64 manylinux wheel，
  需显式 `-target aarch64-linux-gnu.2.17`）。
- AVX-512 运行时验证依赖真实硬件（EPYC 容器），本机只能做静态/编译检查。

## 2/3-bit dequant 内核（2026-10-19 加入 csrc）

从 2bit/3bit 训练原型移植进正式 `csrc`：
- `cpu_ops.h` / `cpu_ops.cpp`：`dequantize_3bit_cpu` / `dequantize_2bit_cpu`（按架构分派：
  ARM NEON / x86 AVX2 / 标量回退），另有 `*_scalar_cpu` 参考实现；
- `pythonInterface.cpp`：导出 `cbdequantize_3bit_cpu` / `cbdequantize_2bit_cpu`（供 ctypes/未来
  Python API 使用）；
- `selftest_cpu.c`：新增第 6/7 项——C 里量化后分别用标量参考与 AVX2/NEON 路径反量化，
  要求 maxdiff < 1e-6。x86 AVX2、generic、aarch64 qemu 全部 7/7 PASS。

aarch64 库的 NEON 类指令从 570 条增加到 **674 条**（新增 dequant NEON 路径的直接证据）。

## 8. csrc fused 3-bit GEMM（第 8 项自检）

`q3bit_gemm_cpu` / `cbq3bit_gemm_cpu`（`cpu_ops.cpp` + `pythonInterface.cpp`）：
`C[M,N] = A[M,K] @ dequant_3bit(B)[N,K]^T`，按 B 行 tile 现场解包到 L2 缓冲，
不物化 fp32 权重矩阵。自检第 8 项要求它与标量参考的相对误差 < 1e-4；x86 AVX2/generic、
aarch64 qemu 全部 **8/8 PASS**。性能见 `bench_results/2bit3bit_proto.md` §7
（lm_head 形状：比 fp32 matmul 快 14–22%，内存 -89%）。

## 9. 训练反向的转置融合 GEMM（第 9 项自检）

`q3bit_gemm_t_cpu` / `cbq3bit_gemm_t_cpu`：`dX[M,K] = dY[M,N] @ dequant(B)[N,K]`，线程私有
dX 部分和再归约。自检第 9 项（transposed fused GEMM vs 标量参考，rel < 1e-4）：x86 AVX2 原生、
x86 generic、aarch64 qemu 全部 **9/9 PASS**。性能见 `bench_results/2bit3bit_proto.md` §8
（反向比 oneDNN fp32 慢 2.4×，暂不替换；前向融合仍严格更优）。
