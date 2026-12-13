# 技术文档：爆改版 bitsandbytes CPU 后端

---

## 1. 背景与动机

上游 bitsandbytes 的 CPU 后端（`backends/cpu/`）主要面向**推理**：
`quantize_blockwise` / `dequantize_blockwise` / 4-bit GEMV 等算子以
「dequant 到 fp32 → oneDNN/MKL GEMM」为默认路径。在纯 CPU 机器
（无 NVIDIA GPU、仅 AVX2 或 ARM64 NEON）上做**训练**时，存在三个硬伤：

| 问题 | 后果 |
|---|---|
| 基座权重以 fp32 存储 | 1.7B 模型 6.8GB，叠加梯度+优化器状态后 12/16GB 机器必 swap |
| dequant-then-GEMM | 每步把全部权重 dequant 成 fp32 临时张量（1.7B≈6.8GB 临时），带宽翻倍 |
| 无训练级 8bit 优化器 | 优化器状态 4 字节/参数（Adam：m+v=8 字节），内存吃紧 |
| Gated DeltaNet（GDN）慢路径 | Qwen3-Next/3.5 的线性注意力在 CPU 上退化为逐时间步 Python 循环，一次反向 728 秒 |

**本 fork 的目标**：在这些 AVX2 / NEON 机器上，把「LoRA 训练、量化冻结层、
对齐（DPO/KTO/…）、SD 生图训练」从"不可用"提升到"可用"（秒级/步）。

---

## 2. 改动总览（相对 upstream 0.50.2 / main）

```
csrc/
  cpu_gdn.cpp          [新增] Gated DeltaNet 前向/反向融合内核（AVX2/FMA，OpenMP 按 head 并行）
  cpu_ops.cpp          [扩展] 8bit/4bit 量化、宏内核、8bit 优化器融合、gemm_8bit 反量化 GEMM
  cpu_ops.h            [扩展] 新增内核声明（gemm_8bit 等）
  pythonInterface.cpp  [扩展] c* CPU 符号导出（extern "C"）
bitsandbytes/
  gdn_cpu.py           [新增] GDN Python 封装 + patch_transformers/patch_fla + selftest
  _ops.py              [新增] bitsandbytes::gemm_8bit op 定义 + fake
  backends/cpu/ops.py  [修改] gemm_8bit CPU 注册 + 4bit GEMV 回退修复
  functional.py        [新增] fused_dequant_linear_8bit API
build_manual/          [新增] Windows MSVC 手动编译（绕过 CMake）+ export.def
build_linux.sh         [新增] Linux g++/clang 编译
selftest_cpu.c         [新增] 无 torch 的 C 层内核自检
tests/test_cpu_e2e.py  [新增] CPU 端到端验证
```

---

## 3. 各内核技术细节

### 3.1 GDN 融合内核（csrc/cpu_gdn.cpp）

**解决的问题**：Qwen3-Next/3.5 的 Gated DeltaNet 线性注意力，在无 Triton 的
CPU 上经 Transformers 慢路径转成逐时间步（per-step）Python 循环，
反向图深度 O(T)，T=1024 时单层反向 728s，训练不可用。

**实现**：
- AVX2/FMA 向量化：`beta_k`、`input_gate`、`output_gate`、状态更新全在寄存器内；
- OpenMP 按**独立 head**（batch×head）并行——head 之间无依赖；
- 反向用**分块检查点**（chunk checkpointing）：内存复杂度由 O(T) 降为 O(⌈T/C⌉)；
- 任意线程数：输出逐位一致（同步规约顺序固定）。

**实测**（i5-10400，T=1024, B=2, H=4, K=V=64）：
`fused 51.6ms vs 朴素逐时间步 1813ms` → **≈35×**；
反向精度（fp32）相对 double 参考 ~1e-7。

### 3.2 8-bit 块量化/反量化（cpu_ops.cpp）

- **量化**（`cquantize_blockwise_cpu_*`）：LUT 加速的最近码搜索。8bit 用
  **线性 code map**（`code[i]=2i/255-1`）。注意：默认 `create_dynamic_map()`
  是零点加密的非线性映射，**无法用标量 FMA 折叠解码**——gemm_8bit 需配合线性 map。
- **反量化**（`cdequantize_blockwise_cpu_*`）：AVX2 查表展开，4096² 实测
  10.6ms（优化前 17.6ms，快 40%）；4-bit NF4/FP4 走 pshufb/NEON LUT。

### 3.2.1 量化基座直接训练（quant_lora.QuantLinearTrainable，R7）

**目标**：把原「STE QAT 伪量化（fp32 master 驻留、不减内存、已知负收益）」的
`quant_base` 改为**真量化存储 + LSQ 可学习标度**，实现真正的权重内存压缩。

**与旧实现的区别**：基座权重**真正存成 8bit/NF4/FP4 码字**（`register_buffer("wq")`
+ `register_buffer("code")`），**fp32 master 权重不再驻留**：

| 精度 | 每元素字节 | 权重内存 | 说明 |
|---|---|---|---|
| 8bit | 1 B | 省约 75% | blockwise 量化 |
| NF4/FP4 | 0.5 B | 省约 87.5% | 打包 4bit |

**训练机制（LSQ，Learned Step-size Quantization）**：
- 仅把 `scale`（每 block 一个标量）作为可学习的 `nn.Parameter`（初值 = 量化时
  `state.absmax`）；
- `forward`：`w = code[wq] * scale` —— 纯 PyTorch 查表 + 广播，无需调用 C 内核；
- `backward`：梯度自然流回 `scale`，**无需对离散码字做 STE**（码字本身冻结）；
- 优化器只维护 `scale`（每 block 一个标量，量级极小）。

**边界**：
- 只调标度、不调码字（量化码字冻结）。若需**同时更新基座权重与低秩增量**，
  请改用 `qlora`（量化冻结基座 + fp32 LoRA）；
- `forward` 仍是「反量化到 fp32 再 GEMM」，**未走 gemm_8bit 融合**（纯 PyTorch 路径，
  主要收益是**权重内存压缩**）；若后续需加速前向，可把 `_dequant` 接驳到
  `gemm_8bit` 融合内核；
- 提供 `quant_weight_bytes()` 统计本层实际占用（码字 + 标度 + 码本）。

**入口**：`from quant_lora import QuantLinearTrainable`；上层统一入口为
`scripts/misc/train.py --method quant_base`（经 `peft_backends._apply_quant_base` 替换 `nn.Linear`）。

**实测**（`jiaoben\scripts/test/test_quant_base.py`，PASSED）：
8bit 权重 48.0KB → 13.2KB（省 72.5%，重标度 max|Δ|=0，scale 梯度 120.77）；
NF4/FP4 48.0KB → 6.8KB（省 85.8%，scale 梯度 126.32 / 141.14）。

### 3.3 8-bit 优化器融合内核（coptimizer_update_8bit_blockwise_cpu）

把 `kOptimizerStatic8bit{1,2}StateBlockwise` 移植为 CPU 单遍融合内核：
**dequant → 更新 → p 更新 → requant** 一次内存扫过，覆盖
Adam/Lion/RMSProp/AdaGrad/Momentum/AdEMAMix（通过 `optimizer_id` 分发）。

- 8bit 状态内存 = fp32 的 **1/3.8**（m、v 各 1 字节/参数 + absmax）；
- 标量与 AVX2 路径逐位一致；`skip_zeros` 与 CUDA 语义对齐；
- 实测 4M 参数单步 13.1ms；与 fp32 收敛终态差 <0.01。

### 3.4 8-bit 融合反量化 GEMM（gemm_8bit，本 fork 特色）

```cpp
// out[M,N] = A[M,K] @ dequant8(B[N,K])^T
void cgemm_8bit_inference_cpu_fp32(A, B_uint8, absmax, out, M,N,K, lda,ldb,ldc, blocksize);
```

**为什么不是「dequant 后再 GEMM」**：
- dequant-then-GEMM 需要把整块权重先变成 fp32 临时张量（如 1.7B→6.8GB 临时），
  且一次额外读写全量权重；
- 融合内核让权重**全程保持 uint8**（DRAM 流量 = fp32 的 1/4），在寄存器内解出
  浮点值参与 FMA：`w = (code·(2/255) - 1)·s = code·(2s/255) - s`（一次 FMA 折叠）；
- 每输出列共享 B 行解码（m 以 4 行一块摊销），AVX2 8 宽 FMA。

**精度**：与 dequant+F.linear 相比相对误差 ~4e-7（仅 fp32 求和顺序差异）。
**适用**：冻结线性层权重 8bit 存储的推理前向 / 训练时 `dx = dout @ dequant(w)`。

**约束**：`K % blocksize == 0`（否则回退 scalar）；用**线性 code map** 量化。

### 3.5 4-bit 推理 GEMV 回退修复

上游 `backends/cpu/ops.py` 的回退路径此前调用仅在 `AVX512+BF16` 构建下编译的
符号 `gemv_4bit_inference_cpu_fp4/nf4_bf16`，AVX2 机器上直接 AttributeError；
且 nf4 分支传 `data_type=0`，命中内核 `data_type!=FP4 && !=NF4` 直接返回
（输出全 0 且无报错）。本 fork：
- 改为调用所有构建导出的 `cgemv_4bit_inference_cpu_{fp32,bf16,fp16}`；
- `data_type` 按内核常量：**FP4=1 / NF4=2**；
- 修复后 nf4/fp4 与参考实现逐位一致（误差 0）。

### 3.5.1 `gemm_4bit`：**训练/批量前向**路径的 4-bit CPU 注册

> §3.5 修的是**推理**的 `gemv_4bit`（M=1 逐 token）；本节是**另一条路径**。

**上游问题**：`autograd/_functions.py:324/334/462/472` 调的是 `gemm_4bit`，而 CPU 后端**没有注册它**
⇒ 退到 default 后端「整块反量化 + 稠密线性」⇒ **每一次批量 4-bit 线性前向都在走慢路径**。

**改法：按 M 分档**（不是二选一）。实测 K=N=4096、OMP=6：

| M | 融合内核 ms | default ms | 谁赢 |
|---|---|---|---|
| 1 | **1.20** | ~14.5 | 融合 **12×** |
| 32 | **16.20** | 28.41 | 融合 1.75× |
| 64 | **28.79** | 31.37 | 融合 1.09× |
| 96 | 43.45 | **37.01** | default 反超 |
| 256 | 166.11 | **64.94** | default **2.56×** |

⇒ `_GEMM_4BIT_FUSED_MAX_M = 64`：M ≤ 64 走融合内核，M > 64 交回 oneDNN 稠密。
⚠️ 该阈值**原先写 16**，于是 M=17~64 被误分给 default、**白慢最多 3.4×**。
（大 M 融合会输是**结构性**的：融合内核内层 `m0 += 4`，每 4 行重读整块权重 ⇒ 权重流量 O(M/4)。）

**★ 极性澄清（最容易被读反的一处）**：`can_fuse` 的首个条件是
`gemm_4bit_forward_kernel is None` ——
**有** AVX512-BF16 且装了 `kernels` 包时它非 None ⇒ `can_fuse=False` ⇒ 走 HuggingFace 外部 kernel；
**AVX2 机器上它是 None ⇒ 才能用我们自己的融合内核**。
⇒ 在 AVX2 机器上，`= None` 是「能够走融合内核」的**前提**，**不是**「被迫走慢路」。

**与上游的关系**：上游 `main` 的 `backends/cpu/ops.py` 至今**没有** `gemm_4bit` 的 CPU 注册、
没有 `cgemv_4bit_inference_cpu_*`、也没有 `_GEMM_4BIT_FUSED_MAX_M`（上游该文件 489 行 / 本 fork 679 行）。

### 3.5.2 融合 elementwise 内核族（本 fork 新增，12 个导出）

**为什么加这一族**（实测，`scripts/probe/probe_step_breakdown.py`，R5-4500U 纯 CPU、30M 级模型）：
```
训练步 2.819 s = GEMM 63.6% / elementwise 20.8% / attention 7.6% / 其它 ~8%
GEMM 已达同形状纯 GEMM 基准的 92% ⇒ 唯一还有空间的是 elementwise 20.8%
```
`RMSNorm` 在 eager 下展开成 **6 个 aten 算子**（`pow/mean/add/rsqrt/mul/mul`），
每个都要完整读写一遍激活 ⇒ **纯带宽浪费**（激活本身只有 `B×T×D×4` 字节）。
把 6 趟压成 1 趟，就是这一族内核的全部意义。
**边界**：它优化的是**带宽**，不是算力；对算术强度已远高于拐点的负载
（例如卷积为主的 UNet）没有收益，那类负载要用别的办法（见 §3.5.1 与 `TECH_REPORT.md` §3.5.1）。

#### 12 个 C 侧导出

`csrc/pythonInterface.cpp` 的 `cfused_*` 包装（`c` 前缀为导出符号）：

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
                                       long long M, long long D);          /* 原地，省一趟 */
long long cfused_add_scale_rmsnorm_cpu(const float* x, const float* y, const float* scale,
                                       const float* weight, float* out, float* xs,
                                       long long M, long long D, float eps);
/* strided 版：gate/up/out 的行跨步与列跨步可不同（吃 chunk 视图，零拷贝） */
long long cfused_swiglu_strided_fwd_cpu(const float* gate, long long gs0, long long gs1,
                                        const float* up,  long long us0, long long us1,
                                        float* out, long long os0, long long M, long long D);
long long cfused_swiglu_strided_bwd_cpu(...);
/* fp16 权重 GEMV/GEMM，三个变体按输出精度分（见下） */
void gemv_fp16w_inference_cpu_fp32(const void* A, const void* W, void* out,
                                   long long M, long long N, long long K,
                                   long long lda, long long ldb, long long ldc);
```

| C 符号 | 语义 |
|---|---|
| `cfused_rmsnorm_fwd_cpu` / `_bwd_cpu` | `(x+res)·rsqrt(mean((x+res)²)+eps)·w` 前/反向 |
| `cfused_swiglu_fwd_cpu` / `_bwd_cpu` | `silu(gate)·up` 前/反向 |
| `cfused_add_scale_cpu` / `_inplace_cpu` | `x + scale·y`（inplace 版再省一趟） |
| `cfused_add_scale_rmsnorm_cpu` | `RMSNorm(x + scale·y)` 一步出 |
| `cfused_swiglu_strided_fwd_cpu` / `_bwd_cpu` | 同上，但行/列跨步可不同 ⇒ 直接吃 chunk 视图，零拷贝 |
| `gemv_fp16w_inference_cpu_{fp32,bf16,fp16}` | fp16 权重 GEMV/GEMM（**已导出，未接 Python**，见下） |

#### 参数约定（容易踩的两个）

- `M` 是**行数**（`B*T`），`D` 是**最后一维**；要求 `x` 行主序、`D` 连续。
- `xs` 是 RMSNorm 前向**必须**输出的中间量（`rsqrt(mean(x²)+eps)`，长度 `M`），
  反向要用它 —— 不能省，也不要用 `torch` 的 `save_for_backward` 重复存。

**strided 版的意义**：`F.silu(a) * b` 里的 `a`、`b` 常常是同一个大张量切出来的
chunk（QKV 融合后的视图）。strided 版直接吃这个视图，**不复制**。

#### Python 侧两条接法

```python
import fused_cpu                       # 显式调用，四个都有 autograd
h = fused_cpu.fused_add_scale_rmsnorm(x, attn_out, self.ls1, self.ln1_w, eps=1e-6)

import enable_fused                    # 一键 monkey-patch 到模型类方法
enable_fused.enable()                  # 只融合 RMSNorm：实测 +5.0~8.0%
enable_fused.enable(block=True)        # 再加残差+LayerScale：+5.5~7.1%
```
★ 收益来自**带宽**：对算术强度远高于拐点的负载（卷积为主的 UNet）≈ 0。
★ `enable_fused` 必须在**建模型之前**调用（patch 的是类方法）；DLL 里没有 `cfused_*`
导出时会直接抛 `RuntimeError`，需先按 `QUICKSTART.md` §2 重新编译。
★ 数值：与 eager 对拍 `max|Δ| ~1e-7`，`state_dict` 键名不变 ⇒ checkpoint 可互载。

#### NT store（非临时存储）

这族里凡"大数组纯写"的地方（8-bit 反量化写出、`fused_add_scale`、`fused_swiglu`），
都会在满足条件时走 `_mm256_stream_ps`。

**原理**：普通存储触发 write-allocate（RFO，先把目标 cache line 读进来再写回），
凭空多出 1/3 的内存流量；NT store 绕过 cache，目标行不读直接写。

**实测（`membw3.c`，纯 AVX2，48/192 MB 足迹，6 线程）**：

| kernel | 普通存储 | NT store | 比值 |
|---|---|---|---|
| copy | 13.40 GB/s | **25.40** | 1.90× |
| triad | 16.09 | **23.86** | 1.48× |

**阈值是运行时发现的，不要硬编码**：

```c
use_nt = bnb_is_aligned_for_nt(out)                        /* 32 字节对齐 */
      && (n * sizeof(T) >= bnb_nt_threshold_bytes());      /* 输出够大 */
```
```
· 输出 <= 1.0 MB : 普通存储赢（NT 亏 0.69~0.73×）—— 因为它把还要用的数据踢出 cache
· 输出 >= 4.2 MB : NT 赢 2.0~3.1×
· 阈值按【运行时 L3 大小】推导（L3 在 8/12/32+ MB 之间变）
```

⚠️ **反面教材**：优化器的 `p` 写入**不能**用 NT —— 那里是读-改-写，
cache line 已经被读过，普通 store 只是标脏，NT 反而强制刷出 ⇒ **倒退 21%**。

#### `gemv_fp16w_inference_cpu_*`：已导出，**尚未接 Python**

三个变体按输出精度分（`_fp32` / `_bf16` / `_fp16`）。

**用途**：权重存 fp16、算子在 fp32 里累加 —— 权重流量减半，而 fp32 的 FMA 吞吐不变。
这是「4-bit 推理在 AVX2-only CPU 上净亏」那个结论的**替代解**：4-bit 需要解包指令
（AVX2 上没有 VNNI，解包反而成为瓶颈），fp16 不需要。

**当前状态必须说清**：
```
· C 侧：已实现、已导出（pythonInterface.cpp L886-904）、已编进 DLL
· Python 侧：没有调用点（全仓 grep `gemv_fp16w` 只命中 C 侧）
⇒ 目前只能从 C/C++ 或 ctypes 直接调用；还没有 LinearFP16W 之类的 nn.Module 封装。
   若要在 Python 里用，最小做法是照 fused_cpu.py 的样子写个 ctypes 绑定。
```
★ 记录这一条的目的：**不要让读者以为它已经能用** —— 已导出 ≠ 已接线。

**dev15 状态**：仍未接入 Python。接线需要三步：①在 `bitsandbytes/_ops.py` 用
`torch.library.define` 定义 `gemv_fp16w` 算子；②注册 CPU kernel，经 ctypes 调
`cgemv_fp16w_inference_cpu_{fp32,bf16,fp16}`；③在 `functional.py` 加公开 API + 单测。
C 侧（含三条导出）已经完备，纯属缺一层 Python 包装。

#### 复跑这些数字

```bat
py -3.11 scripts/test/test_fused_kernels.py        :: 四个核的对拍（前向+反向）+ 计时
py -3.11 scripts/bench/bench_fused_final.py         :: 端到端（RMSNorm + 残差都走融合）
py -3.11 scripts/bench/bench_fused_e2e3.py          :: v1/v2/v3 三种接法对比
py -3.11 scripts/bench/bench_l3_vs_swiglu.py        :: 融合 vs 单独算（隔离对照）
py -3.11 scripts/bench/bench_r5_threads.py          :: 线程数（R5-4500U 上 5 线程最优，6 线程慢 5.9%）
```

### 3.6 GDN 接入 Transformers（gdn_cpu.py）

- Transformers 5.15 中 Qwen3-Next/3.5 的 GDN 慢路径符号为
  `torch_recurrent_gated_delta_rule` 与 `torch_chunk_gated_delta_rule`
  （而非旧版 `fused_recurrent_gated_delta_rule`），模型 forward 动态查询；
  `patch_transformers()` 同时替换这三个符号；
- 语义对齐：慢路径在函数内部对 query 乘 `1/sqrt(K)`，而融合内核默认不缩放，
  在 dispatch 层补缩放；顺序改为「先 L2 归一化、后缩放」；
- 非 CPU 张量 / 非 GDN 场景保持原行为；varlen（`cu_seqlens`）不支持时回退原路径。

### 3.7 EFST：MoE 专家专项微调（efst.py）

**目标**：MoE 模型在纯 CPU / 低内存环境下微调——只训练被选中的专家（及可选 router），
冻结其余全部参数。冻结参数不产生梯度、不占优化器状态，直接压缩内存。

**核心机制**：
- `freeze_all` + `unfreeze_experts`：只解冻 `expert_indices` 指定的专家（可手动，或用
  校准数据 `collect_expert_usage` / `select_top_experts` 按路由热度自动选 `top_k` 个）；
- `add_lora_to_experts`：给选中专家注入 LoRA，把可训练量压到 adapter 级别；
- 自动识别常见专家结构（`experts` / `moe` / `block_sparse_moe`）。

**支持的专家结构与注意点（已实测）**：
- **经典 ModuleList/ModuleDict**：专家容器（如 `mlp.experts`）的**子模块即专家**，
  各专家独立子模块 → 可逐专家解冻 + 注入 LoRA。实测（8 专家模型，top_k=3）：
  `find_expert_groups` 识别出 8 专家、自动选最热 3 个、**冻结其余 5 个**、可训练
  34856→4872（14%）且 loss 收敛。
- **3D 张量专家**：见下方专节（Qwen3Next/Qwen3.5）。
- ⚠️ **嵌套 gate+experts 的自定义 block**（如 `TinyMoEBlock` 内部含 `gate` + `experts`
  ModuleList）：`find_expert_groups` 会把**整个 block** 当专家容器、把 `gate` + `experts`
  两个子模块当成 2 个"专家"，**不会展开 `experts` ModuleList 到 8 个**。若模型是
  标准 MoE（`mlp.experts` = 专家 ModuleList）则无此问题；已实测标准结构 EFST 完全正确。

**3D 张量专家支持（transformers 5.15+ Qwen3Next/Qwen3.5）**：
新版 MoE 专家权重是 `[num_experts, ...]` 大 Parameter（`Qwen3NextExperts` 的
`gate_up_proj` / `down_proj`），无独立子模块。EFST：
- **识别**：类型名含 expert/moe 且持有 3D 参数 → 建 tensor 专家组；
- **路由统计**：用 forward 的 `top_k_index` 逐 token 计数，按专家粒度选热专家；
- **按行解冻**：`split_3d_expert_params` 将 3D 张量拆成 `ParameterList`（PyTorch
  requires_grad 是参数级，不拆无法按行冻），并把 forward 换成逐专家循环版；
- **LoRA 回退**：tensor 专家无 `nn.Linear` 子模块，无法注入 LoRA —— `lora=True`
  时对 tensor 专家**自动回退为直接解冻选中专家行**（经典专家仍走 LoRA）；
- **注意**：拆分后 `state_dict` 键从 `gate_up_proj` 变为 `gate_up_proj.0`… ——
  先 `apply_efst` 再加载权重，保持键一致。

**实测**（i5-10400，随机初始化 Qwen3Next 3 层混合模型）：
3 个 tensor 专家组 × 8 专家、top-2 选择 → 可训练参数 725,712 → 143,600（19.8%），
60 步训练 loss 下降 23% 且收敛正常。

**入口**：`from efst import EFSTConfig, apply_efst`；配合
`bitsandbytes.gdn_cpu.patch_transformers()` + `bnb.optim.AdamW8bit(...)` 使用
（8bit 优化器只给可训练参数分配状态）。

### 3.8 核显（DirectML）块级常驻执行器（gpu_scheduler.py，实验性）

**设计动机**：无独立显存机型（R5-4500U 共享 DDR4-2667）。**按访问模式分开实测**：
streaming read 上限约 25 GB/s、NT store 约 22 GB/s、普通 store 载荷约 8.7 GB/s（含 RFO 的真实
DRAM 流量约 17 GB/s）、copy 双向约 25~26 GB/s（单程约 12.5~13.1 GB/s）；理论值 42.7 GB/s
只作理论参照，不参与任何百分比。在这种机器上，带宽调度没有增量可挖；唯一有效的形态是**减流量 + 少
同步**：冻结基座权重常驻核显（每步 0 权重传输）、前向+反向整步在核显上执行、每步
只同步一次。

**结论**：

| 形态 | 结果 |
|---|---|
| 逐算子调度（每算子排队+排空） | 慢约 2 倍 —— `torch_directml` 每次 `.to("cpu")/item()` 是**整队列排空**，单次约 10~15ms |
| 大 GEMM 流水线（50×2048²，末尾同步一次） | 294.5 GFLOPS vs CPU 226.7 = **1.30×** |
| 真实 Qwen 结构全链 seq=128（权重常驻） | **1.35×** |
| 同全链 seq=512 | 0.70×（DML 的 `F.sdpa` 长序列 3~7× 慢于 CPU；`multi_head_attention` 专用内核需新驱动，R5-4500U 的 27.20.11032 不支持） |

**实现要点**（`IgpuExecutor`，`scripts/misc/train.py --igpu` 的底层）：
- `prepare(tokens=)`：前置检查（DirectML 可用 / 全 fp32 / 基座内存 ≤ 上限 / 每步
  token ≤ `GPU_SCHED_MAX_TOKENS` 默认 256 / 启动时 GEMM 校准达标），成功后
  `model.to(DML)` 整体常驻，并为可训练参数建立 CPU 镜像；失败返回原因、调用方回退
  纯 CPU；
- `grad_to_cpu()`：可训练参数梯度拷回 CPU 镜像（供 bnb 8bit 优化器），并清空核显侧
  梯度——这是训练中唯一的 DML 同步点；
- `weights_from_cpu()`：优化器更新后的权重拷回核显；两处往返量仅适配器规模，可忽略；
- 调用方（scripts/misc/train.py）每步末尾执行一次 `loss.item()`，即整队列排空点；每步只允许一次。

**换机自适应（Intel UHD 630 等，R8）**：不同核显算力差异极大，固定参数无法跨机复用，
故执行器默认自适应，无需逐台手调：
- **内存上限按整机内存等比缩放**：16GB→7000MB、12GB→5250MB、8GB→3500MB
  （`min(7000, RAM×7/16)`；核显共享内存 + DML 运行时约 0.5~1GB 额外开销，
  小内存机型必须收紧；显式 `--igpu_mem_mb` / `GPU_SCHED_MEM_MB` 可覆盖）；
- **启动时 GEMM 校准**（`calibrate_gpu()`）：用 2048² 流水线 GEMM（两轮取较好、
  长预热让核显爬频——单轮实测有 ±0.1 抖动）实测核显/CPU 吞吐比，低于
  `GPU_SCHED_CALIB_MIN`（默认 1.10，`--igpu_min_gain 0` 跳过）自动回退并打印实测值。
  R5-4500U（Vega 6）稳态校准 1.2~1.5x → 启用；UHD 630 预期低于门槛 → 自动回退，
  即「弱核显机器开 --igpu 无害，只是自动不生效」。换机自查：
  `python gpu_scheduler.py` 末行直接打印校准值与判定。

**CPU/核显异步并发：技术成立、训练负收益（R9，收关）**：torch-directml 为
「排空时才执行」的懒执行模型（入队 ~0.3ms，CPU 空转 800ms 后排空仍需完整执行
时间），普通「入队后 CPU 干活」天然串行；唯一能触发真并发的形态是**后台排空
线程**（主线程入队 + 后台线程 `.cpu()` 排空 + 主线程并发算 CPU，混合负载实测
1.32×，两端共享 DDR4 各劣化 ~1.6×）。但用于训练（微批数据并行半 CPU 半 DML）
实测 0.83× vs 常驻——R5-4500U 上 DML 快于 CPU，分给 CPU 的批量连带宽争用一起坐上
关键路径，最优分配＝全部给 DML（即常驻执行器）。非主线程入队为竞态行为
（曾触发裸 RuntimeError），不可依赖。探针：`jiaoben/igpu_async_probe.py` /
`igpu_async_drain_probe.py`。

**普适准则**：CPU/核显并发只在**两设备算力接近**、或**负载天然分属各自强项**时才有正
收益；若一设备明显更快（R5-4500U 上 DML ≈ 1.6× CPU），最优分配＝**全部给快设备**（常驻执行器），
任何「半 CPU 半核显」都会让慢的那半连同带宽争用坐上关键路径。适用于任何「主快副慢」
的异构加速：先测两设备吞吐比，明显 >1（如 1.2~1.5×）就别拆给慢设备；接近 1 或某类算子
本就是慢设备强项时才值得异步，且必须块级/整步一次同步。

**生图（SD）训练不用核显（R8 实测，方向关闭）**：SD UNet 主力算子在 DML 上全面
落后——conv3×3 主力形状 0.50~0.90×、S=1024 自注意力 0.14×（7 倍慢）、投影 GEMM
0.38~0.65×（oneDNN 的 conv/小 GEMM 在 6 核 AVX2 上太强，弱核显无算力优势）；
且 torch-directml 与 diffusers 0.40 存在版本墙（见下条），全链 DML 反向还会触发
插件崩溃。生图训练维持纯 CPU（fp32）路线。

**torch-directml 版本墙（scripts/misc/torch241_compat.py）**：安装 torch-directml 会把 torch
降级到 2.4.1（其硬性依赖），导致 diffusers 0.40 导入即崩（字符串注解的
`infer_schema`、缺 `flex_attention`、`sdpa` 无 `enable_gqa` 三处不兼容）。项目提供
`scripts/misc/torch241_compat.py` 运行时兼容层（幂等，torch≥2.5 自动跳过），凡装了
torch-directml 的环境跑 SD/生图脚本必须在 `import diffusers` 之前引入。
另注意：DML 上「先 `model.to(DML)` 再改 `requires_grad`」会**静默丢梯度图**，
必须先设 requires_grad 再迁移。

**算子兼容性**（DML autograd 实测矩阵，独立进程防队列死锁级联）：
matmul / gelu / `F.softmax` / `F.rms_norm` / SDPA / 因果 `masked_fill` / dropout /
cat / 切片 / RoPE / embedding 查表+反向 —— 全部可用；
- ⚠ `F.layer_norm` 反向仅支持「叶子输入」（贴在 matmul 后必挂）→ 需手搓
  `(x-μ)/√(σ²+ε)·γ+β`（GPT2 系模型注意；Qwen 系用 RMSNorm 无此问题）；
- ⚠ embedding 反向走 `index_add` CPU fallback（可用，有性能提示）；
- ⚠ 手搓 softmax 中的 max 反向撞 DML scatter 限制 → 用 `F.softmax` 即可。

**界限**：量化基座（QuantLinear 等）与 `--flash`（disk_balancer）组合暂不支持；
小模型（H<1024）与长序列（seq>256）为负收益区间，执行器自动拒绝并回退纯 CPU；
生图（SD）训练为已证实的负收益 + 环境不兼容方向，不走核显（见上）。

**设备兼容性**：本执行器基于通用 DirectML（D3D12）接口，已在 AMD Radeon(TM)
Graphics（R5-4500U）实测；Intel UHD 630（i5-10400 等）走同一接口，但核显相对
CPU 更弱，预期收益低于 AMD 机型。`prepare()` 会在检测到软件适配器
（Microsoft Basic Render Driver）时拒绝启用并提示安装厂商驱动；经 `iGPU_name()`
上报设备名（`description()` 输出）。换机自查入口：`py -3.11 gpu_scheduler.py`
（打印设备名与可用性）。

**另一条路**：跨平台的 OpenCL/CLBlast（§3.9）不依赖 DirectML，用于测量核显的真实能力；
两条路的收益/限制/适用区间见 `TECH_REPORT.md` §3.8 的对照表 —— 它们回答的是不同的问题。

---

### 3.9 核显后端（OpenCL/CLBlast）：调用约定、fp16 与设备常驻步

**为什么另起一条路**：DirectML 执行器（§3.8）只能在 Windows 上跑，且受驱动算子支持限制。
OpenCL + CLBlast 用来把"核显能算什么、算到多快"测量清楚——它不依赖 torch_directml。

**列主序调用约定（核心修复）**：CLBlast 的 C API 按列主序解释矩阵。行主序思维下，立方矩阵
碰巧能对（转置后仍立方），**非立方矩阵则返回参数校验错误**（-1011/-1015/-1016，不是内核崩溃）。
正确做法是把"行主序的 C=A@B"映射成一次列主序 Sgemm（零拷贝，转置只体现在 m/n 与 lda/ldb/ldc 上，
见 QUICKSTART §4.11 的映射式）。这解释了整整一轮"CLBlast 在真实形状上不能用"的误判。

**fp16 纯运算**：AMD 驱动下编译器不会为 `mad` 生成 packed f16 指令，但 ISA 里有
`v_pk_add_f16`。用 unroll ×4 + 16~24 个独立累加器 + worksize 98304 的 OpenCL 内核，实测
**1290 GFLOPS**（= GT 1030 理论值 1127 的 1.14×）。GEMM 另算：fp16 GEMM 最高 1039（0.92×），
fp32 GEMM 655（0.58×）——纯运算峰值不等于 GEMM 峰值。

**设备常驻训练步**：早期版本每步都在 host 与 device 之间来回（下载 y 47 ms、torch 里算 loss
16 ms、numpy 转置 32 ms、上传 4 ms），host 胶水吃掉收益。常驻版的形态是：y 留在设备缓冲、
一个小内核算 `d = y - target` 并同时写出梯度与其转置、两阶段归约 `sum(d²)`；host 每步只见
4 字节 loss 和下一批数据。

**dev16 重测（R5-4500U / gfx90c，同一台机器，漂移参考 0.96×）**：2048 宽层 CPU 239.2 ms →
设备 96.8 ms（**2.47×**，逐步骤上传）；1024 层 73.0 → 31.3 ms（**2.33×**，x/target 常驻）；
512 层 8.45 → 8.79 ms（0.96×，常驻，基本持平）。权重相对误差 6.7e-05。旧值（1.50× / 1.35× /
CPU 快 1.24×）测于旧 harness，三处问题都会压低设备臂或抬高 CPU 臂：

1. **batch 预取留在计时区内、却不在任何分项里**。`Xt[idx]` / `Yt[idx]` 的花式索引每步约 30 ms，
   两个臂都付，于是比值被压向 1。现在预取放在计时之前。
2. **转置是散写**。`gyT[n*B+b]` 与 `pT[k*N+n]` 每个元素一次 4 字节、非合并写：`lossgrad`
   实测 21.8 ms，去掉转置只剩 2.4 ms；改成 16×16 分块后 8.1 ms（逐位一致），`adam` 27 → 16.3 ms。
   分块必须是 16×16 —— R5-4500U 的 `max_work_group_size` 只有 **256**，32×32 直接
   `INVALID_WORK_GROUP_SIZE`。
3. **loss 归约是单工作组串行**：256 个线程扫 420 万元素约 22 ms，且没被计时（藏在"未计账"里）。
   改成两阶段（512 组部分和 + 一组收尾）后 0.9 ms，分项与整步对齐到 ±0.3 ms。

**常驻不总是更快**：2048 宽层用逐步骤上传（96.8 ms），用常驻反而 105.8–110.2 ms —— CLBlast
在 `b_off` 非零时走慢路径，那次 dW GEMM 从 31 ms 涨到 48 ms。1024 及以下常驻更快。

**OpenCL 侧三条会让驱动直接 fast-fail（`0xC0000409`，无异常、无栈）的坑**：
① 从未被写过的缓冲被 CLBlast 读 —— 先 `enqueue_copy` 一次把页落实；
② 往队列里堆几千次 GEMM 而不 `finish()` —— 每个阶段一次同步是硬要求；
③ 32×32 的分块超出 `max_work_group_size`（R5-4500U 为 256）。

**为什么不能用"CPU+核显并发"**：两者共享 8 MB L3，CPU 工作集把核显的工作集挤出去。
三档对照（CPU 单线程负载 → 核显相对空闲时的吞吐）：纯 ALU 自旋（工作集 0）**1.03×**、
`torch.mm` 256³（0.8 MB）**1.96×**、`torch.mm` 2048³（48 MB）**6.08×**。
⇒ 一个满功耗零访存的负载只让核显掉 3%，而工作集越大掉得越多 —— **机制是共享 L3 被挤，不是功耗仲裁**
（功耗仲裁是开关式的，缓存争抢是连续可调的）。


**边界**：脚本级、未进 wheel；需要 `pyopencl` 与 CLBlast 动态库；M=1 归 CPU、M≥64 才归核显。

### 3.10 4-bit 优化器内核：块级 4-bit 状态 + AVX2 打包

**只换存储层**：8-bit 优化器的模板已把"AdamW 数学"与"状态存储"分开，4-bit 版本只替换存储
（`state1/state2` 每元素 4 bit，另加每 256 元素一个 fp32 absmax）。码表是 16 个对称电平，
码 0 = −1、码 15 = +1。

**两个实现细节**：① 打包必须用 `pshufb` 而不是饱和加法（`packus` 会把负数饱和掉，状态码
静默错）；② 舍入不调用库函数（call-free rounding），否则每个参数两次函数调用的开销会把
"少一半字节"的收益吃掉。标量参考实现与独立 numpy 版本 50 步逐位一致。

**速度的两个区间**：1M 参数时 0.658 ms vs 8-bit 1.682 ms（2.56×，内核比较隔离了状态宽度）；
参数规模 ≥64M 时收益降到 1.74×（5 次 1.69~1.81）——状态流量与参数/梯度流量的比例随规模变化，
说明"2.63×"只是 1M 参数的数字，不能外推。

### 3.11 NF2/NF3：N-bit 打包格式与"按测量选 level"

**打包**：n 个值每个 `bits` 位，从 LSB 开始连续写入 `ceil(n*bits/8)` 字节；值 k 从 bit
`k*bits` 开始，**3-bit 会跨字节边界**（2/4-bit 不会）。写错是静默的，所以模块自带
"打包已知索引序列→读回比对"的自检。

**电平选择由测量决定**：在 32×32 AR 模型上，2-bit 时 NF 比 uniform 好 11%（5.6206 vs
5.6354）；3-bit 时 NF 只领先 0.0003（噪声内）⇒ 3-bit 用 uniform，让解码保持一次乘加。
存储公式是 `bits + 32/block`：block=64 时 2-bit 为 2.5 bit/权重、3-bit 为 3.5 bit/权重。

**为什么不用现成的 8-bit 索引路径**：通用路径按 8-bit 索引查任意码表，**存储不省**；
要省存储必须把索引位宽本身降下来——这就是两个模块存在的理由。

### 3.12 AVX-512 后端：分派、守卫与"为什么需要构建机自己支持"

**代码形态**：手写 AVX-512 内核包在 `#if defined(__AVX512F__)` 里，入口再套一层运行时守卫
`if (has_avx512f())`；基础路径则用 `#pragma GCC target("avx2,fma,no-avx512f")` 防止编译器在
普通函数里发射 EVEX 编码。`CMakeLists.txt` 的 `BNB_ENABLE_AVX512` 默认 OFF。

**为什么必须"构建机自己跑得动 AVX-512"**：`-mavx512f` 是**整 TU** 级编译开关。实测在 R5-4500U 上
（AVX2-only）强行编译：产物 330 KB、1861 条 zmm 指令，一跑自检就 `Illegal instruction (132)`；
把 zmm 归属到函数后发现，崩溃点不是手写内核，而是 `dequantizeBlockwise4bit/8bitCpu`、
`fused_rmsnorm_bwd_cpu`、`optimizer_update_8bit_blockwise_cpu` 这些**每台机器都会调用**的普通
函数被自动向量化了。⇒ 这就是 CMake 要求"探针在构建机上真跑一遍"的物理原因。

**数值与分派已验证**：在真正的 AVX-512 机器上，5 个内核与 AVX2 构建逐位一致；AVX-512 库自己的
`has_avx512f_cpu()` 返回 True（即守卫成立）。

**收益边界**：硬件峰值是真的（全宽 512 位机器 fp32 2.02×、BF16 点积 2.71×），但现有 AVX-512
内核都是 memory-bound 的（反量化、优化器状态更新、4-bit GEMV），实测只有 0.97~1.02×。
**要拿到峰值收益，必须新写 compute-bound 的 AVX-512 内核（BF16 / VNNI / GEMM），而不是把现有
内核用 AVX-512 编译一遍。**

**双库与选路的实现（本轮）**：AVX-512 版本单独编成 `libbitsandbytes_cpu_avx512.*`，和 AVX2
版本一起分发。加载前由 `bitsandbytes/_cpu_caps.py` 判断能力：优先 torch 的
`get_cpu_capability()`，Linux 上回退 `/proc/cpuinfo`；Windows 上无 torch 时返回"不支持"
（**拒绝加载永远安全，猜错会 SIGILL**）。`cextension.LOADED_NATIVE_LIB` 记录实际加载的路径，
`gdn_cpu._candidate_paths()` 用同一判定，`bitsandbytes-cpu doctor` 打印这三个判定。
`BNB_CPU_DISABLE_AVX512` / `BNB_CPU_FORCE_AVX512` 是强制开关（后者只应在支持 AVX-512 的
机器上用）。构建侧：Linux `build_linux.sh --avx512` 一次出两个 .so；Windows 用
`BNB_BUILD_AVX512=1` 走 `build_manual.bat`。

**第三产物：generic（无 AVX2）**。运行时守卫**不能**替代"二进制里没有 AVX2 指令"：常规构建
整体用 `-mavx2 -mfma` 编译，编译器可以在任何函数（包括标量孪生和胶水代码）里发射 AVX2/FMA。
`--generic` 用 `-march=x86-64 -DBNB_CPU_PORTABLE=1`：① 31 处 `__AVX2__ || x86` 守卫改成
`BNB_AVX2_CODE && ...`，整块 AVX2 代码被预处理掉；② `has_avx2_cpu()` 直接返回 false；
③ `cpu_gdn.cpp` 的 `VO<true>` 与 `<true>` 分派实例不编译，只剩标量孪生。构建后断言
`objdump` 里 AVX 指令 = 0（R5-4500U 上实测：144 KB、**0 条**、便携版 selftest **5/5 PASS**）。
选路三级：AVX-512 → AVX2 → generic（`BNB_CPU_FORCE_GENERIC=1` 强制 generic）。

**构建 flags 的可移植性契约（真机抓到的一次事故，2026-10-18）**：AVX2 产物必须用**显式**
`-mavx2 -mfma -mf16c` 生成，**不能用 `-march=native`**。在 AVX-512 构建机上 `-march=native`
的含义是 AVX-512，于是"AVX2 基线"产物里出现 **1204 条 zmm 指令** —— 这份 .so 发给 AVX2 机器
会 SIGILL，而它正是默认分发给 AVX2 用户的那份。修复：`build_linux.sh` 代码生成固定显式 flags，
并在构建后**断言 zmm 行数 = 0**（非 0 直接 exit 3）；`avx512/dual_lib_e2e.sh` 也做同样的断言。
R5-4500U（AVX2 构建机）重编验证：0 / 1856 条。

## 4. 内存策略：为什么「量化冻结层」而不是「降权重存储精度」

| 方案 | 权重内存 | 5 步耗时（1.7B+i5） | 结论 |
|---|---|---|---|
| fp32（基准） | 6.8GB | 36.8s | 基准 |
| 8bit 量化 + 前向 dequant | ~1.8GB | 375s（≈10×） | 负收益：逐层转换开销 + 量化期峰值内存 → swap |
| bf16 存储 + .float() | ~3.4GB | 1058s（≈29×） | 负收益：每步全权重转换 |
| **fp32 + 控制激活 + 8bit 优化器** | — | 基准 | **推荐** |

结论：AVX2 CPU 上**拒绝**降基座权重精度做训练；内存优化靠
「控制 max_length/batch + 8bit 优化器 + （可选）冻结层量化」。
gemm_8bit 为「真 8bit 冻结层、零 fp32 临时」提供了可能（详见第 3.4 节）。

---

## 5. 构建与测试

| 平台 | 命令 | 产物 |
|---|---|---|
| Windows x86/64 | `build_manual\build_manual.bat amd`（VS x64 终端） | `bitsandbytes\bitsandbytes\libbitsandbytes_cpu.dll` |
| Linux x86_64/aarch64 | `bash build_linux.sh` | `bitsandbytes\libbitsandbytes_cpu.so` |

**自检**（无 torch，内核级）：
```
bash build_linux.sh --selftest
# 或直接编译运行: clang/g++ -I csrc selftest_cpu.c csrc/cpu_ops.cpp csrc/cpu_gdn.cpp csrc/pythonInterface.cpp
# 覆盖: quantize 往返 / gemm_8bit / 4bit GEMV / 8bit 优化器
```

Windows 侧等价入口（MSVC 没有 `clang++ a.c` 这种形式，见脚本头注释）：
```
build_manual\selftest_win.bat        REM 在 VS x64 终端里运行；实测 4/4 PASS，退出码 0
```
该脚本带 `/TP`（把 `.c` 当 C++ 编译，与 Linux 行交给 `g++` 的效果一致），
并带 `/we4556`：把「intrinsic 立即数越界」从警告升级为错误——**这正是 GCC/Clang 的默认行为**，
所以在 MSVC 上干净通过，才是「内核可移植到 gcc/clang」的真证据，而不是假通过。

**完整自检**（需 torch）：
```
python -m bitsandbytes.gdn_cpu    # 应输出 selftest PASSED
python scripts/misc/stress_opt.py             # 210 组合 0 失败（LLM 侧回归）
```

---

## 6. 已知约束与问题

1. **AVX2 机器禁用 bf16**：bf16 GEMM 由 oneDNN 软件模拟，单次 >90s 近乎卡死——训练务必 fp32。
2. **gemm_8bit 与线性 code map**：默认 `create_dynamic_map()` 是非线性映射，无法 FMA 折叠；8bit 量化请传 `code=torch.arange(256)*(2/255)-1`。
3. **换行符（LF vs CRLF）跨编译**：`.gitattributes` 强制 C/C++/sh 为 **LF**（clone 后自动 LF）。MSVC `cl` 在 GBK 代码页下解析 LF 源的中文注释会吞行——**Windows 编译必须在 `build_manual.bat` 加 `/utf-8`**（已内置）；Linux `g++` 天然处理 LF。LF + `/utf-8` = 跨平台一致且稳定。
4. **8bit 优化器 state 需初始化**：首次使用前 state 码与 absmax 需有效（0 状态 = absmax 全 0），否则产生 NaN。
5. **4bit GEMV 的 ldb**：packed B 的行距为 `K/2`，不是 K。
6. **非 AVX2 x86（已支持：generic 产物）**：`build_linux.sh --generic` 产出
   `libbitsandbytes_cpu_generic.so`（编译期去掉全部 AVX2/FMA，构建断言 AVX 指令=0），
   载入端三级选择（AVX-512 → AVX2 → generic）；便携版 selftest 5/5 PASS，
   `BNB_CPU_FORCE_GENERIC=1` 可强制。真·非 AVX2 的动态验证用 qemu-user（-cpu Nehalem，
   e2e 脚本内置、可选）。⚠️ Windows 暂只有 AVX2 DLL。
   （历史：**运行时**那一半本来就有——所有 AVX2 内核都有 `has_avx2_cpu()`（CPUID+XGETBV）守卫、`cpu_gdn.cpp` 用 `VO<true>/VO<false>` 模板孪生、`BNB_CPU_NO_AVX2=1` 可强制标量路径（A/B 测试用，实测 selftest 5/5 PASS）。**但"二进制层面的保证"没有**：分发的产物整体按 `-mavx2 -mfma`（Windows `/arch:AVX2`）编译，编译器可以在**任何函数**（包括标量孪生和胶水代码）里发射 AVX2/FMA 指令 ⇒ 在真正的非 AVX2 x86 上不保证能跑。而且 `build_linux.sh --no-avx2` 的通用 x86-64 构建**目前编译不过**（`cpu_ops.cpp` / `cpu_gdn.cpp` 的 intrinsics 用 `__GNUC__ && x86` / `GDN_X86` 守卫而不是 `__AVX2__`，`-march=x86-64` 下报 `target specific option mismatch`）。**⇒ 现状：x86 的硬下限是 AVX2（本文档与报告 §7.1 的约定）；要支持非 AVX2，需按 AVX-512 双库的同一模式增加第三个 generic 产物（AVX2 内核隔离到独立 TU / target 属性函数 + 载入端按 CPUID 三级选择 + 构建断言"generic 产物 0 条 ymm/vfmadd"）。**
7. **disk_balancer 在 WSL 里对宿主 NTFS 做 9P 卸载 = 严重风险（会扰 MFT，务必排除）**：在 **WSL** 上跑 disk_balancer（`--flash`）时，它的 **Linux 分支（`detect_disks`）会把宿主 Windows 的 NTFS 挂载（`/mnt/c`、`/mnt/d`，经**微软 9P 协议**）当成普通磁盘**，去对它们做冷参数卸载（SSD/HDD 读写）。**9P（网络文件系统语义）在高负载/逼近内存极限下对 NTFS 做高频读写/删除 → NTFS MFT 元数据经 9P 未正确落盘 → 文件系统异常 / 数据丢失**（实测案例：i5 WSL 生图高负载跑 `--flash -a` 后，宿主 D 盘疑似 MFT 紊乱、文件丢失、C 盘受影响）。**根因已定位：disk_balancer 的 Linux 分支未排除 WSL 的 9P/NTFS 挂载点。** **修复：`detect_disks`/`_get_disk_io` 必须排除 `9p`/`fuse`/宿主 NTFS 挂载**（fstype 非 `vfat`/`ntfs`/`9p`/`fuse`，mountpoint 非 `/mnt/[a-z]`），**绝不对宿主 NTFS（`/mnt/c`、`/mnt/d`）做冷参数卸载**；WSL 里遇到 9P/fuse 挂载应跳过/降级（不卸载冷参数，宁可不做也要安全）。**若已出现文件丢失**：① 立即停止 D 盘写入；② **先只读 `chkdsk <盘>:`（不带 /f）**；③ **不要 `chkdsk /f` / 格式化**（会把可恢复数据标记丢失）；④ 优先备份能读出的数据，数据恢复工具（TestDisk/Recuva）装 C 盘/另一盘运行、别写 D 盘。
8. **Qwen3/Qwen3.5 训练需 `transformers>=5.15.0`（否则 CPU backward 段错误）**：实测 **`transformers 5.6.0` + torch 2.13+cpu 在 R5 (AVX2) 上对 `Qwen3ForCausalLM` 做 `loss.backward()` 会触发 `Windows fatal exception: access violation`**（前向正常，纯 torch(不经过 bnb) 也一样崩——是 transformers 5.6.0 的 Qwen3 CPU backward bug，**与 bnb DLL 无关**）。**换 `transformers==5.15.0` 后 backward 恢复正常**。→ **环境要求：`pip install "transformers>=5.15.0"`**。验证脚本：`python tools/verify_train_release.py --model <本地模型目录>`（免联网、免 tokenizer）。注意：`llamafactory 0.9.5` 与 transformers>5.6.0 存在依赖冲突，若同时用 llamafactory 需单独评估版本。
9. **AVX512 / AVX512-BF16 守卫：5 处全部合法、0 雷 —— 但其中一处极易读反**。逐处判定（读源码原文，不看注释结论）：① `ops.py:20` 的 `_has_avx512` 只是标志位；② `ops.py:29` `if torch.__version__>=(2,6) and _has_avx512:` 才注册 `int8_linear_matmul`——这是**避免**掉进 `torch._int_mm` 在无 AVX-512 时的 **scalar 回退（源码注释：比 fp32 matmul 慢得多）**，守卫方向是对的；③ `ops.py:153` `avx512_fallback = _has_avx512 and blocksize>=2048` 是 **AVX512 实现自身**在大 blocksize 时的精度回退，AVX2 机器上短路、不受影响；④ `ops.py:253` `if has_avx512bf16():` 现在**只包住 HuggingFace `kernels-community` 外部 kernel 的动态加载**，而 `@register_kernel("bitsandbytes::gemv_4bit","cpu")` 在 `:268`、**缩进与 `:253` 同级 ⇒ 无条件注册**；⑤ `nn/modules.py:573` 的 `support_avx512bf16_for_cpu` 只在 `forward` 里决定是否做 `_convert_weight_packed_for_cpu`（AVX512-BF16 专用打包），且**额外要求 `not self.training` 且 `x.requires_grad == False`** ⇒ **训练路径永不触发**。**★ 最易读反的一处**：`backends/cpu/ops.py` 的 `gemm_4bit_forward_kernel = None` 是 `can_fuse` 的**首个条件**（`gemm_4bit_forward_kernel is None`）⇒ 在 **AVX2 机器上它正是 None，才使 `can_fuse` 可能为 True、才用上本 fork 自己的融合内核**（见 §3.5.1）；而有 AVX512-BF16 且装了 `kernels` 包时它非 None，反而去走外部 kernel。**⇒ 那个 `= None` 是"能够走融合内核"的前提，不是"被迫走慢路"。** **另有两条真实存在、但互不相同的事故，别再混为一谈**：① §3.5 的**回退调错 C 符号**（`gemv_4bit_inference_cpu_fp4/nf4_bf16` 只在 AVX512+BF16 构建下存在 ⇒ AVX2 上 AttributeError；且 nf4 传 `data_type=0` ⇒ 内核早退、**输出全 0 且无报错**）；② `@register_kernel("bitsandbytes::gemv_4bit","cpu")` 曾被 `if has_avx512bf16():` **整块包住** ⇒ AVX2 上**根本没有 CPU 注册**、静默退到 default 后端「整块反量化 + 稠密线性」，实测 **12.3 ms vs 1.16 ms（10.6×）**。②已于 **2026-09-22** 修复（注册移出守卫、改为无条件），修复前快照留在 `backends/cpu/ops.py.bak_gemvfix`。
