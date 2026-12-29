# 技术报告：纯 CPU 环境的 bitsandbytes 爆改与训练加速

**范畴**：面向无 NVIDIA GPU（仅 CPU，AVX2 / ARM64 NEON，12–16GB 内存）机器的
大模型微调与生图训练加速工程化。

---

## 摘要

本报告记录在**无独立显卡、仅 AVX2 CPU（AMD Ryzen 5 4500U 6C6T 16GB /
Intel i5-10400 6C12T 12GB）**环境下，对 bitsandbytes 的 CPU 后端进行系统性
爆改，使 LoRA 微调、量化冻结层、对齐训练（DPO/KTO/…）、SD 生图训练达到可用水平。

核心贡献：
1. **Gated DeltaNet 融合内核**（Qwen3-Next/3.5 线性注意力）：较朴素逐时间步实现提速约 **35×**；
2. **8-bit 优化器融合内核**：单遍 dequant→update→requant，优化器状态内存压至 fp32 的 **1/3.8**；
3. **8-bit 融合反量化 GEMM**（gemm_8bit）：权重全程 uint8（DRAM 流量 1/4），无 fp32 临时；
4. 面向 AVX2 的 Windows 无 CUDA 编译管线 + **Linux（x86_64/aarch64）跨平台构建 + torch-free 自检**；
5. 明确的**负面结论**：AVX2 上 bf16 GEMM 卡死、基座权重降精度存储**全量训练**路径负收益
   （但真量化存储 + LSQ 只学标度可实现压缩内存，见 §3.5）。
6. **内置数据恢复工具链**（`sector_mirror` / `mft_recover` / `sector_carve`，各带 GUI 版）：
   坏道镜像 + 断点续传、按 `$MFT` 记录还原名字/大小/目录树、签名恢复；三套真卷自测台
   （7/7、4/4、端到端 PASS）证明恢复是**字节级正确**，而不是「能产出文件」。

---

## 1. 问题背景

两台目标机器均无 NVIDIA GPU（仅核显/集显，且核显用系统共享内存，无法作为
权重 offload 目标），指令集上限为 AVX2。此时：

- 1.7B 模型 fp32 权重 6.8GB，叠加梯度+优化器状态后 12/16GB 机器容易 swap；
- 官方 PyTorch CPU wheel（oneDNN 后端）已针对 AVX2 优化，但 **bf16 GEMM 在
  无 AVX512-BF16 指令的机器上由 oneDNN 软件模拟，单次 matmul >90s 近乎卡死**；
- Qwen3-Next/3.5 的 Gated DeltaNet 在无 Triton / 逐时间步环境下一次反向 728s；
- SD 生图（diffusers 0.40）已移除内置 Trainer，训练需手写循环。

---

## 2. 硬件与方法

| 机器 | CPU | 内存 | 指令集 |
|---|---|---|---|
| A | AMD Ryzen 5 4500U | 6C6T | 16GB | AVX2 |
| B | Intel i5-10400 | 6C12T | 12GB | AVX2 |

PyTorch 2.13.0+cpu（oneDNN）、transformers 5.15、peft 0.18.1、trl 1.12、
diffusers 0.40。全部 fp32（AVX2 上 bf16 禁用）。

---

## 3. 核心改动与关键结果

### 3.1 GDN 融合内核（csrc/cpu_gdn.cpp）

| 指标 | 朴素逐时间步 | 融合内核 | 提升 |
|---|---|---|---|
| 单层前向+反向（T=1024,B=2,H=4,K=V=64） | 1813 ms | **51.6 ms** | **≈35×** |
| 反向精度（相对 double 参考，fp32/bf16/fp16） | — | 1e-7 / 1e-3 / 1e-4 | 达标 |
| 检查点内存（T=8192, 8 层，自动 C） | 1074 MB | **134 MB** | **≈8×** |

**0.8B 级 Qwen3Next 反向传播实测**（`scripts/verify/verify_qwen3next_patch.py`，CPU）：
真实 Qwen3Next 解码层（含 Gated DeltaNet 线性注意力），`patch_transformers()` 生效：

| 指标 | 值 |
|---|---|
| patch 前 forward | 59.9 ms |
| patch 后 forward | **11.1 ms（5.4× 加速）** |
| 训练 backward | 75.1 ms，loss 5.5785（有限，收敛） |
| 结果 | QWEN3-NEXT PATCH VERIFY **PASSED** |

> 该测试验证 GDN 融合内核在真实 Qwen3Next 结构上的**前向 + 反向**均正确——这正是
> 0.8B 级 Qwen3Next/Qwen3.5 模型微调的瓶颈。

### 3.2 8-bit 优化器（coptimizer_update_8bit_blockwise_cpu）

| 指标 | 值 |
|---|---|
| 8-bit AdamW 收敛终态 vs fp32 | 差 < 0.01 |
| 优化器状态内存 | fp32 的 **1/3.8** |
| 210 组合压力测试（7 优化器 × 10 尺寸 × 3 dtype） | **0 失败**，determinism diff=0 |
| AdamW8bit 4M 参数单步 | 13.1 ms |

### 3.3 gemm_8bit 融合反量化 GEMM

| 指标 | 值 |
|---|---|
| 权重内存 | uint8（fp32 的 1/4） |
| 前向精度（vs dequant+F.linear） | 相对误差 ≤ 4.7e-7 |
| DRAM 流量 | 权重全程 uint8，无 fp32 临时 |

测试形状：M∈[1,8], K,N∈[320,1280], blocksize∈[64,256]——全部相对误差 ≤ 4.7e-7。

**速度实测（R5-4500U，重要反面结论）**：gemm_8bit 的 CPU 内核（`cgemm_8bit_inference_cpu_fp32`）是**单线程/未充分优化**的 naive 实现，实测**明显落后于 oneDNN 多线程 fp32 BLAS**：

| GEMM（M=256） | fp32 oneDNN | gemm_8bit | 8bit存储+dequant+fp32 BLAS |
|---|---|---|---|
| 2048×2048 | 11.6ms | 29.4ms | 19.0ms |
| 2048×10944 | 81ms | 134ms | 90ms |
| 10944×2048 | 54ms | **500ms** | 72ms |
| 4096×2048 | 19ms | 76ms | 29ms |

→ **8bit 内核 0.2–0.6×、8bit存储+dequant 0.7–0.9×，均慢于 fp32（1.0×，~200 GFLOP/s）**。
**结论：纯 CPU 上量化 GEMM 不省时间**（DRAM 带宽不是瓶颈，dequant/内核未优化反而是开销）。
量化在 CPU 上的真正价值是**省内存**（权重 8bit 存储 + 8bit 优化器避免 swap），而非提速——见 §3.5。
CPU 上最快的 GEMM 仍是 **oneDNN 多线程 fp32**（训练用 fp32 + 物理核数线程）。

### 3.3.1 `gemm_4bit`：M 分档 —— 上表的结论**只对【大 M】成立**

§3.3 的表测的都是大 M（2048×2048 起）。而**训练路径**的 4-bit 线性（`gemm_4bit`，
`autograd/_functions.py:324/334/462/472` 调的就是它）在**小 M** 上结论相反：

| M | 融合内核 ms | default（oneDNN 稠密）ms | 谁赢 |
|---|---|---|---|
| 1 | **1.20** | ~14.5 | 融合 **12×** |
| 8 | **4.71** | 25.14 | 融合 5.3× |
| 32 | **16.20** | 28.41 | 融合 1.75× |
| 64 | **28.79** | 31.37 | 融合 1.09× |
| 96 | 43.45 | **37.01** | default 反超 |
| 256 | 166.11 | **64.94** | default **2.56×** |

（K=N=4096、OMP=6）

→ 阈值 `_GEMM_4BIT_FUSED_MAX_M = 64`：**M ≤ 64 走本 fork 的融合内核，M > 64 交回 oneDNN 稠密**。
→ 该阈值原先写 **16**，于是 M=17~64 被误分给 default、**白慢最多 3.4×**。
→ 大 M 时融合会输是**结构性**的：其内层是 `m0 += 4`，每 4 行就把整块权重重读一遍 ⇒ 权重流量 O(M/4)。

**⇒ 因此 §3.3 那句「CPU 上最快的 GEMM 仍是 oneDNN 多线程 fp32」要限定适用范围**：
它只在 **M ≳ 96** 成立；**M ≤ 64 时本 fork 的融合内核更快**（推理逐 token 即 M=1，正是这个区间）。
两者不矛盾，是**按 M 分档**。实现细节与一处极易读反的极性说明见
`TECHNICAL_GUIDE.md §3.5.1` 与 `§6 第 9 项`。

### 3.4 线程与精度

| 任务 | 6线程 | 8线程 | 12线程 |
|---|---|---|---|
| GEMM 512×2048×8192（GFLOP/s） | 277 | **313** | 273 |
| 2D 卷积 256ch 3×3 64×64（GFLOP/s） | 329 | 489 | **618** |
| latent self-attention（ms） | **123** | 138 | 147 |

- 文本 GEMM 密集 → 8 线程最优；生图卷积密集 → **12 线程**；
- R5-4500U（6C6T 无超线程）→ **6 线程**（物理核拉满）。
- **bf16 在 AVX2 上不可用**（软件模拟 >90s 卡死）——训练一律 fp32。

**两台目标机的真实差距（qwen3-1.7B LoRA，seq256，batch1，纯 CPU fp32）**：

| 机器 | 线程 | 每步 | 说明 |
|---|---|---|---|
| **i5-10400** | 6C12T（超线程） | ~4s | 桌面级，AVX2 强、12 线程 |
| **R5-4500U** | 6C6T（无超线程） | **12–17s** | 低功耗笔记本 U，6 线程 |

实测（R5）用 fp32 / 8bit 量化基座 / Trainer+use_cache=False / torch_cpu_kit(lm) 调优
三种配置，单步均 12–17s（无实质提升）。**结论：12s(R5) vs 4s(i5) 是硬件差距
（线程 12 vs 6 + AVX2 单核强度 + 功耗），不是 bug、也不是量化/优化能弥补的**。
i5 才是主训练机；R5（开发机）已到其硬件天花板。两台机做同一任务时不可直接对比速度。

### 3.5 基座权重降精度存储的负面结论（重要）

| 方案 | 权重内存 | 5 步耗时（1.7B + i5） | 相对 fp32 |
|---|---|---|---|
| fp32 | 6.8GB | 36.8s | 1.0× |
| 8bit 量化 + 前向 dequant | ~1.8GB | 375s | **10.2×** |
| bf16 存储 + .float() | ~3.4GB | 1058s | **28.7×** |

**结论**：AVX2 CPU 上，基座权重的降精度存储（8bit/bf16）因**逐层转换开销 +
量化期峰值内存**反而慢 10~29 倍，不可用于**全量更新基座权重**的训练路径（仅适用纯推理）。
内存优化应靠「控制激活 + 8bit 优化器 + 冻结层量化」。

**补充（量化基座直接训练，quant_base / LSQ）**：上述结论针对「基座权重仍需全量更新」的场景。
若放弃更新码字、仅学习量化标度（LSQ），则可把权重真正存成 8bit/NF4/FP4 码字（fp32 master
不再驻留），8bit 省约 75%、4bit 省约 87.5% 权重内存，实现「压缩内存」目标；代价是训练只
调整 per-block 标度、不更新基座码字。该能力由上层 `quant_lora.QuantLinearTrainable` 实现，
复用本仓库的 `quantize_blockwise` / `quantize_4bit` / 码本（`create_dynamic_map` / `get_4bit_type`）。

### 3.5.1 融合 elementwise 内核族：训练步里唯一还有空间的一块（+5~8%）

**定位**（`scripts/probe/probe_step_breakdown.py`，R5-4500U 纯 CPU、30M 级模型）：
```
训练步 2.819 s 的构成
    GEMM        63.6%   已到同形状纯 GEMM 基准的 92% ⇒ 没空间
    elementwise 20.8%   ★ 唯一还有空间的
    attention    7.6%
```
`RMSNorm` 在 eager 下展开成 6 个 aten 算子（`pow → mean → add → rsqrt → mul → mul`），
激活被完整读写 6 遍 ⇒ 纯带宽浪费。这一族把它们压成 1 遍，即 12 个 `cfused_*` 导出。

**实测收益**（交替测量 6 轮、取配对比值中位；`enable_fused.py`）：
```
只融合 RMSNorm                +5.0%（保守） ~ +8.0%（中位）
RMSNorm + SwiGLU + 残差       +5.5%（保守） ~ +7.1%（中位）
⇒ 两者接近 ⇒ 默认只开 RMSNorm
```
**数值**：与 eager 对拍 `max|Δ| ~1e-7`（fp32 累加顺序），`state_dict` 键名不变 ⇒ checkpoint 可互载。

**NT store 的实测（同一批内核里的带宽优化）**：

普通存储会触发 write-allocate（RFO：先把目标 cache line 读进来再写回），凭空多出 1/3
内存流量；NT store（`_mm256_stream_ps`）绕过 cache 直接写。

| kernel | 普通存储 | NT store | 比值 |
|---|---|---|---|
| copy | 13.40 GB/s | **25.40** | 1.90× |
| triad | 16.09 | **23.86** | 1.48× |

阈值按**运行时 L3 大小**推导：输出 ≥4.2 MB 才赢（2.0~3.1×），≤1.0 MB 反而亏（0.69~0.73×）。
⚠️ 优化器的 `p` 写**不能**用 NT（读-改-写，cache line 已被读过，NT 反而强制刷出，实测倒退 21%）。

★ **边界**：这一族省的是**带宽**不是算力。
同一台机器上，**卷积为主**的 UNet 训练里 elementwise 只占 9.4%、算术强度 394 FLOP/byte
（远高于拐点 9）⇒ 融合 elementwise 对它收益 ≈ 0，该用别的办法（见 `TECHNICAL_GUIDE.md` §3.5.2）。
"elementwise 占 20.8%" 这个数字来自 **Transformer 型**负载，不能外推到卷积型。

★ **一项尚未接线的导出**：`gemv_fp16w_inference_cpu_{fp32,bf16,fp16}`（fp16 权重
GEMV/GEMM，权重流量减半而 fp32 FMA 吞吐不变）在 C 侧已实现、已导出、已编进 DLL，
但 **Python 侧没有调用点** —— 已导出 ≠ 已接线，详见 `TECHNICAL_GUIDE.md` §3.5.2。

**dev15 状态**：仍未接入 Python。接线需要三步：①在 `bitsandbytes/_ops.py` 用 `torch.library.define` 定义 `gemv_fp16w` 算子；②注册 CPU kernel，经 ctypes 调 `cgemv_fp16w_inference_cpu_{fp32,bf16,fp16}`；③在 `functional.py` 加公开 API + 单测。C 侧（含三条导出）已经完备，纯属缺一层 Python 包装。

使用方式（`fused_cpu` 显式调用与 `enable_fused` 一键接线）、参数约定与完整边界表见
[`QUICKSTART.md`](QUICKSTART.md) §4.9；C 侧签名与实现细节见
[`TECHNICAL_GUIDE.md`](TECHNICAL_GUIDE.md) §3.5.2。

### 3.6 EFST：MoE 专家专项微调（efst.py）

**目标**：MoE 模型低内存微调——只训练选中专家（及可选 router），冻结其余，
显著压缩可训练量与内存。

| 指标 | 值 |
|---|---|
| 实测模型 | 随机初始化 Qwen3Next 3 层混合（3 个 3D tensor 专家组 × 8 专家） |
| top-2 选择后 | 可训练 725,712 → 143,600（19.8%） |
| 60 步训练 | loss 下降 23%，收敛正常 |
| 自检 | `scripts/misc/efst_selftest.py` → **PASSED**（moe 专家识别 + LoRA 注入 + 前向/反向） |

**机制**：`freeze_all` + `unfreeze_experts`（手动 `expert_indices` 或校准数据自动选
`top_k`），`add_lora_to_experts`（经典专家注入 LoRA）。对 transformers 5.15+
Qwen3Next/Qwen3.5 的 **3D 张量专家**（`[num_experts,...]` 大 Parameter）：
`split_3d_expert_params` 拆成 `ParameterList` 按行解冻，`lora=True` 时自动回退为
按行解冻（tensor 专家无 `nn.Linear` 子模块）。配合
`bitsandbytes.gdn_cpu.patch_transformers()` + `AdamW8bit` 使用（8bit 优化器只给
可训练参数分配状态）。

### 3.7 核显（DirectML）加速的完整结论：逐算子负优化 → 块级常驻可行

**问题**：无独显机型（R5-4500U，AMD Radeon(TM) Graphics，与 CPU 共享 DDR4-2667）
上，核显能否加速训练？

**阶段一：逐算子调度 = 负优化**

`gpu_scheduler.py` 初版按「计算量/搬运量」比 `M*N/(M+N)` 自动派发大算子。
同机 8 步实测（8 层 BigLinear(2048²) LoRA 式训练）：

| 配置 | 每步耗时 | 峰值 RSS | 损失 |
|---|---|---|---|
| 纯 CPU | 0.069 s | 465 MB | 0.8955 |
| 逐算子核显调度 | 0.134 s（0.51×） | 499 MB | 0.9051 |

**真凶修正**：慢 2 倍不是因为「搬运带宽」，而是 `torch_directml` 每次
`.to("cpu")/item()` 都是**整队列排空（单次约 10~15ms）**——8 层×2 次往返 ≈ 20 次
排空 ≈ 200ms+。带宽实测也证实：**copy 双向约 25~26 GB/s、单程约 12.5~13.1 GB/s**（streaming read 上限约 25、
NT store 约 22），本就是 R5-4500U 的天花板，无带宽可「调度」。42.7 GB/s 理论值不参与百分比。

**阶段二：块级常驻执行器**

形态：全部权重常驻核显（只搬一次）+ 前向/反向整步在核显执行 + 每步一次同步；
可训练参数（LoRA 适配器）梯度/权重以小体积 CPU↔核显往返。

| 实验 | 结果 |
|---|---|
| 大 GEMM 流水线（50×2048²，末尾同步一次） | DML 294.5 GFLOPS vs CPU 226.7 = **1.30×** |
| 真实 Qwen 结构全链（8 层 1024 宽，权重常驻，seq=128） | **1.35×**（206.0 vs 277.4 ms/步） |
| 同全链 seq=512 | 0.70×（1135.4 vs 796.7 ms/步） |
| DML `F.sdpa`（S=256/512/1024） | 4.2 / 27.2 / 158.1 ms vs CPU 1.4 / 5.8 / 22.9 ms（3~7× 慢） |
| `multi_head_attention` 专用内核 | R5-4500U 的驱动 27.20.11032 不支持（RuntimeError，且为 decode 专用） |

**结论**：核显加速在 R5-4500U 上**可行但范围窄**——GEMM 密集 + seq≤256 场景实测
+30~35%；长序列（seq≥512）被 DML 注意力的慢实现拖成 -30%，且驱动限制无法用专用
内核修复。带宽确实是这类内核的天花板，但**读写不对称**（dev16 实测：只读在 4 线程到
27.5 GB/s，读写各一遍只到 14.7 GB/s），所以"带宽满"只对**会写大块 fp32 的内核**成立；
核显只适用于**少同步 + 少搬运**形态。

**阶段三：CPU/核显异步并发**

问题：块级常驻执行器运行时 CPU 全程空闲——能否用异步把 CPU 也参与进来？

| 实验（`jiaoben/igpu_async_probe.py` / `igpu_async_drain_probe.py`） | 结果 |
|---|---|
| 单 GEMM 输出列切分（CPU 半边 + DML 半边，末尾一次排空） | 0.82~1.07×，不如较快的单设备 |
| 微批数据并行（半批 CPU 全程 + 半批 DML 全程，每步一次梯度合并） | 0.96~1.16× vs CPU、0.59~0.71× vs 常驻 ≈ 两设备串行之和 |
| 懒执行根因 | 入队仅 ~0.3ms；CPU 空转 800ms 后排空仍需完整执行时间（563ms）——**DML 在排空时才开始执行**，故「入队后 CPU 干活」天然串行 |
| 后台排空线程（主线程入队 + 后台线程 `.cpu()` 排空 + 主线程并发算 CPU） | 串行 1213ms → 并发 921ms = **1.32×，真并发成立**（共享 DDR4 带宽，两端各劣化约 1.6×，总墙时仍赚） |

但把「后台排空 + 数据并行」用于训练（BS=4 SL=128，8 层 Qwen 风格块）：736.9ms
vs 常驻 615.2ms = **0.83×**——R5-4500U 上 DML 快于 CPU（约 1.6×），任何分给 CPU 的批量
都会连带宽争用一起坐上关键路径，最优分配就是「全部给 DML」＝现有常驻执行器。
**异步并发技术成立（后台排空线程是 torch-directml 下唯一能触发真并发的形态），
但训练收益为负，方向收关**；其适用场景是 CPU 与 GPU 同量级、或混合「CPU 强 /
GPU 强」算子的负载——本训练栈不存在这种形态。另注：非主线程入队是竞态行为
（曾触发裸 RuntimeError、单独跑偶尔成功），不可依赖。

**普适准则**：CPU/核显并发只有在**两设备算力接近**、或**负载天然
分属两设备各自强项**时才有正收益；若一设备显著快于另一设备（R5-4500U 上 DML ≈ 1.6× CPU），
最优分配就是**全部给快设备**（即常驻执行器）——任何「一半 CPU 一半核显」的做法，
都会让较慢的那半、连同共享内存带宽争用一起坐上关键路径，反而更慢。这条准则适用于
任何「主设备快、副设备慢」的异构加速场景：先测两设备吞吐比，若明显 >1（如 1.2~1.5×），
就不要指望把任务拆给慢设备；只有当吞吐比接近 1、或某类算子本来就是慢设备强项时，
异步分割才值得，且必须是「块级/整步一次同步」，避免逐算子同步把收益赔给队列排空。

**0.83× 不是玄学，是一条可算的判据（dev16 补算，未实测）**：设核显比 CPU 快 r 倍、整批在
CPU 上耗时 T、并发时两端各降速 c 倍（争用），则最优拆分给核显 r/(r+1)、墙时 = c·T/(r+1)，
相对「全部给核显」（T/r）的收益是

```
增益 = (r+1) / (r·c)        ⇒ 只有当 c < 1 + 1/r 时并发才赚
```

本机 r ≈ 2.4（CLBlast，dev16 实测）⇒ 要 c < 1.42；DML 实测两端各降约 1.6 倍 ⇒ 增益
`(3+1)/(3×1.6) ≈ 0.83`，与上表的 0.83× 一致。**设备越快，并发越难成立**：r 越大，
留给 c 的余量越窄。这也是「上游/新版核显更快之后，这条方向更没戏」的定量理由。
交接成本另算，而且**实测比估算更贵**（dev16 E1，R5-4500U/gfx90c）：16.8 MB 一层激活单程拷贝
实测 D2H 4.12 / H2D 3.67 ms ≈ **3.9 ms/层**（不是按 14.7 GB/s 估的 2.3 ms —— 单次拷贝只有
约 4.3 GB/s，pageable 主机内存的分级拷贝开销），32 层就是 **119 ms/步**，比整个计算步（96.8 ms）
还大，所以逐层交接直接判死。另外一条可复用的教训：**拷贝必须走独立 command queue** ——
排在计算队列上的 D2H 要 31.58 ms（在队列里等 GEMM 算完），换独立队列立刻回到 3.93 ms。

**但争抢不是主因（dev16 对账 A.19）**：A.19 那轮用「设备常驻缓冲、零主机往返」的纯 GEMM 测并发，
核显只掉 **1.5%**、CPU 掉 4%，两头相加 858 GFLOPS ≈ CPU 单跑的 2.8 倍。所以并发的**理论**上限
确实存在，真正拦住训练的是**依赖链 + 交接搬运**（见 E1 的 3.9 ms/层与 E2 的有效 r=0.57），
不是 L3。历史上 c≈1.6 那个数来自内存密集的混合负载，不能当通用常数。另外 CPU 基线要按
**进程并行**算：单进程 6 线程 182 GFLOPS，6 进程×1 线程可到 250~305 GFLOPS。

**微批数据并行已实测（dev16 E2，1024×1024 / batch 2048 / 10 步）**：CPU 6 线程 75.9 ms/步
（113 GFLOPS）；CPU 6 线程 + 核显分片、真并发 74.0 ms/步（116 GFLOPS）= **1.03×**；CPU 3 线程
+ 核显 91.0 ms/步，反而比 3 线程纯 CPU（84.6）**慢 17%**。⇒ **没过 1.15 的门槛，微批拆分在本机
不成立**。根因不是 GEMM 慢，而是分片那点活被搬运主导：每步上传权重 4.2 MB、下载 y 8.4 MB，
而 dW 仍在 CPU 上算，端到端有效吞吐比只有 r=0.57（6 线程），远低于纯 GEMM 的 2.4 —— 所以
下面公式里的 r 必须用端到端的有效值，不能用 GEMM 峰值。

⚠️ **上面这条只在 15 W APU 上成立，换机器会翻转**。同一份记录里的 A.95 轮（i5-10400 +
UHD 630，65 W 桌面平台）实测：核显在 CPU 满载时保留 **0.80**（4500U 只有 0.25–0.37），
而 CPU 在核显忙碌时**反而快 1.10×**；但同一台机器上 CPU 的 fp32 是核显 fp16 的 **2–3 倍**
（r ≈ 0.4–0.5，与 4500U 的 2.4 相反）。把 c_gpu=1.25、c_cpu=0.91、r=0.45 代进上式，最优拆分
给核显 25%、墙时约 **0.68 T ⇒ 1.47×**。所以「并发在训练上不成立」这句话**必须限定平台**：
15 W 共享功耗预算的 APU 上不成立（0.83×），65 W 桌面上可能成立（记录里的投影 1.3–1.5×，
但**尚未在 i5 上做端到端训练复测**）。判定这条方向的实验必须在 i5 上做，在 4500U 上再做只是
重复已知的负结果。

**最终形态**：`scripts/misc/train.py --igpu` 落地为**块级常驻执行器**（默认关闭）：每步 token ≤
`GPU_SCHED_MAX_TOKENS`（默认 256）、fp32 基座 ≤ 内存自适应上限（16GB→7000MB、
12GB→5250MB、8GB→3500MB）、启动时 GEMM 校准达标、无量化参数时启用；否则打印原因
自动回退纯 CPU。逐算子接口（`big_gemm` / `patch_igpu`）保留仅作实验，不推荐用于
训练。

**换机自适应（R8，面向 Intel UHD 630 等其余机型）**：不同核显算力差异极大，固定
参数无法跨机复用，故执行器不再按机型写死：(1) 内存上限按整机内存等比缩放
（`min(7000, RAM×7/16)`，核显共享内存 + DML 运行时开销，小内存机型自动收紧）；
(2) `prepare()` 时以 `calibrate_gpu()` 实测 R5-4500U 的「2048² 流水线 GEMM 核显/CPU 吞吐比」
（两轮取较好、长预热促核显爬频——单轮实测有 ±0.1 抖动，同机曾测得 1.20x 与
1.06x 的波动），低于 `GPU_SCHED_CALIB_MIN`（默认 1.10，`--igpu_min_gain` 可调、
0 跳过）自动回退并打印实测值。R5-4500U（Vega 6）稳态校准 1.2~1.5x → 启用；UHD 630
预期低于门槛 → 自动回退，「弱核显机器开 --igpu 无害，只是自动不生效」。换机自查：
`python gpu_scheduler.py` 末行直接打印校准值与判定。

**核显跑 Stable Diffusion（R5，本次补充）**：上面的异步/常驻结论针对**训练**（反向、需
同步梯度）。对**图像生成**（SD，纯前向迭代）核显另有一层结论：

| 配置 | 512×512×25步 | 对比 CPU | 画面 |
|---|---|---|---|
| CPU fp32 | 286.8s | 基准 | 清晰逼真 |
| **核显(fp16 + DML)** | **228.2s** | **+1.26x** | 同样清晰 |

- **兼容层（关键）**：torch_directml 钉死 torch 2.4.1，而现代 diffusers 要 torch≥2.5；
  用 `.venv_dml` 装 diffusers 0.27 + transformers 4.38 + hf-hub 0.36，`sitecustomize.py`
  给新版 hf-hub **补一个 `cached_download` 兼容 shim**（diffusers 0.27 仍 import 旧 API）
  → 三者自洽，SD/AnimateDiff pipeline 可 import。
- **fp16（关键）**：DML 硬件原生支持 fp16，且**规避 fp32 下 attention 崩溃**；fp16 还
  内存减半（16GB 更轻松）。fp32 下 SD 前向的 cross-attention 在 torch_directml 报错。
- **视频（AnimateDiff）局限**：核显跑**单张图像 OK**（如上述），但图像→视频的
  **motion temporal attention 用 SDPA / baddbmm，torch_directml 均不支持**（逐个算子崩），
  需改纯 matmul 磁改 attention，工作量大且可能仍有 DML 不支持算子。**结论：核显图像
  生成可用（+1.26x、fp16 省内存）；核显视频生成受 DML 对现代 attention 算子的原生限制**
  （SDPA/baddbmm），当前不实用，视频仍走 CPU。

**设备适用性**：实测数据全部来自 AMD Radeon(TM) Graphics（R5-4500U）；Intel
UHD 630（i5-10400 等）走同一 DirectML 接口，收益由启动校准自动判定、无需人工
预判。检测到软件适配器（Basic Render Driver）时执行器拒绝启用并提示安装厂商
驱动；`iGPU_name()` 上报设备名。

---

### 3.8 核显（OpenCL/CLBlast）：真实形状 2.6~2.7× CPU，而并发不如顺序

**列主序根因**：CLBlast 在非立方形状上的全部失败（-1011/-1015/-1016）都不是内核问题，而是
**行主序调用方式**违反了它的列主序 API。改成"列主序 + 转置映射"的零拷贝调用后，真实模型形状
全部可用。

**实测（Vega 6 / R5-4500U，fp32）**：MLP up 535.0、MLP down 512.5、QKV 531.5、o proj 371.5、
head 486.0、attn QK/AV 116.7/119.5 GFLOPS；同形状 CPU 164~256。**套件平均 505~551 vs CPU 204
⇒ 2.6~2.7×**，立方 2048³ 655.0 GFLOPS。

**与 GT 1030 的等效性**：fp16 纯运算 1290.1 GFLOPS = GT 1030 理论值（1127）的 **1.14×**；
fp16 GEMM 最高 1039.4（0.92×）；fp32 GEMM 655（0.58×）。**"纯运算达标"不等于"GEMM 达标"**，
两个数字必须分开报。

**设备常驻单层训练步**（dev16 重测，同机、漂移参考 0.96×）：2048 宽层 CPU 239.2 ms vs 设备
96.8 ms = **2.47×**（逐步骤上传）；1024 层 73.0 → 31.3 ms = **2.33×**（x/target 常驻）；
512 层 8.45 → 8.79 ms = 0.96×（常驻，基本持平）。权重相对误差 6.7e-05，设备端只回传 4 字节 loss。
旧值 1.50× / 1.35× / CPU 快 1.24× 测于旧 harness：它把 batch 的花式索引预取留在计时区内（两臂
各付约 30 ms），且 `lossgrad`/`adam` 的转置是散写、loss 归约是单工作组串行（22 ms 且未计账）。
三处修完后 2048 的分项是 `gemm_fwd 31.2 · gemm_dW 30.8 · adam 16.1 · loss+归约 8.9 · 上传 10.0 ms`。

**何时用核显**：M=1 归 CPU；**M≥64 归核显（约 2×）**。**并发不是答案**：历史一轮 iGPU 保留 **54%**、
CPU **53%**（共享 L3 被挤），投影 1.1~1.3× < 顺序 1.51×；**但保留率随核显频率剧烈变化**——2026-12-06 重跑为 94%/80%、独跑吞吐仅历史一半，投影反而 1.73× > 1.11×（见 QUICKSTART §4.10）。结论不变（并发收益不稳定），数字必须带条件。

**适用性**：实验性、脚本级、未进 wheel；核显训练只在"参数≥16 MB 且 K 大"的层上成立。

**两条核显路线必须分开读：**

| | DirectML 执行器（§3.7） | OpenCL/CLBlast（本节） |
|---|---|---|
| 平台 | 仅 Windows（`torch_directml`，钉死 torch 2.4.1） | 跨平台（`pyopencl` + CLBlast） |
| 用途 | 把**整步**放核显（块级常驻，训练用） | 测量与验证（GEMM、常驻单层步），未接入训练 |
| 实测收益 | 训练 +30~35%（GEMM 密集、seq≤256）；SD 生成 +1.26× | 真实形状套件 2.6~2.7× CPU；fp16 纯运算 1290 GFLOPS |
| 限制 | seq≥512 被 DML 注意力拖成 −30%；视频 attention 算子不支持 | 未进 wheel；M=1 不划算 |

**M 判定（同一台机器，单位 ms）**：

| M | 核显 | CPU |
|---|---|---|
| 1 | 5.3 | **11.7**（CPU 赢） |
| 64 | **356.8** | 56.7 |
| 2048 | **425.3** | 199.7 |

⇒ **M=1 给 CPU，M≥64 给核显（约 2×）**；"两者一起"只比核显单独高 7%，因为共享 L3 是零和的。

**设备常驻训练（OpenCL 版，与 CPU 逐位一致）**：梯度 dX 1.3e-06 / dW 1.0e-06、Adam 1.7e-07、
转置副本逐位精确、端到端 loss 与权重变化量与 CPU **逐位一致**，host 流量 O(NK)→O(BK+BN)。
适用区间：

| N×K×B | 参数 | CPU ms | 设备 ms | 判定 |
|---|---|---|---|---|
| 512×512×1024 | 1.0 MB | 7.24 | 13.28 | CPU 赢 1.84× |
| 1024×1024×1024 | 4.2 MB | 40.68 | 37.69 | 平 |
| **2048×2048×1024** | 16.8 MB | 152.56 | **117.42** | 设备赢 1.30× |
| 4096×1024×4096 | 16.8 MB | 570.55 | 594.87 | 平 |

⇒ **适用区间 = 参数 ≥ 16 MB 且 K 大；batch 几乎无影响**（1024→4096 时 1.30→1.31）。

⚠️ **两个数字不是矛盾，是两代 harness**：上表是"OpenCL GEMM 作为 `torch.autograd.Function`"
版本的数（1.30×）；更晚的**设备常驻步**（loss/反向/Adam 全在设备、host 每步只见 4 字节）
dev16 重测把 2048 宽层做到 **2.47×**（本节前文；旧 harness 的 1.50× 已被三处修正替代）。
**同一件事的几代版本，引用时必须带版本号。**

### 3.9 4-bit 优化器：内存 1.031 B/参数，速度 1M 2.56×、≥64M 1.74×

| 量 | 实测 |
|---|---|
| 状态内存（1M 参数） | 1.031 B/参数（8-bit 2.062、fp32 8.0） |
| 30.49M 模型 | 232.6 MB → 29.5 MB（7.9×） |
| 内核步（1M 参数） | 0.658 ms vs 8-bit 1.682 ms = 2.56× |
| 内核步（≥64M 参数） | **1.74×**（5 次 1.69~1.81）——早期"2.63×"是 1M 参数值，已收回 |
| 训练轨迹（120 步 AR） | 与 fp32 相差 0.27% |
| 状态码 | 与独立 numpy 50 步逐位一致 |

**结论**：4-bit 优化器是"工具"不是"玩具"——内存确定减半、轨迹同轨、速度在足够大的参数规模上
+74%。但它只在 fp32 参数、blocksize=256、且 DLL 含 4-bit 内核时成立；缺内核时导入即报错。

### 3.10 2-bit/3-bit 量化：损失代价已知，端到端判决是"分两条路"

**损失（32×32 AR 模型，512 条验证样本）**：fp32 5.5038；4-bit +0.004；3-bit +0.019；
2-bit nf +0.117（2.1%）。**2-bit 时 NF 比 uniform 好 11%，3-bit 时 NF 只差 0.0003（噪声）**。

**两条端到端判决**：
- ⚠️ **SD1.5 全 pipeline 用 2-bit 权重：不成立**（存储 −39.5%，图像彻底坏掉）
- ✓ **冻结 2-bit 基座 + LoRA：成立**（只替换 `nn.Linear`，初始验证 loss 5.5538 与格式一致，
  LoRA 可训、loss 下降）

**存储**：2-bit 2.5 bit/权重、3-bit 3.5 bit/权重（block=64），对比 4-bit 的 4.5 与 fp32 的 32。
脚本级组件，未进 wheel。

### 3.10.1 2-bit 权重的 σ-Lloyd–Max 量化与混合精度（dev17）

**量化器**（`scripts/lib/quant_lm.py`）：block=64，尺度用块内 RMS **σ**（不是 absmax），
电平取高斯 Lloyd–Max 最优 4 级：±0.4528σ、±1.5104σ（门限 ±0.9816σ）。同样 2.5 bit/权重，
Qwen3-1.7B 的 q/k/o/down 四个 Linear 的 relL2 从 uniform 的 0.52–0.55 → **0.34–0.35**；
再叠 block-Hadamard 只到 0.338（不值），8 维 256 码字向量码本 0.59（更差）。
3/4-bit 同族表的高斯块 relL2 = 0.183 / 0.096。

**端到端（32×32 AR，512 条验证）**：σ-LM 2-bit val loss 6.8419 / 6.8660，fp32
6.9276 / 6.9562（两个 ckpt）→ **比 fp32 还低 ~0.09**；uniform +0.093/+0.117，NF +0.015/+0.039。
量化后权重方差 ×1.218（不是 shrink）——低于 fp32 的原因未坐实，别当"免费赚"。

**SD1.5（512²，20 步，seed 1234）——混合精度判决**：

| 配置 | 量化权重 | 结果 | MAE vs fp32 |
|---|---|---|---|
| ff2 | FFN 148.7M 2-bit | ✓ 苹果 | 14.48 |
| attn4_ff2 | attn 93.5M 4-bit + FFN 148.7M 2-bit | ✓ 苹果 | 27.55 |
| attn2 | attn 93.5M 2-bit | ✗ 红竖条纹 | 52.70 |
| all2 | UNet+TE+VAE 357.1M 2-bit | ✗ 彩色噪声 | 78.74 |
| attn4_ff2_other4 | 再加 other 27.9M 4-bit | ✗ 彩色噪声 | 84.21 |

⇒ **2-bit 的敏感点是 attention 与 time-embedding（other：`time_emb_proj` 27.9M）**。
FFN 可以 2-bit、attention 可以 4-bit、other 必须 fp32。省内存：FFN 2-bit −0.55 GB，
attn4+FFN2 −0.87 GB。脚本 `scripts/lib/quant_lm.py`、`scripts/misc/eval_lm2bit_ar.py`、
`scripts/misc/sd15_lm2bit.py`；明细 `bench_results/2bit_lm.md`。仍是脚本级（无打包/无内核）。

### 3.11 AVX-512 后端实测：数值全对，现有内核 0.97~1.02×，峰值要等新内核

**第一次真机验证**（Ubuntu 22.04 / gcc 11.4 / 全宽 512 位 CPU / 2 核容器）：

| 项 | 结果 |
|---|---|
| 构建 | AVX2 基线 256 KB、AVX-512 变体 284 KB（同一份源码，只差 flags） |
| 分派 | `has_avx512f_cpu()=True`、`has_avx512bf16_cpu()=True` |
| 正确性 | quantize8 / dequantize8 / gemm_8bit / gemm_8bit_M64 / gemv_4bit / adamw8bit **6/6 逐位一致** |
| 硬件峰值（单线程） | fp32 FMA 113.7 → **229.3 GFLOPS（2.02×）**；BF16 点积 **308.6 GFLOPS（2.71× AVX2-fp32）** |
| 真实内核 | quantize8 0.99× · dequantize8 0.99× · gemm_8bit 0.97× · gemm_M64 1.02× · gemv_4bit 1.01× · adamw8bit 1.02× |

**为什么峰值 2× 而内核只有 1.0×**：这些内核全是**搬字节**的（反量化、优化器状态、M=1 的 GEMV），
没有一处吃 FMA 峰值；连特意改成的算力型 `gemm_8bit_M64` 也只有 1.02×，因为现有实现是"逐块
反量化 B 再 GEMM"，时间花在 LUT/gather 与 fp32 中间缓冲上。**⇒ AVX-512 的收益不在"重编译"，
而在"为 compute-bound 路径新写内核"（BF16 点积 / VNNI int8）。**

**另一个必须记住的坑**：在 R5-4500U（只有 AVX2）上强行编译 AVX-512 版，产物 1861 条 zmm 指令，一跑就
SIGILL；zmm 归属证明崩溃点在**普通函数**（dequantize/rmsnorm/optimizer）而不是手写内核——
`-mavx512f` 是整 TU 开关，这是"构建机必须自己支持 AVX-512"的物理原因。

**双库落地（本轮）**：AVX-512 版本作为独立产物 `libbitsandbytes_cpu_avx512.*` 与 AVX2 版本
一起分发，加载前由 `_cpu_caps.py` 判断 CPU 能力（torch `get_cpu_capability()` 优先，Linux
回退 `/proc/cpuinfo`），`cextension` 与 `gdn_cpu` 共用同一判定，`doctor` 打印判定。

**真机 e2e（AVX-512 容器，2026-10-18）**：`build_linux.sh --avx512` 双产物构建成功，`doctor`
判定 `cpu supports AVX-512 yes / AVX-512 library present / will load ...avx512.so`；
`LOADED_NATIVE_LIB` 实测为 AVX-512 产物，`has_avx512f_cpu` / `has_avx512bf16_cpu` 均 present；
`BNB_CPU_DISABLE_AVX512=1` 强制回 AVX2 产物；包自带 selftest **0 failure**（4-bit 层 /
8-bit 优化器 / GDN）。加载器级计时：auto **4.296 ms** vs forced AVX2 **4.294 ms**（**1.00×**）
—— 与 §7.113"现有内核 memory-bound、命中 AVX-512 路径也不提速"的结论一致。
⚠️ **同一次运行抓出一个发布包级 bug**：AVX2 产物里有 1204 条 zmm 指令（`-march=native` 在
AVX-512 构建机上把"AVX2 基线"变成了 AVX-512-only）。修复与验证见 §7.116。

**第三产物：generic x86-64（无 AVX2）**：Linux `build_linux.sh --generic` 产出 144 KB 的
`libbitsandbytes_cpu_generic.so`，编译期去掉 AVX2/FMA；反汇编 **AVX 指令 0 条**（构建脚本内置
断言，非 0 直接失败）。便携版 selftest（同源码 + `-DBNB_CPU_PORTABLE=1`）**5/5 PASS**；
`BNB_CPU_FORCE_GENERIC=1` 时 `doctor`/`LOADED_NATIVE_LIB` 选 generic，否则按 CPU 能力选
AVX2/AVX-512。⚠️ Windows 目前只有 AVX2 DLL。详见 §7.117。

**真机验证（AVX-512 容器，2026-10-18）**：一次构建三产物（AVX2 256 KB / AVX-512 284 KB /
generic 132 KB），指令审计 zmm **0 / 1196**、generic **AVX 0**；`doctor` 与
`LOADED_NATIVE_LIB` 的三级选择全部符合预期；包 selftest 0 failure、便携版 selftest 5/5 PASS。

**非 AVX2 的动态验证（2026-10-18）**：无 root 装 qemu-user（下载 .deb + `dpkg-deb -x`），
`qemu-x86_64 -cpu Nehalem`（模拟无 AVX/AVX2 的 CPU）跑便携 selftest → **5/5 PASS**；
Windows 侧用 zig 自带 clang 交叉编译 portable DLL（三 TU **0 条 AVX**），R5-4500U 上 ctypes 加载并
跑量化往返内核（**0.39%** 误差）→ OK。MSVC 官方 DLL 入口在 `build_manual.bat` 的
`BNB_BUILD_GENERIC=1`（没有 MSVC 环境，未编译）。
构建侧：Linux `build_linux.sh --avx512` 一次出两个 .so（实测 293 KB / 330 KB，
反汇编 zmm 行数 **0 / 1856**——AVX2 产物确实不含 EVEX）；Windows 用 `BNB_BUILD_AVX512=1`
走 `build_manual.bat`（开发机没有 MSVC，这条产线未在该产线验证，列入待办）。
R5-4500U（AVX2）选择逻辑实测：正常导入选 AVX2 库；把一个同内容的假 AVX-512 DLL 放进包目录、
并设 `BNB_CPU_FORCE_AVX512=1` 后，`cextension` 与 `gdn_cpu` 都选到 AVX-512 产物、`doctor`
三个字段一致；清掉后恢复 AVX2。**真机 AVX-512 的端到端回归仍待做**（R5-4500U 没有 AVX-512）。

## 4. 生图训练实测（R5-4500U）

| 模型 | UNet | 256px 单步 | 峰值 RSS | 500步 | 512px 单步 |
|---|---|---|---|---|---|
| tiny-sd | 323M | 2.18s | 3.0GB | 18min | — |
| bk-sdm-tiny | 323M | 2.24s | 2.6GB | 19min | — |
| bk-sdm-small | 482M | **2.10s** | 3.2GB | 18min | 8.29s（4.1GB） |
| bk-sdm-small+8bit 量化冻结层 | 482M | 3.16s | 3.7GB | 26min | 12.59s（4.5GB） |

- **256px fp32 就是甜点**（绝不"一小时一步"）；512px 可行（8.3s/步、不 swap）。
- 冻结层 8bit 量化在 256px 是负收益（慢 1.5x、RSS 还因页滞留略高），仅内存紧时用。
- 调用分布（profiler，单步）：conv 43.6%、注意力投影 20%、dropout(LoRA) 14%。
- **核显（DML）不用于生图训练**：UNet 主力算子在 DML 上全面
  落后——conv3×3 主力形状 0.50~0.90×、S=1024 自注意力 **0.14×**（head_dim=40，
  7 倍慢）、投影 GEMM 0.38~0.65×，仅 320ch@64² conv 与 64×1280² GEMM 打平；
  全链 DML 反向另有 GroupNorm backward CPU fallback 与插件空消息 RuntimeError。
  探针留存于 `jiaoben/igpu_sd_probe.py` / `igpu_sd_fullchain.py`。
- **torch-directml 版本墙**：安装 torch-directml 会把 torch 降至 2.4.1（硬性依赖），
  与 diffusers 0.40 三处不兼容（字符串注解 `infer_schema`、缺 `flex_attention`、
  `sdpa` 无 `enable_gqa`）——**装了 torch-directml 的环境，纯 CPU 生图训练也会
  import 崩溃**。修复：`scripts/misc/torch241_compat.py` 运行时兼容层（幂等，torch≥2.5 自动
  跳过），`train_sd_lora.py` 已在 `import diffusers` 前引入。另注意 DML 上先
  `model.to(DML)` 再改 `requires_grad` 会静默丢梯度图，必须先设 requires_grad
  再迁移。

### 4.1 进阶方法（ControlNet / iP-Adapter）

| 方法 | 注入 | 可训练 | 单步 | 实测 |
|---|---|---|---|---|
| controlnet | ControlNetModel.from_unet | 123.2M（27.6%） | 2.94s | 2 步 loss 正常，存盘+采样通过 |
| ip_adapter | 9 个 attn2 + ImageProjection | 10.32M（3.1%） | 2.01s | 2 步 loss 正常，存盘+采样通过 |

关键坑（已解决）：老 config（mid_block_type=None）的 from_unet 兼容；
controlnet 条件图是原始像素（非 VAE 潜变量）；iP-Adapter 只注入 attn2（cross-attn）。

---

## 5. 硬盘均衡负载（disk_balancer）

**动机**：Windows 虚拟内存（swap）在训练时频繁擦写导致硬盘活动 100%、SSD 寿命受损。

**设计**：异步写盘（queue.Queue）不阻塞训练循环；内存紧张时自动检测冻结层
（冷参数）卸载到磁盘（SSD 热/HDD 冷）；读回 mmap 零拷贝。

**压力测试**（8 步 512px + 4×200MB dummy 冷参数，内存阈值 50%）：
- 5 次逐 step 卸载，内存 61%→52%（可用 6.1→7.4GB）；
- 冷参数读回 **5/5 数值完整**；
- **速度对照**（同配置 6 步）：无 balancer 39s vs 有 balancer 38s —— **几乎零开销**。

**结论**：balancer 在内存充足时零延迟（`update_step` 立即返回），仅在内存逼近
阈值时按需卸载（每次 1 个，有界），不拖累训练速度。

**真实 LLM 实测发现的崩溃**：§5 的压力测试用的是"自带 dummy 冷参数"
（`4×200MB dummy`），未测真实模型。在 **Qwen3-1.7B LoRA 训练**（fp32 基座 ~7GB，
内存逼近阈值触发卸载）上，`update_step()` 遍历 `named_parameters()` 把
`requires_grad=False` 的 **`embed_tokens.embedding.weight`（1.24GB）也当成冷参数卸载**，
`put_cold` 执行 `tensor.data = torch.empty(0)`，使 embedding 前向报
`'weight' must be 2-D` 崩溃。

**根因**：自动卸载机制**只对"参数不参与前向"的场景安全**（卸载后需手动
`get_cold` 读回）；但 `update_step()` 自动卸载的冻结层（LoRA 冻结基座）**每步都参与
前向**，卸载后无读回 → 崩。而且不只 embedding——任何被 forward 读取的冻结层
（含 transformer Linear，形态被置成 `[0]`）都会崩。

**修复（`_is_cold_param`）**：跳过嵌入/输出/归一化层（`embed_tokens`/`lm_head`/
`word_embeddings`/`layernorm`/`layer_norm` 等权重被 forward 直接读取、最易崩的层）。
修复后 `--flash` 在 Qwen3-1.7B 真实 LoRA 训练上可正常跑通。

**适用边界（重要）**：自动卸载仅适合"该层本轮不参与前向"或配合手动 `get_cold`
读回的场景。若训练中所有冻结层都前向（普通 LoRA 冻结基座），自动卸载仍可能命中
transformer Linear 层导致崩溃，此时应**不启用 -flash**（量化基座省内存更稳妥），或
用 `offload_prefix` 限定只卸载真正非前向的参数。

---

## 6. 跨平台构建与自检

| 平台 | 命令 | 产物 | 验证 |
|---|---|---|---|
| Windows x86/64 | `build_manual\build_manual.bat amd` | `libbitsandbytes_cpu.dll` | `python -m bitsandbytes.gdn_cpu` → PASSED；gemm_8bit OK |
| Linux x86_64/aarch64 | `bash build_linux.sh` | `libbitsandbytes_cpu.so` | `--selftest` → C 层 4/4 PASS |

**torch-free C 自检**（`selftest_cpu.c`，Linux/x86_64+aarch64 与 Windows 通用，直接链接内核源码）：
quantize_blockwise 8bit 往返 / gemm_8bit 前向 / 4bit GEMV(nf4) / AdamW8bit 单步 —— **4/4 PASS**
（Windows 侧用 `build_manual\selftest_win.bat`，MSVC `/TP /we4556`，已实测 4/4 PASS、退出码 0；
Linux 侧 `bash build_linux.sh --selftest`，仅差编译链差异）。

---

## 7. 结论与展望

- **AVX2 CPU 纯训练可用**：1.7B LoRA 7s/步、8B NF4 38s/步（16GB）、SD 生图 2.1s/步，
  全部无"小时级一步"。关键在 GDN 融合（35×）、8bit 优化器（内存 1/3.8）、
  fp32 + 控制激活，而非降基座权重精度。
- **负面结论明确**：AVX2 上 bf16 禁用；基座权重 8bit/bf16 存储**全量训练**负收益（但真量化
  存储 + LSQ 只学标度可用于压缩内存，见 §3.5）。
- **跨平台**：Windows/Linux（x86_64/aarch64）构建 + torch-free 自检已备；
  **Android/Termux 已在真机验证（dev15）**：Kirin 810 / clang 21.1.8，`.so` 1.2 MB、
  24 个 CPU 符号、C 层自检 **9/9 通过**（含 3-bit dequant 与两条 fused 3-bit GEMM），
  与 Linux 构建同一套内核覆盖。

**展望（2026-12-06 更新）**：

已落地：
- ✓ 3-bit（`bitsandbytes.q3bit`）转正为 **stable**（dev14：冻结 API + 回归套件）；
- ✓ Android/Termux 成为受支持目标并真机验证（dev15）；
- ✓ iGPU offload 的负收益结论已用实测定性（R5 Vega 6 / i5 M240，均打不过同代 CPU）。

仍在待办（按优先级）：
1. 为 AVX2 补 int8 GEMM **训练**内核（让 8bit 权重量化训练真正可行，而非仅 dequant）；
2. 8bit / 3-bit 量化对**长程训练精度**的系统评估（目前 q3bit 只有 30 步收敛测试，
   2-bit 仍是 experimental 且无长跑质量研究）；
3. 视频模型（Wan/CogVideoX/…）在纯 CPU 的 LoRA 训练；
4. 跨机链路 Rivet（流水线阶段传输，原表述 "CPU NVLink"）：**已在两台机器上跑通实验（1.67× 吞吐）但暂不发布**，
   待双机长期验证后再合并；本报告其余结论不依赖它；
5. 带**独立显存**的低端 GPU offload 需另配设备验证（iGPU 共享显存路径已判定负收益，
   不要再走）。

**视频生成（AnimateDiff）适配实测 + 高分辨率优化路径 + 训练支持（本次补充）**

**适配打通（标准 diffusers，无格式不匹配）**：SD1.5 unet（3.2GB）+ motion adapter
(v1-5-2) + 标准 SD1.5 vae/text_encoder + **词表修复**（CLIP vocab = 49408，此前词表缺失
导致 prompt 无语义、画面抽象——词表修复后 512 出清晰逼真图）。生成 256/512 视频实测：

| 配置 | 速度（oneDNN+线程） | 峰值内存 |
|---|---|---|
| 256×8帧×15步 | 341–375s | ~9GB |
| 512×8帧×3步 | 369s | **11.56GB**（16GB 能跑）|
| 1080p×15秒 | **不可行** | 估算 >90GB |

**关键结论（诚实）**：`oneDNN + 多线程`（视觉卷积密集最优，R5 6核）让 CPU 视频生成
快 ~31%（543→341s）；`512×8帧` 峰值 11.56GB 是 **16GB 能跑的极限配置**。

**1080p×15秒 的硬件现实**：512→1080p 空间放大 `(1920/512)×(1080/512)≈7.9×`，
内存估算 >90GB（远超 16GB），且一帧/一步 CPU 要数分钟。**16GB CPU 无法生成 1080p 长视频**，
这是硬件（无独立显存）的根本限制，需**独立显存 GPU**（1080p 长视频是 GPU 场景）。

**1080p 优化路径（若上更强硬件）**：①低分辨率先生成再 VAE 放大；②分块生成（tile 逐块
推理再拼）；③`attention/Vae slicing`（实测 16GB 上无效，反而略增——记负面）；④模型
8bit/4bit 量化 + 卸载（省内存可行，dequant 有开销）；⑤activation checkpointing（训练用）。
**内存压榨结论**：`attention_slicing` 在 R5-4500U 上无效（11.84GB vs 11.56GB 反而略增 + 更慢），
真正降内存靠降分辨率/帧数（降质量）或更强硬件。

**训练支持（AnimateDiff motion 微调）**：数据链路已通——`facebook/PE-Video`(798MB)
下载 + 解包 500 对视频+json + PyAV 抽帧 8帧/视频（`.npy`）。但**训练**在 16GB 上卡在
①video latent 布局（AnimateDiff 内部 temporal 帧对齐，需复用 diffusers 训级实现）
②1.3G unet(fp32) + video latent + 反向 = 16GB 段错误。**方案**：用 `ddpmscheduler +
video latent 处理` + `gradient checkpointing`（省激活内存）+ 更小帧/分辨率 + CPU offload
（disk_balancer 魔改做 device/内存卸载）。**16GB 上训练 motion 需降配置或更强硬件**；数据
+ 适配基础已备，训练是下一步（含内存策略）。

**低分辨率生成 + 超分到 1080p/2K 的"类 DLSS"路径（实测 + 三难全结论）**：

用户工作流=低分辨率(256/512)生成视频 → 超分到 1080p/2K。超分方案实测（512/384 源）：

| 超分方案 | 512→2K速度 | 4x质量 | 视频可行 |
|---|---|---|---|
| FSR 1.0（空间, 官方算法）| 0.55s/帧 | ❌ **抹布/颗粒**（真实视频 4x 实测）| ✅ |
| Real-ESRGAN x4plus（AI, 16.7M）| 110s/帧 | ✅ **锐利自然**（lear 真实细节）| ❌（582帧=18h）|
| 自训 FSRCNN（轻量 2.25万参数）| 0.4s/帧 | ⚠️ **无颗粒但色偏/偏软**（小模型限制）| ✅ |

**关键**：16GB CPU 上超分**三难全**——要快（视频可行）就得小模型，小模型要么慢（Real-ESRGAN）
要么色偏/细节软（自训 FSRCNN）；**质量自然 + 轻量 + 视频可行**三者在纯 CPU 无法兼得。
且 64 源超分**必崩**（源只有 4096 像素无细节，空间/AI 都补不回——"垃圾进垃圾出"）。
**结论**：CPU 视频超分现实=FSR(快但4x颗粒) 或 Real-ESRGAN(质量好但慢)；要"轻量+自然"需
官方轻量超分权重(不是自训)或 GPU(Real-ESRGAN 视频实时)。上游(AMD FSR 2/3时间/FSR 4.0 AI)、
AI 超分(Real-ESRGAN)均已测, 定性为"硬件边界"。

**矩阵乘法合并（LoRA merge）推理实测**：把 `W + A@B`（低秩更新）**预合并**成 `W+A@B`
一次 matmul——推理省掉 LoRA 的小 matmul。实测(2048² 层 + LoRA r=16)：不合并 1.890ms vs
合并 1.671ms = **+1.13x（13%）**，数值误差 6.2e-07(一致)。**结论**：LoRA merge 是推理的
**常数级小优化**(白赚~13%)，仅推理有效(训练权重变不可预合并)，**无法"干翻 GPU"**(GPU 上千
并行+专用算力的数量级优势；合并是常数级)。CPU 上用 LoRA 推理时可 merge 提速。

**15秒 2K 视频成品（端到端管线打通）**：`generate → interpolate → super-resolve` 三段拼出
2K 15秒成品（`final_2k_15s.mp4`，2048×1216，106帧）：
1. 生成 8帧 360×216（DDIM 8步，v1-5 motion 时序稳定）→ 2. 光流插帧 8→106（RAFT，低分辨率
算省内存，2K 上算光流 corr volume 6GB 会 OOM）→ 3. FSRCNN d64 超分到 2K。**推理管线可交付**。

**训练优化方向（反向传播加速）**：视频生成训练（含反向）是更头疼的——前向 58s/步，反向 2-3x
更慢，16GB 上 video latent + 反向段错误。**正路 = LoRA 低秩训练**（只训 motion 的低秩小参数，
反向只算 LoRA 梯度，省 2-3x 计算；不训整个 unet），配合 gradient checkpointing（省激活内存）。
推理提速用 DDIM 少步（已测 1.8x）。底层 AVX2 算子（GEMM 手写 vs torch）实测**超不过**（numba
naive 慢 107x，torch oneDNN/MKL 工业级墙），故底层加速到头，走算法/结构层（DDIM+LoRA）。
**LoRA 反向实测**：全参反向 5.19ms vs LoRA(r=16) 反向 1.00ms = **+5.2x（反向省 80%）**——只算
低秩 A/B 梯度，不算整 W 梯度。**训练反向加速 = LoRA**（前向不变，反向省 80%，总训练每步省 ~40%）。

---

## 7.1 全量实测验证：生图 + LLM 各 500 步真实训练（R5，纯 CPU）

> 目的：在真实训练环境下彻查整套 CPU 训练链（DLL 内核 + 8bit 优化器 + LoRA）的功能
> 正确性，并记录速度 / 内存 / loss。设备：R5-4500U（6C6T / 16GB / AVX2），torch
> 2.13.0+cpu，transformers 5.15.0。

### 7.1.1 全面检查发现并修复的问题

| 问题 | 根因 | 处置 |
|------|------|------|
| `build_manual.bat` 报 `'??具' is not recognized` / `... was unexpected` | 灾难工具 REM 注释为中文（GBK 非 ASCII），cmd 的 GBK 代码页把注释字节当命令解析 | 改为纯 ASCII 英文 |
| `gpu_scheduler.py` 未入库 | 核显换机自适应（calibrate_gpu / 内存按整机缩放 / 校准门槛）此前仅在文档 | 补提交该功能 |
| 8 个 `.obj` 编译产物 + `build_release_tmp\` | 编译中间文件残留 | 删除 |
| LLM 真实文本训练阻塞 | `deepseek-coder-1.3b-base` **缺 tokenizer**（只有 config/model） | 改用有完整 tokenizer 的 `qwen3.5-0.8B`（MoE） |
| qwen3 系 CPU backward 段错误 | transformers 5.6.0 的 Qwen3 backward bug（纯 torch 也崩） | 升到 5.15.0 根治 |

### 7.1.2 生图 LoRA 训练 500 步（bk-sdm-tiny）

- 模型：bk-sdm-tiny（UNet ~324M），LoRA trainable 0.43M（rank=4）；256px，batch=1，
  grad_accum=4，fp32，opt=bnb.optim.AdamW8bit，线程 6。
- **结果**：500/500 步跑完；**平均 ~1.7 s/步**，总 ~19 分钟；峰值 RSS **~2.15 GB**；
  loss 波动在 0.002~0.80（生图 LoRA 正常收敛）；每 100 步采样出图 + LoRA 存 `final_lora`。
- **结论**：生图 LoRA 训练在纯 CPU + bnb 8bit 优化器上完全可用，达「可边改边训练不卡」水准。

### 7.1.3 LLM LoRA 训练 500 步（qwen3.5-0.8B）

- 模型：qwen3.5-0.8B（Qwen3_5ForCausalLM，混合注意力 + MoE），752.4M 参数；
  LoRA（target=q/k/v/o_proj，rank=16），trainable **1.08M**（基座 753.5M 冻结）；
  真实 jsonl 文本，seq=128，batch=1，纯 CPU fp32，opt=bnb.optim.AdamW8bit。
- **结果**：500/500 步跑完；**0.25 step/s（~4s/步）**，总 **~33 分钟**；
  loss **2.999 → 1.8315**（后期稳定在 ~1.1-1.9）；**无崩溃**（此前 qwen 系 backward
  崩溃已被 5.15.0 根治）。
- **结论**：MoE 混合注意力 LLM 的 LoRA 训练在纯 CPU + bnb AdamW8bit 上完全可用，
  500 步稳定收敛。4s/步在同级 CPU 上合理。

### 7.1.4 小结

- 功能正确性：生图 + LLM 两个真实模型各 500 步 CPU 训练**全部成功、loss 收敛、无崩溃**
  —— 爆改 bnb 的 CPU 训练链在真实数据上可信可用。
- 速度/内存（R5 6C6T 16GB）：生图 ~1.7s/步、~2.1GB；LLM 0.8B MoE LoRA ~4s/步。
- 已知边界：**AVX2 禁 bf16（须 fp32）**；`deepseek-coder-1.3b-base` 缺 tokenizer（需自补或联网）。
- 注：训练用 500 步（非 1000 步）为控制 CPU 时效；若要 1000 步可将步数翻倍。

---

## 7.2 测试发现与修复

> 用 workflow 把 fork 新增的所有组件分成 4 组并行测试（正常/边界/非法输入/极端值），
> 共发现 20+ 个问题并全部修复。

### 已修复（按严重性）

**数值 / 功能错误（🔴）**
| 问题 | 根因 | 修复提交 |
|------|------|---------|
| `sector_carve` 输出目录不可写时「假报成功」（报共恢复 N 个、exit=0，实际 0 文件） | `CreateFileW` 失败仍 `g_carved++` + 无条件 return 0 | 仅实际完整写出才计数/成功；失败报「无法创建」(`1753c8b`) |
| `sector_carve` 假头导致死循环 | extractFile 返回 0 时 readPos 不推进 | readPos 至少前进一个扇区 (`1753c8b`) |
| `quant_lora` nf4u/fp4u + `from_quantized` broken（dtype 不匹配崩溃） | QuantState 用 `dtype=torch.uint8`，dequantize_blockwise 返回 uint8 而非 float32 | 改 `dtype=torch.float32`（与自然量化一致）(`a5e10da`) |
| `gemm_8bit` 非对齐 K 静默返回错值 | 融合内核要求 K % blocksize == 0 但无校验 | `fused_dequant_linear_8bit` 加 K 对齐校验(`a5e10da`) |

**健壮性（🟡，参数校验缺失）**
| 问题 | 修复 |
|------|------|
| disk_balancer `memory_threshold=1.5` 静默禁用卸载；`None` 崩；`min_free_ratio=1.5` 负缓存 | `DiskBalancerConfig.__post_init__` 校验范围/非 None，非法报错(`d80777a`) |
| disk_balancer `parse_flash_args` 盘符丢冒号（`c`→应 `C:`），manual 模式匹配不到盘 | re-append `:`(`d80777a`) |
| efst `apply_efst(None)`/`freeze_all(None)` 崩；`top_k=-1` 静默选反 | None 报错；top_k>=1(`5959855`) |
| sd_quant `apply_quant_frozen(None)` 崩；`_pick_bs(0)` 返回 256 | None 报错；k<=0 返回 0(`5959855`) |
| quant_lora `lora_r=0` ZeroDivisionError；`weight=None` 崩；fp16 输入崩 | None/lora_r 校验；非 fp32 weight 转 float(`5959855`) |

**训练脚本（🟢）**
| 问题 | 修复 |
|------|------|
| verify_train_release / train_llm_sft `--steps 0` IndexError 崩 | 校验 steps>=1 / batch>=1 / 非空数据；结果段防空列表(`0e19101`) |
| verify delta 打印符号错 | 改 `losses[-1]-losses[0]`(`0e19101`) |

### 通过项（无需修）
- 内核数值：量化往返 / gemm_8bit(对齐) / GDN / 8bit优化器 精度全部达标(normRel ~3e-7，GDN selftest PASSED)。
- disk_balancer 正常路径、efst / quant_lora / sd_quant 正常调用、灾难工具正常恢复、gpu_scheduler CPU 回退路径。
- 文档完整性（中英对称、关键章节、无空文档）。

### 备注（环境不可测）
- GPU/DirectML(WSL 9P / 物理盘 / 显卡)相关路径在 R5 不可测（无 GPU / R5 WSL 坏 / 物理盘缺失），
  仅验证了 CPU 回退/不崩路径；`gpu_scheduler` 的核显实际调度需 GPU 机验证。

---

## 8. 内置数据恢复工具链（sector_mirror / mft_recover / sector_carve）

> 起因很现实：一块误删/掉盘的 U 盘要救回来。目标不是"包一层 winfr 的壳"，而是**敢在坏盘上用，
> 并且能证明自己字节级是对的**。

### 8.1 三件套与决策树

| 工具 | 做什么 | 什么时候用 |
|---|---|---|
| `sector_mirror.exe` / `sector_mirror_gui.exe` | 按原始扇区把整盘镜像出来：坏道重试 3 次后逐级降粒度抢救（1MB→64KB→4KB），读不出的填 0；全 0 块写成稀疏洞；CLI 与 GUI **都支持断点续传**（`<镜像>.progress`） | **第一步，永远先镜像**：后面所有操作都在镜像上做，受损盘只读 |
| `mft_recover.exe` / `mft_recover_gui.exe` | 按 `$MFT` 记录还原：原名 + 精确大小 + **原始目录树**；`--all` 连未删的一起导、`--flat` 旧扁平命名、`--include/--exclude` 名字过滤、`--debug` 逐条判定 | **MFT 还在**（绝大多数"误删"场景） |
| `sector_carve.exe` / `sector_carve_gui.exe` | 签名恢复：PNG/JPEG/GIF/ZIP（自动识别 docx/xlsx/pptx）/PDF/MP4，流式跨块；`--ext` / `--min-size` 过滤 | **MFT 已毁**，或目标文件的记录被覆盖 |

一句话决策：**MFT 能读 → `mft_recover`（有名字有目录）；MFT 已毁 → `sector_carve`（只有内容）。
两个都可以跑，结果取并集。**

### 8.2 关键实现细节（每一条都对应一个真 bug）

- **`$MFT` 自己也是非驻留文件**：必须先解析它自身的 `$DATA` runlist 才能遍历记录；MFT 碎片化时
  按 run 表累加「记录号 → 卷内偏移」。
- **一个簇里有 `cluster/recSize` 条记录**（4KB 簇 + 1KB 记录 = 每簇 4 条）：按簇遍历必须过簇内
  每一条。第一版只读簇首，76 条记录里只看得到 18 条，**漏掉 3/4 的文件（包括全部目标文件）**。
- **`$FILE_NAME` 是驻留属性**：属性头 0x18 字节，名字长度在 `属性起点 + valueoff + 0x40`；
  写成 `属性起点 + 0x40` 读到的是时间戳/大小字段，表现为"记录找到了、名字是垃圾、导出 0 个"。
- **fixup（更新序列）必须还原**：每个扇区末 2 字节被 USA 值替换，不还原就无法正确解析属性。
  反过来，**这也是签名扫描救不回小于约 700B 驻留文件的原因**——内容就在记录里，末 2 字节已被替换。
- **用父目录引用还原目录树**：`$FILE_NAME` 值前 8 字节是父目录的文件引用（低 48 位 = 记录号），
  顺父链上溯即可重建 `deleted\<原目录>\<原名>`；父链断了落 `_orphan\`，同名加 ` (2)` 后缀。
- **ZIP/OOXML 长度必须按结构走**：旧实现取"缓冲区里最后一个 `PK\x05\x06`"，同一镜像里有多个
  zip/Office 文件时会一路吞到别人的 EOCD 上（实测 3KB 的 docx 被切成 461KB，并把中间的 zip 一起吃掉）。
- **GIF 长度按块遍历**：旧实现"找第一个 0x3B 字节"会把真实 GIF 截在图像数据里偶现的 0x3B 上
  （4289B → 608B）。

### 8.3 可验证性（这才是和"能跑"的区别）

| 自测台 | 覆盖 | 结果 |
|---|---|---|
| `tools/mft_selftest.py` | 5 个真 NTFS 卷（默认 / 8KB 簇 / 1KB 簇 / 4KB 扇区 / 人为清零一条记录）+ 96MB/500 文件批量场景 + **把 `$MFT` 撑裂成 2 段**的碎片化场景；每个文件按 sha256 比对；顺带跑 GUI 版与 `--flat` 老格式回归 | **7/7 PASS** |
| `tools/carve_selftest.py` | 真实素材（2 真 jpg + png/gif/pdf/zip）+ 4 种损坏变体；按"内容是否 byte-identical"打分；同时校验 **GUI 与 CLI 结果一致**、`--ext/--min-size` 过滤的精确数量 | **4/4 + 4/4 + 3/3** |
| `tools/recovery_pipeline_selftest.py` | 端到端决策树：64MB 真卷装 9 个真文件（含 docx/xlsx/pptx）→ 全部删除 → 分支 A `mft_recover` 9/9 字节一致；把 `$MFT` 数据区 77,824 字节整段清零 → 分支 B `mft_recover` 干净报 0、`sector_carve` 9/9 字节一致 | **PASS** |
| `sector_mirror_gui.exe --selftest` | 断点续传纯逻辑：断点识别 / 续拷字节一致 / 超长断点被拒绝 | **PASS** |

性能参考：5084 条记录 / 2500 个文件的 256MB 卷，树状还原 **3.56 s**（约 1.4 ms/文件，瓶颈在创建
文件而不是解析记录）。

### 8.4 已知边界（写清楚比吹牛有用）

- **压缩 / 加密数据流**（`$DATA` 非驻留标志 2/3）保守跳过并计入统计，不解 LZNT1、不解 EFS；
- 属性被 `$ATTRIBUTE_LIST` 拆到 extension record 的文件同样保守跳过；
- `mft_recover` 不扫 `$I30` 目录索引，因此**记录已被覆盖**的文件拿不回名字（此时只能靠 carve 捞内容）；
- `sector_carve` 没有名字、也不重建目录（元数据已毁，本来就无从得知），输出统一为 `carved_%06d.<ext>`；
- 小于约 700B 的驻留文件：MFT 在时 `mft_recover` 字节精确；MFT 毁后签名扫描**注定差那 2 字节**。

### 8.5 本轮修掉的问题（恢复工具部分）

| 问题 | 根因 | 修复 |
|---|---|---|
| `mft_recover` 少看 3/4 记录 | 按簇遍历只读簇首记录 | 每簇遍历 `cluster/recSize` 条（geom8k 场景做回归） |
| `mft_recover` 名字全垃圾、导出 0 | `$FILE_NAME` 名字偏移漏了属性头的 `valueoff` | `attr + valueoff + 0x40/0x41/0x42` |
| CLI 静默导出 0（抽出共享内核后） | `mft_open` 里 `memset(ctx)` 把调用方设的回调/输出目录一起清了 | 只初始化内核自己拥有的字段 |
| `sector_carve` 把 3KB docx 切成 461KB | ZIP 结束 = 缓冲区里**最后一个** `PK\x05\x06` | 按 zip 结构顺序解析（local → central → EOCD） |
| GUI 版 carve 仍用旧 GIF/ZIP 逻辑 | GUI 自带一份内核副本，前两次修复只改了 CLI | 解析器按字节搬进 GUI + `carve_selftest.py` 增加 GUI/CLI 一致性断言 |
| `sector_carve` 输出无法 grep | 无条件 `_O_U16TEXT` | 控制台 UTF-16、重定向 UTF-8 |
| `sector_mirror_gui` 无断点续传 | 只有 CLI 有 `--resume` | GUI 写 `.progress` + 勾选框；续跑必须用 `OPEN_ALWAYS`（`CREATE_ALWAYS` 会先截断半截镜像） |
| `sector_mirror_gui --selftest` 崩 0xC0000005 | GUI 子系统下 `__argv/__wargv` 为空 | 改用 `CommandLineToArgvW` |

---

## 附录：复现要点

- 机器 A（R5-4500U）：线程 **6**（无超线程，物理核拉满）；fp32；`max_length ≤ 512`。
- 机器 B（i5-10400）：文本 **8** 线程、生图 **12** 线程；fp32。
- 重编 DLL：VS x64 终端 `build_manual\build_manual.bat amd`（AMD）或 `intel`（Intel）；
  cpp/h 保持 **CRLF** 行尾（LF + GBK 注释会被 cl 吞行）。
- 自检：`python -m bitsandbytes.gdn_cpu`（PASSED）；`scripts/misc/stress_opt.py`（210 组合 0 失败）；
  `selftest_cpu.c`（4/4）。

---

## 9. dev11 的 NT store 与发布身份

**4-bit dequant 的 NT 门限**：纯写核按 `m*n*sizeof(T) > 16 MiB` 且输出 32 B 对齐启用
`_mm256_stream_ps`，每行后 `_mm_sfence`。16 MiB 是线程无关的保守拐点（实测 8/16/32/64 MB
均赢，4 MiB 会输）。R5-4500U 上 32 MB 输出 1.7–2.0×；阈值改由 `BNB_NT_THRESHOLD_MB` 单一来源控制，
`BNB_NT_FORCE_OFF` 也作用于该核（A/B 控制臂）。

**RMSNorm 的 NT 判据**：读写混合核不能用纯写阈值。判据改为总足迹
`out_bytes * (res ? 3 : 2)` 与每 CCX L3（R5-4500U 为 4 MiB）比较，超过才 NT；实测 out=1 MiB
（足迹 3 MiB）无益、out=2 MiB（足迹 6 MiB）约 1.8×。CPU 拓扑里 `l3_sharing` 取
EDX[25:14]（12 位，掩码 `0xfff`），Windows 上由 `GetLogicalProcessorInformationEx` 覆盖。

**发布身份**：sdist 的原始字节随 mtime/顺序变化，不能做等价判据。归一化（按名排序、
mtime=0、uid/gid=0、GNU tar、gzip mtime=0）后，dev10 的可复现身份为
gzip `b85cf8086d36fb94…`、**解压 tar `7d5d95a1e6eb86f8…`**；后者不依赖 zlib，跨机器用它。
门禁审计的是**上传字节**：DLL 必须在 `<top>/bitsandbytes/`，kernel+vcomp 恰好各 1 个，
身份只认 sha256（同一 403,968 B 尺寸下存在多个不同 kernel，按 size 校验会放过 stale 构建）。
