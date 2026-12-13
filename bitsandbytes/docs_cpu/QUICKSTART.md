# 快速入门流程指南

---

## 0. 装完之后第一件事：`bitsandbytes-cpu help`

本 fork 会随包安装一个 `bitsandbytes-cpu` 命令（简写 `bnb-cpu`）。它是这份文档的命令行版本：**每个新增功能怎么调用、参数是什么、报错长什么样**，每条都带一段可以直接复制的代码，而且这些代码在发版前都会真跑一遍。

```bash
bitsandbytes-cpu detect        # 这台机器是什么 CPU、几核、SIMD、内存、推荐线程数
bitsandbytes-cpu selftest      # 真跑一遍 4-bit 层、8-bit 优化器、GDN 内核；失败退出码 1
bitsandbytes-cpu doctor        # 加载的是哪个 .dll/.so、能不能加载、符号齐不齐
bitsandbytes-cpu help          # 完整参考
bitsandbytes-cpu help 8bitopt  # 只看一节：8-bit 优化器
bitsandbytes-cpu help 4bit     # 只看一节：CPU 上的 4-bit 层
```

节名：`intro start 4bit qlora 8bitopt 4bitopt igpu quant23 avx512 kernels toolkit threads memory gdn disks layers optim functional notes`。

`help` / `detect` / `doctor` / `version` **不需要 torch**：本包刻意不依赖 torch（PyPI 上的 `torch` 是 CUDA 版，约 2.5 GB），所以一个还没装 torch 的用户也能先读到该装什么。只有 `selftest` 需要 torch，缺了会直接告诉你怎么装。

Markdown 版本由同一份表格生成，即 [`API_REFERENCE.md`](API_REFERENCE.md)（[English](API_REFERENCE_EN.md)）；下面的第 4 节是同一批功能的长文说明。

---

## 1. 前置条件

本项目是 bitsandbytes 的 **CPU 后端扩展**，面向**无独立显卡**（仅 CPU 计算、AVX2 或 ARM64 NEON 指令集）的机器，用于加速大模型的微调训练并降低内存占用。

### 依赖组件

| 组件 | 用途 | 安装方式 |
|---|---|---|
| Python **≥ 3.10**（验证用 3.11） | 运行环境 | 官方安装包 |
| PyTorch **≥ 2.6**（CPU 版本） | 张量计算核心 | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| 本项目 | 训练加速与内存优化 | 见「2. 编译」 |

> 注意：本环境无 NVIDIA 显卡，请安装 PyTorch 的 **CPU 版本**。若您使用 GPU 环境，本项目并非为 GPU 场景设计，不推荐使用。

---

## 2. 编译（Windows 平台）

在 Windows 上需**预先安装 Visual Studio**（勾选「C++ 生成工具」工作负载），随后打开 **x64 Native Tools 命令提示符**，执行：

```bat
cd /d <克隆路径>\bitsandbytes\build_manual
build_manual.bat amd
```

| 参数 | 取值 | 说明 |
|---|---|---|
| `amd` | 可选 | 强制使用 `/favor:AMD64`（针对 AMD CPU 的指令调度优化） |
| `intel` | 可选 | 强制使用 `/favor:INTEL64`（针对 Intel CPU） |
| （缺省） | — | 自动检测 CPU 厂商 |

**编译产物**：`bitsandbytes\bitsandbytes\libbitsandbytes_cpu.dll`。成功时输出 `[OK]`。

**编译验证**：

```bat
py -3.11 -m bitsandbytes.gdn_cpu
```

输出 `selftest PASSED` 即表示编译成功。

---

## 2A. 编译与其他平台

### 2A.1 Linux

```bash
cd <克隆路径>/bitsandbytes
bash build_linux.sh --selftest
```

脚本会自动探测 AVX2（x86_64）或 NEON（aarch64），并探测 OpenMP 是否可用（OpenMP 缺失时关闭）。产物为 `bitsandbytes/libbitsandbytes_cpu.so`。**x86 的硬下限是 AVX2**：无 AVX2 的机器没有可用的通用产物（`--no-avx2` 当前编译不过，原因见 `TECHNICAL_GUIDE.md` §6 第 6 条）。

**交叉编译**：`build_linux.sh` 只接受 `CC` / `CXX` 环境变量指定工具链，**没有 `--arch` 之类的架构开关**；编译 flags 固定为显式 `-march=x86-64 -mavx2 -mfma -mf16c`（脚本刻意不用 `-march=native`：在 AVX-512 构建机上它会把「AVX2 基线」悄悄编成 AVX-512-only），所以交叉工具链只要认得这几个 flag 即可。

### 2A.2 Android / Termux（ARM64）

```bash
pkg install -y clang libomp make python
cd ~/bitsandbytes && bash build_termux.sh --selftest
```

产物为 `bitsandbytes/libbitsandbytes_cpu.so`。Termux 的 clang 对 `-mcpu=native` 支持不稳定，脚本会先试编译再决定是否启用；OpenMP 需要单独 `pkg install libomp`，没有时自动降级为单线程。

**2026-10-18 回归**：aarch64 交叉编译 + 静态 ARM64 自检在 `qemu-aarch64` 下 **5/5 PASS**；同轮发现并修复一处 ARM64 编译阻断（fused RMSNorm 的 `_mm_sfence()` 未加架构守卫）。x86 的 AVX-512 / generic 产物与 Termux 无关，ARM64 始终使用常规 `.so`。

**2026-12-06 真机验证（dev15）**：在 HUAWEI nova 5i Pro（Kirin 810 / Android 10 / Termux / clang 21.1.8）上 `bash build_termux.sh --selftest` 一次通过 —— `.so` 1.2 MB、24 个 CPU 符号、C 层自检 **9/9 PASS**（含 3-bit dequant 与两条 fused 3-bit GEMM），与 Linux 构建同一套内核覆盖。实测训练速度供参考：5.15M 参数的 AR 小模型在手机上 **0.30 步/s**（3.31 s/步，约为 6 核笔记本的 0.30 倍），这也是下面"不建议在手机上训练"的另一条硬理由。

**Python 侧的两个约束（dev15 已写入脚本尾部提示）**：

1. Termux **没有官方 aarch64 PyTorch wheel**；社区移植版 2.11.0（约 35 MB 下载 / 266 MB 安装）可用。
2. `build_termux.sh` **静态链接 libomp**，而 PyTorch 自带另一份 OpenMP ⇒ 同一进程加载两者会触发 OpenMP `Error #15` 直接 abort。**必须分进程**（一个只加载 `.so`、一个只 `import torch`）；`KMP_DUPLICATE_LIB_OK=TRUE` 虽能压掉 abort，但 OpenMP 文档明确允许它带来**静默的错误结果**，因此数值正确性测试不得在该开关下运行。

> ## ⚠️ 风险声明：不建议在手机上训练
>
> Termux 支持**已经实现并在真机（HUAWEI nova 5i Pro）上通过测试**，但**不推荐在 Termux 上训练或微调模型**。
>
> 该操作可能导致您的设备损坏。如执意继续，请先备份数据。若您的设备已 root，**请勿删除温控文件**，并保持在合理数值。
>
> 具体风险：
>
> | 风险 | 说明 |
> |---|---|
> | **闪存寿命** | `disk_balancer` 会在内存紧张时把冷参数写入磁盘。手机闪存（UFS/eMMC）的写入寿命远低于桌面 SSD，该功能**并非为手机设计**，不建议在手机上启用 |
> | **SoC 虚焊** | 持续训练的高温会反复热胀冷缩，可能导致 SoC 焊点开裂，设备无法开机 |
> | **电池不可逆衰减** | 长时间满载供电会永久降低续航能力 |
> | **保修失效** | 上述操作可能使您失去设备保修资格（具体请访问您设备制造商的官网获取保修信息） |
>
> **继续使用即视为您已同意上述全部风险。**
>
> 相关测试数据见 [技术文档](TECHNICAL_GUIDE.md) 与 [技术报告](TECH_REPORT.md)；Termux 专项说明见
> [TERMUX.md](TERMUX.md)（构建/真机验证矩阵/性能实测/排错）与仓库根的 `TERMUX_GUIDE.md`（ADB 自动化细节）。

---

## 3. 环境配置

每次执行前（或置于脚本开头）：

```bat
set PYTHONPATH=<克隆路径>\bitsandbytes
set PYTHONIOENCODING=utf-8
```

---

## 4. 常用功能

### 4.1 量化冻结层（降低内存占用）

```python
# 仅源码树内可用（scripts/video/），不随 wheel 发布
from scripts.video.sd_quant import apply_quant_frozen
n, saved = apply_quant_frozen(model, quant_dtype='8bit',
                              exclude_names=('to_q','to_v','to_k','to_out'))
print(f"已量化 {n} 层，节省 {saved//1048576} MB")
```

**说明**：将不参与训练的层（冻结层）权重由 fp32 压缩至 8-bit，可降低约 75% 的显存/内存占用。

> 注意：`exclude_names` 必须包含**需要训练**的层（如 `fc2`）。若全部层均被量化，优化器将因参数列表为空而报错。

| 参数 | 说明 | 默认值 |
|---|---|---|
| `quant_dtype` | 量化精度：`8bit` / `nf4` / `fp4` | `8bit` |
| `exclude_names` | 不参与量化、保持 fp32 的层名 | 空 |
| `cache` | 是否缓存反量化结果（`True` 提高速度但内存翻倍） | `False` |

### 4.2 8-bit 优化器（降低优化器内存）

```python
import bitsandbytes as bnb
opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=1e-4)
```

**说明**：以 8-bit 存储优化器状态，占用约为标准 Adam 的 1/3.8。

### 4.3 8-bit 融合 GEMM（冻结层推理/训练）

```python
from bitsandbytes.functional import fused_dequant_linear_8bit, quantize_blockwise
import torch

code = torch.arange(256, dtype=torch.float32) * (2/255) - 1   # 线性 code map
q, st = quantize_blockwise(weight.reshape(-1), code=code, blocksize=256)
out = fused_dequant_linear_8bit(x, q.view(N,K), st.absmax.view(N,-1), 256)
```

**说明**：对 8-bit 量化权重直接执行矩阵乘法，全程不产生 fp32 大临时张量。计算式为 `out = x @ dequant8(w)^T`。

### 4.4 Qwen3-Next / Qwen3.5 快速内核（可选）

```python
from bitsandbytes.gdn_cpu import patch_transformers
patch_transformers()        # 必须在加载模型之前调用
```

**说明**：将 Qwen3-Next/3.5 中较慢的 Gated DeltaNet 计算替换为本项目提供的融合内核。口径两档：单层前向+反向微基准（T=1024）**≈35×**；端到端反向 728 s → 秒级，**约 45×**。

### 4.5 后台内存监视（保护 SSD）

```python
from bitsandbytes.torch_cpu_kit import start_mem_monitor, suspend_mem_monitor
ev = start_mem_monitor(interval=10)     # 每 10 秒检查一次
... 训练循环 ...
suspend_mem_monitor(ev)
```

**说明**：持续监控内存占用，当接近满载（可能触发磁盘 swap、频繁读写）时输出 `SWAP!` 告警。

| 参数 | 说明 | 默认值 |
|---|---|---|
| `interval` | 检查间隔（秒） | 20 |

### 4.6 量化基座直接训练（真量化存储 + LSQ）

```python
# 仅源码树内可用（scripts/lib/），不随 wheel 发布
from scripts.lib.quant_lora import QuantLinearTrainable
import torch.nn as nn

lin = nn.Linear(128, 96)
q = QuantLinearTrainable(lin.weight, lin.bias, quant_dtype='nf4')
out = q(torch.randn(4, 128))   # 前向：查表反量化 + GEMM
out.sum().backward()           # 反向：梯度流回可学习标度 scale（LSQ）
```

**说明**：将基座权重真正存成 8bit/NF4/FP4 码字，fp32 master 权重不再驻留，仅学习每个
量化块的标度（LSQ，Learned Step-size Quantization）。收益是压缩权重内存——8bit 省约
75%、4bit（nf4/fp4）省约 87.5%；基座码字本身不更新。适用于内存紧张、且接受「只调标度
不调码字」的场景。本能力复用本仓库的 `quantize_blockwise` / `quantize_4bit` 与码本接口。

统一训练入口（本仓库的 `scripts/misc/train.py`；`--base_model` / `--data_path` 都是必填）：

```bat
cd /d <克隆路径>
py -3.11 scripts/misc/train.py --method quant_base --base_model <path> --data_path <jsonl> --quant_dtype nf4
```

### 4.7 EFST：MoE 专家专项微调（省内存）

**用途**：MoE 模型在内存紧张时微调——只训练被选中的专家，冻结其余参数，
显著降低可训练量与内存占用。

```python
from bitsandbytes.efst import EFSTConfig, apply_efst

# 方式 A：用校准数据自动选最热的 top_k 个专家
config = EFSTConfig(
    top_k=2,                       # 自动选最热的 2 个专家
    calibration_dataloader=train_loader,          # 路由统计用的小批量数据
    calibration_forward_fn=lambda batch: model(**batch),
    tune_router=True,              # 同时微调 router/gate
    lora=True, lora_r=8, lora_alpha=16,   # 专家内注入 LoRA（进一步压参数量）
)
# 方式 B：手动指定专家（无需校准数据）
# config = EFSTConfig(expert_indices={"mlp.experts": [0, 3, 7]}, lora=False)

info = apply_efst(model, config)
print(info.summary())

# 之后用 8bit 优化器（只给可训练参数分配状态）
import bitsandbytes as bnb
opt = bnb.optim.AdamW8bit(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
```

**说明**：冻结参数不产生梯度、不占优化器状态。支持 `lora=True`（经典专家注入 LoRA）
与 **3D 张量专家**（transformers 5.15+ Qwen3Next/Qwen3.5，`lora=True` 自动回退为按行解冻）。
实测（Qwen3Next 3 层混合，top-2）：可训练 725,712 → 143,600（19.8%），60 步 loss 下降 23%。
标准 ModuleList 结构（8 专家，top_k=3）实测：识别 8 专家、冻结 5 个、可训练 34856→4872（14%）。
> 注意：专家容器应为**标准 MoE 结构**（如 `mlp.experts` = 各专家子模块的 ModuleList）；
> 若用嵌套 `gate`+`experts` 的自定义 block，EFST 会把 `gate`+`experts` 当 2 个专家而非展开子专家。

### 4.8 核显（DirectML）块级常驻执行器（实验性，默认关闭）

> 仅适用于 Windows + `pip install torch_directml` 的环境；未检测到 DirectML 核显、
> 或回退条件不满足时，`--igpu` 会打印原因并自动回退纯 CPU，不影响正常训练。
>
> **另有一条跨平台核显路线（OpenCL/CLBlast）见 §4.11**：它不依赖 DirectML，用于测量与验证；
> 两条路的收益和限制不同，**结论不要混用**（对照表见 `TECH_REPORT.md` §3.8）。

```bat
:: 启用核显块级常驻执行器（实验性，默认关闭）
:: 注意：主训练环境（torch ≥2.6）不装 torch-directml（两者钉死的 torch 版本互斥，
:: 同环境安装会互相破坏）；跑 --igpu 请用独立 DML venv（torch 2.4.1 + torch_directml），
:: 下文 <DML venv>\python.exe 即该 venv 的解释器；--base_model / --data_path 必填。
<DML venv>\python.exe scripts/misc/train.py --igpu --base_model <path> --data_path <jsonl>

:: 自定义每步 token 上限 与 fp32 基座内存上限（MB）
<DML venv>\python.exe scripts/misc/train.py --igpu --base_model <path> --data_path <jsonl> --igpu_max_tokens 128 --igpu_mem_mb 4096

:: 调低核显启用门槛（校准比 ≥ 该值才启用）；0 = 跳过启动校准
<DML venv>\python.exe scripts/misc/train.py --igpu --base_model <path> --data_path <jsonl> --igpu_min_gain 1.05
```

**作用**：训练时把**全部权重常驻核显**（冻结基座只搬一次），前向+反向全程在核显上
执行，**每步只同步一次**——这是 R5-4500U / Vega 6 上实测唯一有正收益的核显形态（GEMM 段约 +30%）。

**为什么不是「逐算子调度」**：`torch_directml` 的每次 `.to("cpu")` / `item()` 都是
一次**整队列排空（实测单次约 10~15ms）**，逐算子/逐层往返等于每步付 10+ 次排空，
实测比纯 CPU 慢约 2 倍。因此必须「权重常驻 + 整步不落地 + 每步一次同步」；可训练
参数（LoRA 适配器等）的梯度与更新后权重以小体积 CPU↔核显往返。

**自动回退条件**（任一满足即回退纯 CPU 并打印原因）：

| 条件 | 默认值 | 覆盖方式 |
|---|---|---|
| 每步 token 数（batch×seq） | ≤ 256 | `--igpu_max_tokens` / env `GPU_SCHED_MAX_TOKENS` |
| fp32 基座参数内存 | 按整机内存自适应：16GB→7000MB、12GB→5250MB、8GB→3500MB | `--igpu_mem_mb` / env `GPU_SCHED_MEM_MB` |
| 启动时 GEMM 校准核显/CPU 吞吐比 | ≥ 1.10 | `--igpu_min_gain` / env `GPU_SCHED_CALIB_MIN`（`=0` 跳过校准） |
| 模型含非 fp32 参数（量化基座） | 不支持 | — |
| 与 `--flash`（disk_balancer）同用 | 不兼容 | —（本次忽略 `--igpu`） |

**重要说明（实测结论，R5-4500U 同机）**：大 GEMM 流水线（50 个 2048²，末尾同步
一次）DML 294.5 GFLOPS vs CPU 226.7 GFLOPS = **1.30×**；真实 Qwen 结构全链
（8 层 1024 宽，权重常驻）**seq=128：1.35×**；但 **seq=512：0.70×**——DML 的
`F.sdpa` 在长序列上比 CPU 慢 3~7 倍（S=1024 实测 158ms vs 22.9ms），且专用
`multi_head_attention` 内核需要较新的 GPU 驱动（R5-4500U 那台机器上的 27.20.11032 不支持）。
**结论：只建议「batch×seq ≤ 256 token」的短序列训练开启（这正是自动回退的门槛口径）；长序列、小模型（H<1024）、量化基座
请保持纯 CPU。**

**兼容性与换机自查**：本执行器基于通用 DirectML（D3D12）接口，已在 AMD Radeon(TM)
Graphics（R5-4500U）实测；Intel UHD 630（i5-10400 等）走同一接口——自 R8 轮引入校准门槛后，执行器
为**换机自适应，无需人工预判**：内存上限按整机内存等比缩放，启动时 `calibrate_gpu()`
实测该机核显/CPU GEMM 吞吐比（两轮取较好、长预热促核显爬频——单轮实测有 ±0.1 抖动），
低于门槛（默认 1.10，`--igpu_min_gain 0` 跳过）自动回退并打印实测值，即「弱核显机器
开 --igpu 无害，只是自动不生效」。换机后运行 `py -3.11 gpu_scheduler.py`，末行直接
打印校准值与判定。若提示「Basic Render Driver / 软件适配器」，说明未安装或未启用
厂商图形驱动，执行器会自动拒绝启用。

**异步/并发压榨已证死路（R9 轮实验）**：CPU/核显真并发技术上是可行的（后台排空线程，
混合负载 1.32×），但用于训练实测 0.83× vs 常驻——在 R5-4500U 上核显快于 CPU，分批给 CPU
只会坐上关键路径。不要尝试「半 CPU 半核显」的数据并行或算子切分方案。

**生图（SD）训练不要开核显**：同机实测 SD UNet 主力算子在 DML 上全面落后
（conv 主力形状 0.50~0.90×、S=1024 自注意力 0.14×、投影 GEMM 0.38~0.65×），
且 torch-directml 钉死 torch 2.4.1 与 diffusers 0.40 导入不兼容（修复：
`scripts/misc/torch241_compat.py`，train_sd_lora.py 已在 import diffusers 前引入），真实 UNet
的 DML 反向还会触发插件崩溃。SD 训练保持纯 CPU（fp32）。

**Python 接口**（脚本内自行驱动，`scripts/misc/train.py` 已内置同款流程）：

```python
# 仅源码树内可用（scripts/lib/），不随 wheel 发布
from scripts.lib.gpu_scheduler import IgpuExecutor

ex = IgpuExecutor(model)                 # 不满足条件时 prepare() 返回原因
print(ex.prepare(tokens=batch_size * seq_len))  # "OK" = 已启用，模型常驻核显
# 之后每步：model(input_ids=..., labels=...) -> loss.backward()
#          -> ex.grad_to_cpu() -> CPU 优化器 step -> ex.weights_from_cpu()
```

低阶接口 `big_gemm / big_linear / big_conv2d / patch_igpu` 仍保留（单算子实验用途），
但**逐算子调度在训练中为负收益，官方不推荐**。

### 4.9 融合 elementwise 内核（RMSNorm / SwiGLU / 残差+LayerScale）

**它解决什么**：实测训练步里 **elementwise 占 20.8%**（GEMM 已到基准的 92%，没空间了）。
`RMSNorm` 在 eager 下是 6 个 aten 算子（`pow → mean → add → rsqrt → mul → mul`），
激活要被完整读写 6 遍 ⇒ 纯带宽浪费。这一族把它们压成 1 遍。

**可用函数**（`fused_cpu.py`）：

| 函数 | 语义 | 对应 eager 写法 |
|---|---|---|
| `fused_rmsnorm(x, weight=None, res=None, eps=1e-6)` | `(x + res) * rsqrt(mean((x+res)²) + eps) * weight` | 6 个 aten 算子 |
| `fused_swiglu(gate, up)` | `silu(gate) * up` | `F.silu(gate) * up` |
| `fused_add_scale(x, y, scale=None)` | `x + scale * y`（`scale=None` 时退化为 `x + y`） | `x + scale * y` |
| `fused_add_scale_rmsnorm(x, y, scale, weight, eps=1e-6)` | `RMSNorm(x + scale*y)` 一步出 | 残差 + norm 两趟 |

前三个是独立的 `torch.autograd.Function` 子类；`fused_add_scale_rmsnorm` 是它们之上的组合封装。
**前向反向都有** ⇒ 可直接放进训练图，不需要手写 backward。

**方式 A：一键接线（推荐，不改模型代码）**
```python
from scripts.lib import enable_fused   # 仅源码树内可用
enable_fused.enable()             # 只融合 RMSNorm（改动面最小，最稳）
enable_fused.enable(block=True)   # 再加残差 + LayerScale
# enable_fused.enable(rmsnorm=True, swiglu=True, block=True)   # 全开
```
实测收益（交替 6 轮、配对比值中位）：RMSNorm **+5.0 ~ 8.0%**；
加残差后 **+5.5 ~ 7.1%**（两者接近 ⇒ 默认只开 RMSNorm）。
⚠️ 必须在**创建模型实例之前**调用（它 patch 的是类方法，对已建实例也生效，但顺序清晰更好排查）。

**方式 B：显式调用**
```python
from scripts.lib import fused_cpu      # 仅源码树内可用
assert fused_cpu.available()          # DLL 里必须有 cfused_* 导出，否则要重新编译

# 残差 + LayerScale + RMSNorm 一步出（原来是两趟）
h  = fused_cpu.fused_add_scale_rmsnorm(x, attn_out, self.ls1, self.ln1_w, eps=1e-6)
# SwiGLU
h2 = self.w2(fused_cpu.fused_swiglu(self.w1(h), self.w3(h)))
# 残差（scale=None 时退化为 x + y）
x  = fused_cpu.fused_add_scale(h, h2, self.ls2)
```

**核对与复跑**：
```bat
py -3.11 scripts/test/test_fused_kernels.py     :: 四个核 vs eager 对拍（前向+反向）+ 计时
py -3.11 scripts/bench/bench_fused_final.py      :: 端到端（RMSNorm + 残差都走融合）
py -3.11 scripts/bench/bench_fused_e2e3.py       :: v1/v2/v3 三种接法对比
py -3.11 scripts/bench/bench_l3_vs_swiglu.py     :: 融合 vs 单独算（隔离对照）
py -3.11 scripts/bench/bench_r5_threads.py       :: 线程数（R5-4500U 上 5 线程最优，6 线程慢 5.9%）
```
数值：与 eager `max|Δ| ~1e-7 ~ 1e-6`（fp32 累加顺序不同所致），
`state_dict` 键名不变 ⇒ checkpoint 可安全互载。

**边界与使用约束**：

| 边界 | 说明 |
|---|---|
| 只省**带宽**，不省算力 | 对算术强度远高于拐点的负载（卷积为主的 UNet）收益 ≈ 0 |
| 需要**重新编译** | DLL 里没有 `cfused_*` 时 `fused_cpu.available()` 返回 False；`enable_fused` 会抛 `RuntimeError('DLL 里没有融合核 —— 需要重新编译 bnb（含 cfused_* 导出）')` ⇒ 见本文 §2 |
| `enable_fused` 要在建模型前调用 | patch 的是类方法 |
| NT store 有**阈值与对齐**要求 | 输出 ≤1.0 MB 时反而倒退；阈值按运行时 L3 推导，不要硬编码（详见 `TECHNICAL_GUIDE.md` §3.5.2） |
| `gemv_fp16w_*` 未接 Python | C 侧已实现已导出，但**没有 Python 调用点**，只能从 C/C++ 或 ctypes 调用（详见 `TECHNICAL_GUIDE.md` §3.5.2） |
| 数值是 fp32 舍入级差异 | `max|Δ| ~1e-7`，checkpoint 可互载 |

完整实现细节（C 侧导出签名、参数约定、strided 版、NT store 阈值机制）见
[`TECHNICAL_GUIDE.md`](TECHNICAL_GUIDE.md) §3.5.2；整步占比与对照数字见
[`TECH_REPORT.md`](TECH_REPORT.md) §3.5.1。

### 4.10 `fused_dequant_linear_8bit`：支持任意前导维 + K 校验

8-bit 融合反量化线性层前向（`functional.fused_dequant_linear_8bit`）**行为有变化**：

```python
import bitsandbytes.functional as F
# 现在 A 支持任意前导维：A.shape == (..., K)，输出 A.shape[:-1] + (N,)
out = F.fused_dequant_linear_8bit(A5d, wq, absmax, blocksize=64)
```

- **视频 latent 用法**：先把通道 permute 到最后（`[B,T,H,W,K]`），或把 `(B,T,H,W)` 展平成 2D；
  **不要**直接传 `[B,C,T,H,W]`（最后一维不是 K）
- **新增显式校验**：`K % blocksize != 0` 时**抛 `ValueError`** —— 原因是这个融合内核按
  行块布局，K 不整除时**会静默返回错值**；上游没有这个检查
- 收益前提：权重全程保持 uint8，不产生 fp32 权重临时张量（DRAM 流量 = fp32 的 1/4）

---

### 4.11 核显加速（OpenCL / CLBlast，实验性）

§4.8 的核显路径是 Windows 专用的 DirectML 执行器。另有一条**跨平台**路径：OpenCL + CLBlast，
用于回答"这块核显到底能算多快、算得对不对"。

**调用约定（踩过的坑）**：CLBlast 的 C API 是**列主序**的。用行主序思维传非立方矩阵会返回
`-1011/-1015/-1016`（参数校验失败，而不是内核崩溃）。正确做法是"列主序调用 + 转置映射"，
零拷贝：

```
C_row(m×n) = A_row(m×k) @ B_row(k×n)
  ⇔ Sgemm(COL, NO, NO, m=n, n=m, k=k,
          A=B_row 在显存里的地址, lda=n,
          B=A_row 在显存里的地址, ldb=k,
          C=C_row 在显存里的地址, ldc=n)
```

**实测（Vega 6 / R5-4500U，fp32，CLBlast）**：

| 形状 | 核显 GFLOPS | 同形状 CPU |
|---|---|---|
| MLP up (k=2048→n=2048) | 535.0 | 217 |
| MLP down (k=2048→n=512) | 512.5 | 256 |
| QKV (k=512→n=2048) | 531.5 | 235 |
| o proj (k=512→n=512) | 371.5 | 164 |
| head (k=512→n=1024) | 486.0 | 219 |
| attn QK / AV | 116.7 / 119.5 | — |

套件平均 **505~551 GFLOPS vs CPU 204 ⇒ 2.6~2.7×**。fp16 纯运算（unroll ×4、16~24 累加器、
worksize 98304）实测 **1290 GFLOPS = GT 1030 理论值 1127 的 1.14×**；但 fp16 GEMM 最高 1039
（0.92×），fp32 GEMM 655（0.58×）。

**设备常驻单层训练步**（权重常驻显存、loss/反向/Adam 全在设备上，host 每步只见 4 字节 loss）：

| 层宽 | CPU | 核显常驻 | 加速 |
|---|---|---|---|
| 2048 | 202.9 ms | 135.1 ms | **1.50×** |
| 1024 | — | — | 1.35× |
| 512 | — | — | **CPU 反而快 1.24×** |

权重对拍相对误差 7.6e-05，先对拍再读速度。

**什么时候用核显（由 M 决定，不是"谁快"）**：M=1 给 CPU；**M≥64 给核显（约 2×）**。
**异步并发不要做**：CPU 与核显同时跑会互相拖慢（共享 8 MB L3 被 CPU 工作集挤掉）。历史一轮实测保留率 iGPU **54%** / CPU **53%**（报告 §7.109.5：551→298 GFLOPS、62.6→33.3 units/s），按分项投影并发 **1.1~1.3×**，不如顺序执行 **1.51×**。**但保留率不能当常数引用**：2026-12-06 重跑 `igpu_overlap_probe.py` 得到 iGPU 94% / CPU 80%、投影并发 1.73× > 顺序 1.11× —— 同机核显独跑吞吐只有历史值的一半（252 vs 551 GFLOPS），保留率对核显频率状态极敏感。**结论仍是不建议并发（收益不确定、实现复杂），引用数字时必须带上核显状态。**

**复跑脚本**（仓库根目录，需要 `pyopencl` + CLBlast 动态库）：

```bat
py -3.11 scripts/misc/clblast_colmajor_shapes.py     :: CLBlast 列主序修复 + 真实形状 GFLOPS 表
py -3.11 scripts/igpu/igpu_clblast_resident.py       :: 设备常驻单层训练步（先对拍、后计时）
py -3.11 scripts/igpu/igpu_fp16_tune.py              :: fp16 纯运算调参（nacc/worksize/unroll 网格）
```

⚠️ **状态：实验性，尚未接入训练/推理主路径**，也没有随 wheel 发布 Python API；把它当
"测量与验证工具"用。它与 §4.8 的 DirectML 执行器是两条不同的路（DirectML 仅 Windows，
OpenCL 跨平台），结论不能混用。


### 4.12 4-bit 优化器（AdamW4bit：状态再减半）

8-bit 优化器的两阶矩状态已压到约 2.3 B/参数；`AdamW4bit` 再把状态压到 **约 1.03 B/参数**
（fp32 AdamW 是 8.0）。用法与 8-bit 优化器同形：

```python
from bitsandbytes.optim import AdamW4bit

opt = AdamW4bit(model.parameters(), lr=1e-4, weight_decay=0.01)
opt.zero_grad()
loss = loss_fn(model(x), y)
loss.backward()
opt.step()               # 训练循环其余部分不变
```

**状态布局**：两阶矩各按 4-bit 码保存（每字节两个码，高半字节是偶数下标），每 256 个元素一个
fp32 absmax；16 个对称电平（码 0 = −1，码 15 = +1）。**精确 0 不在码表里**——全零块写入码 8
（对应 +1/15），因为 absmax 也是 0，反量化后仍是 0。

**收益（在 30.49M 参数的 AR 模型上实测量）**：

| 项 | 数值 |
|---|---|
| 状态内存 | 232.6 MB → **29.5 MB**（8-bit 优化器的 1/2，fp32 的 1/8） |
| 内核步耗时（1M 参数） | 0.658 ms vs 8-bit 1.682 ms = **2.56×** |
| 内核步耗时（≥64M 参数） | **1.74×**（5 次：1.69~1.81）——量级越大收益越小，别拿 1M 的数字外推 |
| 训练轨迹（120 步 AR） | 两条 loss 曲线相差 **0.27%**（不是"一致"，是"同轨"） |
| 状态码正确性 | 与独立 numpy 实现 50 步**逐位一致** |

**边界**（每条都是踩过的）：

- 只支持 **fp32 参数**；`blocksize` 编译期固定 256，传其它值直接报错
- 它是**独立类**，不替换 `torch.optim.AdamW`；量化状态**不保证可复现轨迹**（同 seed 同数据，路径与 fp32 不同）
- DLL 里没有 `coptimizer_update_4bit_blockwise_cpu` 时**不会报错**：自动走纯 torch 回退
  （`BNB_ADAMW4BIT_FORCE_TORCH=1` 可强制该路径），当前版本也不打印提示 —— 想确认到底走没走
  原生内核，用 `bitsandbytes.optim.adamw4bit.native_available()`
- 发布状态：`0.50.2.dev3` 起的构建提供

### 4.13 2-bit / 3-bit 量化（quant2bit / quantnbit）

**2-bit（`quant2bit.py`）**：块级（block=64）最近电平量化，**每字节打包 4 个索引**。
存储 **2.5 bit/权重**（2 + 32/64），对比 4-bit 路径的 4.5 bit 和 fp32 的 32 bit。

**3-bit（`quantnbit.py`）**：通用 N-bit 打包（LSB 优先，3-bit 会跨字节边界），自带
"打包→解包"自检。3-bit 选 **uniform** 电平而不是 NF：两者损失只差 0.0003（噪声内），
uniform 让解码回到一次乘加。

**损失代价**（训练好的 32×32 AR 模型，512 条验证样本）：

| 存储格式 | 验证 loss | 相对 fp32 |
|---|---|---|
| fp32 | 5.5038 | — |
| 4-bit（uniform / nf） | 5.5080 / 5.5084 | +0.004 |
| 3-bit（uniform / nf） | 5.5234 / 5.5231 | +0.019 |
| **2-bit nf** | **5.6206** | **+0.117（≈2.1%）** |
| 2-bit uniform | 5.6354 | +0.132 |

⇒ **2-bit 时 NF 比 uniform 好 11%；3-bit 及更宽时 NF 没有意义。**

**两个端到端判决**：

- ⚠️ **SD1.5 全 pipeline 用 2-bit 权重：不成立** —— 存储省 39.5%，但生成的图彻底坏掉
- ✓ **冻结的 2-bit 基座 + LoRA 训练：成立** —— 只替换 `nn.Linear`，初始验证 loss
  5.5538（与格式自身的值一致），LoRA 参数可训、loss 下降，基座不需要可微

```python
from scripts.lib.quant2bit import quantize, dequantize, bytes_per_weight      # 2-bit：2.5 bit/权重
from scripts.lib.quantnbit import quantize as quantize_n, dequantize as dequantize_n   # 任意 N-bit

packed, absmax, n, pad, shape = quantize(w, block=64)   # 2-bit 打包（4 码/字节），返回 5 个值
w2 = dequantize(packed, absmax, n, pad, shape)
print(bytes_per_weight(64))                             # 0.3125 字节 = 2.5 bit/权重

packed3, absmax3, meta3 = quantize_n(w, bits=3, block=64)   # 3-bit
w3 = dequantize_n(packed3, absmax3, meta3)
```

⚠️ **状态：脚本级组件（仓库根目录），尚未进 wheel**；它是"格式与测量"的参考实现，
不是训练主路径的一部分。

### 4.14 AVX-512 构建（实验性）

CPU 后端在 AVX2 之外还有一套手写 AVX-512 内核（4-bit 反量化的 16-lane 路径、bf16 GEMV 的
tinygemm 路径）。两条构建路线：

```bat
:: 双库路线（推荐；在任意 x86_64 机器上都能编，产出 AVX2 + AVX-512 两个产物）
bash build_linux.sh --avx512                 :: Linux: libbitsandbytes_cpu{,_avx512}.so
set BNB_BUILD_AVX512=1 && build_manual\build_manual.bat   :: Windows: 两个 .dll（需 VS2017+）
set BNB_BUILD_GENERIC=1 && build_manual\build_manual.bat :: Windows: generic DLL（无 AVX2，需 VS2017+）

:: CMake 路线：要求构建机自己就是 AVX-512 机器（探针真要跑），BNB_ENABLE_AVX512 默认 OFF
cmake -DBNB_ENABLE_AVX512=ON ..
```

**已验证的事实（远程 AVX-512 机器实测）**：

| 项 | 结果 |
|---|---|
| 数值正确性 | 5 个内核与 AVX2 构建**逐位一致**（误差 0.00e+00） |
| 分派 | 库内 `has_avx512f_cpu()=True`，受保护内核的守卫成立 |
| 硬件峰值 | 全宽 512 位机器：fp32 FMA **2.02×** AVX2、BF16 点积 **2.71×**（同编译器、单线程） |
| 真实内核 | 现有 memory-bound 内核 **0.97~1.02×**（见 `TECH_REPORT.md` §3.11） |

⚠️ **注意**：`-mavx512f` 是**整编译单元**级开关，会让普通内核（dequantize、优化器、rmsnorm）
被编译器自动向量化成 zmm → 在 AVX2 机器上**一调用就 SIGILL**。所以 AVX-512 二进制不能发给
AVX2 机器，载入端必须按 CPU 能力选择。

**双库与自动选路（已实现）**：`bitsandbytes/_cpu_caps.py` 在加载前判断能力——优先问 torch
的 `get_cpu_capability()`（Windows 上无 torch 时返回"不支持"），Linux 上回退 `/proc/cpuinfo`；
只有支持时才加载 AVX-512 那个，文件缺失/能力未知/被环境变量关闭时一律回退 AVX2。
`cextension.LOADED_NATIVE_LIB` 记录实际选择，`gdn_cpu` 用同一判定，`doctor` 直接打印判定结果。

| 环境变量 | 作用 |
|---|---|
| `BNB_CPU_DISABLE_AVX512=1` | 强制用 AVX2 库（对比两个后端时用） |
| `BNB_CPU_FORCE_AVX512=1` | 强制选 AVX-512 库（只应在支持 AVX-512 的机器上用） |

**产物契约（必须记住）**：AVX2 产物里**不许出现 zmm/EVEX 指令**（否则它在 AVX2 机器上一调用
就 SIGILL）。`build_linux.sh` 现在构建后会数一遍 zmm 行数，非 0 直接构建失败；**不要在 AVX2
产物上用 `-march=native`** —— 在 AVX-512 构建机上它会悄悄把"AVX2 基线"变成 AVX-512-only
（2026-10-18 实测：1204 条 zmm）。

**通用 x86-64 产物（给没有 AVX2 的机器）**：第三条产物 `libbitsandbytes_cpu_generic.so`（`bash build_linux.sh --generic`）在**编译期**去掉全部
AVX2/FMA（`-DBNB_CPU_PORTABLE`），只保留 SSE2 基线；构建后断言 **AVX 指令 = 0 条**（非 0
直接失败）。载入端三级选择：**AVX-512 库 → AVX2 库 → generic 库**；`BNB_CPU_FORCE_GENERIC=1`
可强制 generic（它在任何 x86-64 上都能跑，便于验证）。⚠️ Windows 目前只提供 AVX2 DLL，
没有 generic DLL。

```
bitsandbytes-cpu doctor
  cpu supports AVX-512  yes|no
  AVX-512 library       libbitsandbytes_cpu_avx512.dll (present|absent)
  this process will load  libbitsandbytes_cpu_avx512.dll|libbitsandbytes_cpu.dll
```

## 5. 硬盘均衡负载（disk_balancer，SSD 保护）

> ### 免责声明与使用限制（请务必阅读）
> 本模块（`disk_balancer`，下称"本功能"）在**受支持的环境下**提供训练期内存均衡卸载
> 能力。**本功能并非对所有运行环境安全**。在**不受支持的环境**中使用本功能，**存在
> 导致存储介质（含宿主机文件系统）数据损坏、文件丢失、不可恢复性损伤的现实风险**，
> 该等风险由使用者自行承担。
>
> **受支持环境（仅限）**：
> - Windows（`os.name == "nt"`）——通过原生 ctypes 访问磁盘；
> - 非 WSL 的 Linux（真正的 ext4 等本地分区）。
>
> **明确不受支持、禁止使用**：
> - **WSL（Windows Subsystem for Linux）及其派生环境**。WSL 下宿主磁盘以 **9P 协议**
>   （网络文件系统语义）挂载于 `/mnt/c`、`/mnt/d` 等。在 WSL 中使用本功能，本功能将对
>   宿主 NTFS 进行高频读写/删除，**已实测可导致宿主 NTFS 主文件表（MFT）严重扰动、
>   数据无法落盘、文件丢失**（真实事故案例）。**任何在 WSL 中使用本功能造成的
>   数据损失，本项目不承担任何责任**。代码已在检测到 WSL 时自动禁用本功能
>   （`update_step` 空转、忽略 `--flash` 参数），但此防错机制不构成对使用者
>   在非支持环境下使用的授权或保证。
> - **系统盘剩余空间严重不足**、**训练期间强制关机/断电**等场景。
>
> **数据损失处置**：若已发生文件丢失，请**仅**以只读方式运行 `chkdsk <盘>:`（不带
> `/f`）进行诊断；**严禁使用 `chkdsk /f`、格式化或任何可能覆写受损介质的操作**，
> 上述操作可能将可恢复数据标记为已丢失。**建议在使用任何数据恢复操作前咨询专业人员。**
>
> **免责声明**：在获得明确授权前，请在**受支持环境**（如上）使用本功能。因在
> 非受支持环境（尤其 WSL）使用本功能所产生的任何数据损坏、丢失、系统故障或
> 其他损失，本项目（及其维护者）**不承担任何明示或暗示的责任**。

**作用**：当内存紧张时，自动将**不参与训练的冻结层权重（冷参数）**卸载至硬盘，释放内存，避免 Windows 虚拟内存导致 SSD 频繁擦写（训练期间磁盘活动 100% 会损害 SSD 寿命）。

本项目的 bitsandbytes CPU 后端在训练时提供**硬盘均衡负载**技术，可通过 `--flash` 参数激活（技术详情见 `docs_cpu/TECHNICAL_GUIDE.md` 与 `docs_cpu/TECH_REPORT.md`）。

> **注意事项**：该脚本在理想状态下可在内存紧张时继续训练，但**无法完全替代 Windows 虚拟内存**。训练过程中我们**仍建议用户保留至少 1GB 的虚拟内存**，以应对计划外的内存突发情况。

### 5.1 命令行控制

在训练命令末尾追加相应参数：

```bat
:: 自动模式（推荐）：内存使用率超过阈值时，将冷参数卸载至硬盘
py -3.11 scripts/misc/train.py --flash auto

:: 速度优先：优先训练速度，不优先保护磁盘
py -3.11 scripts/misc/train.py --flash auto --flash_speed

:: 手动模式：指定各磁盘缓存容量(MB)
py -3.11 scripts/misc/train.py --flash manual --flash_sizes C:2048,D:4096

:: 指定缓存路径，并在训练结束后保留缓存文件
py -3.11 scripts/misc/train.py --flash auto --flash_paths D:\cache,E:\cache --flash_keep

:: 调低阈值：内存使用率达到 60% 即触发卸载
py -3.11 scripts/misc/train.py --flash auto --flash_threshold 0.6
```

### 5.2 参数表

| 参数 | 取值 | 说明 | 默认值 |
|---|---|---|---|
| `--flash` | `auto` / `a` / `true` = 自动；`manual` = 手动 | 启用硬盘均衡负载 | 关闭 |
| `--flash_sizes` | `C:2048,D:4096` | 手动模式下各磁盘缓存容量(MB) | 无 |
| `--flash_paths` | `D:\cache,E:\cache` | 缓存路径（逗号分隔） | 脚本所在目录 |
| `--flash_speed` | 布尔 | 速度优先模式（不优先保护磁盘） | `False` |
| `--flash_keep` | 布尔 | 训练结束后保留缓存文件 | `False` |
| `--flash_threshold` | 0.0~1.0 | 触发卸载的内存使用率阈值 | 0.8 |

### 5.3 冷参数读回（Python 接口）

```python
from bitsandbytes.disk_balancer import DiskLoadBalancer, DiskBalancerConfig
balancer = DiskLoadBalancer(DiskBalancerConfig(mode="auto"))
balancer.attach_model(model)      # 注册模型，自动检测冻结层冷参数
balancer.start()
# 训练循环内调用 balancer.update_step()  每步检查内存并自动迁移
t = balancer.get_cold("model.fc1.weight")   # 从磁盘读回冷参数
balancer.cleanup()                # 训练结束后删除缓存
```

### 5.4 DiskLoadBalancer 状态控制接口

| 方法 | 说明 |
|---|---|
| `attach_model(model)` | 注册模型，自动检测冻结层冷参数 |
| `start(script_dir=)` | 启动（自动分配缓存目录） |
| `update_step()` | 每一步检查内存，超过阈值时自动迁移一个冷参数（返回迁移数量） |
| `put_cold(key, tensor)` | 手动将某参数标记为冷参数并卸载至磁盘 |
| `get_cold(key)` | 从磁盘读回冷参数（mmap 零拷贝） |
| `get_cold_shape(key, shape)` | 按指定形状读回冷参数 |
| `contains(key)` | 判断指定键是否位于冷参数缓存中 |
| `drop(key)` | 删除指定冷参数缓存 |
| `stats()` | 返回迁移数量、冷参数数量、内存使用率、磁盘分布 |
| `wait_writes()` | 等待异步写盘完成 |
| `cleanup()` | 删除全部缓存文件 |
| `__enter__/__exit__` | 支持上下文管理器（退出时自动清理） |

### 5.5 在 Python 脚本中使用

> `--flash` 是 **CLI 参数**，仅对使用了 `add_flash_args()` 的命令行入口（如 `scripts/misc/train.py`）
> 生效。若您在自己的 Python 脚本中调用，请使用以下两种方式。

**方式一：复用 `--flash` 参数（若您的脚本用 argparse）**

```python
import argparse
from bitsandbytes.disk_balancer import add_flash_args, parse_flash_args

parser = argparse.ArgumentParser()
add_flash_args(parser)              # 为脚本注入 --flash 等相关参数
args = parser.parse_args()

cfg = parse_flash_args(args)        # 若未传 --flash，返回 None（不启用）
if cfg is not None:
    balancer = DiskLoadBalancer(cfg)
    balancer.attach_model(model)
    balancer.start()
```

**方式二：直接构造配置对象（不经过命令行）**

```python
from bitsandbytes.disk_balancer import DiskBalancerConfig, DiskLoadBalancer

cfg = DiskBalancerConfig(
    mode="auto",              # "auto" / "manual"
    sizes={"C:": 2048, "D:": 4096},   # 手动模式各盘缓存(MB)
    paths=["D:\\cache", "E:\\cache"], # 缓存路径（缺省=脚本目录下 .flash_cache）
    speed_first=False,        # True=速度优先（不优先保护磁盘）
    keep_cache=False,         # True=训练后保留缓存文件
    memory_threshold=0.8,     # 内存使用率超过该值触发卸载
    min_param_size=100000,    # 参数元素数低于此值不卸载
    throttle_threshold=0.85,  # 磁盘活动率超过此值暂停写入
    min_free_ratio=0.05,      # 磁盘剩余空间低于此比例禁止写入
    offload_prefix="",        # 仅卸载前缀匹配的冷参数（空=全部）
)
balancer = DiskLoadBalancer(cfg)
balancer.attach_model(model)
balancer.start()
# 训练循环中每步调用 balancer.update_step() ...
```

**说明**：若未启用 `--flash`（或未构造 config），`cfg` 与 `balancer` 为 `None`，
`update_step()` 将直接返回 `0`，不影响原训练流程。

---

## 6. 开始使用

1. **首次**：安装 Python 与 PyTorch，完成「2. 编译」并确认 `selftest PASSED`。
2. **初步验证**：使用「4.1 量化冻结层」与「4.2 8-bit 优化器」执行一次小规模 LoRA 训练。
3. **运行监控**：后台启用「4.5 后台内存监视」，确认无磁盘异常读写。
4. **异常排查**：参考「7. 常见问题」。

---

## 7. 常见问题

| 现象 | 处理方法 |
|---|---|
| `selftest` 输出非 PASSED | 编译未成功：重新执行 `build_manual\build_manual.bat amd` |
| `No module named bitsandbytes` | `PYTHONPATH` 配置错误：检查「3. 环境配置」 |
| 训练期间磁盘频繁读写、速度缓慢 | 内存溢出导致交换：降低 `max_length` / `batch`，或启用「4.1 量化冻结层」 |
| 编译提示「未声明标识符」 | cpp 文件行尾格式错误：改用 CRLF，或编译时增加 `/utf-8` 参数 |
| 某一矩阵乘法长时间无响应 | 误用了 bf16：本环境需使用 fp32 |
| 加了 `--igpu` 训练反而更慢 | 通常为长序列（seq>256）或小模型：执行器会打印原因并自动回退纯 CPU；可用 `--igpu_max_tokens` 调整启用区间 |

---

## 8. 进阶文档

- 技术文档：`docs_cpu/TECHNICAL_GUIDE.md`（各内核的改动细节）
- 技术报告：`docs_cpu/TECH_REPORT.md`（完整实验数据与结论）

---

## 9. 灾难恢复（Disaster Recovery）

> **适用范围**：当 `disk_balancer`（`--flash`）在**非受支持环境**（尤指 WSL）下使用，可能
> 导致宿主 Windows 文件系统（NTFS / 主文件表 MFT）损坏与数据丢失。
>
> **前置条件**：请先阅读本文件 §5 的「免责声明与使用限制」，确认您处于**受支持环境**。
> 本流程为一般性恢复路径，**不构成对特定结果的保证**；若涉及重要数据且不确定，
> **应首选咨询专业数据恢复机构**。

> ### 必需：先准备一块「独立的存储介质」（U 盘 / 移动硬盘）
>
> **开始任何镜像/恢复前，必须准备一块【与受损盘不同物理磁盘】的独立存储介质**，
> 且其**剩余空间 ≥ 受损盘的总容量**（整盘镜像需要等大的空间）。
>
> **为什么必须独立物理盘**：镜像的目标**必须写在另一块物理磁盘上**，绝不能在受损盘
> 自身 / 与受损盘同一块的其它分区上。例如——如果您的 C:/D:/E:… 全是同一块物理 SSD
> 上的不同分区，那么 U 盘 / 移动硬盘（独立物理盘）就是**唯一安全的目标**；若把镜像
> 写到同一块 SSD 的另一个分区，相当于往正在损坏的盘上继续写数据，**会加剧损坏**。
>
> **可用的目标**：USB 闪存盘、外接移动硬盘、**另一块与受损盘不同的内置盘**（能在
> 「磁盘管理 / diskpart → list disk」确认是**另一块 PhysicalDriveN**）。
> **绝不可用**：受损盘本身的其它分区 / 与受损盘同一物理盘的任何分区。
>
> **准备要点**：
> 1. 插上 U 盘 / 移动硬盘，容量 ≥ 受损盘总大小；
> 2. 用「磁盘管理（diskmgmt.msc）」或 `diskpart` → `list disk` 确认它确实是
>    **另一块物理盘**（不同 PhysicalDrive 编号），不是受损盘的分区；
> 3. 确认目标盘有足够的剩余空间，且可写。

### 9.1 诊断阶段：仅执行只读检查（勿修改数据）

数据损坏时，**唯一正确且安全的第一步**是**只读诊断**，**不修改磁盘**：

```
chkdsk <盘符>:          （不带 /f —— 只读报告，不修改数据）
```

- 若 `chkdsk` 报告 MFT / 文件系统错误 → 进入下一阶段恢复；
- **严禁**立即执行 `chkdsk <盘符>: /f`（会修改磁盘，可能将本可恢复的数据标记为丢失）；
- **严禁**对受损盘执行格式化 / 覆写 / 任何写操作。

> 在完成镜像或确认恢复方案前，**不要向受损盘写入任何数据**——哪怕一个字节都可能
> 覆盖 MFT 中待恢复的记录，造成不可逆损失。

### 9.2 尝试用 `sector_mirror`（绕过文件系统）

> **适用**：本仓库仍可用（含已编译的 `sector_mirror.exe` / `sector_mirror_gui.exe`）。
> 该工具使用 Win32 内核 API（`CreateFile` + `ReadFile`）**绕过文件系统**，直接读取磁盘
> **原始扇区**（`\\.\PhysicalDriveN`），将受损盘**整盘镜像**到一个**完好的驱动器**。
> **不依赖 Python**——即使 MFT 损坏导致 Python 无法运行，只要 `sector_mirror.exe`
> 存在即可使用。
>
> 提供**两个版本**，内核完全相同（读原始扇区 + 稀疏镜像）：
> - **`sector_mirror_gui.exe`（GUI 版，推荐）**——纯 Win32 图形界面：**双击即用**，
>   下拉选「源盘」、点「浏览」选「目标镜像」、点「开始镜像」，进度条 + 日志，
>   **完全不需要命令行 / 传参**。当 `cmd.exe` / `powershell.exe` 因系统损坏无法工作时，
>   这是**最可靠**的入口（Win32 原生 GUI，不依赖任何 shell）。
> - **`sector_mirror.exe`（命令行版）**——在管理员命令行里指定源盘和目标镜像。

#### 9.2.1 编译（在完好的机器上）

```bat
:: 命令行版（VS x64 原生终端）
cl /O2 tools\sector_mirror.c /Fe:sector_mirror.exe /link advapi32.lib
:: GUI 版（依赖已由源码 #pragma 声明，无需手动 /link）
cl /O2 /utf-8 /DNOMINMAX /DNDEBUG tools\sector_mirror_gui.c /Fe:sector_mirror_gui.exe
:: 或 MinGW（命令行版）
gcc -O2 -o sector_mirror.exe tools\sector_mirror.c -ladvapi32
```

> **注意**：两版均为 Windows 专用（依赖 Win32 内核 API）。**命令行版已在
> Windows + MSVC `cl` 上编译通过并实测验证**：无参数列盘、源盘符自动解析到物理盘、稀疏镜像、
> 进度显示均正常。**GUI 版**也编译通过，仅依赖 Windows 系统 DLL。不同系统/盘符组合
> 请先小范围验证（稀疏文件在 FAT32 移动盘上可能不支持，建议 NTFS 移动盘）。

#### 9.2.2 使用（GUI 版，推荐 —— 无需命令行）

> 当 `cmd` / `powershell` 打不开时，**双击 `sector_mirror_gui.exe`** 即可。

```text
1) 插好 U 盘（必须是【不同物理盘】，可读 NTFS）；
2) 双击 sector_mirror_gui.exe（自动 UAC 提权，点「是」）；
3) 「源盘」下拉选受损盘（如 D:）；「目标镜像」点「浏览...」选 U 盘文件名；
4) 点「开始镜像」；进度条 + 日志（可随时「取消」）；
5) 完成后，在完好机器上用 TestDisk / 7-Zip / winfr 从 .img 恢复。
```

- **自动提权**：双击即自动 UAC 获得管理员权限；
- **防二次损伤**：GUI 校验目标不得为源盘 / 系统盘 `C:`；
- **进度条 + 日志** + **可取消**（已写部分保留）。

#### 9.2.3 使用（命令行版，管理员命令提示符）

```bat
:: ① 无参数运行，列出所有盘符 + 容量 + 物理盘号，识别源盘
sector_mirror.exe
:: ② 用「源盘符」镜像：D:（受损盘）-> E:\d_drive.img
sector_mirror.exe D: E:\d_drive.img
:: ③ （旧版兼容）用「物理盘号」镜像：PhysicalDrive1 = 1
sector_mirror.exe 1 E:\d_drive.img
```

- **源盘符（推荐）**：自动解析成 `PhysicalDriveN`；
- **目标不得为源盘**：拒绝写向系统盘 C: / 同一物理盘；
- **稀疏镜像**：全 0 扇区写成「稀疏空洞」，不占 U 盘实际空间；
- **管理员权限** + **Ctrl+C 中断**（已写部分保留）。

**断点续传**（镜像跑几个小时被打断也不用从头再来）：

- **GUI 版**：进度自动写进 `<镜像>.progress`；重新打开后保持勾选「断点续传」再点开始，
  就从断点继续（上次干净完成则断点文件已自动删除，正常从头镜像）；
- **CLI 版**：`sector_mirror.exe D: E:\d_drive.img --resume`；
- **自检**（不需要管理员、不需要真盘）：`sector_mirror_gui.exe --selftest`，日志在
  `%TEMP%\sm_resume_selftest.log`，会验证「断点识别 / 续拷字节一致 / 超长断点被拒绝」。

#### 9.2.4 恢复（镜像完成后，在完好机器上操作）

- 先用本仓库自带的 **`mft_recover`**（§9.2.6，按 MFT 记录精确还原名字/大小/内容）或
  **`sector_carve`**（§9.2.5，MFT 已毁时的签名恢复）；或
- 用 **TestDisk**（便携版）从 `d_drive.img` 恢复分区 / 文件；或
- 用 **7-Zip** 提取 `.img`（若文件系统尚可读）；或
- 用 **Windows File Recovery** 对镜像深度扫描（`winfr` 支持从镜像恢复）。

#### 9.2.5 签名恢复 `sector_carve`

> **用途**：当 **MFT / 文件系统已损坏**、但**数据扇区还在**时，用【文件签名(magic bytes)】
> **绕过文件系统**直接从镜像/原始扇区里把仍完整的常见文件抠出来 —— 这是 winfr 的
> signature 模式做的事，但本工具**直接在已镜像的 `.img` 或原始扇区上做**，无需依赖 winfr。
> **MFT 坏了 winfr 的 segment 模式反而不灵，而签名恢复此时最有效。**

```bat
:: 用法：sector_carve <镜像/盘符> <输出目录>（输出目录必须在另一块完好盘上）
sector_carve.exe D:\usb_mom.img D:\carved_mom
:: 或直接扫盘符（建议先镜像再扫；物理盘扫描请用 GUI 版）
sector_carve.exe E: D:\carved_mom
```

- **支持格式**：PNG/JPEG/GIF/ZIP(自动识别 docx/xlsx/pptx)/PDF/MP4 —— 流式跨块提取。
- **过滤**（大镜像上很省时间/空间）：`--ext jpg,png` 只保留这些类型；`--min-size 100k`
  跳过小于该尺寸的结果（支持 k/m/g 后缀）。例：
  `sector_carve.exe D:\usb.img D:\carved --ext jpg,png --min-size 20k`。
  （`--ext` / `--min-size` 只在**命令行版**提供；GUI 版为了界面简单没有过滤项。）
- **ZIP / OOXML 长度是「按结构算」出来的**：顺序走 local header → 中央目录 → EOCD，
  所以同一镜像里有多个 zip/docx/xlsx/pptx 时不会互相吞并（旧实现是找缓冲区内最后一个
  `PK\x05\x06`，实测会把 3KB 的 docx 切成 461KB 的大块）。
- **一个硬限制**：小于约 700 字节的小文件会被 NTFS 直接**驻留**在 `$MFT` 记录里，记录末尾
  2 字节被 fixup 值替换 —— 纯签名扫描天生读不全这 2 字节。这类文件**只能靠 §9.2.6 的
  `mft_recover`**（它会过 fixup）精确还原；`sector_carve` 只对**非驻留**（>1KB）文件字节精确。
- **GUI 版 `sector_carve_gui.exe`（推荐）**：双击即用，无需命令行。
- **零写入原盘** + **输出目录禁止写回受损盘**。

> **实测参考**：MFT 已损坏的 U 盘（7.5GB）经 sector_mirror 镜像 + sector_carve 扫，
> 恢复 **3200+ 个文件**（照片/压缩包/PDF/MP4/Word/Excel/PPT）；PNG 99.6% 可打开、
> docx 10/10 有效、MP4 完整；GUI 直扫物理盘恢复 **~95% 可用**。

#### 9.2.6 元数据恢复 `mft_recover`
> **用途**：**MFT 本身还在**（哪怕文件已被删除、目录项已消失），按 `$MFT` 记录里的
> `$FILE_NAME` / 大小 / 数据运行列表**精确还原**——这就是 winfr 的 regular 模式，但本工具
> **只读**、**直接吃镜像或盘符**、**不需要挂载 NTFS**，还能按原始名字 + 精确大小输出。

```bat
:: 用法：mft_recover <镜像/盘符> [输出目录] [--all] [--debug]
mft_recover.exe D:\usb_mom.img D:\recovered          :: 只还原「已删除」的文件
mft_recover.exe D:\usb_mom.img D:\recovered --all    :: 连没删的一起导出
mft_recover.exe D:\usb_mom.img --debug               :: 只统计 + 逐条打印判定（排查用）
mft_recover.exe \\.\F: D:\recovered                  :: 直接扫盘符（需管理员）
```

- **GUI 版 `mft_recover_gui.exe`（推荐，双击即用）**：选镜像（或用盘符下拉框直接选盘，也可把镜像/输出目录直接**拖进窗口**）→
  选输出目录 → 点「开始恢复」，带进度条 / 日志 / 随时停止；**输出目录和源在同一盘时直接
  拒绝执行**，防止把恢复出的文件写回待恢复的盘；扫物理盘会自动申请管理员权限。
- **输出布局**：默认**按 `$FILE_NAME` 里的父目录引用还原原始目录树** ——
  `<输出目录>\deleted\<原目录>\<原名>`（未删除的放 `live\`）；父链断了的放
  `deleted\_orphan\`；同名文件自动加 ` (2)` 后缀，不会互相覆盖。
  `--flat` 可退回扁平命名 `del_<记录号>_<原名>` / `live_<记录号>_<原名>`（记录号可回查 `--debug`）。
- **能还原**：驻留小文件（含 0 字节文件）、非驻留大文件（按 runlist 逐簇拷贝，稀疏段补 0）、
  UTF-16 中文文件名、原始目录结构。
- **过滤**：`--include "*.jpg;*.png"` 只恢复匹配的、`--exclude "*.tmp"` 跳过匹配的；支持 `*`
  和 `?`，多个模式用 `;` 分隔，**文件名和还原后的路径都参与匹配**（所以 `--include "照片\*"`
  也可以）。GUI 版对应 ③ 那一行输入框。
- **还不能还原**：记录已被覆写/清零的文件、压缩或加密的数据流、属性被
  `$ATTRIBUTE_LIST` 拆到 extension record 的超多属性文件。
- **先跑哪个**：**MFT 还能读 → 先 `mft_recover`**（有名字、大小精确）；**MFT 已毁 →
  `sector_carve` 签名恢复**（没名字、靠文件头尾特征）。两个可以都跑，结果取并集。

> **自测**：`python tools\mft_selftest.py`（需要 WSL + ntfs-3g）会造 5 个真 NTFS 卷
> （默认几何 / 8KB 簇 / 1KB 簇 / 4KB 扇区 / 人为清零一条记录），逐文件核对 sha256，
> **全 PASS** 才说明恢复是字节级正确的，而不是「大小差不多」。

#### 9.2.7 工具自检（改完代码 / 出问题先跑这些）

工具本身带自测台，不需要坏硬件、不需要真盘：

```bat
:: 镜像：断点续传逻辑（断点识别 / 续拷一致 / 超长断点被拒绝）
sector_mirror_gui.exe --selftest

:: 签名恢复：用真实素材 + 4 种损坏变体验证「恢复出来是不是字节一致」
python tools\carve_selftest.py

:: 元数据恢复：5 个真 NTFS 卷（默认/8KB 簇/1KB 簇/4KB 扇区/坏记录）
python tools\mft_selftest.py

:: 端到端决策链：MFT 在 -> mft_recover；MFT 毁 -> sector_carve
python tools\recovery_pipeline_selftest.py
```

- `carve_selftest.py` / `mft_selftest.py` / `recovery_pipeline_selftest.py` 需要 **WSL + ntfs-3g**（用 `mkfs.ntfs` 造真卷）；
- `mft_selftest.py` 还会顺带跑 GUI 版（`mft_recover_gui.exe --selftest`）与 `--flat` 老格式回归；
- `carve_selftest.py` 会顺带比对 **GUI 版与 CLI 版结果是否一致**（两个前端共用一套内核逻辑，防止改一处漏一处）。

### 9.3 或者用时 → Windows File Recovery

> **适用**：**MFT 损坏过于严重，连本仓库 / Python / exe 都无法运行**。退回微软商店的
> Windows File Recovery。

```bat
:: 深度扫描 D 盘，恢复全部文件到 E:\recovered（E 为另一块完好盘）
winfr D: E:\recovered /extensive /n *
```

- **输出必须写入另一块盘（E）**，**严禁写回受损盘（D）**；
- `/extensive` 为深度扫描——MFT 损坏时找回概率更高。

### 9.4 防二次损伤要点（务必遵守）

1. **恢复完成前，禁止向受损盘写入任何数据**；
2. **优先镜像（第一梯队 Tier 1）再操作**——在完好副本上恢复最安全；
3. 数据恢复工具（TestDisk / PhotoRec / winfr）**应从另一块盘运行，输出写另一块盘**；
4. 若不确定 / 涉及重要数据，**先只读 `chkdsk` 诊断，并咨询专业人员**。

### 9.5 结论陈述

- 若按上述路径**恢复成功**：数据可找回，请按本指南操作；
- 若**恢复失败**（MFT 损坏过深 / 扇区已被覆写）：**损失数据可能无法恢复**——请以
  **备份 / 镜像为准**，**切勿在受损盘上反复尝试覆写类操作**（只会加剧损坏）。

> **最后提醒**：任何数据恢复操作都存在不确定性。若数据价值较高，**请优先采用
> 专业数据恢复服务，而非自行反复尝试**。

---

## 10. dev11 变更摘要（2026-11）

- **NT store 快路径**：4-bit dequant 的大输出（≥16 MiB）与 RMSNorm（按 `x + res + out` 总足迹 vs
  每 CCX L3）启用 non-temporal 写；32/64 MB 输出实测 1.7–2.0×（两次独立运行）。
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

## 11. dev12 变更摘要（2026-11）

- **文档与 PyPI 描述同步**：README / 包描述写入视频**已验证**结论（43 帧 257.0 vs 280.9 s、逐帧
  PSNR **73.2 dB**；18 帧对照 run 为 71.95 dB）与训练**仅环路验证**的边界。
- **4-bit CPU 路径**：9 项可用性审计修复（未量化层给出可操作的报错、prequantized/checkpoint 往返、
  OMP_NUM_THREADS 与 torch 线程的关系）。
- **实验归档**：`exp/ue8m0/` 记录 MX power-of-two 块缩放的负结果（CPU 上不划算）。

---

## 12. dev13 / dev14 / dev15 变更摘要（2026-12）

**dev13（2026-11 末）**

- **Windows 构建恢复 4-bit 优化器符号**，并把 `dumpbin /exports` 断言写进构建流程：缺任何一个必需符号直接让构建失败（dev12 曾静默缺失 `coptimizer_update_4bit_blockwise_cpu`，导致 `AdamW4bit` 退化为纯 torch 路径）。`AdamW4bit` 也不再静默回退，改为抛 `RuntimeWarning`。
- **iGPU/OpenCL**：arena 分块上限按 `CL_DEVICE_MAX_MEM_ALLOC_SIZE` 的 0.9 倍裁剪（单次分配上限低于 3.9 GB 的设备不再首次分配即失败）；SD1.5 VAE/UNet 收益边界实测（VAE 只在单帧 ≤256×256 划算；64×64 UNet 朴素整链 ~31.7 s vs CPU ~4.5 s）；**分段混合执行 0.82×**（全 CPU 1672.8 ms → 1368.4 ms），优于两端极值（全 iGPU 0.91×）。

**dev14（2026-12-03）**

- **`bitsandbytes.q3bit` 转正为 stable**：公开 API 冻结 + 正式回归套件；存储为 fp32 的 **10.94%**（0.4375 B/weight）；原生 vs 纯 torch 一致性 ≤ 4e-7；fused GEMM vs 反量化后 matmul ≤ 4e-7；LoRA-A / LoRA-B / 输入梯度与反量化参考**逐位一致**；30 步收敛测试；真实权重重建相对误差 0.218-0.272。2-bit 仍为 experimental。

**dev15（2026-12-06）**

- **Android/Termux 成为受支持目标并真机验证**：HUAWEI nova 5i Pro（Kirin 810 / Android 10 / Termux / clang 21.1.8）上 `bash build_termux.sh --selftest` 一次通过 —— `.so` 1.2 MB、24 个 CPU 符号、C 层自检 **9/9**（含 3-bit dequant 与两条 fused 3-bit GEMM）；自检项由 5 项扩到 9 项，与 `build_linux.sh` 对齐，Android 上没有被裁剪或 stub 掉的内核。
- **脚本尾部写明两个 Python 侧约束**：①Termux 无官方 aarch64 torch wheel（社区移植 2.11.0 可用）；②`build_termux.sh` 静态链接 libomp 而 PyTorch 自带 OpenMP，同进程加载触发 `Error #15` ⇒ 必须分进程；`KMP_DUPLICATE_LIB_OK=TRUE` 不得用于数值正确性测试。
- **跨机链路 Rivet 暂不发布**（流水线阶段传输，原表述 "CPU NVLink"）：两台机器上的实验已跑通（1.67× 吞吐），按计划延后到双机长期验证后再合并；本版其余能力不依赖它。
