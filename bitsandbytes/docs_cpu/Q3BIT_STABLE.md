# q3bit — 3-bit frozen base + LoRA（正式版）

> 状态：**stable**（2026-12-03 起）
> 适用平台：Windows（x86_64，MSVC DLL）｜ Linux（x86_64 / aarch64，`build_linux.sh`）｜
> **Android/Termux（aarch64，`build_termux.sh`；3-bit dequant 与两条 fused 3-bit GEMM 已包含在
> 9 项 C 层自检里，dev15 真机 9/9 通过 —— 见 [TERMUX.md](TERMUX.md)）**
> 定位：**内存特性**——把冻结基座的权重压到 fp32 的 10.9%，配合 LoRA 训练。
> 明确不是速度特性（见 §4）。

---

## 1. 它是什么

```python
from bitsandbytes import q3bit

# 量化一个 nn.Linear 的权重（冻结），配套可训练 LoRA
ql = q3bit.QuantLinear3bit.from_linear(layer, block=64, lora_r=8)
y  = ql(x)

# 或者整模型替换（lm_head 默认保留 fp32）
n = q3bit.convert_linears_3bit(model, block=64, lora_r=8)

# 底层 API
packed, absmax = q3bit.quantize_3bit(w, block=64)     # 3-bit 码 + 每块 absmax
wq = q3bit.dequantize_3bit(packed, absmax, w.shape)   # 反量化
y  = q3bit.gemm_3bit(x, packed, absmax)               # 无梯度推理：不物化 fp32 权重
y  = q3bit.gemm_3bit_transposed(dy, packed, absmax)   # 反向用（当前默认不走它）
```

布局：每 `block`（默认 64）个元素一组，3-bit 对称码（8 级），每块一个 fp32 absmax，
`value = code * absmax / 3.5 - absmax`。

## 2. 性能数据
| 项目 | 保证 | 实测 |
|---|---|---|
| 存储 | 0.4375 B/权重（fp32 的 10.9%）| **10.94%** |
| API 稳定性 | 冻结，`__all__` 不变 | ✅ |
| 原生/Torch 等价 | 相对误差 ≤ 1e-5 | **≤ 4e-7** |
| fused GEMM ↔ 反量化+matmul | 相对误差 ≤ 1e-5 | **≤ 4e-7** |
| LoRA 梯度 ↔ 反量化参考实现 | 相对误差 ≤ 1e-5 | **0.0（逐位相同）** |
| 训练可用性 | 30 步内 loss 明显下降 | **2.357 → 1.763** |
| 回退路径 | 无原生库时纯 torch 仍可用 | ✅（受支持配置，非降级） |

**精度说明（重要）**：对称分块 3-bit 的**固有**权重相对 L2 误差约 **22%**
（块内间距 = absmax/3.5，块内 absmax ≈ 2.7σ）。这是设计取舍：
本特性的用法是「冻结基座 + LoRA 训练」，量化噪声由训练吸收
（Qwen3-1.7B 实测 **+0.0196 nats**）。**不要**把它当无损压缩或纯推理加速用。


### 2.1 端到端实测（deepseek-coder-1.3b-base）

| 指标 | fp32 | q3bit | 对比 |
|---|---|---|---|
| 步时中位 | 11.32 s | 13.79 s | q3 **+21.4%** |
| RSS 峰值 | 6.11 GB | **1.52 GB** | q3 **4.02× 更省** |
| 量化损伤（eval）| — | 3.7521 → 4.1874（+0.435 nats）| — |
| 训练 300 步后 eval | — | **2.6831**（比 fp32 基座低 1.070）| — |

300 步长跑完整结果：D:\work\_q3_longrun.json（168 层转换、可训练 7.50 M、总 73.5 分钟）。

## 3. 平台支持矩阵

| 平台 | 原生库 | 验证方式 | 状态 |
|---|---|---|---|
| Windows x86_64 | `libbitsandbytes_cpu.dll`（MSVC，已导出 4 个 q3bit 内核）| `pytest` 21/21 | ✅ |
| Linux x86_64 | `build_linux.sh` → `libbitsandbytes_cpu.so`（g++，AVX2，130 导出含 4 个 q3bit 内核）| C 层 selftest **9/9** + `pytest` **21/21** | ✅ |
| Linux aarch64 | 同脚本走 NEON 路径 | 未在本轮实测（脚本支持）| ⚠️ 待验证 |
| Windows/Linux 无原生库 | 纯 torch 回退 | `test_forced_fallback` | ✅ |

Linux 构建：
```bash
cd bitsandbytes && bash build_linux.sh            # 产物 bitsandbytes/bitsandbytes/libbitsandbytes_cpu.so
bash build_linux.sh --selftest                     # 额外跑 C 层自检（无需 torch）
```

## 4. 性能

实测（6 核 Ryzen 4500U，B=256，torch 2.13/2.15 CPU）：

| 形状 | fp32 matmul | q3 反量化+matmul | q3 原生 fused GEMM |
|---|---|---|---|
| qkv 6144×2048 | 62.1 ms | 81.5 ms（1.31×）| 151.8 ms（2.03×）|
| o 2048×2048 | 19.7 ms | 32.0 ms（1.62×）| — |
| gate/up 5504×2048 | 58.6 ms | 72.3 ms（1.23×）| 129.1 ms（2.24×）|
| down 2048×5504 | 46.4 ms | 59.8 ms（1.29×）| 157.2 ms（3.34×）|

结论：
- **训练**（grad 模式）= 反量化 + `F.linear`，比 fp32 **慢 ~30%**（换 10.9% 内存）。
- **推理**（`no_grad` + 原生）= 不物化 fp32 权重（省 4× 峰值内存），但比 oneDNN fp32 matmul **慢 2~3.3×**。
- 原生 GEMM 已扫过 `threads ∈ {0,1,2,4,6} × ntile ∈ {16..256}`，最优仍 2~3.3×，**不是参数问题**。
- ⇒ 选择 q3 的理由只能是**内存不够**，不是想更快。

## 5. 什么时候该用它

```
该用：
  · 显存/内存装不下 fp32 冻结基座，但还想要可训练适配器（LoRA）
  · 需要把 1.35B 模型的训练内存从 5.6 GB 压到 ~1.0 GB（实测 RSS 5.92 → 2.03 GB）
不该用：
  · 只做推理且内存够（fp32/bf16 更快）
  · 想要"压缩后更快"（本特性不提供）
  · 需要全参数微调（q3 基座是冻结的）
```

## 6. 回归测试

```bash
# Windows
$env:PYTHONPATH="<repo>\bitsandbytes;<repo>"
python -m pytest scripts/test/test_q3bit_api.py scripts/test/test_q3bit_kernels.py \
                 scripts/test/test_q3bit_formal.py -q        # 21 passed

# Linux
PYTHONPATH=<repo>/bitsandbytes:<repo> python3 -m pytest <同上> -q   # 21 passed
```

`test_q3bit_formal.py` 覆盖：存储比、合成/真实权重误差界、fused 与转置 GEMM 一致性、
原生 vs torch 一致性、**LoRA 梯度逐位对比**、no_grad 路径一致性、convert 行为、30 步收敛。

## 7. 并发特性
q3bit 是 **CPU** 特性，torch 默认吃满全部核心（R5-4500U 6/6）。
因此"并发"不是白得算力，而是**分时**：

| 配置 | 步时 | 相对 |
|---|---|---|
| torch 6 线程，无协作者 | 14.36 s | 基线 |
| torch 6 线程 + 1 个 CPU 协作者 | 17.28 s | **+20.3%** |
| torch 4 线程 + 1 个 CPU 协作者 | 19.79 s | +37.8% |

⇒ **q3 长跑不要叠加 CPU 重活**；也**不要**为了"腾核"把 torch 线程数调低（更糟）。
要并发获益，应把并行工作放在 **iGPU** 上（那条路径 CPU 是闲的）。

## 8. 可训练的 q3 基座：quant_base + LSQ（dev16 新增，冒烟级）

`QuantLinearTrainable` 多了一档 `quant_dtype="q3"`：权重真存成 q3bit 的 3-bit 块
（3 字节/8 权重 + 每 64 个一个 fp32 absmax，无码本），fp32 master 不驻留；唯一可训练参数是
per-block absmax（LSQ）：

```
w = code * (absmax / 3.5) - absmax,   code ∈ [0, 7]
```

⚠️ forward **不能走 `q3bit.dequantize_3bit`** —— 它会进 native kernel，autograd 断在 ctypes 边界。
`quant_lora` 用同式的纯 torch 解包（数值对拍 1.49e-08）。

```python
from scripts.lib.peft_backends import apply_method
apply_method(model, "quant_base", quant_dtype="q3")
# 或：python train.py --method quant_base --quant_dtype q3 --base_model <path>
```

单元测试（`test_quant_base.py` 加 q3 后全绿）：48 KB → 5.2 KB（省 **89.1%**），对拍官方 dequant
max|Δ| = 1.49e-08，scale 梯度范数 133.6（梯度确实流进 absmax）。

训练冒烟（ToyLM，296,192 参数，30 步，AdamW lr=1e-3，4 线程）：

| mode | loss0 | loss30 | ms/step | trainable | weight MB |
|---|---|---|---|---|---|
| fp32 | 5.0095 | **0.0079** | 13.94 | 296,192 | 1.18 |
| 8bit LSQ | 5.0101 | 4.4845 | 13.04 | 18,752 | 0.29 |
| **q3 LSQ** | 5.0135 | 4.0897 | 15.48 | 22,016 | **0.12** |
| **q2 LSQ** | 5.0841 | 3.9650 | 13.44 | 22,016 | **0.09** |

q3 权重 **9.72× 小于 fp32**、步时 1.11× fp32；**但 loss 几乎不动**（8bit LSQ 也一样）。
这里的「全参」只学每 64 个权重一个 absmax，码字冻结 —— 管线和内存收益是实的，学习能力受限。
精度怎么办（换可训练项 / STE 更新码字 / 调 absmax 初始化与学习率）尚未决定。

同一套 `QuantLinearTrainable` 也接了 **q2（`quant_dtype="q2"`，NF2 四级电平，每字节 4 个码）**：
权重 2.5 bit/元素（打包 + 每 64 一个 fp32 absmax），电平取 quant2bit 的 NF2 表，无码本、只学 absmax。
单元测试 48 KB → 3.8 KB（省 92.2%），重构与 quant2bit.dequantize 对拍 max|Δ| = 0；
scale 梯度范数 155.6。ToyLM 30 步：5.0841 → 3.9650（0.09 MB，13.6× 小于 fp32，步时 1.06×）。
⚠️ 2-bit 仍是 experimental（quant2bit 是脚本级组件，未进 wheel）。

**200 步补测**（同一 ToyLM）：fp32 0.0002 / 8bit LSQ 0.0222 / q3 LSQ 0.0090 / q2 LSQ 0.0067
⇒ 30 步「loss 几乎不动」只是步数太短；给够步数四档都能收敛（LSQ 只学 absmax 也学得动）。

**真实 32×32 AR 上试了一把（2026-12-19）**：`_ar32_v3_20k_BEST.pt`（step 8000，30.5M，val 554 条）

| | val CE | vs fp32 |
|---|---|---|
| fp32 | 4.25650 | — |
| quant_base(q2) PTQ | 4.56842 | **+0.3119（+7.3%）** |
| + LSQ 30 步（lr 1e-4, bs 8, AdamW）| **4.45458** | **+0.1981** |
| + LSQ 60 步（lr 1e-4, bs 4，from scratch 同 init）| **4.44089** | **+0.1844** |

- 权重内存省 119.3 MB；trainable 1,143,816（scale 530,056 + bias + 未量化的 embedding / row / col / norm）
- LSQ 30 步回收了 0.312 里的 0.114（≈37%）；60 步（bs4）到 4.44089（回收 ≈41%），收益递减
- ⚠️ bs8 的 60 步跑了两次都撞「低虚拟内存」：T=1024/B=8 的 attention 激活每层 268 MB ⇒ VM 13.2 GB（事件 2004）；改 bs4 后 VM 11.2 GB、60 步 613 s 跑通
- 注：这一路 AdamW 更新的是**所有 requires_grad 参数**（quant 层内 = absmax + bias，另有未量化的 embedding/norm）——
  上文「只学 absmax」指的是量化层内部

## 9. q3 全参：码字可学的 `ste_mode`（dev17 新增，实验性；与 q3bit 同一套 3-bit 格式）

先澄清命名：**q3 只有一套格式**（`bitsandbytes.q3bit` 3-bit 块对称，3 字节/8 权重 + 每 64 个 fp32 absmax，正式版）。
`q3bit.QuantLinear3bit` / `convert_linears_3bit` 是「冻结基座 + LoRA」（§1–7，正式版 API 不动）；
`quant_base` + `quant_dtype="q3"` 是**同一格式的全参训练**（dev16 起 LSQ 只学 scale；dev17 起 `ste_mode` 让码字也可学）。
不是「q3 LoRA」和「q3 全参」两个产品，而是同一 q3 格式的两种训练用法。

`QuantLinearTrainable(..., ste_mode=...)`（默认 `None` = 原 LSQ 行为，旧单测全绿）：

| ste_mode | 前向 | 更新 | 额外驻留 |
|---|---|---|---|
| `None` | 码字 buffer 反量化 | 只学 `scale`（LSQ） | 0 |
| `latent` | 由 `latent` 现算码字再反量化 | STE 直通 `latent`（fp32 影子）；scale 仍 LSQ | 4 B/权重 |
| `latent_fp16` | 同上（fp16 影子） | 同上 | 2 B/权重 |
| `codes` | 码字 buffer 反量化 | 按 `∂L/∂w` 对 packed 3-bit 码字做随机舍入 SGD（无影子；每步每元素最多翻 1 码） | 0 |
| `codes_ef` | 同上 | 同上 + fp16 误差反馈残差（每步最多 1 码） | 2 B/权重（fp16 `res`） |

```python
from scripts.lib.peft_backends import apply_method
apply_method(model, "quant_base", quant_dtype="q3", ste_mode="codes")
# 真实模型建议保留 lm_head 为 fp32（同 q3bit 的默认）：
apply_method(model, "quant_base", quant_dtype="q3", ste_mode=None, skip_names=("lm_head",))
```

`codes`/`codes_ef` 需在 `loss.backward()` 后、`opt.step()` 前对每个量化层调用 `step_codes(code_lr)`；
`latent` 训练后 `refresh_codes()` 把 latent 的码字写回打包缓冲；`training_state_bytes()` 报额外字节。
q3 反量化已改为自定义 autograd Function（`_Q3DequantFn`；latent 用 `_Q3SteFn`）：前向同式，反向解析只算
scale 梯度（latent 另有 STE 直通），只保存 wq+scale（否则 1.3B 模型 autograd 保存整层中间量会 OOM）。

**ToyLM（296,192 参数，30 步，3 seed 均值；eval=16 固定 batch）**：

| 臂 | eval loss | active bytes | 码字翻转 |
|---|---|---|---|
| fp32 AdamW | 0.0055 | 3,554,344 | — |
| q3 LSQ（旧） | 4.1388 | 368,680 | 0 |
| **q3_ste_codes**（code_lr 1.0） | **0.0048** | **368,680**（1/9.6） | 0.330 |
| q3_ste_codes_ef | 0.0059 | 925,736 | 0.277 |
| q3_ste_latent | 0.0065 | 3,711,036 | 0.605 |
| q3_ste_latent_fp16（eps 1e-4） | 0.0001 | 2,039,868 | 0.770 |

100 步 eval：fp32 0.0003 / latent 0.0004 / **codes 0.0010** / codes_ef 0.0011 / fp32-SGD 0.0032 / LSQ 0.5864。
第二架构（d=256、3 层、1.64M 参数、50 步）：fp32 6.2e-6 / latent 9.1e-6 / **codes 7.5e-4** / ef 1.1e-3 / LSQ 9.2e-2；
active 19.7 MB vs **1.34 MB**。

**真实模型（deepseek-coder-1.3b-base / qwen3.5-0.8B / qwen3-1.7B；3 步、seq32、lr 1e-4、单 eval batch）**：

| 模型 | fp32 eval | q3 PTQ | LSQ 3 步后 |
|---|---|---|---|
| deepseek-coder-1.3b-base | 4.2488 | 5.5776 (+1.329) | **5.4777** (−0.100) |
| qwen3.5-0.8B | 5.6333 | 7.0369 (+1.404) | **6.7287** (−0.308) |
| qwen3-1.7B（skip lm_head + freeze embed） | 4.7875 | 10.6988 (+5.911) | **7.8372** (−2.862) |

- **LSQ（默认）在真实预训练模型上可跑、能降 eval**（步时 29–43 s/step @seq32，训练步 RSS 2.9–6.5 GB）。
- **codes / codes_ef 在预训练模型上失败**（code_lr=0.02）：deepseek 3 步 eval 16.10 / 12.70（PTQ 5.58）——梯度选出的
  码字翻 1 个码 = 0.77σ 整步跳变，预训练最优点过冲（只做一次 backward+step_codes、不跑 AdamW 就 5.58→13.67，clamp±1 后 11.01）；
  随机翻 39,502 个码只 5.5776→5.5813。qwen3.5-0.8B 梯度更大（mean|g|/step 1.86，max 948）且第一步 OOM。
  → **codes/codes_ef 只适合从零训练（ToyLM）；预训练模型请用 LSQ。**
- `latent_fp16` 在 qwen3.5-0.8B 上也失控（eval 6.91→16.43，fp16 AdamW 状态的 v/eps 下溢）；fp32 `latent` 才对齐 fp32（内存回到 fp32 量级）。
- 细节与探针证据见仓库根 `Q3_FULLPARAM_STE_TEST.md`（§8）；`scripts/test/test_quant_base_q3_ste_unit.py`、
  `test_quant_base_q3_ste_train.py`、`q3_ste_matrix.py`、`test_q3_fullparam_real.py`、`q3_fullparam_scan.py`。
