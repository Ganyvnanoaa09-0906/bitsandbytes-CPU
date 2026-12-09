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
q3bit 是 **CPU** 特性，torch 默认吃满全部核心（本机 6/6）。
因此"并发"不是白得算力，而是**分时**：

| 配置 | 步时 | 相对 |
|---|---|---|
| torch 6 线程，无协作者 | 14.36 s | 基线 |
| torch 6 线程 + 1 个 CPU 协作者 | 17.28 s | **+20.3%** |
| torch 4 线程 + 1 个 CPU 协作者 | 19.79 s | +37.8% |

⇒ **q3 长跑不要叠加 CPU 重活**；也**不要**为了"腾核"把 torch 线程数调低（更糟）。
要并发获益，应把并行工作放在 **iGPU** 上（那条路径 CPU 是闲的）。
