# q3 全参（码字可学：STE / 码字直接更新）首测 — 2026-12-28 夜

承接 [Q3_FULLPARAM_LSQ_TEST.md](Q3_FULLPARAM_LSQ_TEST.md)：上次 q3 LSQ 冒烟里**只有每 64 权重一个 absmax（scale）可学、码字冻结**，30 步 loss 5.01→4.09（fp32 是 5.01→0.0079）。这次把「码字本身」变可学，共四种模式；**默认行为（`ste_mode=None`）保持不变**，旧单测全绿。

## 0. 结论（TL;DR）

- **码字真的能学**：四种新模式下 ToyLM 的 3-bit 码字都在动（30 步翻码比例 28%–77%），全部 8 个码值都在用。
- **最省内存的「真·全参」= `ste_mode="codes"`**：无影子权重、无 fp32 master、无额外状态；直接按 `∂L/∂w` 对 packed 3-bit 码字做随机舍入 SGD，LSQ scale 继续用 AdamW。ToyLM 30 步 held-out eval loss **0.0048**（fp32 AdamW 0.0055、q3-LSQ 4.14、fp32 SGD 0.0140）；100 步 **0.0010**（fp32 0.0003、q3-LSQ 0.586、fp32 SGD 0.0032）。active 内存 **368,680 B**，是 fp32+AdamW（3,554,344 B）的 **1/9.6**，和旧 q3-LSQ 完全一样。
- **精度上界 = `ste_mode="latent"`**（fp32 影子 + STE）：30 步 eval 0.0065 ≈ fp32 的 0.0055；100 步 0.0004 vs fp32 0.0003。但影子 fp32 让训练内存 3.71 MB（比 fp32 还大 4%）；影子换 fp16 后 2.04 MB（0.57×），但 AdamW **eps 必须 ≥1e-4**（eps=1e-8 时 fp16 的 `exp_avg_sq` 下溢 → NaN）。
- `ste_mode="codes_ef"`（码字 + fp16 误差反馈残差）效果与 codes 同档（30 步 0.0059 / 100 步 0.0011），多花 2 B/权重（active 925,736 B = fp32 的 1/3.8）。
- **更大模型（d=256、3 层、1.64M 参数、50 步）结论一致**：eval fp32 6.2e-6、STE latent 9.1e-6、**codes 7.5e-4**、codes_ef 1.1e-3、fp32 SGD 3.5e-3、q3-LSQ 9.2e-2；active fp32 19.7 MB vs codes **1.34 MB（省 14.7×）**。
- codes 模式的代价：码字 SGD 步长 `code_lr` 需要 **~1.0**（AdamW 的 1e-3 的 30–100×，因为一个码步 = 块 absmax/3.5 ≈ 0.02–0.03，码字是离散单位）；步时 ~2.2× fp32（23.9 vs 10.8 ms/step，含每步解包/重打包）。且**这是 ToyLM 冒烟（确定性 token 映射任务），不是 LLM 级结论**。

## 1. 问题回顾

q3 格式（`bitsandbytes.q3bit`）：每 64 权重一块，`w = code*(scale/3.5) − scale`，`code∈[0,7]` uint8，3 bit/权重 + 每块 fp32 scale ⇒ 0.4375 B/权重。LSQ 版 `QuantLinearTrainable` 只把 `scale` 当 Parameter，`wq`（打包码字）是冻结 buffer：每层 278,528 个权重只有 4,352 个 scale（1/64 自由度）能动，所以 loss 几乎不动。

要让码字可学，有三条路：
1. **STE + 影子权重（latent）**：影子存 fp32/fp16，前向用 `round` 后的码字，反向直通影子；
2. **无影子直接改码字**：用 `∂L/∂w` 在「码字单位」里做随机舍入（无偏）或误差反馈（确定性）；
3. 换可训练项（码本等）——q3 无码本，不做。

## 2. 实现（`scripts/lib/quant_lora.py`）

`QuantLinearTrainable(weight, bias, quant_dtype="nf4", blocksize=None, ste_mode=None)` 新增参数：

| `ste_mode` | 前向 | 反向 / 更新 | 额外驻留 |
|---|---|---|---|
| `None`（默认） | 码字 buffer 反量化 | 只学 `scale`（LSQ） | 0 |
| `"latent"` | 由 `latent` 用当前 scale 现算码字再反量化 | `∂L/∂latent = ∂L/∂w`（STE）；`scale` 仍走 LSQ 梯度 | fp32 影子 4 B/权重 |
| `"latent_fp16"` | 同上 | 同上（影子 fp16） | fp16 影子 2 B/权重 |
| `"codes"` | 码字 buffer 反量化（同旧） | 训练后 `step_codes(lr)`：按 `∂L/∂w` 用**随机舍入**直接改 packed 码字 | 0 |
| `"codes_ef"` | 同上 | `step_codes(lr)`：随机舍入换成 **误差反馈** `tot=u+res; Δc=round(tot); res=tot−Δc`（res fp16） | fp16 残差 2 B/权重 |

细节：
- **latent 模式**：`q = round(clamp(latent/(scale/3.5)+3.5, 0, 7))`（detach），`dq = q*(scale/3.5) − scale`，返回 `dq + (latent − latent.detach())`：前向值 = `dq`，梯度对 `latent` 恒等直通；`scale` 的梯度走 `dq` 的 LSQ 公式（码字该步视为常数）。`refresh_codes()` 可把当前 latent 的码字写回打包缓冲（训练后导出/推理用；与 `q3bit.dequantize_3bit` 对拍一致）。
- **codes / codes_ef**：`forward` 里在反量化权重张量 `w` 上挂 hook 抓 `g = ∂L/∂w`（`no_grad` 评估时不挂）。`step_codes(lr)`：
  - `step_b = scale_b/3.5`；`u_i = −lr · g_i / step_b` 是「码字单位」的期望连续位移；
  - `"codes"`：`u` clamp 到 [−1,1] 后 `Δc = floor(u) + Bernoulli(frac(u))`（E[Δc]=u，无偏；只在 |u|>1 饱和）；`"codes_ef"`：`Δc = clamp(round(u + res), −1, 1)`，`res ← u + res − Δc` 存 fp16；
  - **每步每元素最多翻 1 个码**（2026-12-28 修）：梯度重尾时 |u| 可达 ~6，一次翻多码 = 权重跳 2–4.6σ；真实预训练模型上会立刻打坏（§8）。
  - `c ← clamp(c + Δc, 0, 7)`，`q3bit.pack_3bit` 重新打包回 `wq`（3-bit 忠实存储，不是伪量化）；
  - 返回本次翻转码字数；`_gw` 用后清零。
- **scale 一直可学**：四种模式下 `scale` 都是 `nn.Parameter`，梯度自然从反量化公式来；codes 模式下 scale/bias/embed 照旧交给 AdamW。
- **`training_state_bytes()`**：latent 模式 = latent 字节；codes_ef = res 字节；codes = 0。`quant_weight_bytes()` 不变（wq+scale，q3 无码本）。
- `peft_backends._apply_quant_base(model, quant_dtype=..., blocksize=..., ste_mode=...)`；`apply_method(model, "quant_base", quant_dtype="q3", ste_mode="codes")` 透传。
- **q3 反量化 `_Q3DequantFn`**（2026-12-28 修，真实大模型需要）：原 `_dequant` 用普通 autograd 写 `codes*(am/3.5)-am`（`am = scale.repeat_interleave(64)`），autograd 会把 `codes.float()`/`am`/`am/3.5`/`w` 多份整层张量都存下来（1.3B 模型 ~20 GB）→ 训练第一步就 OOM（Windows access violation）；评估在 `no_grad` 下不保存所以没事。改成自定义 autograd Function：前向公式逐位不变，反向只对 scale 求解析梯度 `∂L/∂scale_b = Σ_{i∈block b} grad_i·(code_i/3.5 − 1)`，只保存 wq + scale。改后 1.3B 训练步 RSS ~4.3–5.1 GB（峰值 9.6–11.3 GB）。toy 单测与 30 步结果不变。
- 目前 `ste_mode` 只支持 `quant_dtype="q3"`；其他量化档传 `ste_mode` 会报 ValueError。

## 3. 单元测试

- 旧 `scripts/test/test_quant_base.py`：**ALL PASSED**（8bit/nf4/fp4/q3/q2 与 apply 全绿，默认行为未变）。
- 新 `scripts/test/test_quant_base_q3_ste_unit.py`：**ALL PASSED**
  - `[latent]` 前向与显式 `_dequant()` 逐位一致（max|Δ|=0）；`∂L/∂latent` 与 `∂L/∂w` 逐位一致；`scale` 梯度与显式反量化路径一致；SGD 3 步后 `refresh_codes()` → `q3bit.dequantize_3bit`（native）与 `_dequant_ste()` 对拍 <1e-5。
  - `[codes]` grad 捕获非零；小步长随机舍入翻转数 73 vs 期望 Σ|u|=91.5（5σ 内）；翻转方向与 u 同号；码值始终 [0,7]；小步长只翻 0/1。
  - `[codes_ef]` 残差守恒 `max|u − (Δc+res)| = 1.22e-4`（fp16 精度；排除被 clamp 在 0/7 边界的元素）；翻转 2,414。
  - `[apply]` ste_mode 透传；默认 `ste_mode=None` 时每层只有 scale+bias 两个 Parameter、无 latent/res。

## 4. 实验协议

- **模型**：`ToyLM(vocab=128, d=128, n_layer=2)` — embedding 128×128 + 2×[Linear(128→512)+GELU+Linear(512→128)] + lm_head(128×128, 无 bias)。共 **296,192** 参数；其中 5 个 nn.Linear 的权重 278,528 个被 q3 量化（4,352 个 scale），embedding 16,384 与 bias 1,280 保持 fp32 可训练。
- **数据/目标**：`x ~ Uniform{0..127}`（B=16、T=32）；`y=(x*7+3) % 128`；CrossEntropy。**评估**：另用 generator seed=999 的 16 个固定 batch（8,192 token）平均 CE，与训练 batch 独立。
- **优化器**：fp32 / q3-LSQ / latent 臂：AdamW(lr=1e-3) 作用于全部 requires_grad 参数；fp32_sgd 臂：SGD(lr=1.0)；codes 臂：AdamW(lr=1e-3) 作用于 scale+bias+embed，另加 `step_codes(code_lr=1.0)`（SGD，无 momentum）。
- **步数/种子**：30 步 × seed {0,1,2}；100 步 × seed {0,1}；大模型 50 步 × seed 0。4 线程。步时=均值（含每步前向/反向/更新/重打包）。
- **字节**：`wbytes`=Σ`quant_weight_bytes()`（fp32 臂=全部参数 fp32 字节）；`extra`=Σ`training_state_bytes()`；`opt`=优化器 state 张量字节；`active`=`wbytes+extra+opt`+其余可训练 fp32 参数（embed/bias）。
- 复现：`scripts/test/test_quant_base_q3_ste_train.py`（单臂）、`scripts/test/q3_ste_matrix.py`（矩阵）；产物在 `D:\work\_igpu_train\q3_ste_*.json/log`。

## 5. 结果

### 5.1 ToyLM 30 步（eval 为 3 seed 均值，括号为 [min,max]）

| 臂 | 配置 | eval loss（held-out） | train loss 末批 | ms/step | trainable 参数 | 码字翻转比例 | active bytes |
|---|---|---|---|---|---|---|---|
| fp32 | AdamW 1e-3 | **0.0055** [0.0052, 0.0057] | 0.0073 | 10.8 | 296,192 | — | 3,554,344 |
| fp32_sgd | SGD 1.0 | 0.0140 [0.0138, 0.0141] | 0.0147 | 10.1 | 296,192 | — | 1,184,768 |
| q3 (LSQ) | AdamW 1e-3 | **4.1388** [4.0824, 4.2481] | 4.1678 | 14.4 | 22,016 | 0.000 | 368,680 |
| q3_ste_latent | AdamW 1e-3 | **0.0065** [0.0059, 0.0068] | 0.0090 | 17.0 | 300,544 | 0.605 | 3,711,036 |
| q3_ste_latent_fp16 | AdamW 1e-3, eps 1e-4 | **0.0001** (6.4e-5) | 7.0e-5 | 17.2 | 300,544 | 0.770 | 2,039,868 |
| **q3_ste_codes** | AdamW 1e-3 + 码字 SGD 1.0 | **0.0048** [0.0047, 0.0049] | 0.0052 | 23.9 | 22,016 (+278,528 码字) | 0.330 | **368,680** |
| q3_ste_codes_ef | 同上 + fp16 残差 | **0.0059** [0.0058, 0.0060] | 0.0064 | 21.0 | 22,016 (+278,528 码字) | 0.277 | 925,736 |

- 码字分布（30 步 seed 0，8 档计数，总量 278,528）：q3-LSQ 不动 `[21789,39103,39179,39097,39299,39023,39286,21752]`（0/7 饱和 16%）；codes `[29237,34684,37487,37785,37784,37328,34965,29258]`（饱和 21%）；codes_ef 饱和 19%；latent 饱和 9.6%；latent_fp16 饱和 44%（往两端跑得最快）。全部 8 档都有码字。

### 5.2 ToyLM 100 步（eval 为 2 seed 均值）

| 臂 | eval loss | train loss 末批 | ms/step | active bytes | 翻转比例 |
|---|---|---|---|---|---|
| fp32 | **0.0003** | 0.0003 | 10.1 | 3,554,344 | — |
| fp32_sgd (SGD 1.0) | 0.0032 | 0.0033 | 8.7 | 1,184,768 | — |
| q3 (LSQ) | **0.5864** [0.4850, 0.6879] | 0.6096 | 13.7 | 368,680 | 0.000 |
| q3_ste_latent | 0.0004 | 0.0004 | 15.5 | 3,711,036 | 0.635 |
| **q3_ste_codes** | **0.0010** | 0.0010 | 22.6 | **368,680** | 0.339 |
| q3_ste_codes_ef | 0.0011 | 0.0011 | 21.3 | 925,736 | 0.287 |

### 5.3 码字 SGD 步长扫描（30 步 seed 0；train loss 末批 / eval）

| code_lr | codes（SR） | codes_ef（EF） |
|---|---|---|
| 0.01 | 3.6752 / — | 4.0886 / — |
| 0.03 | 2.8020 / — | 3.5773 / — |
| 0.1 | 0.6457 / 0.5330 | 1.0499 / 0.9349 |
| 0.3 | 0.0308 / 0.0258 | 0.0479 / 0.0400 |
| **1.0** | **0.0051 / 0.0047** | **0.0063 / 0.0058** |

对照 fp32 SGD（30 步，lr）：1e-3: 4.8939；0.01: 4.5179；0.03: 3.7038；0.1: 1.3244；0.3: 0.0984（eval 0.0893）；1.0: 0.0147（eval 0.0138）。
→ 以同 lr 的 fp32 SGD 为参照，码字更新（SR/EF）在 0.1–1.0 都更快一点：因为码步 = 块 absmax/3.5，随机舍入给出的是**相对块尺度**的步长，且每翻一个码就是一次真实的离散移动。

### 5.4 第二架构：d=256、3 层、1.64M 参数、50 步 seed 0

| 臂 | eval loss | train loss 末批 | ms/step | active bytes | 翻转比例 |
|---|---|---|---|---|---|
| fp32 | 6.20e-6 | 4.98e-6 | 45.8 | 19,706,936 | — |
| fp32_sgd (SGD 1.0) | 0.00351 | 0.00361 | 41.1 | 6,568,960 | — |
| q3 (LSQ) | 0.09155 | 0.11864 | 52.6 | 1,342,520 | 0.000 |
| q3_ste_latent | 9.08e-6 | 8.20e-6 | 60.5 | 20,610,132 | 0.600 |
| q3_ste_latent_fp16 | 2.73e-5 | 2.96e-5 | 60.6 | 10,976,340 | 0.760 |
| **q3_ste_codes** | **7.50e-4** | 7.55e-4 | 86.1 | **1,342,520** | 0.190 |
| q3_ste_codes_ef | 1.07e-3 | 1.09e-3 | 78.5 | 4,553,784 | 0.109 |

（fp16 latent 的 AdamW eps=1e-4；codes 的 code_lr=1.0。）

### 5.5 内存/速度小结（30 步 ToyLM，4 线程）

- `wbytes`（码字+scale）：q3 系 121,856 B vs fp32 1,184,768 B（9.7× 小）。
- active（含优化器状态/额外训练态）：
  - fp32+AdamW 3,554,344 B（1.0×）
  - codes **368,680 B（9.6× 省）**、q3-LSQ 同 368,680 B；codes_ef 925,736 B（3.8× 省）；latent_fp16 2,039,868 B（1.74× 省）；latent fp32 3,711,036 B（**比 fp32 大 4.4%**）。
- 步时：fp32 10.8 → q3-LSQ 14.4 → latent 17.0 → codes_ef 21.0 → codes 23.9 ms（23.9/10.8 = 2.2×）。大模型同样：45.8 → 52.6 → 60.5 → 86.1（codes，1.88×）/ 78.5（ef）。

## 6. 解读与限制

- **为什么 codes 能学**：LSQ 只动 4,352 个 scale（每 64 权重 1 个标量），这是上次 loss 卡在 4.09 的原因。codes 模式直接优化 278,528 个 3-bit 码字（每权重一个离散变量），梯度信息足够把权重移到需要的位置；随机舍入/误差反馈只是把连续的 `−lr·g` 位移量化到码格上的两种手段（无偏 / 低误差），不需要影子权重或 fp32 master。
- **codes 的代价**：① 码字 SGD 步长要 ~1.0（等价的「每权重步长」= lr/step ≈ 1.0/0.025 ≈ 40 倍于 AdamW lr 1e-3，但码字一次翻转就是整步，细粒度不如 AdamW 的逐元素自适应）；② 每个训练步要解包 278,528 个码字→算 `u`→更新→重打包，ToyLM 上 +9.5 ms/step；③ 目前 `step_codes()` 需训练循环在 `loss.backward()` 之后显式调用（未接入 `torch.optim`，无 momentum/Adam 状态；码字单位里加动量需要额外每元素状态）。
- **latent 模式的定位**：它是「精度上界」：STE 把码字量化误差藏在影子权重里，码字随影子更新，最终 loss 追平 fp32；但训练时影子 fp32 让内存比 fp32 还大（latent 4 B + 码字 0.44 B + scale ≈ 4.44 B/权重），latent_fp16（2.44 B/权重）能省 ~43% 且更快收敛，但 fp16 状态下 AdamW eps=1e-8 会 NaN（`exp_avg_sq` 下溢），eps≥1e-4 才稳；**它是「验证码字可学/精度天花板」的工具，不是省内存的答案**。省内存的答案是 codes / codes_ef。
- **latent_fp16 30 步 eval 0.0001 比 fp32 0.0055 好**：这是 fp16+eps=1e-4 的有效步长更大导致这个小任务收敛更快，不代表 fp16 更优；同一 seed 三种子都复现，仅此说明。
- **局限**：① 这是 ToyLM 的确定性 token 映射任务（可记忆），**不能外推到 LLM 精度**；② 只测了 q3/64 块、4 线程 CPU；③ codes 模式未测更大规模、未加码字动量、未做不同 `code_lr` 调度/衰减；④ `q3_ste_codes` 的「可训练参数」在 PyTorch 视角仍是 22,016（scale+bias+embed），码字是 278,528 个离散变量由 `step_codes` 更新——不是 `nn.Parameter`；⑤ 未接 `train.py` 真实训练循环（只改了 quant_base 基础设施 + ToyLM 冒烟）。
- **下一步建议**（如要继续）：① codes 模式接 `train.py` 的 q3 全参路径（训练循环里插 `step_codes`），试 `--code_lr` 调度；② 试码字动量（fp16 每元素 momentum，+2 B/权重）或 Adam 预条件；③ 在真实小 LM 上用 LoRA 基座做对照（q3-LSQ 冻结码字 vs codes 全参）。

## 7. 改动与产物

- 改：`scripts/lib/quant_lora.py`（`QuantLinearTrainable(..., ste_mode=)`、`_dequant_ste`、`_gw_hook`、`step_codes`、`refresh_codes`、`training_state_bytes`、`extra_repr`）；`scripts/lib/peft_backends.py`（`_apply_quant_base(..., ste_mode=)`、`apply_method` 透传）。
- 新：`scripts/test/test_quant_base_q3_ste_unit.py`（单测）、`scripts/test/test_quant_base_q3_ste_train.py`（ToyLM 冒烟单臂）、`scripts/test/q3_ste_matrix.py`（矩阵驱动）。
- 产物（`D:\work\_igpu_train\`）：`q3_ste_matrix30.json/.log`、`q3_ste_matrix100.json/.log`、`q3_ste_matrix_big50.json/.log`、`q3_ste_codes30_lr{01,03,1}.json`、`q3_ste_latent30.json`、`q3_ste_latentfp16_30.json`、`q3_ste_main30.json`、`q3_ste_unit.log`。
- 未提交。D 盘剩 2.60 GB、F 剩 4.79 GB（本任务无 ckpt，只有 JSON/日志）。

## 8. 真实模型测试（models.7z，2026-12-28 深夜追加）

环境：AMD Ryzen 5 4500U（6 线程）/ 15.4 GB RAM / torch 2.13.0+cpu / transformers 5.16.1 / Windows。
脚本：`scripts/test/test_q3_fullparam_real.py`（单臂）、`scripts/test/q3_fullparam_scan.py`（发现+扫描）。

### 8.1 覆盖情况

`D:\deepsleep\models.7z`（41.6 GB，9 个模型）：`deepseek-coder-1.3b-base`、`qwen3.5-0.8B`、`Qwen3-8B`、`qwen3-1.7B-nf4`、`Qwen3-8B-nf4`、`sd-v1-5`、`tiny-sd`、`bk-sdm-small`、`bk-sdm-tiny`。

- **已测（3 个稠密因果 LM）**：`deepseek-coder-1.3b-base`（`_test\models` 下已解压）、`qwen3.5-0.8B`（`models\`）、`qwen3-1.7B`（`D:\deepsleep\qwen3-1.7B`，不在 archive 里但同机已有 bf16 HF 权重）。
- **跳过**：`qwen3-1.7B-nf4`、`Qwen3-8B-nf4` —— `quant_meta.json` 自定义 NF4 布局，已经是量化模型（再做 q3 全参是二次量化，没意义）。
- **未测（磁盘放不下）**：`Qwen3-8B`（bf16 ~16 GB）、`sd-v1-5`（解包 26 GB，且 listing 里是 `.part` 不完整）、`tiny-sd` / `bk-sdm-small` / `bk-sdm-tiny`（SD 小模型，未解压）。D 剩 2.6 GB、F 4.7 GB，解不出。

### 8.2 协议

`AutoModelForCausalLM.from_pretrained(dtype=float32, low_cpu_mem_usage=True)` → 语料（仓库 5 份文档拼接，和 `q3bit_real_train.load_corpus()` 同一份）上 eval CE（seq 32、1 个固定 batch seed 99）→ `apply_method(model, "quant_base", quant_dtype="q3", ste_mode=…)` → 量化后 eval → **3 步固定 batch 训练**（seq 32、AdamW lr=1e-4 更新所有 requires_grad 参数：`scale` + embedding + norm；`codes`/`codes_ef` 在 backward 后调 `step_codes(code_lr=0.02)`；`--skip-lm-head` 时 lm_head 保持 fp32；`--freeze-embed` 只训量化层的 scale/latent）→ eval。

### 8.3 结果（3 个模型）

| 模型 | 参数 | 类别 | fp32 eval | q3 PTQ | 配置 | LSQ 3 步后 eval | 步时 |
|---|---|---|---|---|---|---|---|
| deepseek-coder-1.3b-base | 1.346 B | LlamaForCausalLM | 4.2488 | 5.5776 (+1.329) | 全 Linear 量化 | **5.4777** (−0.100) | 33 s (fwd15/bwd17/opt0.5) |
| qwen3.5-0.8B | 0.752 B | Qwen3_5ForCausalLM | 5.6333 | 7.0369 (+1.404) | 全 Linear 量化 | **6.7287** (−0.308) | 29 s (fwd12/bwd14/opt2.0) |
| qwen3-1.7B | 1.721 B | Qwen3ForCausalLM | 4.7875 | 10.6988 (+5.911) / 10.7809 (含 lm_head) | skip lm_head + freeze embed（内存）；含 lm_head 那组只测了 PTQ | **7.8372** (−2.862) | 43 s (fwd20/bwd22/opt0.1) |

- 量化损伤 +1.3 / +1.4 / +5.9 nats 差异极大（qwen3-1.7B 几乎打到随机 ln(151936)=11.9；skip lm_head 也救不了，说明损伤在 transformer 层里）；
- LSQ（只学 64 权重 1 个 absmax + embed/norm）3 步就都能降 eval：deepseek −0.10、qwen3.5 −0.31、qwen3-1.7B −2.86；训练 batch loss 也都是单调降（8.61→6.75→5.72；7.44→4.05→1.90；11.12→7.67→5.65）。
- 步时/内存：deepseek 训练步 RSS 3.0–4.9 GB（峰值 9.6–11.3 GB）；qwen3.5 6.5 GB；qwen3-1.7B 2.9 GB（freeze embed 后；否则第一步就 OOM）。

### 8.4 `codes` / `codes_ef` 在预训练模型上（code_lr=0.02）——失败及原因

| 模型 | 臂 | eval after 3 步 | 码字翻转 | 步时 (fwd/bwd/code/opt) |
|---|---|---|---|---|
| deepseek-1.3b | codes（随机舍入；clip 前） | **16.0965**（PTQ 5.5776） | 6,943,914 = 0.542%（[1.55M,1.22M,4.18M]） | 77 s (16/18/41/0.6) |
| deepseek-1.3b | codes_ef（误差反馈；clip 前） | **12.7038** | 39,502 = 0.0031%（[5083,7570,26849]） | 76 s (17/18/37/0.6) |
| qwen3.5-0.8B | codes_ef | 第一步崩（内存：convert 后 RSS 7.0 GB 含 res 1.5 GB；训练步 + 保存 w 2.8 GB + hook 留存 grad 2.8 GB + AdamW 2 GB → >15.4 GB） | — | — |
| qwen3-1.7B | codes_ef | 第一步崩（内存） | — | — |

诊断（deepseek-1.3b）：
1. `pack(unpack(wq)) == wq` 逐层 169/169 成立（不是打包问题）。
2. **随机翻码不危险**：随机翻 39,502 个码（±1）eval 5.5776→5.5813（+0.0037）；再随机翻 1.55M 个 → 5.5944（+0.017）。
3. **梯度选出的翻码才危险**：只做 1 次 forward/backward（不做 AdamW）后调用 `step_codes(0.02)`：翻 5,083 个码 → eval **5.5776→13.673（+8.10）**；加"每步最多 1 码"clamp 后仍 **→11.007（+5.43）**。
4. 原因：`u = −code_lr·g/step` 梯度重尾——`|u|>=1` 有 1,525 个元素、`>=2` 277 个、`>=3` 35 个、**max|u|=5.91**（一个码步 = 块 absmax/3.5 ≈ 0.77σ；翻 6 个码 = 4.6σ 跳变 → 预训练最优附近直接崩）。**clip 到每步 ±1 码后仍有 5,083 个高梯度元素被整码步 (0.77σ) 过冲**，损失 +5.4 nats。
5. qwen3.5-0.8B 的梯度更大：量化后样本层 `mean(|g|/step)` = 1.857 / 0.337 / 0.00116（max 948 / 385 / 110）→ `mean|u|` @code_lr=0.02 = 0.037（一层 3.7% 码字会翻）→ 比 deepseek 还糟，且内存直接不够。

**结论**：`codes` / `codes_ef`（离散码步更新）在**从零训练**的 ToyLM 上能学（§5），但在**预训练**的 3-bit 模型上码步太粗：梯度选中的码字一翻就是 0.77σ 的整步跳变，在已经尖锐的极小点处过冲，几倍于"LSQ 的 0.2% 级微调"。对预训练模型 q3 全参应使用 **LSQ（默认，安全有效）**，或 STE 影子权重（`latent`）。

### 8.5 STE latent 在真实模型上

| 模型 | 臂 | PTQ eval | 3 步后 eval | 步时 | 备注 |
|---|---|---|---|---|---|
| qwen3.5-0.8B | latent_fp16（skip lm_head + freeze embed，lr 1e-4, eps 1e-4） | 6.9073 | **16.4264**（train 7.30→9.57→10.92） | 15.9 s (5.5/8.1/opt2.3) | fp16 参数 + fp16 AdamW 状态：v/eps 下溢（eps 1e-4），qwen3.5 梯度很大 → 步长失控。**fp16 latent 不可靠** |
| qwen3.5-0.8B | latent（fp32 影子，skip lm_head + freeze embed，lr 3e-5，eps 默认） | 6.9077 | **8.8492**（train batch loss 7.30→1.98→0.29） | 19 s (fwd6/bwd7/opt6) | 不是崩：**3 步 AdamW 就把这个 32-token 训练 batch 记住了**（loss→0.29），另一个 eval batch 反而变差（过拟合）。RSS 9.5–9.9 GB（峰值 11.9）、opt 4.04 GB。 |

- 说明：ToyLM 上 latent / latent_fp16 追平甚至优于 fp32；但真实预训练模型上 fp16 影子 + fp16 AdamW 状态容易失控（梯度大时 eps 太小会放大步长，eps=1e-4 又可能让更新偏小；两难）。能对齐 fp32 的用法是 **latent fp32 + fp32 AdamW**（内存与 fp32 训练同量级 + 0.44 B/权重码字，省不了内存；属于"精度上界/验证码字可学"，不是省内存路径）。
- fp32 latent 确实强（32-token 训练 loss 3 步从 7.30 掉到 0.29）——但这也说明"在一个固定小 batch 上做全参 AdamW"会立刻过拟合；真实微调需要更大 batch/多 batch 流 + 更小 lr。eval 用 1 个 32-token batch 噪声也很大（训练 batch 与 eval batch 的 fp32 loss 本身就能差 1–3 nats）。

### 8.6 一句话

真实模型上 **q3 quant_base 转换 + LSQ 训练可跑、能降 eval**（3 个模型各 3 步均降，−0.10 / −0.31 / −2.86）且内存/步时可用（29–43 s/步 @seq32，2.9–6.5 GB）；**码字离散更新（codes/codes_ef）和 fp16 latent 在预训练模型上不适合**（过冲/数值），它们只在从零训练里有正结果。fp32 `latent` 确实能学（qwen3.5-0.8B 3 步把训练 batch loss 7.30→0.29），但没有内存优势，而且在单个 32-token batch 上 3 步就过拟合（另一 eval batch 6.91→8.85）——真实微调要用多 batch 流 + 更小 lr。
