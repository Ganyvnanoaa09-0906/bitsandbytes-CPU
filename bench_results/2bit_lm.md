# 2-bit 权重：σ-Lloyd–Max + 混合精度（2026-12-25）

2-bit 权重的三组实验：权重级 relL2、32×32 AR 端到端 val loss、SD1.5 混合精度出图。

- 量化器：`scripts/lib/quant_lm.py`（块内 **σ=RMS** 尺度 + 高斯 **Lloyd–Max** 最优电平，block=64）
- AR 评测：`scripts/misc/eval_lm2bit_ar.py`
- SD1.5：`scripts/misc/sd15_lm2bit.py`（`gen --mode ...` / `proxy`）
- 全程纯 torch 模拟（quantise→dequantise，无打包、无 C 内核）；2.5 bit/weight 与
  `scripts/lib/quant2bit.py` 的 uniform 相同。

## 1. 权重级 relL2 — Qwen3-1.7B（block=64）

| 张量 | uniform+absmax | **LM σ** | LM σ + Hadamard | 4-bit uniform |
|---|---|---|---|---|
| q_proj | 0.552 | **0.352** | 0.338 | 0.107 |
| k_proj | 0.530 | **0.346** | 0.338 | 0.104 |
| o_proj | 0.515 | **0.341** | 0.338 | 0.102 |
| down_proj | 0.535 | **0.348** | 0.338 | 0.105 |

- 4 级电平：±0.4528σ、±1.5104σ（门限 ±0.9816σ）；3-bit/4-bit 也用同一族表。
- Hadamard 旋转（FWHT block=64）单独只把 0.552→0.504；叠在 LM 上 0.35→0.338（添头）。
- 反例：8 维 256 码字 k-means 向量码本 relL2 0.590，比 scalar 还差。
- 合成分布上 Hadamard 收益巨大（t₃ 1.23→0.47；1% outlier×20 2.07→0.38），但真实 Qwen
  权重 outlier 少，收益温和。高斯分布无收益（0.505→0.503）。

## 2. 端到端 val loss — 32×32 AR，512 条验证，block=64

| 配置 | _ar32_v3_12k_BEST | Δ | _ar32_v3_20k_BEST | Δ |
|---|---|---|---|---|
| fp32 | 6.9276 | — | 6.9562 | — |
| 2bit uniform | 7.0206 | +0.0930 | 7.0727 | +0.1166 |
| 2bit NF (mid-quantile) | 6.9426 | +0.0150 | 6.9952 | +0.0391 |
| **2bit LM σ** | **6.8419** | **−0.0857** | **6.8660** | **−0.0902** |
| 2bit LM σ + Hadamard | 6.8544 | −0.0732 | — | — |

- σ-Lloyd–Max 是唯一不掉点的 2-bit 量化器，两个 ckpt 都**比 fp32 低 ~0.09**。
- ⚠️ 量化后权重方差实测 ×1.218（不是 shrink）——"低于 fp32" 的原因还没坐实，别当免费午餐。

## 3. SD1.5 全 pipeline 与混合精度

512×512，20 步，guidance 7.5，seed 1234，prompt
`a photograph of a red apple on a wooden table, detailed, 4k`，R5-4500U 6 线程。
fp32 出图为正常苹果（171.6 s）；"全 2-bit（uniform）"之前已判死，这里换成 σ-LM 重测。

| 配置 | 量化了什么 | 结果 | 像素 MAE vs fp32 |
|---|---|---|---|
| fp32 | — | 苹果 | — |
| **ff2** | UNet FFN 148.7M，2-bit | **✓ 苹果** | **14.48** |
| **attn4_ff2** | attn 93.5M 4-bit + FFN 148.7M 2-bit（其余 fp32） | **✓ 苹果** | **27.55** |
| attn2 | UNet attn 93.5M，2-bit | ✗ 红竖条纹 | 52.70 |
| all2 | UNet+TE+VAE 的 Linear 357.1M，2-bit | ✗ 彩色噪声 | 78.74 |
| attn4_ff2_other4 | 上面 attn4+ff2 再加 other 27.9M 4-bit | ✗ 彩色噪声 | 84.21 |

- UNet Linear 分类：**attn 93.5M / ff 148.7M / other 27.9M**（UNet 859.5M 参数）。
- **2-bit 的敏感点是 attention 和 time-embedding（"other"：`time_emb_proj`/`time_embedding`）**；
  FFN 可以 2-bit，attention 可以 4-bit，other 必须 fp32。
- 省内存：FFN 2-bit **−0.55 GB**；attn4+FFN2 **−0.87 GB**
  （从 fp32 968.8 MB → 99.1 MB，242.2M 权重）。
- 单次 UNet forward 的 eps 代理也支持这个排序（attn-only rel 0.092、ff-only 0.101 vs all-2 0.283；
  但代理对 3/4-bit 不全单调，只能当粗略排序，别引用绝对值）。
- 图（D 盘临时目录）：`D:\work\_sd15_lm2bit_out\` 的 fp32.png / ff2_only.png /
  attn4_ff2_ofp32.png / attn2_only.png / lm2bit.png / attn4_ff2.png。

## 4. 复现

```powershell
$env:PYTHONPATH = "D:\work\bnb-4bit-avx2"
py -3.11 scripts\lib\quant_lm.py                      # 高斯块 relL2: 2b .339 / 3b .183 / 4b .096
py -3.11 scripts\misc\eval_lm2bit_ar.py --ckpt D:\work\_ar32_v3_12k_BEST.pt
py -3.11 scripts\misc\sd15_lm2bit.py gen --mode ff2
py -3.11 scripts\misc\sd15_lm2bit.py gen --mode attn4_ff2
py -3.11 scripts\misc\sd15_lm2bit.py proxy
```
