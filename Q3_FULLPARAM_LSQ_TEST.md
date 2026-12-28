# q3 全参（quant_base + LSQ）首测 — 2026-12-14 晚

## 改了什么

`QuantLinearTrainable`（`scripts/lib/quant_lora.py`）多了 `quant_dtype="q3"` 一档：

- 权重用 `q3bit.quantize_3bit(w, block=64)` → 打包 3-bit 码（无码本）+ per-block absmax；
- `_dequant`：`code ∈ [0,7]`，`w = code*(absmax/3.5) - absmax`（与 `q3bit._dequantize_torch` 同式），
  **不能走 `q3bit.dequantize_3bit`** —— 它会进 native kernel，autograd 断在 ctypes 边界；
- `scale = absmax` 是唯一可训练参数（LSQ）；
- `quant_weight_bytes()` 对 `code=None` 做了保护（q3 没有码本）；
- `train.py` 的 `--quant_dtype` choices 加了 `"q3"`。

## 单元测试（`scripts/test/test_quant_base.py`，加 q3 后全绿）

- 权重 48 KB → **5.2 KB（省 89.1%）**
- 重构 max|Δ| = 1.49e-08（与 `q3bit.dequantize_3bit` 原生对拍）
- scale 梯度范数 133.6（梯度确实流进 absmax）
- `apply_method(model, "quant_base", quant_dtype="q3")` 正常替换全模型

## 训练冒烟（`scripts/test/test_quant_base_q3_train.py`）

ToyLM：vocab 128、d 128、2 层 MLP block，296,192 参数，30 步，AdamW lr=1e-3，4 线程。

| mode | loss0 | loss30 | ms/step | trainable | weight MB |
|---|---|---|---|---|---|
| fp32 | 5.0095 | **0.0079** | 13.94 | 296,192 | 1.18 |
| 8bit LSQ | 5.0101 | 4.4845 | 13.04 | 18,752 | 0.29 |
| **q3 LSQ** | 5.0135 | **4.0897** | 15.48 | 22,016 | **0.12** |

- q3 权重 **9.72× 小于 fp32**（0.12 MB vs 1.18 MB），步时 1.11× fp32
- **但 loss 几乎不动**（30 步 5.01→4.09），8bit LSQ 也一样（5.01→4.48）——只学 scale 的
  「全参」不是真的全参：码字冻结，能动的只有每 64 个权重一个标量。

⇒ 结论（冒烟级，不是精度定论）：**q3 + LSQ 的管线跑得通，内存收益是实的；学习能力受限于
「只学 scale」**。精度怎样、要不要换别的可训练项（或 STE 更新码字），留给后面再琢磨。

> **后续（2026-12-28）**：码字可学版已做，见 [Q3_FULLPARAM_STE_TEST.md](Q3_FULLPARAM_STE_TEST.md) ——
> `QuantLinearTrainable(ste_mode=...)` 支持 `latent`/`latent_fp16`/`codes`/`codes_ef` 四种模式；
> ToyLM 30 步 eval：fp32 0.0055、q3-LSQ 4.14、`codes` 0.0048（active 368,680 B，比 fp32 省 9.6×）、
> `latent` 0.0065（追平 fp32 但需影子）；默认 `ste_mode=None` 仍是本文件的 LSQ 行为。
