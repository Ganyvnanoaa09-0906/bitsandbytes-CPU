# Wan2.1 LoRA-on-4bit-base：真实数据 flow-matching（2026-12-25）

## 数据准备

- 源：`D:\work\video_mvp\data\data_S128_T16_caps.pt` —— 16 clips，`pixels (16,3,16,128,128)` ∈[-1,1]，
  每条一个 caption（elf cosplay 描述），原本给 AnimateDiff 用的 SD-VAE latent (4ch) / CLIP text (77,768)。
- Wan 需要 16-channel VAE latent 和 T5 (4096) 文本。重新编：
  1. 每 clip 取前 9 帧（4k+1），官方 `WanVAE(...).model.encode(x, v.scale)`（ref_wan/wan/modules/vae.py）
     → `(1,16,3,16,16)` / clip；16 clip 69.7 s（~4.4 s/clip）→ `D:\work\_wan_real_latents.pt`
     `(16,16,3,16,16)`，mean 0.112 std 0.727。
  2. 官方 `ref_wan/wan/modules/t5.py` 的 `T5SelfAttention` / `T5LayerNorm`，
     `torch.load(..., mmap=True)` 的权重一次只物化 1 个 block；`AutoTokenizer` padding=True 编码
     16 条 caption（长度 41–46），trim 后右侧补零到 512 → `D:\work\_wan_caption_hidden.pt`
     `(16,512,4096)`，std 0.0212（总），259 s。

## 训练

`python scripts/wan/wan_lora_real_train.py`（env: STEPS=30 RANK=4 LR=1e-4 WAN_LAT=... WAN_TXT=...）

- 与 §9 的 smoke 同一配置：fp32 Wan transformer lean load → 300 个 `bnb Linear4bit NF4`
  （`condition_embedder`/`proj_out` 不换）→ PEFT LoRA r=4 alpha=8 `to_q/k/v/to_out.0`
  → **2,949,120 trainable params**；`AdamW4bit(lr=1e-4)`。
- Flow matching：σ ~ U(0,1)；xt=(1−σ)x0+σ ε；target=ε−x0；timestep=round(σ*1000)。
  每步用 1 个 clip（16 clip 轮转，30 步 ≈ 2 轮），对应 caption 的 T5 hidden 做 encoder_hidden_states。
- 结果：30 步 **10.5–19.3 s/步（平均 12.3 s）**，RSS ~7.2 GB；
  loss 前 10 步均值 **0.7093** → 后 10 步 **0.4482**（min 0.2072 / max 1.2554；每步 clip+σ 不同，噪声大）。
- 完整结果行在 `D:\work\_wan_lora_real_train.log`（UTF-16 日志）。

## 还没有做

- 带 LoRA 的采样质量对照（修后的 Wan pipeline + 训练过的 adapter 生成看看有什么变化）。
- held-out 评估 / 多 epoch / lr 调参。

## LoRA 采样对照（30 步 adapter）

- adapter：`D:\work\_wan_lora_adapter`（11.85 MB，`adapter_model.safetensors`）。
- 评测脚本 `scripts/wan/wan_lora_eval.py`：NF4 量化基座 + `PeftModel.from_pretrained`；
  seed=1234、256²×9 帧、8 步、CFG 5；prompt = `_wan_caption_hidden.pt[0]`（dataset caption #0），
  negative = `prompt_empty_hidden.pt`。
- 对照方式：同一 seed 下 `model.disable_adapter()`（base）vs adapter 开（lora）。
  耗时：base 257.4 s / lora 291.2 s。
- 结果：两张都是白髮绿裙 elf 女性；LoRA 版可见但小变化：
  - 全帧 MAE **5.29 / 255**（每帧 6.23→4.47）
  - 帧间 |Δ| base 5.96 / lora 6.12；整体 std 19.53 vs 19.99
- 产物：`D:\work\_wan_lora_eval\{base,lora}\`（frame_*.png / anim.gif / frames.npy）。
- ⇒ 30 步 lr1e-4 已有一点效果（非零），但量很小；更多步数 / held-out 评估待做。

## 20 步采样对照（同 seed=1234，其余不变）

| | base | lora |
|---|---|---|
| 耗时 | 626.5 s | 686.3 s |
| 帧间 \|Δ\| | 6.19 | 6.09 |
| 整体 std | 21.15 | 20.12 |

- 全帧 MAE **4.48 / 255**（逐帧 5.53 → 4.12）。
- 画面：20 步的 base 人像更清楚（五官/姿势更稳）；LoRA 版有可见变化，但差异不大。
- 8 步 → 20 步：MAE 5.29 → 4.48（LoRA 与 base 的差距反而略小）。
- 产物：`D:\work\_wan_lora_eval20\{base,lora}\`（frame_*.png / anim.gif / frames.npy）。

## 加长到 120 步（2026-12-26）

- 训练脚本加了 `SEED`（`torch.manual_seed(SEED)`），`STEPS=120 LR=1e-4 SEED=1234`
  → adapter `D:\work\_wan_lora_adapter_120`；**120 步、7.5 轮、1412 s（均 11.8 s/步）**。
- loss（每 30 步均值）：**0.5504 → 0.3676 → 0.3891 → 0.3201**（min 0.209, max 1.253）。
- 8 步采样对照（同 seed=1234、caption #0、256²×9帧）：base 258.0 s / lora 265.0 s
  → **全帧 MAE 4.51 / 255**（逐帧 5.38 → 3.81），帧间 |Δ| base 5.96 / lora 6.33。
- 对比 30 步的 5.29：**MAE 反而略小**（30 步那次没设 seed，LoRA 初始化的随机性不一样；
  且 MAE 只是“离 base 多远”，不是质量）。⇒ 拉长步数没有把“可见变化”放大；loss 是降了。
