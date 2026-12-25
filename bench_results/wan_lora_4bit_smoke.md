# Wan2.1 LoRA-on-4bit-base CPU smoke（2026-12-25）

脚本：`scripts/wan/wan_lora_smoke.py`（`STEPS=20 py -3.11 scripts/wan/wan_lora_smoke.py`）

## 配置

1. lean load fp32 `WanTransformer3DModel`（safetensors 用 `safe_open`，在 `torch.device("meta")`
   上建 model，`load_state_dict(assign=True)`；`rope.freqs_cos/sin` 两个 non-persistent buffer
   是 meta，用 `WanRotaryPosEmbed(...)` 重建）。
2. `model.requires_grad_(False)`，把 300 个 `nn.Linear`（除 `condition_embedder.*` / `proj_out`）
   换成 `bnb.nn.Linear4bit(in,out, compute_dtype=torch.float32, quant_type="nf4",
   compress_statistics=True)`。→ 量化 17–20 s。
3. PEFT：`LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
   target_modules=["to_q","to_k","to_v","to_out.0"])` → **2,949,120 trainable params（480 tensors）**。
4. 优化器：`bnb.optim.AdamW4bit(trainable, lr=1e-3)`（本 worktree 的 dev17 bnb）。
5. 输入：latent `(1,16,1,8,8)` 随机、`timestep=[500]`（long）、
   `encoder_hidden_states=prompt_cat_hidden.pt (1,512,4096)`，target 为随机噪声。
   **这是梯度通路 smoke，不是真实训练数据。**

## 结果（20 步，worktree bnb dev17）

| 指标 | 值 |
|---|---|
| 量化 Linear | 300 |
| trainable | 2.95 M / 480 tensors |
| 每步 | 6.1–7.8 s |
| RSS | ~7.18 GB |
| loss | 3.2770 → 0.6842 单调下降 |

loss：3.277, 3.037, 2.604, 2.203, 1.915, 1.711, 1.543, 1.404, 1.289, 1.195, 1.124, 1.063,
1.007, 0.951, 0.897, 0.849, 0.815, 0.779, 0.733, 0.684

## 备注

- 之前跑过一遍用 site-packages 的 bnb 0.50.2.dev13，数字同量级（loss 3.277→0.630，6.3–7.0 s/step）。
  修好 sys.path 后强制用 worktree 的 **dev17** bnb，数字见上。
- 这个 smoke 证明：**4bit NF4 基座 + LoRA + 4bit 优化器在 CPU 上 forward/backward/step 通**
  （LoRA 的梯度能穿过冻结的 4bit Linear 反传到上游 LoRA：输入 x 的 grad 有限，B 的 grad 非零）。
- 还没做：真实视频数据/文本条件训练、生成质量对照（LoRA 学到什么）。
