# Wan2.1 输出的模糊根因：VAE post_quant_conv 没加载（2026-12-25）

## 根因

`scripts/wan/wan_vae_decoder_map.py` 的 `map_key` 从来没有映射原权重的 `conv2.{weight,bias}` →
diffusers `AutoencoderKLWan.post_quant_conv` 一直保持**随机初始化**。
映射自检只比对 `decoder.*` 的键，所以 missing=0 一路绿灯，实际漏了 2 个键：

```
ref keys 108 mapped 106 missing 2: post_quant_conv.weight / post_quant_conv.bias
```

## 证据：同一个 latent，diffusers decode vs 官方 WanVAE_.decode

latent `(1,16,3,16,16)` → 输出 `(1,3,9,128,128)`；diffusers 侧先做 pipeline 一样的
`latent*std+mean`，官方 `WanVAE_.decode` 内部做同样缩放。

| | maxdiff | rel | std 官方 / diffusers |
|---|---|---|---|
| 修前（post_quant_conv 随机） | 2.11 | **1.37** | 0.3809 / 0.4075 |
| 补上 post_quant_conv | **0.28** | **0.0067** | 0.3809 / 0.3806 |

## 修复（commit 7246fa5a）

- `wan_vae_decoder_map.map_key`: `conv2.weight/bias → post_quant_conv.weight/bias`
- 自检的 ref 与 `wan_vae_profile.load_decoder` 的 ref 都纳入 `post_quant_conv.*`

## 修复后重跑（Wan2.1-T2V-1.3B，官方 WanPipeline，256²×9 帧，seed 1234，prompt "a cat walking on grass"）

| 后端 | 步数 | 总时间 | 结束 RSS | mean_std | 画面 |
|---|---|---|---|---|---|
| fp32 | 8 | 390.6 s | 8.0 GB | 0.1096 | 草地上的猫 |
| NF4 (300 Linear) | 8 | 398.6 s | 8.55 GB | 0.0945 | 草地上的猫 |
| NF4 | 20 | 765.5 s | 6.76 GB | 0.0835 | 草地上的猫（朝镜头走来） |

- 帧间 mean|Δ|（gif，0-255）: fp32-8 8.66 / nf4-8 8.30 / nf4-20 7.63（有运动）
- 产物：`D:\work\_wan_afterfix_out\wan21_official_{fp32_8step,nf4_8step,nf4_20step}_9f\`（frame_*.png + anim.gif）
- 修复前同配置（fp32 20 步 562.8s；NF4 20 步 640.9s）是 `research/bench_results/wan21_official_*` 的蓝底糊块。

## 其他已排除的嫌疑（同一轮）

- **T5**：官方 `ref_wan/wan/modules/t5.py` 逐 block 流式复算（mmap 读原 .pth，一次 1 个 block）与
  `prompt_cat_hidden.pt` 逐 token std 完全一致（0.0644…0.0171），maxdiff 0.0098（bf16 舍入）。
  std 0.0075 整体小只是因为 506 个 padding 零 + UMT5 final RMSNorm 的 weight（rms 0.46、mean 0.45）。
- scheduler shift 2/7、CFG negative 换真实空 prompt：都没改善（旧结论仍成立，但当时是 VAE bug 主导）。

## 复现备注

- 现在 `gt1030/wan21_pipeline_official.py` 的 sys.path 改成 repo 相对（不再指向 D:\work\bitsandbytes-CPU），
  所以它加载的是本 worktree 的修复版 map。
- 若空闲内存 < ~10 GB，原 `load_wan_transformer`（model + load_file 双份 5.68GB）会 0xC0000005；
  本轮临时用 `torch.device("meta")` 建 model + `load_state_dict(assign=True)` + 重建两个 meta rope buffer
  的 lean loader 绕过（`D:\work\_wan_afterfix_lean.py`，未进 repo）。

## 超分到 1024p

修后的 NF4 20 步 9 帧（256²）用 RealESRGAN anime 6B（6 块）4× 放大：**9 帧共 47.8 s**（~5 s/帧），
输出 1024×1024，`D:\work\_wan_afterfix_out\wan21_official_nf4_20step_9f\sr1024\`
（frame_*_1024.png + anim_1024.gif）。anime 6B 偏插画风；写实的 x4plus 23 块在 256 输入会段错误（见 VIDEO_GUIDE §5.2）。
