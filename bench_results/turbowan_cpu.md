# TurboWan2.1-T2V-1.3B-480P on CPU（2026-12-26）

模型：`TurboDiffusion/TurboWan2.1-T2V-1.3B-480P`（hf-mirror），
`TurboWan2.1-T2V-1.3B-480P.pth` **2.84 GB bf16**，
sha256 `a067945b…c78149574` = hf tree 的 lfs oid（核过）。
下载：hf-mirror 单流被限速 ~50 KB/s（还提示 egress 限额）；**20 线程 Range** 跑到 ~3.3 MB/s，
2840 MB / 1746 s（`_dl_parallel.py`）。落 `D:\work\textmodel\turbowan-1.3b-480p\`。

## 载入（脚本 `scripts/wan/turbowan_run.py`）

- Turbo ckpt 是原版 Wan 键名（885 张量）：**825** 张可用 `wan21_convert.map_key` 映到
  diffusers `WanTransformer3DModel`；**60** 张是 SLA 的 `blocks.N.self_attn.attn_op.local_attn.proj_l.{weight,bias}`
  （每层 128×128 + 128 bias）→ 我们跑 **original attention，丢掉不用**。
- `patch_embedding.weight` 是 flatten 的 `(1536,64)`，要 reshape 回 `(1536,16,1,2,2)`。
- 照旧 NF4 量化 300 个 Linear（`wan_lora_smoke.quantize_linears`），`.rope` 用 `WanRotaryPosEmbed` 重建。
- 采样器照 TurboDiffusion `wan2.1_t2v_infer.py` 的 rCM 公式：
  `t_steps=sin(θ)/(cosθ+sinθ)`，θ=[atan(σmax=80), 1.5,1.4,1.0 (前 steps−1 个), 0]
  → `[0.9877, 0.9338, 0.8529, 0.609, 0]`；
  `x=noise*t0`；每步 `v=model(x, t*1000)`（**无 CFG**，单前向）；`x=(1−t_next)(x−t_cur·v)+t_next·noise`。
- 文本：`_wan_caption_hidden.pt[0]`（cap 第 0 条长英文 prompt，dataset elf cosplay）。

## 实测

| 配置 | 时间 | 说明 |
|---|---|---|
| 256² × 9 帧, 4 步 | **105.3 s**（采样 55.4 s ≈ 13.8 s/步 + VAE decode 33.8 s）| 白发 elf 卡通人像 |
| 480p(832×480) × 9 帧, 4 步 | **443.4 s**（~7.4 min；decode 146.9 s）| 绿翼精灵 elf，832×480 |
| 480p × 81 帧(5s), 4 步 | **采样 4703 s = 78.4 min**（每步 1229/1185/1153/1135 s）| 采完 **decode 段 0xC0000005**（81 帧 480p VAE 解码 OOM）；且 latent 没先存（已在 repo 脚本里补上 `_latent_pre_decode.npy` 保存）|

产物：`D:\work\_turbowan_out\`（`test_256_9f*`, `480p_9f*` 的 png/npy）。
480p 81 帧的完整视频**没拿到**（decode 崩了）。下一步：分段/chunked VAE decode + 先存 latent。

## 复测：81 帧 480p VAE decode 在**新进程**里能过

`_wan_decode_test.py`：只 load VAE（不载 transformer）、随机 `(1,16,21,60,104)` latent →
`vae.decode` **1357.0 s（22.6 min）**，输出 `(1,3,81,480,832)`，进程 WS 峰值 ~4.56GB，exit 0。
⇒ 上次崩不是 decode 本身不行，而是采样完的进程里内存已被占掉；**采样与 decode 分开进程**即可。
已在 `scripts/wan/turbowan_run.py` 加 `SKIP_DECODE=1`（存 `_latent_pre_decode.npy` 后直接退出），
新增 `scripts/wan/wan_decode_latent.py` 从该 .npy 在全新进程解码。

## 480p × 81 帧（5 秒）最终跑通

- 采样（`SKIP_DECODE=1` 的 TurboWan 4 步）：**4847 s = 80.8 min**（四步 1215/1214/1209/1209 s）；
  latent 存 `D:\work\_turbowan_out\480p_81f_latent_pre_decode.npy`（8.4 MB）
- 新鲜进程 VAE decode：**1352.9 s = 22.5 min** → `(1,3,81,480,832)`
- **总计 ~6224 s = 1 h 44 min**；输出 `(81,480,832,3)` uint8
- 画面：绿裙白发 coser 坐在床上，抬手 → 放下（内容对题，动作连贯）；
  帧间 mean|Δ| **5.20**，首尾差 **32.3**
- 产物：`D:\work\_turbowan_out\480p_81f_frames.npy`（97 MB）、`_f000/_f040/_f080.png`、
  `480p_81f_anim.gif`（18.7 MB）

## 稳定性：换 seed 的 480p×9帧×4步（2026-12-26）

同样 832×480、9 帧、4 步、同 caption，只换 seed（采样器/权重不变）：

| seed | 耗时 | 帧间 mean\|Δ\| | 首尾差 | 画面 |
|---|---|---|---|---|
| 1234 | 443.4 s | 3.31 | 15.5 | 白裙精灵（照片感）|
| 0 | 450.2 s | **0.90** | 3.3 | 绿裙精灵（卡通平涂）|
| 7 | 458.9 s | **2.40** | 8.1 | 绿裙精灵（卡通平涂）|

⇒ 内容都**对题**（绿裙白毛精灵、床上、室内），但**风格/运动幅度不稳定**：1234 是照片感，另外两个是平涂插画；
短 9 帧 sample 的帧间运动 0.90–3.31 差很多。seed 1234 的 81 帧 5s 版帧间 |Δ| 5.20、动作连贯。
产物：`D:\work\_turbowan_out\480p_9f_s0_*`、`480p_9f_s7_*`。
