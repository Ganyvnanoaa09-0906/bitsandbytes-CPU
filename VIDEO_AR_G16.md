# 视频 next-frame 时序 AR：首轮冒烟（2026-12-14 深夜）

## 起点（A.161/A.162 的结论）

- 帧间 token：**直接拷贝上一帧命中 66.7%**；±2 位移拷贝无提升（最优位移恒 (0,0)）⇒ 变化是局部细节重置
- H(tok_{t+1} | tok_t 同位) = 2.312 bit/token；给定整帧条件，每帧只需 592 bit（独立生成的 34.6%）
- ⇒ 正确形态是【拷贝 + 局部重生成】，做** token 空间 AR 时序**

## 数据

`tokens_vid_S128_T16_g16.pt` = (16 clips, 16 frames, 256 tokens) int16，全是同一个 GIF 源（无多样性）

```
pairs = torch.stack([t[:, :-1], t[:, 1:]], 2).reshape(-1, 512)   # (240, 512): 前 256=prev，后 256=cur
→ F:\weibo_cos\_dataset_vol1\tokens_vid_pairs_g16.pt
```

切分（clip-major）：行 0–179 = clip 0–11（train），行 180–239 = clip 12–15（val，60 对）

## 基线（同一 val 切分上，必须比它高才算学会）

| 基线 | val 60 对 |
|---|---|
| 拷贝上一帧 top-1 | **0.7113**（changed 位置占 28.87%） |
| 一元最频繁 token | 0.0556 |
| 全量 240 对拷贝 | 0.6670（train 侧 0.6523） |

判据：val top-1 > 0.7113，**且 changed 位置命中率 > 0**（拷贝在这一档恒为 0% ——
只报总 top-1 会被拷贝主导骗过去）。

## 训练

`ar_gpu_train.py --cond-len 256 --grid 16`（条件带 = 上一帧 256 token 前缀；order = [0..255]+[0..255]）
d192×4 / ffn 768 / bs 16 / lr 3e-4 / warmup 100 / 3000 步 / val-n 60 / vocab 256 / fused 1

计划任务 `vid_ar_g16`（`D:\work\_run_vid_ar_g16.bat` → `D:\work\_vid_ar_g16.out`，ckpt 在 `D:\work\_vid_ar_g16\`）

两个坑（已修）：
1. `n_val = min(a.val_n, max(1, tok.shape[0] // 50))` —— 240 行时 val 被卡在 4；改成
   `min(a.val_n, tok.shape[0] - 1)`，再传 `--val-n 60`。
2. 我第一次的 bat 照对方发的命令原样抄，**漏了 `--cond-len 256`** → 崩在 embed（512 vs 256）。
   补上后正常：日志出现「条件带：256 个粗 token（16×16, step=1）+ 256 个细 token」。

## 状态（23:27）

- step 250：**loss 3.52688**（均匀 = ln 256 = 5.545），gnorm 0.34，379.5 s → **1.52 s/步**
- 3000 步 ≈ 76 分钟 → 预计 00:35 跑完；每 1000 步会打 VAL
- 下一轮：读 val CE / top-1（总体 + changed 位置）、bits/token 对 2.312、抽帧解码看 PSNR/MAD


## 23:44 结果（step 1000，用户叫停）

训练：250→3.53、500→2.36、750→2.02、1000→**1.58**（train loss，nats），VAL **ce=4.55431**。
1000 步用 1435 s（1.44 s/步）。用户说"今晚放他一马" → 停了（schtasks /end + 残留 pid 17256），
ckpt_1000.pt（9.3 MB）保留，可 `--ckpt D:\work\_vid_ar_g16\ckpt_1000.pt` 续。

评估 `_vid_eval.py ckpt_1000.pt`（val 60 对，K=256）：

| 指标 | 值 | 参考 |
|---|---|---|
| val CE | 4.554 nats = **6.570 bit/token** | 均匀 8.0；H(tok\|prev 同位) 2.312 |
| top-1 总体 | **0.3406** | 拷贝基线 0.7113 |
| top-1 same 位 | 0.4357 | 拷贝 1.0 |
| top-1 changed 位 | **0.1062** | 拷贝 0 |

读：changed 位 >0（0.106）说明确实学到一点时序；但总体 0.34 远低于拷贝 0.71 —— 它还没学会
「该抄就抄」。train 1.58 < val 4.55 → 过拟合 240 对。**结论：1000 步不足以超过拷贝基线。**
下一步（若续训）：续到 3000、或改成「拷贝 + 局部修正」的结构（先抄，模型只预测改动位）。


## 2026-12-15 早 · 续训 + 「拷贝+局部修正」的结构改动

### 1) 续训（先1）
`vid_ar_g16b`：`--ckpt D:\work\_vid_ar_g16\ckpt_1000.pt --steps 2000 --out D:\work\_vid_ar_g16b`
（从累计 1000→3000；lr 调度会从头 warmup 100 步）。预计 08:50–09:00 完。

### 2) 门控拷贝（不重训，只调推理规则）—— ckpt_1000 上不行
规则：默认抄 prev；只有 argmax≠prev 且 pmax≥τ 才改口。扫 τ：

| τ | 总体 | same位 | changed位 | 改口数 |
|---|---|---|---|---|
| 0（=纯模型） | 0.3406 | 0.4357 | 0.1062 | 10187 |
| 0.50 | 0.5925 | 0.8085 | 0.0602 | 3197 |
| 0.90 | 0.6902 | 0.9628 | 0.0185 | 607 |
| 0.99 | 0.7063 | 0.9908 | 0.0052 | 149 |

最优 0.7063 **仍低于纯拷贝 0.7113**（−0.0051）⇒ 在 step-1000 的模型上，光靠门控救不回来。

### 3) 结构改动：SAME token（后2）
把目标段的 token 重编码：`cur==prev → 256（SAME）`，否则就是 cur 本身；vocab=257。
数据 `tokens_vid_pairs_g16_same.pt`（same 占 66.7%）。这样「抄」只要输出一个符号，
模型只需学「什么时候抄、改的时候改成什么」。任务 `vid_ar_g16_same`（等续训完自动起，3000 步、
从零、vocab 257），评估 `_vid_same_eval.py`（pred==256 → 用 prev）。

watcher 后台作业：等 vid_ar_g16b 结束 → 起 vid_ar_g16_same → 结束后自动 eval 各 ckpt。


## 2026-12-15 09:25 · 续训结果 + SAME-token 中途结果

**watcher 出了个竞态**：08:02 第一次查进程拿到空（CIM 瞬时为空），以为 g16b 完了，就把
vid_ar_g16_same 也起了 → 两个训练从 08:02 起并行抢 6 核 → g16b 用了 81.5 分钟（不是 48）。
只影响速度，不影响数值。已重新 arm 更稳的 watcher（要连续 4 次空+或日志 done 才算完）。

### 先1（续训到 3000）—— 失败：过拟合崩塌

| ckpt | train loss | val CE | top-1 | same | changed |
|---|---|---|---|---|---|
| step1000 | 1.576 | 4.554 | 0.3406 | 0.436 | 0.106 |
| step2000（g16b 末） | **0.0495** | **26.46** | **0.3101** | 0.398 | 0.094 |

val CE 4.55 → 26.46（爆炸），train 掉到 0.05 ⇒ 180 对训练数据被死记。**续训没用，反而更差。**

### 后2（SAME token，vocab 257）—— 跑到 step 2000

| ckpt | train loss | val CE | top-1 | same | changed | 预测 SAME 占比 |
|---|---|---|---|---|---|---|
| step1000 | 1.771 | 2.141 | **0.7082** | 0.9953 | 0.0007 | 99.04% |
| step2000 | 1.294 | 2.868 | 待评 | | | |

step1000：top-1 0.7082 ≈ 拷贝 0.7113（差 0.003），changed **0.0007**，预测 SAME 99.04%
→ **塌到「永远 SAME」**。val CE 1000→2000 从 2.14 升到 2.87 ⇒ 也在过拟合。

诊断：16 clips（且全是同一个 GIF）的 180 对训练样本，两种结构都很快过拟合。
下一步若继续：要治「永远 SAME」的塌缩（类别加权 / 变化门控头），或者先解决数据量。


## 2026-12-15 09:44 · SAME-token 跑完（3000 步，101 分钟）—— 也没赢过拷贝

| ckpt | val CE (nats) | top-1 总 | same位 | changed位 | 预测 SAME |
|---|---|---|---|---|---|
| 1000 | 2.141 | **0.7082** | 0.9953 | 0.0007 | 99.04% |
| 2000 | 2.868 | 0.6837 | 0.9584 | 0.0065 | 91.97% |
| 3000 | 3.587 | 0.6678 | 0.9355 | 0.0083 | 88.29% |

（拷贝基线 top-1 = 0.7113）

轨迹：随训练推进，模型从「永远 SAME」慢慢松口（99%→88%），changed 位从 0.0007 涨到 0.0083，
但 val CE 一路变差（2.14→3.59），总体 top-1 一路下降。**最好的仍是 step 1000 的 0.7082，低于拷贝 0.7113。**

⇒ **先1（续训 256 类模型）与后2（SAME token 257）双双失败**，共同病因是数据太少
（180 对训练样本、16 clips 同一个 GIF 源）导致过拟合：train loss 1.13 vs val CE 3.59。

**下一步候选**：
1. 类别加权（压 SAME 权重）／变化门控头（BCE 判该不该改）—— 治「塌到永远 SAME」；
2. **扩数据**：`D:\work\sujvji\dl_sets` 下有 **78 个 GIF**（多来源），比现在 16 clips（单一 405842）大得多；
   `data_win_S128_T8.pt` 有 345 个窗口（但只有 VAE latents、没有 pixels），要么从 GIF 重新抽帧+重编码。


## 2026-12-15 11:05 · 扩数据：78 个 GIF 全部 token 化

`dl_sets\405842\*.gif` 共 78 个（716×402，26–75 帧，全部同一来源目录 405842），
`_make_vid_tokens_all78.py` 复用 build_dataset.decode_gif 的预处理（时间轴均匀取 16 帧、
BILINEAR→128²、[-1,1]）→ VQ k256 编码：

- `tokens_vid_S128_T16_all78.pt` (78,16,256) int16，0.6 MB
- **校验：前 16 个 clip 与旧 tokens_vid_S128_T16_g16.pt 一致率 1.0000** ✓（预处理对得上）
- `tokens_vid_pairs_g16_all78.pt` (1170,512)：前 62 clip（0..929 行）= train，后 16 clip（930..1169）= val

基线（同一 val 切分）：

| | n | copy top-1 | changed |
|---|---|---|---|
| train | 930 | 0.6001 | 0.3999 |
| **val** | 240 | **0.5587** | 0.4413 |

（val 的 copy 从旧 0.7113 降到 0.5587 —— 换了一批 clip，运动更大。）

训练：`vid_ar_g16_all78`（计划任务）—— 同前设置（256 类、cond-len 256、grid 16、d192×4、
bs16、lr3e-4、warmup 100、3000 步、val-n 240、从零）→ 预计 ~12:20。watcher → 自动 eval。


## 2026-12-15 12:12 · all78（256 类）跑完 —— 不再过拟合，但离拷贝仍差得远

3000 步 68.0 分钟；train loss 4.14 → 2.11，VAL ce 4.338 → 4.322 → 4.435。

| ckpt | val CE | top-1 总 | same位 | changed位 |
|---|---|---|---|---|
| 1000 | 4.338 | 0.1316 | 0.180 | 0.071 |
| 2000 | 4.322 | 0.1617 | 0.224 | 0.083 |
| 3000 | 4.435 | 0.1675 | 0.231 | 0.087 |

（all78 val 拷贝基线 0.5587）

对比旧 240 对（val 0.7113）的最好 0.3406 —— **top-1 反而低了**（因为 val 换成了运动更大的 16 个 clip）。
但有一条正面信号：train 2.11 vs val 4.43 **不再崩塌式过拟合**（旧：train 0.05 / val 26.5）。
⇒ 是**欠拟合**而不是过拟合：3000 步 / d192×4 对这个 930 对的数据量来说不够。

**接着跑了 all78 的 SAME-token 版**（`vid_ar_g16_all78_same`，vocab 257，3000 步，~13:25 完）；
数据 `tokens_vid_pairs_g16_all78_same.pt`（same=0.5916），watcher4 会自动 eval（`_vid_same_eval_all78.py`）。

## 12:15 用户叫停（中午有事）

`vid_ar_g16_all78_same`（12:13 起，只跑了 ~2 分钟）被 schtasks /end + 杀进程（pid 9352）；未到 step 250，无 ckpt。load 回到 10%。


## 2026-12-15 21:58 · all78 SAME-token 跑完 —— 又塌到永远 SAME

3000 步 63.9 分钟。all78 val 拷贝基线 = **0.5587**（eval 脚本里 0.7113 那串是旧版硬编码，已改成动态算）。

| ckpt | val CE | top-1 | same位 | changed位 | 预测 SAME |
|---|---|---|---|---|---|
| 1000 | 2.709 | 0.5587 | 0.9999 | 0.0000 | 99.97% |
| 2000 | 2.674 | 0.5590 | 0.9989 | 0.0021 | 99.24% |
| 3000 | 2.666 | 0.5588 | 0.9978 | 0.0031 | 98.55% |

top-1 与拷贝基线 0.5587 **一模一样** ⇒ 模型输出恒为 SAME。数据扩到 78 clip 也没治好塌缩。
（CE 2.67 比 256 类版的 4.34 好，但那是把 59% 的「抄」压成一个符号换来的。）

**下一步（已起）：类别加权**。`ar_gpu_train.py` 的 `ce()` 加了 `VID_SAME_W` 环境变量：
SAME(class 256) 的 CE 权重 ×0.2，其余 1.0；val_ce 不受影响（还是普通 CE）。
任务 `vid_ar_g16_all78_same_w`（from scratch，3000 步，~23:05 完），out `_vid_ar_g16_all78_same_w.out`。


## 2026-12-15 23:03 · 类别加权（VID_SAME_W=0.2）跑完 —— 敢改口了，但总账仍低于拷贝

3000 步 63.8 分钟。all78 val 拷贝基线 0.5587。

| ckpt | val CE | top-1 | same位 | changed位 | 预测 SAME |
|---|---|---|---|---|---|
| 1000 | 3.001 | 0.5419 | 0.963 | 0.0092 | 91.87% |
| 2000 | 2.927 | 0.5204 | 0.914 | 0.0216 | 81.86% |
| 3000 | 2.921 | 0.5144 | 0.901 | **0.0243** | 79.19% |

加权起作用了：SAME 预测从 99.97% 降到 79.19%，changed 位从 0.0000 涨到 **0.0243**（每 41 个改对 1 个），
但 same 位从 0.9999 掉到 0.9014 → 总体 0.5144 < 0.5587。

**门控扫描**（`_vid_same_gate.py`，默认抄 prev，只在「非 SAME 且 pmax≥τ」时改口）：
τ=0.30 → 0.5556（改口 938 次，changed 0.0041）；τ=0.57 最佳 0.5588 = **+0.0000**。
⇒ 加权的收益全被「改错」抵消，门控也捞不回来。

**六轮到此**：small-plain 0.3406（val 0.7113）/ small-resume 0.3101 / small-SAME 0.7082 / all78-plain 0.1675 /
all78-SAME 0.5588（=拷贝）/ all78-SAME-w 0.5144。**没有一轮超过同切分的拷贝基线。**

下一步候选：plain all78 是欠拟合（train 2.11 vs val 4.43）→ 续训更久 / 放大模型；或者换个结构（显式变化门控头）。

## 2026-12-16 08:05 · 续训 plain all78（从 ckpt_3000）

`vid_ar_g16_all78_more`：--ckpt _vid_ar_g16_all78\ckpt_3000.pt，再 3000 步（同 lr 设置），out `_vid_ar_g16_all78_more`。
起因：plain all78 是欠拟合（train 2.11 / val 4.43），先看训久一点会不会降 val CE。~09:20 完，watcher7 自动 eval。


## 2026-12-16 09:16 · 续训更糟了（还是过拟合）+ 一个诊断发现 + seg_emb

### 续训 all78 more（从 ckpt_3000 再 3000 步）

| 新 run ckpt | val CE | top-1 | same | changed |
|---|---|---|---|---|
| 1000 | 5.098 | 0.1790 | 0.248 | 0.091 |
| 2000 | 6.302 | 0.1783 | 0.247 | 0.091 |
| 3000 | 7.087 | 0.1760 | 0.245 | 0.089 |

train loss 1.24 → **又过拟合了**（val CE 5.1→7.1）。续训这条路否掉。
目前 all78 最好仍是第一轮 step 2000（val CE 4.322, top-1 0.1617）。

### 诊断：查表基线比模型强得多

在 train 上数 P(cur | prev 同位置)（256×256 表，alpha=1 平滑），val 上：

| 基线 | val CE | top-1 |
|---|---|---|
| unigram | 4.817 nats | — |
| **查表 P(cur\|prev 同位置)** | **2.461 nats (3.55 bit)** | 0.5587（= 拷贝） |
| 我们的模型（最好） | 4.322 nats | 0.1617 |

⇒ 一个简单的「看上一个 token 的计数」就能做到 2.46 nats，我们的 transformer 只有 4.32 —— 
**连「同位看上一帧」都没学到**。怀疑：两帧共用同一份 2D 位置嵌入（order 恒等），
模型没有「帧号」信息，只能靠因果顺序分辨 prev/cur。

### 改：帧段嵌入 seg_emb（2026-12-16）

- `small_image_model_v2.py`：`cfg.seg_emb` 时建 `seg_emb = nn.Parameter(zeros(2,d))`，
  embed() 里对 pos≥seg_len 的 token 加 seg_emb[1]（前 256 = seg 0，后 256 = seg 1）。
- `ar_gpu_train.py`：环境变量 `VID_SEG_EMB=1` → `cfg.seg_emb=True; cfg.seg_len=cond_len`。
- 冒烟通过（forward ok, params 2,439,360 = 原来 2,435,952 + 384）。
- 新任务 `vid_ar_g16_all78_seg`，from scratch 3000 步，out `_vid_ar_g16_all78_seg.out`。


## 2026-12-16 10:20 · seg_emb 跑完 —— 没帮上忙

| ckpt | val CE | top-1 | same | changed |
|---|---|---|---|---|
| 1000 | 4.495 | 0.1138 | 0.156 | 0.060 |
| 2000 | 4.819 | 0.1383 | 0.189 | 0.074 |
| 3000 | 4.939 | 0.1455 | 0.200 | 0.076 |

对比无 seg_emb 的 all78：4.338 / 4.322 / 4.435，top-1 0.132 / 0.162 / 0.168 —— **seg_emb 反而略差**。
⇒ 「缺帧号」不是主因（至少这一个随手加的嵌入没解决）。

**下一个：从头训 10000 步**（warmup 300、其余同）；任务 `vid_ar_g16_all78_long`，10:22 起，约 3.4h → ~13:55 完。
watcher9 会在结束时评 ckpt 1000/2000/3000/5000/7000/10000。


## 2026-12-16 15:22 · 10000 步长跑：watcher 超时，训练其实 13:47 就停了（step 7250）

任务 LastTaskResult = 0xFFFFFFFF，无 traceback；out 最后写在 13:47:58。ckpt 1000–7000 在盘上。
也不重要了 —— 曲线已经说明问题：

| step | VAL ce | top-1 |
|---|---|---|
| 1000 | **4.327** | **0.1218** (same .167, changed .0645) |
| 2000 | 4.422 | |
| 3000 | 5.225 | |
| 4000 | 6.994 | |
| 5000 | 9.608 | |
| 6000 | 13.614 | |
| 7000 | 19.245 | |

**1000 步之后就开始过拟合**（val CE 4.33→19.2，train loss 掉到 0.24）。
⇒ 「训久一点」也否掉。长跑最好也只是 4.327 nats / top-1 0.1218，与之前最好（4.322 / 0.1617）持平。

**视频时序 AR 至今全部失败的总结**（都是同一 val：all78 val 240 对，拷贝基线 0.5587，查表 2.46 nats）：
plain 4.32 / 续训 5-7（过拟合）/ SAME 2.67（恒 SAME）/ SAME 加权 2.92 / seg_emb 4.50 / 长跑 4.33。
**没有一轮 top-1 超过 0.5587 的拷贝基线**。


## 2026-12-16 16:30 · 更正 seg_emb 的评估（之前评错了）+ 变化门控头开跑

### ⚠️ 更正：seg_emb 那组数是错的

eval 脚本重建 cfg 时只保留 dataclass fields → 把动态加的 `seg_emb/seg_len` 丢了 → 评的是【没有 seg_emb 的模型】
（load_state_dict strict=False 下 unexp 被默默吞掉）。**修**：`_vid_eval*.py` 现在把非 field 的属性 setattr 回去。

修后 seg_emb 的真实数（与训练日志的 VAL 吻合）：

| ckpt | val CE | top-1 |
|---|---|---|
| 1000 | 4.3239 | 0.1241 |
| 2000 | 4.3440 | 0.1565 |
| 3000 | 4.4021 | 0.1608 |

对比 plain all78（4.338/4.322/4.435，top-1 0.132/0.162/0.168）→ **基本持平**，仍然没有帮上忙。结论不变。

### 变化门控头（最后一个未试项）

- `small_image_model_v2.py`：`cfg.change_head` → `change_head = nn.Linear(d,1)`；forward_logits 里
  `self.last_change_logits = change_head(x).squeeze(-1)`（(B,T)，位置 i 对应预测 i+1 的移位口径）。
- `ar_gpu_train.py`：`VID_CHANGE_W` → 训练 loss = CE + λ·BCE(gate, cur≠prev)，λ=1.0。
- 冒烟通过：forward ok, change (2,512), params 2,439,169（比 plain 多 1216）。
- 任务 `vid_ar_g16_all78_chg`，16:29 起，3000 步 from scratch，预计 ~17:35 完。
- 评估 `_vid_chg_eval.py`：gate BCE / gate 判别率 / 阈值扫描（τ: gate≥τ → 采纳 argmax，否则抄 prev）/ top-1。


## 2026-12-16 19:50 · 两次训练的中断原因查到了：系统低内存（java.exe 12GB）

Windows System 事件 **2004 (Resource-Exhaustion-Detector)**：

- 13:48:58 — java.exe (22904) 11797245952 B ≈ 11.8 GB + python ... → 长跑在 13:47:58 停（step 7250）
- 17:08:18 — java.exe (10048) 11797245952 B + python 1.37 GB + DSH 814 MB → chg 在 17:00 停（step 1250）

⇒ 不是代码问题，是机器内存被 java 吃满触发 low virtual memory。现在无 java.exe（javaw 1.2 GB，free 2.2 GB）。
（提醒：如果那时在开 Minecraft 之类的 java 游戏，它会把训练带走。）

### 变化门控 · step 1000 的评估（_vid_chg_eval.py）

- val CE **4.31225**（目前最好，略优于 plain 4.322）；argmax top-1 0.1245
- gate BCE 0.6814；**gate 判别准确率 0.5747**（真 changed 占比 0.4413 → 只比"恒说改"好一点点）
- gate>0 在 changed 位 0.7774、same 位 0.5854 → 几乎分不开
- 阈值扫描：τ=0 → 0.2771；τ=1 → 0.5290；τ=2 → 0.5587（只改口 7 次）
  **最佳 0.5587 = +0.0000 vs 拷贝**

### 续训

已从 chg\ckpt_1000.pt 再跑 2000 步（累计 3000）：`vid_ar_g16_all78_chg2`，19:50 起，~20:35 完。
顺带修了 resume 路径的 cfg 重建（原来同样会把 change_head 丢掉；现在 setattr 回去，
日志 missing=0 unexpected=0 ✓）。


## 2026-12-16 21:10 · 变化门控续训跑完（chg2）—— 也没救回来

| ckpt | val CE | argmax top-1 | gate BCE | gate 判别准确率 | 阈值扫描最佳 |
|---|---|---|---|---|---|
| 1000（累计 2000） | 4.3526 | 0.1735 | 0.6640 | 0.6174 | 0.5587 (+0.0000) |
| 2000（累计 3000） | 4.6725 | **0.1777** | 0.6694 | 0.6198 | 0.5587 (+0.0000) |

gate 判别从 0.5747 → 0.6198（有进步，但真 changed 位 gate>0 只有 0.63-0.68，same 位 0.39-0.43，
用起来一改就错）。**阈值扫描永远停在拷贝基线 0.5587**。

### 视频时序 AR 最终账（2026-12-15 ~ 16）

| 尝试 | 最好 val CE | 最好 top-1 |
|---|---|---|
| 小数据 plain (16 clips, val copy 0.7113) | 4.554 | 0.3406 |
| 小数据 续训 | 26.46 | 0.3101 |
| 小数据 SAME token | 2.141 | 0.7082 |
| all78 plain | 4.322 | 0.1617 |
| all78 续训 | 5.098 | 0.1790 |
| all78 SAME | 2.666 | 0.5588 |
| all78 SAME 加权 | 2.921 | 0.5144 |
| all78 seg_emb（更正后） | 4.324 | 0.1608 |
| all78 长跑 10000 | 4.327 | 0.1218 |
| all78 变化门控（chg + chg2） | 4.312 | 0.1777 |
| **拷贝基线** | — | **0.5587** |
| **查表 P(cur\|prev 同位置)** | **2.461** | 0.5587 |

**十轮，没有一轮 top-1 超过拷贝基线 0.5587；模型 CE ~4.3 也远不如查表 2.461。**


## 2026-12-17 · 读了 Weight-Space Programming 后：撬开 AR 的脑子（条件带消融）

论文/博文在 `D:\work\research\weight_space_programming\`（mit_blog.html/txt、2612.07194 批驳、
2611.21449 复现，均含 .txt 抽取版）。

**探测** `_vid_ar_probe.py` 对 all78 最好的 plain ckpt（ckpt_2000, val CE 4.3221, top-1 0.1617）：

| variant | val CE | top-1 |
|---|---|---|
| normal | 4.3221 | 0.1617 |
| cond_shuf（换同一 val 集里别的样本的 prev） | 4.3474 | 0.1580 |
| cond_posshuf（行内打乱 prev 的 256 个位置） | 4.5176 | 0.1396 |
| cond_rand（换成 train 里随机一个 prev） | 5.5964 | 0.0938 |
| cond_zero | 5.7768 | 0.0728 |
| no_cond_only_cur（cond 直接填 cur 自己） | 4.3352 | 0.1612 |

**结论：模型根本没在用「上一帧」做 token 级拷贝。**
- 换成别的 val 样本的 prev：CE 只差 0.025（几乎无感）
- 把 cur 自己当 cond：4.335 ≈ normal 4.322 → 有它没它一样
- 但换 train 的 prev / 全零 → 5.6~5.8 大崩；行内打乱位置 → 4.52 小崩
⇒ 模型把 cond 当**粗粒度风格/分布信号**（画面大概长啥样），不是当记忆来抄。
这解释了它为什么永远输给拷贝基线（0.5587）：它从未学过「同位对上帧」。

（这就是「撬开脑子看哪坏了」的答案：坏的不是容量，是条件信号没有被用作 copy——下一步可试
"copy hint"：把 prev 的 token embedding 直接加到同位 target embedding 上，让抄变得容易学。）


## 2026-12-17 16:00 · copy hint 开跑（修「cond 只当风格用」）

按消融结论做了 copy hint：`small_image_model_v2.py` 的 embed() 里
`x[:, K:] += token_emb(tokens[:, :K])`（把上一帧同位 token 的 embedding 加到目标段；
复用同一个 token_emb 表，无新参数）。开：`VID_COPY_HINT=1` → cfg.copy_hint/copy_len。
冒烟：forward ok，改 prev → logits max diff 3.94（hint 生效）。

任务 `vid_ar_g16_all78_hint`，15:59 起，from scratch 3000 步（其余设置同 plain all78），
预计 ~17:05 完；watcher12 自动评 ckpt_1000/2000/3000。


## 2026-12-17 16:35 · 两张图对比（copy-hint ckpt vs 成绩最好 ckpt）

- copy-hint: `_vid_ar_g16_all78_hint\ckpt_1000.pt`（val CE 4.4705，top-1 0.1155，已早停）
- 成绩最好（top-1）: `_vid_ar_g16_all78_chg2\ckpt_2000.pt`（top-1 0.1777）
- 输入同一 val 对：`data[930]`（clip 62 的 t0→t1）；greedy 256 token（无 KV cache，整段前向），
  VQ k256 解码 → `D:\work\_vid_gen_compare.png`（prev | real next | hint | best）
- 生成时把 copy_hint 的 embed 推广到部分序列（T>ck，hint 取前 T-ck 个）——否则 KV-cache 路径 T=1 不触发 hint。

| | gen==prev | gen==cur | PSNR vs real |
|---|---|---|---|
| hint ckpt_1000 | 0.168 | 0.176 | 14.68 dB |
| best chg2_2000 | 0.184 | 0.195 | 15.17 dB |
| (参照) copy prev | — | 0.656 for this pair | 24.91 dB |

两张都是糊成一团的色块，两张都远不如直接抄 prev（24.91 dB）。
