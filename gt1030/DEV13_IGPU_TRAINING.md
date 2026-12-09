# 核显常驻训练：结论与边界（dev13 技术总结）

> 一句话：**GEMM/注意力主导的负载上，这台 6 CU 核显比 6 线程 CPU 快 3.09×；
> 卷积主导的负载经 k-major 改造后从"慢 1.1–20×"变成"1.22–3.42× 提速、对 CPU 最快快 1.34×、
> 最低通道层仍慢 5.4×"。** 胜负的关键始终是**访存是否合并**，不是"GPU vs CPU"。

本文汇总 2026-11-17 ~ 11-23 的实验结论，推导细节在
`D:\work\research\CPU_FORGE_TECHNICAL_REPORT.md` 的 A.17.x 各节。所有数字均为本机实测，
且经重复测量（本机单次测量噪声 ±1.3%）。

---

## 1. 硬件与口径

| 项 | 值 |
|---|---|
| GPU | AMD Radeon(TM) Graphics · **gfx90c**（Ryzen 5 4500U，Renoir，**6 CU**）|
| 驱动 | 31.0.21925.1001（2026-05-20）· OpenCL 2.0 AMD-APP (3584.0) |
| 设备能力 | max_work_group **256** · local_mem **32 KB** · max_alloc **4.74 GB** · global 6.08 GB |
| fp16 峰值（理论） | **2.30 TFLOPS**（6 CU × 64 SP × 2 flop × 1.5 GHz，fp16 打包）|
| CPU | Ryzen 5 4500U，6 核，torch fp32，6 线程 |

---

## 2. 结论一：哪些负载核显赢

### 2.1 纯算力利用率（同一块卡，换负载）

| 负载 | 实测 | 占峰值 |
|---|---|---|
| 纯 GEMM 2048×2048×4096 | **779 GFLOPS** | **34%** |
| 稠密 MLP 前向（2 GEMM）| 618 | 27% |
| 稠密 MLP 反向（3 GEMM）| 659 | 29% |
| 卷积内部 GEMM（320→320 / 128→128）| 597 / 399 | 26% / 17% |
| AR 训练一步（含注意力/norm/Adam）| 323 | 14% |

**读法**：同一硬件，GEMM/MLP 型负载的利用率是注意力型负载的 2.3–2.8 倍。
"12% 利用率"是**特定模型**的结论，不是硬件上限。

### 2.2 端到端：AR 训练步 vs CPU

| 后端 | 每步（30.5M AR，T=1024，B=2）| 有效算力 |
|---|---|---|
| **核显（fp16 常驻 + 分块注意力）** | **1.160 s** | ~323 GFLOPS |
| CPU（torch fp32，6 线程，同权重同形状）| **3.581 s** | 105 GFLOPS |
| | **核显 3.09× 快** | |

### 2.3 端到端：卷积训练 vs CPU（k-major 改造前后）

| 形状（fwd+bwd）| 旧 im2col | **新 k-major** | 加速 | CPU | 对 CPU（前→后）|
|---|---|---|---|---|---|
| 320→320 @32²×B2 | 30.8 ms | **25.2 ms** | 1.22× | 33.7 | 慢 1.11× → **快 1.34×** |
| 128→128 @64²×B4 | 142.5 ms | **56.1 ms** | **2.54×** | 38.0 | 慢 4.80× → 慢 1.48× |
| 64→3 @64²×B4 | 64.9 ms | **19.0 ms** | **3.42×** | 3.5 | 慢 20.1× → 慢 5.4× |

**根因**：旧实现 `cols[m*K + k]` 的写按 K 步长跳、相邻 work-item 变 m ⇒ **写完全不合并**
（128→128 只有 **0.36 GB/s**，物化占该层 90% 时间），而里面的 GEMM 一直是 399–597 GFLOPS。
改成 `cols[k*M + m]`（k-major）后读写成连续，卷积变成 `y = w·colsᵀ`（`hgemm_tn`），
反向 `dcolsT = wT·dyᵀ`、`dwT = colsT·dy`、`col2im_t`。

### 2.4 选型规则

```
算术强度高（大 GEMM / 注意力 / 高通道低分辨率卷积）→ 核显
算术强度低（低通道卷积 conv_out、VAE 解码、逐元素链）→ CPU
```
与 A.17.9 的算术强度窗口、A.17.10 的"分层挑选 0.82×"一致；卷积侧的例外正是 2.3 节那张表。

---

## 3. 结论二：整套工程是怎么搭起来的

| 层 | 做法 | 关键约束（都是实测撞出来的）|
|---|---|---|
| 内存 | 共享 arena，分块 `min(arena, 3900 MB, 0.9×max_alloc)`，显式 `release` + best-fit 复用 | max_alloc 只有 4.74 GB，且与系统共享 |
| 权重 | fp16 常驻 device，fp32 master + Adam 状态 | 一次性上传 1.7 GB ≈ 4.4 s，必须缓存 |
| 打包 | 每层一个 OpenCL context | gfx90c 驱动：单 context 内**大小混杂的 buffer >~130 个会静默踩内存** |
| 缓冲生命周期 | `begin_session()/end_session(keep=)` 每轮归还 | 否则第二次 forward 直接被驱动杀进程 |
| 注意力 | 分块（flash 式）：S 不落盘、softmax 融进 GEMM | **32 KB 片上预算 ⇒ 只能 64×64 分块**；local 数组必须**转置布局**（行主序 16 路 bank 冲突，慢 1.7×）|
| 卷积 | cols **k-major**：读写成连续 | 写不合并时只有 0.36 GB/s；k-major 后物化开销降一个数量级 |
| 同步 | 阶段边界每 2 段 `finish()` | Windows WDDM 看门狗（默认 2 s）会重置 GPU，连带打崩桌面程序 |

### 3.1 分块注意力的实测（一层，B=2/T=1024/HD=64）

| 实现 | 耗时 | 效率 |
|---|---|---|
| `flash_fwd`（S+softmax+PV）| **9.47 ms** | 227 GFLOPS |
| `dpds_dq`（dP+softmax+dQ）| 10.21 ms | 210 GFLOPS |
| `dkdv`（dV=PᵀdO）| 4.98 ms | 216 GFLOPS |
| `dkdv`（dK=dSᵀQ）| 4.21 ms | 255 GFLOPS |

对照旧 8-kernel 路径：前向 12.98 → 9.47（1.37×）、反向 28.64 → 19.41（1.48×），
**合计 41.6 → 28.9 ms（1.44×）**。赢的是**不再落盘** T×T 的 S/dP/dS（每头 33.5 MB）。

---

## 4. 结论三：踩过的真 bug 与四次结论修正

### 4.1 真 bug

| # | bug | 表现 | 根因 |
|---|---|---|---|
| 1 | 时间步被转 fp16 | 整链输出全错（rel 1.78）| `sinusoidal` 内核按 `float*` 读，上传助手统一转 fp16 |
| 2 | 逐头拷贝后缺 `finish()` | 多头注意力**全零** | pyopencl 拷贝 + CLBlast launch 混用时 in-order 队列不够 |
| 3 | 缓冲不归还 | 第二次 forward **进程被驱动杀掉**（无 traceback）| 一轮结束仍占 2.9 GB |
| 4 | softmax 并行度 1/256 | 自注意力吃 63% 时间 | 一行一个 work-item |
| 5 | WDDM 看门狗 | Unity/explorer 崩、OpenCL 卡死 | 长提交被判"GPU 无响应" |

### 4.2 四次结论修正（同一件事，逐次被数据推翻）

| 轮次 | 结论 | 依据 |
|---|---|---|
| 1 | 卷积核显输 CPU 1.1–20× | 端到端 fwd+bwd 对比 |
| 2 | 该上 Winograd | 理论降乘加 2.25× |
| 3 | **不做 Winograd** | 实测算出只有 1.61×，且只对 320→320 有效；64→3 只 4 GFLOPS |
| 4 | **改 k-major 布局** | 拆账发现瓶颈是 cols 写不合并（0.36 GB/s），GEMM 本身 399–597 GFLOPS |

> 教训：**"慢"要先拆成"算"和"搬"**。四次里有三次都是先入为主地以为是"算不动"。

### 4.3 试过但失败/搁置的方向

| 方向 | 结果 |
|---|---|
| Conv2d 对象缓存 | 4 次尝试全灭（`rel 0.16` / `nan`）；最小实验证明对象复用本身安全，问题在分配路径 |
| 自写 `sgemm_tn64`（dV/dK）| 返回 NaN 未定位，已回滚（分块注意力上线后此路已不需要）|
| tick 节流 | A/B 无差别（±0.2%），已回滚 |
| 反向碎片优化 | 10 个碎片 kernel 合计 103.5 ms/步（8.9%），最坏两个加起来 3.2% < 噪声 |

---

## 5. 复现命令

```powershell
cd D:\work\bitsandbytes-CPU
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'
$env:PYTHONPATH='D:\work\bitsandbytes-CPU\bitsandbytes;D:\work\bitsandbytes-CPU'

# 1) 训练一步的分段与总时间（默认已走分块注意力）
python -u gt1030\bench_step_breakdown.py --steps 20

# 2) 分段占比
$env:AR_PROF='1'; python -u gt1030\probe_step_profile.py --steps 8 --warmup 2

# 3) CPU 同模型基线
python -u gt1030\bench_cpu_step.py --steps 10 --warmup 3

# 4) 分块注意力对拍（fp16 vs torch SDPA，含反向）
python -u gt1030\attn_flash.py --check

# 5) 不同负载的利用率
python -u gt1030\probe_train_workloads.py

# 6) 卷积：拆账 / k-major 前向 / k-major 反向
python -u gt1030\probe_conv_split.py
python -u gt1030\probe_conv_t.py
python -u gt1030\probe_conv_t_bwd.py

# 7) 卷积训练 CPU vs 核显（旧路径）
python -u gt1030\bench_conv_train.py

# 8) 驱动/换机后的原语巡检（一分钟）
python -u gt1030\check_opencl_suite.py

# 9) 稳定性浸泡（10 分钟）
python -u gt1030\soak_igpu.py --minutes 10
```

---

## 6. 已知限制与下一步

1. **低通道卷积仍慢 5.4×**（64→3）：不是访存问题，是"每层 GEMM 太小"（Ci=64/Co=3），
   只能靠**算子融合**（多层合成一次大 GEMM）解决。
2. **batch 无法放大** —— 30.5M AR 在 B=4 就要 >4.4 GB。要放大只能 gradient checkpointing；
   注意 GEMM 效率在 B≥2 已饱和，所以放大 batch 的收益只在减少 launch/同步次数。
3. **UNet 训练已跑通（小拓扑）** —— 完整拓扑（conv_in/Down/Mid(含 cross-attn)/Up+跳连/head）
   与 torch **同权重对拍 fwd 7.57e-03 / dX 7.05e-03**，逐级 ≤6e-03；40 步 SGD loss 2.05 → 1.87（−8.9%）。
   **常驻训练也成立**：device Adam + 一步一回收，68.5 ms/步、驻留量恒定 3.1 MB、300 步 loss −69.6%。
   **真实 SD 权重（bk-sdm-tiny, 323M）整网 fp32 对拍通过**：前向 **2.6e-04**、dX **1.0e-03**
   （目标是 1e-1，余量 100×）；fp16 版是 5.6e-02 / 6.4e-01 —— 所以真实模型走 fp32、小模型走 fp16。
4. **32 KB 片上预算是硬墙** —— 再大的 tile 需多趟载入，收益要重新评估。
5. **碎片已到收益边界** —— 继续抠单 kernel 不如做算子融合。

---

## 7. 一页速查

| 问题 | 答案 |
|---|---|
| 核显能训练吗？| 能，GEMM/注意力主导最好，卷积经 k-major 后也可用 |
| 比 CPU 快多少？| **AR 3.09×**；卷积 320→320 **1.34×**，128→128 慢 1.48×，64→3 慢 5.4× |
| 利用率天花板？| GEMM 34% / MLP 27–29% / 卷积内部 GEMM 17–26% / AR 步 14% |
| 最大的坑？| WDDM 看门狗、单 context buffer 数上限、**写不合并**（cols 0.36 GB/s）|
| 内存上限？| 单次分配 4.74 GB，与系统共享 6.08 GB |
| UNet 训练？| **小模型 fp16**：对拍 7.6e-03，68.5 ms/步，驻留 3.1 MB，300 步 −69.6% |
| **真实 SD UNet？** | **fp32 跑通常驻训练**：对拍 fwd 2.6e-04 / dX 1.0e-03；**1.80 s/步**，驻留 **3895 MB 恒定**，40 步 loss **−99.3%** |
| 带宽 / L3？| DRAM 平台 **~24 GB/s**；缓存可见窗口仅 **~0.5 MB**（~85 GB/s）|
| **SD1.5 同构（4 级+mid，通道减半）？** | 219.8 M；对拍 **6.9e-05 / 1.2e-04**；**1.71 s/步**；**驻留 2659 MB 恒定**；20 步 loss **−99.7%** |
| **当前最快配置？** | fp32 计算 + **halfv Adam**（m fp32 + sqrt(v) half + 下限）+ **N=2 latent 32×32**：median 4.76~4.84 s/步、**2.324 ms/像素·样本（基线 6.1×）**、峰值 ~7.5 GB、驻留 **3252 MB 恒定**、对拍 fwd 1.387e-04 / dX 8.278e-04 |
| 训练分辨率上限？ | **32×32**；64×64 需 ~7.5 GB，跨分块即 `0xC0000005` 驱动硬崩，唯一出路是注意力 tile 化（flash 式）|
| 860M 原尺寸？ | **不可行**：fp32 权重 3.44 GB + Adam 6.88 GB = 10.31 GB，单块上限 5.09 GB、可见 6.52 GB ⇒ 只能落宿主内存（本机余 ~2 GB）|
| 最值钱的一条经验？| 先把"慢"拆成"算"和"搬"再动手 |
