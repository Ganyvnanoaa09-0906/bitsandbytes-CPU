# 核显常驻训练：结论与边界（dev13 技术总结）

> 一句话：**在 GEMM/注意力主导的负载上，这台 6 CU 的核显比 6 线程 CPU 快 3.09×；
> 在卷积主导的负载上，它慢 1.1–20×。** 这不是硬件强弱问题，是算术强度问题。

本文汇总 2026-11-17 ~ 11-23 这一轮实验的**可复现结论**，详细推导在
`D:\work\research\CPU_FORGE_TECHNICAL_REPORT.md` 的 A.17.x 各节。
所有数字都来自本机实测，且经过重复测量（本机单次测量噪声 ±1.3%）。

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

## 2. 结论一：哪些负载核显赢，哪些输

### 2.1 纯算力利用率（同一块卡，换负载）

| 负载 | 实测 | 占峰值 |
|---|---|---|
| 纯 GEMM 2048³ / 2048×2048×4096 | **779 GFLOPS** | **34%** |
| 稠密 MLP 前向（2 GEMM）| 618 | 27% |
| 稠密 MLP 反向（3 GEMM）| 659 | 29% |
| 卷积前向 320→320 @32² | 282 | 12% |
| 卷积反向 同上 | 359 | 16% |
| **AR 训练一步**（含注意力/norm/Adam）| **274→323** | **12→14%** |

**读法**：同一硬件，GEMM/MLP 型负载的利用率是 AR 那种注意力型负载的 **2.3–2.8 倍**。
"12% 利用率"是**特定模型**的结论，不是硬件上限。

### 2.2 端到端：AR 训练步 vs CPU

| 后端 | 每步（30.5M AR，T=1024，B=2）| 有效算力 |
|---|---|---|
| **核显（fp16 常驻 + 分块注意力）** | **1.160 s** | ~323 GFLOPS |
| CPU（torch fp32，6 线程，同权重同形状）| **3.581 s** | 105 GFLOPS |
| | **核显 3.09× 快** | |

### 2.3 端到端：卷积训练 vs CPU

| 形状 | CPU | 核显 | 比值 | 核显/CPU 算力 |
|---|---|---|---|---|
| 320→320 @32²×B2 | 33.7 ms | 37.5 ms | **1.11× 慢** | 302 / 336 |
| 320→320 @32²×B8 | 106.5 | 252.4 | **2.37× 慢** | 179 / 426 |
| 128→128 @64²×B4 | 38.0 | 182.7 | **4.80× 慢** | 79 / 381 |
| 64→64 @64²×B4 | 12.3 | 88.2 | **7.18× 慢** | 41 / 295 |
| **64→3 @64²×B4** | 3.5 | 71.0 | **20.1× 慢** | **2** / 48 |

**为什么**：CPU 侧是 MKL-DNN 的 **Winograd** 卷积；我们核显侧是 **im2col + CLBlast**。
通道越少、系数 K=C·9 越小，skinny GEMM + 反向 col2im 的访存放大越致命。
⇒ 结论是"**GEMM 比 GEMM 快**"，不是"GPU 比 CPU 快"。

### 2.4 选型规则

```
算术强度高（大 GEMM / 注意力 / 高通道低分辨率）→ 核显
算术强度低（conv_out、VAE 解码、低通道大分辨率、逐元素链）→ CPU
```
这与 A.17.9 的算术强度窗口、A.17.10 的"分层挑选 0.82×"一致。

---

## 3. 结论二：整套工程是怎么搭起来的

| 层 | 做法 | 关键约束（都是实测撞出来的）|
|---|---|---|
| 内存 | 共享 arena，分块 `min(arena, 3900 MB, 0.9×max_alloc)`，显式 `release` + best-fit 复用 | max_alloc 只有 4.74 GB，且与系统共享 |
| 权重 | fp16 常驻 device，fp32 master + Adam 状态 | 一次性上传 1.7 GB ≈ 4.4 s，必须缓存 |
| 打包 | 每层一个 OpenCL context | gfx90c 驱动：单 context 内**大小混杂的 buffer >~130 个会静默踩内存** |
| 缓冲生命周期 | `begin_session()/end_session(keep=)` 每轮归还 | 否则第二次 forward 直接被驱动杀进程 |
| 注意力 | 分块（flash 式）：S 不落盘、softmax 融进 GEMM | **32 KB 片上预算 ⇒ 只能 64×64 分块**；local 数组必须**转置布局**（行主序 16 路 bank 冲突，慢 1.7×）|
| 同步 | 阶段边界每 2 段 `finish()` | Windows WDDM 看门狗（默认 2 s）会重置 GPU，连带打崩桌面程序 |

### 3.1 分块注意力的实测

一层（B=2, T=1024, HD=64, BH=16）：

| 实现 | 耗时 | 效率 |
|---|---|---|
| `flash_fwd`（S+softmax+PV）| **9.47 ms** | 227 GFLOPS |
| `dpds_dq`（dP+softmax+dQ）| 10.21 ms | 210 GFLOPS |
| `dkdv`（dV=PᵀdO）| 4.98 ms | 216 GFLOPS |
| `dkdv`（dK=dSᵀQ）| 4.21 ms | 255 GFLOPS |

对照旧 8-kernel 路径：前向 12.98 → 9.47（1.37×）、反向 28.64 → 19.41（1.48×），
**合计 41.6 → 28.9 ms（1.44×）**。赢的不是 FLOPs，是**不再落盘** T×T 的 S/dP/dS（每头 33.5 MB）。

---

## 4. 结论三：踩过的真 bug（都伪装成"性能问题"或"神秘失败"）

| # | bug | 表现 | 根因 |
|---|---|---|---|
| 1 | 时间步被转 fp16 | 整链输出全错（rel 1.78）| `sinusoidal` 内核按 `float*` 读，上传助手统一转 fp16 |
| 2 | 逐头拷贝后缺 `finish()` | 多头注意力**全零** | pyopencl 拷贝 + CLBlast launch 混用时 in-order 队列不够 |
| 3 | 缓冲不归还 | 第二次 forward **进程被驱动杀掉**（无 traceback）| 一轮结束仍占 2.9 GB |
| 4 | softmax 并行度 1/256 | 自注意力吃掉 63% 时间 | 一行一个 work-item，Tk=4096 时每线程串行走两遍 |
| 5 | WDDM 看门狗 | Unity/explorer 崩、OpenCL 卡死 | 长提交被判"GPU 无响应"，驱动重置 |

**诊断口诀**：
- 进程静默 exit 1 → 先看**最小 OpenCL 测试**（建 context+queue），失败就是驱动状态，不是代码；
- 插件/工具"enabled 但不工作" → 先看 `fiberPhase`（`pending` = 卡依赖，日志一句错没有）；
- 任何"变慢"结论 → **先证明 CPU 基线没动**（今天一次 30% 的"退化"就是后台进程占了 79% CPU）。

### 4.1 试过但失败的方向（不进主干，留档）

| 方向 | 结果 |
|---|---|
| Conv2d 对象缓存（复用 cols/y）| 4 次尝试全灭：`rel 0.16` / `nan`。最小实验证明对象复用本身安全，问题在分配路径交互 |
| 自写 `sgemm_tn64`（dV/dK 用）| 返回 **NaN**，未定位；已回滚 |
| tick 节流（每 16 步自检）| A/B 无差别（±0.2%），已回滚 |

---

## 5. 复现命令

```powershell
cd D:\work\bitsandbytes-CPU
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'
$env:PYTHONPATH='D:\work\bitsandbytes-CPU\bitsandbytes;D:\work\bitsandbytes-CPU'

# 1) 训练一步的分段与总时间（默认已走分块注意力）
python -u gt1030\bench_step_breakdown.py --steps 20

# 2) 分段占比（fwd/bwd/opt 内部）
$env:AR_PROF='1'; python -u gt1030\probe_step_profile.py --steps 8 --warmup 2

# 3) CPU 同模型基线
python -u gt1030\bench_cpu_step.py --steps 10 --warmup 3

# 4) 分块注意力对拍（fp16 vs torch SDPA，含反向）
python -u gt1030\attn_flash.py --check

# 5) 不同负载的利用率（FMA / MLP / 卷积）
python -u gt1030\probe_train_workloads.py

# 6) 卷积训练 vs CPU
python -u gt1030\bench_conv_train.py

# 7) 驱动/换机后的原语巡检（一分钟）
python -u gt1030\check_opencl_suite.py

# 8) 稳定性浸泡（10 分钟，检数值漂移与内存增长）
python -u gt1030\soak_igpu.py --minutes 10
```

---

## 6. 已知限制与下一步

1. **卷积仍是 im2col** —— 要赢 CPU 必须换 **Winograd F(2×2,3×3)** 或直接卷积，这是算法问题。
2. **batch 无法放大** —— 30.5M AR 在 B=4 就要 >4.4 GB（10 层激活全留）。要放大只能上
   gradient checkpointing（重算激活）。注意：**GEMM 效率在 B≥2 已饱和**，所以放大 batch 的收益
   只在"减少 launch/同步次数"，不在 GEMM 本身。
3. **UNet 只有前向** —— `igpu_unet_full_dev` 是推理链（rel 1.23e-02），训练需要补反向。
4. **32 KB 片上预算是硬墙** —— 再大的 tile 需要多趟载入，收益要重新评估。
5. **attention bwd 的碎片已到收益边界** —— 10 个碎片 kernel 合计仅 103.5 ms/步（8.9%），
   最坏两个加起来 3.2%，低于测量噪声。

---

## 7. 一页速查

| 问题 | 答案 |
|---|---|
| 核显能训练吗？| 能，GEMM/注意力主导的模型可以 |
| 比 CPU 快多少？| **3.09×**（30.5M AR，1.160 s vs 3.581 s） |
| 卷积呢？| **慢 1.1–20×**，除非换 Winograd |
| 利用率天花板？| GEMM 34% / MLP 27–29% / 卷积 12–16% / AR 步 14% |
| 最大的坑？| WDDM 看门狗（GPU 重置）、单 context buffer 数上限、T×T 中间矩阵落盘 |
| 内存上限？| 单次分配 4.74 GB，与系统共享 6.08 GB |
