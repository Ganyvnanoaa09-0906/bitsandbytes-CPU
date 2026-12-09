# Termux / Android（ARM64）构建与验证

> **状态：受支持**（`0.50.2.dev15` 起在真机验证）。本页是 [QUICKSTART.md](QUICKSTART.md) §2A.2 的展开版；
> 仓库根的 `TERMUX_GUIDE.md` 记录更细的 ADB 自动化流程与历史调试过程（中文）。
> 英文版：[TERMUX_EN.md](TERMUX_EN.md)。

---

## 1. 适用设备与前提

| 项目 | 要求 |
|---|---|
| 系统 | Android 10 及以上，aarch64（`uname -m` 为 `aarch64`） |
| 终端 | [Termux](https://f-droid.org/packages/com.termux/)（F-Droid 版；Play 版已停更） |
| 工具链 | `pkg install -y clang libomp make python` |
| 磁盘 | sdist 构建 < 5 MB（`.so` 仅约 1.2 MB）；若要跑 Python 侧，PyTorch 社区移植另需约 266 MB |
| 内存 | 构建 < 1 GB |

**为什么需要专用脚本**：Termux 与普通 Linux 有四处实际差异 —— 编译器是 `clang++`（没有 `g++`）、
OpenMP 要单独 `pkg install libomp`、`-mcpu=native` 在 Android clang 上行为不稳、磁盘/内存小。

---

## 2. 构建

```bash
pkg install -y clang libomp make python
cd ~/bitsandbytes

bash build_termux.sh               # -> bitsandbytes/libbitsandbytes_cpu.so
bash build_termux.sh --selftest    # 额外编译并运行无 torch 的 C 层自检（推荐）
bash build_termux.sh --no-openmp   # libomp 装不上时强制单线程
```

脚本会：探测编译器 → 试编译决定是否启用 `-mcpu=native` → 探测 OpenMP → 编译 `.so` →
抽查必需导出符号（缺失即 `exit 1`）→ 可选运行 C 层自检。

---

## 3. 真机验证矩阵（dev15）

| 项目 | 实测值 |
|---|---|
| 设备 | HUAWEI nova 5i Pro（SPN-AL00，SoC "orlando" = Kirin 810，8 核，7.9 GB RAM） |
| 系统 / 工具链 | Android 10 / Termux clang **21.1.8**（target `aarch64-unknown-linux-android24`） |
| 编译器能力探测 | `-mcpu=native` 通过；OpenMP（libomp）可用 |
| 产物 | `bitsandbytes/libbitsandbytes_cpu.so` **1.2 MB** |
| 导出符号 | 5/5 必需符号存在；CPU 相关符号**总数 24** |
| C 层自检 | **9/9 PASS** |

九项自检内容（与 `build_linux.sh` 同一套判据）：

```
[PASS] quantize_blockwise 8bit 往返误差 <0.6%
[PASS] gemm_8bit 前向误差 <1%
[PASS] gemv_4bit nf4 输出有限且非全零
[PASS] AdamW8bit 单步更新有限且有效
[PASS] 向量分派(bs=64)与标量(bs=32)结果逐位一致
[PASS] 3-bit dequant 向量路径与标量参考一致
[PASS] 2-bit dequant 向量路径与标量参考一致
[PASS] transposed fused 3-bit GEMM 与标量参考一致
[PASS] fused 3-bit dequant+GEMM 与标量参考一致
```

> 自检项在 dev15 由 5 项扩到 9 项。之前 5 项**不能**证明向量路径正确：前 4 项在 ARM64 上
> 都会跳过 NEON 分派（分派条件是 `n % blocksize == 0 && blocksize % 16 == 0`），第 5 项才是
> 与架构无关的"向量路径 == 标量路径"逐位判据。**Android 上没有内核被裁剪或 stub 掉**。

---

## 4. Python 侧的两个约束

1. **没有官方 aarch64 PyTorch wheel**。社区移植版 2.11.0 可用（约 35 MB 下载 / 约 266 MB 安装）。
2. **OpenMP 冲突**：`build_termux.sh` 把 libomp **静态链接**进 `.so`，而 PyTorch 自带另一份
   OpenMP ⇒ 同一进程里加载两者会触发 OpenMP `Error #15` 直接 abort。
   解决：**分进程** —— 一个进程只加载 `.so` 跑内核检查，另一个只 `import torch`
   （参考 `termux_check.py` / `torch_part.py`）。

> `KMP_DUPLICATE_LIB_OK=TRUE` 能压掉这个 abort，但 OpenMP 文档明确允许它带来**静默的错误结果**。
> 数值正确性测试**不得**在该开关下运行。

---

## 5. 性能实测：不要指望手机训练

在 Termux（proot Ubuntu + conda Python 3.12 + PyTorch 2.6.0+cpu）里实测：

| 项目 | 数值 |
|---|---|
| 5.15M 参数 AR 小模型，batch 32 | **0.302 步/s（3.31 s/步）** |
| 对照：6 核 x86-64 笔记本同模型 | 1.005 s/步 ⇒ 手机约为其 **0.30 倍** |
| 线程数 2 / 4 / 6 / 8 | 0.295~0.299 步/s（**无差别**） |

线程数无差别说明瓶颈不在 CPU 并行度（大核少 + 调度限制），加上散热/闪存寿命/SoC 虚焊风险，
**结论是：手机适合验证与轻量推理，不适合作为训练算力**。详见 [QUICKSTART.md](QUICKSTART.md) §2A.2
的风险声明。

---

## 6. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| `g++: command not found` | Termux 没有 g++，用脚本默认的 `clang++` |
| 链接期 `-fopenmp` 报错 | 没装 libomp：`pkg install libomp`，或加 `--no-openmp` |
| `-mcpu=native` 编译失败 | 脚本已自动回退；也可手动指定保守标志 |
| 磁盘不足（< 1.2 GB） | 只构建 `.so`（不需要 PyTorch）；清理 pip 缓存 `rm -rf ~/.cache/pip` |
| Termux 被系统杀掉 | 开启 Termux 的 wake-lock 并保持前台；构建期间不要锁屏休眠 |
| 同进程 `Error #15` | 分进程跑（见 §4） |

---

## 7. 自动化（从 PC 驱动手机）

仓库根的 `termux_adb_test.ps1` 支持：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\work\termux_adb_test.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File D:\work\termux_adb_test.ps1 -ProbeOnly
```

流程：`adb` 连接 → 校验 Termux 环境 → 推送源码 → 设备侧编译 → 校验文件大小一致 → 跑自检 →
把日志与 `.so` 拉回。细节与历史问题见 `TERMUX_GUIDE.md`。
