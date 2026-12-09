# Shale

**专为老旧与高性价比 NVIDIA GPU 打造的极限大模型推理引擎，首发全面榨干 NVIDIA Turing (`sm_75`) 架构硅片算力。**

> **上游致谢与开源协议**：**Shale** 基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)**（VecSzn 及 PolyStrata 贡献者）与 **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 及 Strata 贡献者）深度分叉构建，完整保留上游全部 Git 提交历史与原始 MIT [`LICENSE`](./LICENSE)。

[English README (`README.md`)](./README.md) · [硬件配置预设 (`presets/`)](./presets/README.md) · [可复现质量审计与性能剖析 (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` 硅片原型 (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## 核心战绩 — 单张魔改 RTX 2080 Ti 22GB (`sm_75`) @ 524K 上下文

- **实测平台**：单张魔改 **NVIDIA RTX 2080 Ti 22GB**（`TU102`，Turing `sm_75`，68 SM，352-bit GDDR6 **616 GB/s**，单块最大动态共享内存 64 KiB，无 `cp.async`、无原生 BF16/FP8）+ Intel Xeon E5-2698B v3（2014 年 Haswell-EP）+ PCIe 3.0。
- **测试模型**：`Qwen4-35B-A3B`（`IQ3_S`，40 Trunk 层 [30 GDN + 10 QSA] + 1 MTP 层，256 路由专家 / 8 激活，**`10,496 / 10,496` 全专家 100% 常驻 VRAM，0 溢出**，**524,288 上下文**［32K 显存热环 `q8_0` KV + 524K 锁页内存冷环］）。
- **全核零寄存器溢出**：Shale 所有新增与改写 CUDA 核均经 `cuobjdump -res-usage` 硬检满足 **`STACK == 0 && LOCAL == 0`**。

### 单卡完整性能演进表（Commit 8 → Commit 15 · `Shale v0.2`）

> **严谨复现口径**：所有 **纯软件** 行严格使用同一份封存的 pre-Dec-7 `IQ3_S` GGUF 与一致参数（`--kv q8_0 --kv-resident 32768 --max-context 524288 --prompt-batch 2048 --lookup 3 --window 8 --vram-pool --expert-swaps 0 --cpu-share 0 --temperature 0 --seed 0 --draft-vocab-file qwen4-draft-98304.bin`）。官方 1207 新 MTP 侧载权重（`qwen4-mtp-1207.gguf`，464 MiB 经 `--draft-model` 挂载，零修改主 GGUF）单独分列，绝不混报。

| 里程碑 / 版本 | 权重口径 | 4K / 16K Prefill (tok/s) | `code_fix128` (`T0`) 热态 `--serve` (中位 / 峰值) | `realdocs code_fix` (`T1`, 512 tok) | `realdocs zh_qa` (`T1`, 256 tok) | 峰值 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Commit 8** (`fbefc8f51`, Q4_0 草稿头) | 纯软件 | `~1,567` / — | `~195` (CLI) | — | — | `19.24 GiB` |
| **Commit 9** (`75e4d83b9`, `sm_75` FP16 GDN TC) | 纯软件 | `2,375.5` / `2,369.1` | `198.27` (CLI) | `160.84` (CLI) | `133.81` (CLI) | `19.24 GiB` |
| **Commit 10** (`e8f43380e`, 全 Trunk CUDA Graph) | 纯软件 | `~2,375` / `~2,369` | `226.83` 中位 | — | — | `< 19.3 GiB` |
| **Commit 11** (`e94558f01`, 无冲突 INT8 TC 稠密/GR) | 纯软件 | `2,371.1` / `2,398.9` | `254.12` / `273.56` | `181.03` (CLI) | `148.23` (CLI) | `18.96 GiB` |
| **Commit 12** (`b6911b4e8`, `IQ3_S` MoE INT8 TC + K-Split) | 纯软件 | `2,365.5` / `2,373.1` | `288.42–295.89` / `297.19` | `205.33` | `162.90` | `18.91 GiB` |
| **v0.1 · Commit 13** (`9dc8233b0`, 精确 Split-3/3 LM Head) | 纯软件 | `2,331.6` / `2,404.1` | `299.07` / `303.89` | `192.44` *(较 C12 +2.7%)* | — | `19.23 GiB` |
| **v0.1 · Commit 13 + 1207 MTP** (`shale-v0.1-frozen`) | + 1207 MTP | `2,331.6` / `2,404.1` | `326.53` / `338.53` | `236.89` / `239.32` | `191.57` / `201.57` | `19.23 GiB` |
| **v0.2 · Commit 14+15** (`shale-v0.2-release`) | **纯软件** | **`2,472.5` / `2,543.9`** *(峰 `2,523`/`2,553`)* | **`300.95` / `302.02`** *(3/3 全破 300)* | — | — | **`19.21 GiB`** |
| **v0.2 · Commit 14+15 + 1207 MTP** | **+ 1207 MTP** | **`2,472.5` / `2,543.9`** *(峰 `2,523`/`2,553`)* | **`342.78` / `343.99`** (**`2.91 ms/tok`**) | **`242.43` / `257.44`** | **`205.50` / `208.11`** | **`19.19–19.21 GiB`** |

---

## 四维端到端质量审计（`Shale` vs C9 前黄金基线）

全部审计脚本已脱敏收入 [`benchmarks/shale_v02/`](./benchmarks/shale_v02/README.md)，欢迎任何开发者独立复现。

| 审计维度 | 测试方法 | 基线（C9 前 `T0`） | 满血 `Shale`（`v0.1` / `v0.2`） | 判定 |
| :--- | :--- | :---: | :---: | :---: |
| **0. 回退与单步逐字节等价** | Tier A 3/3（`--lookup 0 --no-draft, GDN_TURING=0`）+ 全开关关闭 512 步对拍 | 3/3 SHA · `KLD=0` | **3/3 逐字节匹配** · **`512/512`（`KLD=0.000e+00`）** | **0-ULP 通过** |
| **1. Teacher-Forced PPL 与 KLD**（[`audit1_ppl_kld.py`](./benchmarks/shale_v02/audit1_ppl_kld.py)） | 2,048 token 混合英/CUDA/中文 Prefill（触发 `GDN_TURING=1`）+ 512 token 续写 | PPL `5.9294` · GT Top-1 `56.64%` | PPL `5.9889`（`+1.00%`）· **GT Top-1 `57.42%`（`+0.78%`）** · P50 KLD `9.43e-3` | **无损通过** |
| **2. M3 剪枝 LM Head 千级 Token 零漏检** | `M=8` 投机验证，10 类多样化提示词 × 256 token（`M3=1` vs `M3=0`） | — | **`2,560 / 2,560` token（`100.00%`）逐字完全一致**（0 次误剪 argmax） | **0-ULP 通过** |
| **3. 20 题客观能力小考**（[`audit3_exam_20.py`](./benchmarks/shale_v02/audit3_exam_20.py)） | 10 道 Python 自动单元测试编程题 + 10 道精确数值数学/逻辑题（`temp=0`）+ 5 题 `temp=0.7` | `20 / 20` | **`20 / 20`**（`v0.1` & `v0.2`，编程 `10/10` + 数学 `10/10`）+ **`5 / 5`**（`temp=0.7`） | **通过** |
| **4. 39K 跨 32K 热区边界 NIAH**（[`audit4_niah_38k.py`](./benchmarks/shale_v02/audit4_niah_38k.py)） | `39,164` token 跨越 `32,768` 显存热环触发 Lazy KV Mirror 刷写与内存流式（埋针 2K / 20K / 35K） | — | **`4 / 4`（100%）精准召回** · `19.16 GiB` 显存 · `10,496/10,496` 专家常驻 · `0` CUDA 错误 | **通过** |

---

## 快速编译与运行（`sm_75` Turing）

### 1. 编译
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. 运行（单卡魔改 RTX 2080 Ti 22GB 预设）
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-98304.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # 可选

./presets/rtx2080ti-22gb-mod.sh --prompt "用 CUDA 写一个 warp 级归约内核。" --max-new 256
```

更多显存档位预设（**22GB 魔改 2080 Ti 实测配置**、**16GB Tesla T4** 与 **11GB 2080 Ti** 显存预算参考预设）及全部可独立开关的环境变量说明详见 [`presets/README.md`](./presets/README.md)。

---

## 致谢与协议

- 本项目基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** 与 **[Strata](https://github.com/Niko1221/Strata)** 打造，量化基础来自 GGML。
- 采用 MIT 开源协议，详见根目录 [`LICENSE`](./LICENSE)。
