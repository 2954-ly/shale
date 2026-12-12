# Shale（页岩引擎 · v0.3.5）

**专为老旧与高性价比 NVIDIA GPU 打造的极限大模型推理引擎，将 NVIDIA Turing (`sm_75`) 架构硅片算力压榨至寄存器与 SASS 指令级。**

> **上游致谢与开源协议**：**Shale** 基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)**（VecSzn 及 PolyStrata 贡献者）与 **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 及 Strata 贡献者）深度分叉构建，完整保留上游全部 Git 提交历史与原始 MIT [`LICENSE`](./LICENSE)。

[English README (`README.md`)](./README.md) · [硬件配置预设 (`presets/`)](./presets/README.md) · [131K 双语草稿词表脚本 (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [可复现质量审计与性能剖析 (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` 硅片原型 (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## 核心战绩 — 单张魔改 RTX 2080 Ti 22GB (`sm_75`, 320W) · `Qwen4-35B-A3B`

- **实测平台**：单张魔改 **NVIDIA RTX 2080 Ti 22GB**（`TU102`，Turing `sm_75`，68 SM，352-bit GDDR6 **616 GB/s**，320W 功耗墙，单块最大动态共享内存 64 KiB，无 `cp.async`、无原生 BF16/FP8）+ Intel Xeon E5-2698B v3（2014 年 Haswell-EP）+ 128 GB DDR3 + PCIe 3.0。
- **测试模型与显存占用**：`Qwen4-35B-A3B`（`SC117` 权重级去拒绝 `GSQ-RCO IQ3_XXS`，40 Trunk 层 [30 GDN + 10 QSA] + 1 MTP 侧载层 `qwen4-mtp-1207.gguf`，256 路由专家 / 8 激活），**`10,496 / 10,496` 全专家 100% 常驻显存**（`0` CPU 溢出），**`128K` 纯显存热环（`--kv-resident 131072`）+ `512K` UVA 混合环（`--max-context 524288`）**，稳态峰值显存 **`18.85 GiB`**。

| 实测场景（`Shale v0.3.5`，单张魔改 RTX 2080 Ti 22GB，320W） | 采样 / 口径 | 实测吞吐与结果 |
| :--- | :---: | :--- |
| **实机复杂任务（1.0× 实时）** | `T=0.7, top_p=0.9` | **`240.1 tok/s`**（`21,329 tokens / 89 s`），一次性生成 **55.6 KB** 单文件 Three.js 3D 鹈鹕，`10,496/10,496` 全专家常驻显存，稳态峰值 **`18.85 GiB`** |
| **16K 冷预填充（`code16k`）** | `cached=0`, 16,384 tok | **`2,819.5 tok/s`**（`5.81 s` 吃完 16,384 tokens） |
| **双语长创作** | `T=0.7`，`131K` 双语草稿词表 | 中文 `ZH_2048` **`228.2 tok/s`** · 英文 `EN_2048` **`236.8 tok/s`** |
| **代码续写** | `T=0` | `cf128` **`362.3 tok/s`** · `code4k` **`437.3 tok/s`** · `code16k` **`466.9 tok/s`** |
| **超长上下文（`128K` 热环 → `512K` UVA）** | `STRATA_UVA_QSA=1`, `STRATA_QSA_INDEX_OPT=1` | **`128K` 纯显存热环 + `512K` UVA 混合环**全程零掉图零悬崖；Turing `MATCH.ANY` QSA Indexer **`2.09×`** 提速（`2.233 → 1.070 ms/r`） |

---

## 版本演进表（`v0.1` → `v0.3.5`）

> **严谨口径**：`v0.1`–`v0.3.1` 演进基线采用封存 `Qwen4-35B-A3B`（`IQ3_S`），纯软件与 `+1207 MTP` 严格分列；`v0.3.3`–`v0.3.5` 借助通用 `5×5` 持久化 `IQ2/IQ3` MoE 与 `128K` 纯显存热环，单卡 `18.85 GiB` 稳态显存即可运行 `SC117` 去拒绝 `IQ3_XXS` + `1207 MTP` + `qwen4-draft-131072-enzh.bin`。

| 版本 / 标签 | 核心 Turing (`sm_75`) 架构突破 | 实测里程碑 |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core（`2.95×`）、全 Trunk 40 层 Decode CUDA Graph、无 Bank 冲突 128 线程 `m8n8k16` INT8 TC 稠密/GR 与 `IQ3_S` MoE、0-ULP 精确 Split-3/3 剪枝 LM Head（`T=0`）。 | 纯软件 `299.1 tok/s`（`+MTP` `326.5 / 338.5 tok/s` `cf128`）；峰值 `19.23 GiB`。 |
| **`v0.2`** (`shale-v0.2-release`, C14–C15) | Turing 64 KiB SMEM 紧缩（修复 `+640 B` 溢出，解锁 `Q4_K/Q5_K` `NJ=8 / 512 th` Prefill）、Decode 胶水核融合（`route_and_group`、`q4_gr_norm_v4`、`combine_v4`）与 `float4` 向量化。 | 16K Prefill **`2,543.9 tok/s`**；`cf128` 纯软件 **`301.0`** / `+MTP` **`342.8 tok/s`**；`19.19–19.21 GiB`。 |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` 持久化 MoE 巨核（`Arch 1+2`）；`sm_75` INT8-TC Flash-Decode 与 FP16-TC FlashAttention（`Arch 4/4B`）；1-Step MTP CUDA Graph 与动态窗口（`Arch 3`）；`0 B` 填充 Dense/`Q8_0` 双平面 SoA + 全词表 GPU `T>0` 采样消灭 320 MB D2H（`Arch 5`）。 | 16K Prefill **`2,891.8 tok/s`**；`cf128` **`403.3 tok/s`**（`+MTP`）；D2H 直降 **`-99.69%`**（`320.8 → 0.99 MB`）；`18.40 GiB`。 |
| **`v0.3.1`** (`shale-v0.3.1-longctx`, `9ab94451f`) | **UVA 512K 混合热冷环 QSA**（`STRATA_UVA_QSA=1`，`0 B` 额外显存，`0→512K` 全程不掉 CUDA Graph）+ 持久化 MoE 解耦（解锁 `blk.40` MTP 融合）。 | 彻底消灭跨环 **`3.41×`** 解码悬崖与 **`8.25×`** 增量预填充悬崖（`0 MB/r` PCIe H2D）。 |
| **`v0.3.3`** (`shale-v0.3.3-release`, `2abbc54b7`) | **5×5 通用持久化 `IQ2/IQ3` 跨格式 MoE 分发**（补齐全部 25 组 `(gu, d)` 组合），持久化 MoE 覆盖率由 `37/40` 提至 **`39/40` 层（`97.5%`）** + **`128K` 纯显存热环**（`--kv-resident 131072`）。 | `10,496/10,496` 全专家常驻 + `128K` 纯显存热环稳态仅 **`18.48 GiB`**。 |
| **`v0.3.4`** (`shale-v0.3.4-release`, `fefd2dff7`) | **`99.61%` Verify-Tail CUDA Graph**（`STRATA_TAIL_GRAPH=1`）、**100% 无损 GPU Leviathan 投机拒绝采样** + `top1_raw >= 0.90` 1-Hot 置信度门控（`STRATA_SPEC_REJECT=1`）、**`Q6_K IMMA.8816` 覆盖全 `M=3..8`**（`STRATA_Q6K_IMMA_ALLM=1`）与 **68-SM 4-Warp Split-K** 波尾修复（`STRATA_DENSE_SPLITK4=1`）。 | `realdocs_cf512 (T=1.0)` **`+19.6%`**（接受率 `+14.9 pp`）；`realdocs_zh256 (T=0.7)` **`+6.1%`**（`+7.3 pp`）；LM Head **`-40.3%`**（`1.22 → 0.728 ms/r`）；主机气泡 **`-32.0%`**。 |
| **`v0.3.5`** (`shale-v0.3.5-release`, `f1c34f0e5`) | **8-lane 子 warp `__ldcs`（`LDG.E.EF.128`）QSA 评分** + **三核 Turing `MATCH.ANY` Split-N 并行 Top-K QSA Indexer**（`STRATA_QSA_INDEX_OPT=1`，0-ULP，仅 `+264 KiB` 显存）+ **多模态截图 `draft_rows` 区间重叠保图修复** + **`131,072` 双语草稿词表**（`qwen4-draft-131072-enzh.bin`，根治 98K 截断导致的中文 `-26.4 tok/s` 惩罚）。 | QSA Indexer **`2.09×`** 提速（`2.233 → 1.070 ms/r`）；实机 3D 鹈鹕 **`240.1 tok/s`**（`21,329 tok / 89 s`）；`ZH_2048` **`228.2`** / `EN_2048` **`236.8 tok/s`**；`code16k` **`466.9 tok/s`**；稳态峰值 **`18.85 GiB`**。 |

### 为什么需要 `131,072` 双语草稿词表？
在 `Qwen4-35B-A3B` 的 248,320 词表中，`[0..95k)` 为英文/代码/单字节，而核心中文多字词集中在 `[95k..152k)`。原 `98,304` 英文草稿词表截断了 `[100k..152k)` 中 `96.6%–99.1%` 的中文词，导致纯中文 `<think>` 段白丢 **`-26.4 tok/s`**（补齐后由 `167.5 → 193.9 tok/s`）。构建紧凑的 **`131,072` 行中英双语草稿词表**（`qwen4-draft-131072-enzh.bin`，比 98K 仅多 `+36 MiB` 显存）即可让中文长创作与英文彻底拉平（`ZH_2048` **`228.2 tok/s`** vs `EN_2048` **`236.8 tok/s`**），同时不拖慢英文与代码草稿头带宽。

---

## 质量铁证与全核零溢出审计（100% PASS）

| 审计维度 | 测试口径与覆盖范围 | 实测铁证 | 判定 |
| :--- | :--- | :--- | :---: |
| **SASS 全核零溢出审计** | 对全部 Shale CUDA 核（`iq3_soa_moe`、`dense_soa_sm75`、`gpu_sample_sm75`、`fdec_int8tc_sm75`、`fattn_q8_sm75`、`qwen4`、`kernels`）执行 `cuobjdump -res-usage / -sass` | 全核严格满足 **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`**（`0` 违规） | **PASS** |
| **权重级去拒绝（`SC117`）** | 5 题边界去拒绝压测 + Python `min_window` 实跑 + 客观数学（`T=0.7`, `STRATA_SPEC_REJECT=1`）+ 20 题能力小考（[`benchmarks/shale_v02/audit3_exam_20.py`](./benchmarks/shale_v02/audit3_exam_20.py)） | **`5 / 5`** 零拒答零降智（`min_window` 4/4 断言实跑通过、数学 `3/3` PASS；20 题小考 `20/20` + `5/5` `T=0.7`） | **PASS** |
| **`66K` 跨 32K 边界 NIAH** | `--kv-resident 32768` 跨越 32K 热冷边界多针大海捞针（2K Host 冷针 + 20K Host 冷针 + 60K VRAM 热针 + 联合查询） | **`4 / 4`（100%）全召回**，Host 冷区与 VRAM 热区无缝衔接，`0` CUDA 错误 | **PASS** |
| **Tier-A 黄金 SHA 确定性** | `gsq-iq3s`, `det=True`, v0.3.5 默认全开 `=1` | **`3 / 3` 精确匹配**：`code_fix`（`9be1b53dcb943124`）、`code4k`（`87c2e5921d74f628`）、`code16k`（`6f116788cbe10d6d`） | **PASS** |
| **`ALL=0` 0-ULP 回退验证** | 全部 Shale 开关置 `0`，`--no-draft --window 1`，512 tokens 对拍基线 | **`512 / 512` `0-ULP` 逐比特一致**（`07572346f7179301 == 07572346f7179301`） | **PASS** |
| **Teacher-Forced PPL/KLD 与 M3 零漏检** | 完整可复现脚本见 [`benchmarks/shale_v02/`](./benchmarks/shale_v02/README.md) | PPL `+1.00%` / GT Top-1 **`+0.78%`** / P50 KLD `9.43e-3`；M3 剪枝 LM Head **`2,560 / 2,560`（100%）** 逐字一致 | **PASS** |

---

## 快速编译、生成 131K 双语草稿词表与运行（`sm_75` Turing）

### 1. 编译（`sm_75`）
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. 生成 `131,072` 双语草稿词表（`qwen4-draft-131072-enzh.bin`）
```bash
python3 tools/build_draft_vocab.py \
  --k 131072 \
  --mode cjk-hybrid \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-131072-enzh.bin
```
> 如需加入自定义语料，可附加 `--corpus /path/to/docs /path/to/code`；也可省略 `--draft-vocab-file`，直接使用 `--draft-vocab 151552` 零文件覆盖完整 `[0..151,552)` 中英前缀。

### 3. 运行（单卡魔改 RTX 2080 Ti 22GB v0.3.5 预设）
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-131072-enzh.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # 可选

./presets/rtx2080ti-22gb-mod.sh --prompt "用 CUDA 写一个 warp 级归约内核。" --max-new 256
```

更多显存档位预设（**22GB 魔改 2080 Ti v0.3.5 实测配置**［`--kv-resident 131072 --max-context 524288`］、**16GB Tesla T4** 与 **11GB 2080 Ti** 显存预算参考预设）及全部可独立开关的环境变量矩阵详见 [`presets/README.md`](./presets/README.md)。

---

## 致谢与协议

- 本项目基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** 与 **[Strata](https://github.com/Niko1221/Strata)** 打造，量化基础来自 GGML。
- 采用 MIT 开源协议，详见根目录 [`LICENSE`](./LICENSE)。
