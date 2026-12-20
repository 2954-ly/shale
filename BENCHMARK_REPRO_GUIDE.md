# Shale v0.7.0 单卡 `GSQ-RCO-Q4_K_S` 复测速度、配置与精度说明（`BENCHMARK_REPRO_GUIDE.md`）

> 本说明面向 **单卡 `1× RTX 2080 Ti 22GB` (`sm_75`) + 默频 `250W`（零超频）**，与双卡版 `v0.8.2-tp2`（`main`）及单卡 `v0.6.1-single-gpu`（`single-gpu`）严格区分。所有原始报告（`.md` + `.json`）已归档于 [`benchmarks/single-gpu-v07-gsq-q4ks/`](benchmarks/single-gpu-v07-gsq-q4ks/)。

---

## 一、全部实测数据总表（`1× RTX 2080 Ti 22GB`, 默频 `250W`, `0-Spill`）

### 1. 长上下文 `16K → 512K` 预填充与解码阶梯（Wave 4 `BORROW=1, CS=40960` + `prompt_arena` 归还清零修复）
- 门禁：**`experts=10,496/10,496` | `arena=16610→16610`（零缩水）| `vpool_min=196 MiB` | `GATE=PASS` | `all_3of3=True`**
- 零显存借用日志：`Wave 4 zero-VRAM prefill cold-KV borrow active (124.1 MiB idle gu_..mqx_ -> 119460 rows / 29865 blocks vs 40960 perm rows, 0 B extra VRAM)`

| 上下文 | Prompt Toks | 优化前 PF (`tok/s`) | **v0.7 PF (`tok/s`)** | 加速比 | 耗时 | `T=0.7` 解码 (`tok/s`) | `ms/r` | 3-Needle 召回 | `rep8` | 显存 / 温度 |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`16K`** | `15,872` | `4,668.3` | **`5,008.7 – 5,107.7`** | `1.09×` | `3.17s` | **`242.1`** | `14.55` | `3/3` | `0.160` | `21852M / 51°C` |
| **`64K`** | `65,024` | — | **`4,537.9`** | — | `14.33s` | **`185.4`** | `14.22` | **`3/3`** | `0.115` | `21773M / 56°C` |
| **`128K`** | `130,560` | `2,898.9` | **`4,032.6`** | **`1.39×`** | `32.38s` | **`181.3`** | `14.65` | **`3/3`** | `0.151` | `21857M / 65°C` |
| **`256K`** | `261,632` | `1,621.4` | **`3,440.9`** | **`2.12×`** | `76.04s` | **`171.0`** | `15.21` | **`3/3`** | `0.160` | `21784M / 75°C` |
| **`512K`** | `523,776` | `1,201.1` | **`2,636.1`** | **`2.19×`** | `198.70s` | **`168.1`** | `16.08` | **`3/3`** | `0.126` | `21798M / 77°C` |

> 原始报告：[`gsq_wave4_longctx_report.md`](benchmarks/single-gpu-v07-gsq-q4ks/gsq_wave4_longctx_report.md) / [`.json`](benchmarks/single-gpu-v07-gsq-q4ks/gsq_wave4_longctx_report.json)

### 2. `GSQ-RCO-Q4_K_S` 演进对拍（`SoA=0` → `39/40` 持久核 → `360/360 Q8_0 SoA` → `Wave 3`）

| 阶段 | 配置 | Persist | `arena` (Init→Min) | `vpool` | Gate | `16K` PF | `CODE16K` DEC (`T=0`) | `Daily T=0.7` (中/代) | `80K NIAH` (PF/DEC/Recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 基线** | `soa=0`, built-in `blk.40` | `None` | — | — | `PASS` | `4,312.3` | `249.2` (`19.38ms/r`) | — | — |
| **Wave 1 + MTP 修复** | `39/40` `IQ4_XS`, built-in `blk.40`, `330 Q8 SoA` | `39/40` | `16610→16586` | `0/0` | `FAIL` | `4,610.7` | `305.1` (`17.48ms/r`) | `198.5` (`190.6/207.2`) | `4022.0 / 307.0 / 3/3` |
| **Wave 1 + 外挂 4-bit MTP** | `39/40` `IQ4_XS`, `qwen4-mtp-1207`, `330 Q8 SoA` | `39/40` | `16610→16584` | `0/0` | `FAIL` | `4,565.9` | `305.6` (`17.45ms/r`) | `206.6` (`186.6/231.2`) | `3995.0 / 298.2 / 3/3` |
| **Wave 2 (`PB=1024, BFLY=1`)** | `39/40` `IQ4_XS`, `BFLY=1, CS=81920` | `39/40` | `16610→16610` | `56/56` | **`PASS`** | `4,668.3` | `327.2` (`16.30ms/r`) | `207.1` (`192.7/223.7`) | `4173.5 / 322.4 / 3/3` |
| **Wave 2 (`PB=1024, BFLY=2`)** | `39/40` `IQ4_XS`, `BFLY=2, CS=81920` | `39/40` | `16610→16610` | `58/58` | **`PASS`** | `4,664.9` | `308.4` (`16.53ms/r`) | **`210.0`** (`197.4/224.4`) | `4133.0 / 265.7 / 3/3` |
| **`360/360 Q8_0 SoA` 解锁** | `32 MiB` scratch, `BFLY=1, SMEM=1` | `39/40` | `16610→16602` | `0/0` | `FAIL` | `4,955.2` | `220.7` (`13.65ms/r`) | `204.7` (`195.3/215.1`) | **`4308.7 / 337.1 / 3/3`** |
| **Wave 3 (`W=8, F16=1`)** | `CS=40960, 360 Q8 SoA` | `39/40` | `16610→16610` | `302/302` | **`PASS`** | `5,082.1` | `227.1` (`13.26ms/r`) | **`209.5`** (`202.1/217.4`) | `4132.7 / 327.7 / 3/3` |
| **Wave 3 (`W=8, F16=3`)** | `CS=40960, 360 Q8 SoA` | `39/40` | `16610→16610` | `314/314` | **`PASS`** | **`5,107.7`** | **`364.2`** (`16.74ms/r`) | `200.5` (`189.3/213.2`) | `4133.7 / 329.0 / 3/3` |
| **对照 `v4-Q4_K_M` 基线** | `40/40`, `kv=32768`, `F16=3` | `40/40` | `16270→16270` | `464/464` | **`PASS`** | `4,896.1` | `464.4` (`15.75ms/r`) | `223.2` (`205.4/244.3`) | `4427.6 / 322.0 / 3/3` |

### 3. 长文防复读 / 防工具死循环（Part 2）& 智商阶梯 / 视觉（Part 3）
- **Part 2（3/3 PASS）**：
  - `T1_SHORT_TOOL_ANTILOOP`（`293 tok`）：**PASS** (`0.48s`, `rep8=0.000/0.000`)
  - `T2_LONGCTX_32K_TOOL_CHAIN`（`48,509 tok`）：**PASS** (`11.77s`, `rep8=0.000/0.000`)
  - `T3_LONGCTX_80K_TOOL_ANTILOOP`（`124,203 tok`）：**PASS** (`34.83s`, `rep8=0.000/0.000`, `hits=3/3`)
- **Part 3（修复 `release_vision_arena()` 清零后）**：
  - `Q01_L1_EASY_ARITH`：**PASS** (`1.45s`, `362 tok`, `matched=108`)
  - `Q02_L1_CN_LOGIC_JSON`：**PASS** (`1.22s`, `266 tok`, `EXACT_JSON_MATCH`)
  - `Q03_L2_AIME2026_P1`：**PASS** (`3.39s`, `1032 tok`, `matched=277`)
  - `Q04_L2_AIME2026_P2`：**PASS** (`7.67s`, `1902 tok`, `matched=62`)
  - `Q05_L3_CPA_TAX_2025`：**PASS** (`3.65s`, `895 tok`, `matched=45`)
  - `Q06_L3_AIME2026_P3`：**PASS** (`13.02s`, `2977 tok`, `matched=79`)
  - **`Q10_MM_GPU_VISION`（Route C HTTP 进程内 GPU 视觉）**：**PASS** (`0.91s`, `144 tok`, **`colors=True/True/True shapes=True/True/True`**, **`vram=21769→21741(-28MiB)`** 零泄漏)
  - 注：`Q07` / `Q08` / `Q09` 为修复 `prompt_arena` 清零前测得（当时受复读与 `budget=16384` 影响），后续可按需复测。

---

## 二、关键配置与启动说明

### 1. 推荐配置项解释（[`presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json`](presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json)）

| 参数 / 环境变量 | 推荐值 | 作用与注意事项 |
| :--- | :---: | :--- |
| `STRATA_LMHEAD_PRUNE_SM75` | **`0`** | **硬要求！** GSQ `output.weight` 为 `Q6_K`，开启裁剪会白占 `225.6 MiB` 导致无法常驻 `10,496/10,496` 与 `39/40` 持久 SoA |
| `STRATA_PF_COLD_BORROW` | **`1`** | 开启 Wave 4 零显存借用 `124.1 MiB` 闲置 `gu_..mqx_`（`119,460` 行聚合冷搬运池），`256K/512K` 预填充提速 **`2.1×–2.2×`** |
| `STRATA_PF_COLD_ROWS` | **`40960`** | 配合 `BORROW=1` 与 `qwen4.cpp` 归还清零修复，100% 稳定且留足 `vpool_min=196 MiB` |
| `STRATA_Q8_IMMA_BFLY` / `STRATA_Q8_SOA_SMEM` | **`1` / `1`** | 开启 `360/360 Q8_0` Dual-Plane SoA 与蝶形 IMMA 解码核 |
| `STRATA_PF_F16ACC_SM75` | **`1`**（追求代码峰值可用 `3`） | `F16ACC=1` 日常 `T=0.7` 更稳（`209.5 tok/s`）；`F16ACC=3` `CODE16K` 可达 `364.2 tok/s` |
| `--max-context` / `--kv-resident` | `1048576` / `16384` | 1M 上下文 + 16K 显存热环（`q8_0` KV） |
| `--prompt-batch` / `--window` | `1024` / `8` | 单卡 `22GB` 最佳甜点，保证 `10,496/10,496` 零驱逐 |
| `vision.in_process` | `true` | Route C 进程内 GPU 视觉（`0 MiB` 额外常驻显存，归还 `prompt_arena` 自动清零） |

### 2. 启动命令示例
```bash
export LD_LIBRARY_PATH="/path/to/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/terminal"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export STRATA_PF_I8MMA_TURING=1 STRATA_Q8_V70=1 STRATA_GDN_MMA_TURING=1 STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1 STRATA_DECODE_P3_SM75=1 STRATA_LMHEAD_PRUNE_SM75=0 STRATA_PF_SM75_COMPACT=1
export STRATA_DECODE_V02_SM75=1 STRATA_UVA_QSA=1 STRATA_SPEC_REJECT=1 STRATA_TAIL_GRAPH=1
export STRATA_Q6K_IMMA_ALLM=1 STRATA_DENSE_SPLITK4=1 STRATA_QSA_INDEX_OPT=1 STRATA_DENSE_V05=1
export STRATA_GR_V05=15 STRATA_GDN_V05=1 STRATA_D4_V05=15 STRATA_MOE_V05=1 STRATA_D6B_V05=7
export STRATA_GPU_PENALTY_V05=1 STRATA_PF_LONGCTX_V06=3 STRATA_MOE_CTA_V06=1 STRATA_PF_512K_V06=15
export STRATA_DHQ4_FINALIZE_FAST=1 STRATA_DECODE_BUBBLE_V06=15 STRATA_DEC_512K_V06=3 STRATA_BF16_GEMV_V06=3
export STRATA_Q8_OUTPUT_SOA=1 STRATA_KQ_SOA=1 STRATA_MOE_DET=1 STRATA_SUFFIX_CURSOR=1 STRATA_GPU_SAMPLE=1
export STRATA_GR_Q8_SOA=1 STRATA_GR_UP_TC_512=0 STRATA_PF_F16ACC_SM75=1 STRATA_PF_M14_OPT=5 STRATA_Q6K_M8_4W=1
export STRATA_Q8_IMMA_BFLY=1 STRATA_Q8_SOA_SMEM=1 STRATA_PF_COLD_BORROW=1 STRATA_PF_COLD_ROWS=40960

python3 -m serve.server --engine strata --config presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json --port 8081
```
