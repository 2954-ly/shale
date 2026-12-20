# Shale v0.7.0 — Single-GPU `GSQ-RCO-Q4_K_S` (`sm_75`, 1× RTX 2080 Ti 22GB)

> **独立分支与版本说明**（与双卡版及单卡 v0.6 严格区分）：
>
> | 版本线 | 分支 | Tag / Release | 硬件 / 目标模型 |
> | :--- | :--- | :--- | :--- |
> | **Dual-GPU (Latest)** | `main` | `v0.8.2-tp2` | 2× RTX 2080 Ti 22GB (NVLink TP2) |
> | **Single-GPU v0.6** | `single-gpu` / `v0.6.1-t0-det` | `v0.6.1-single-gpu` | 1× RTX 2080 Ti 22GB (`v0.6` 基线) |
> | **Single-GPU v0.7 (本版)** | **`single-gpu-v0.7-gsq-q4ks`** | **`v0.7.0-single-gpu-gsq-q4ks`** | **1× RTX 2080 Ti 22GB (`GSQ-RCO-Q4_K_S` + 4-bit MTP, 1M `q8_0` KV)** |

---

## 核心特性（相对单卡 v0.6 新增）

1. **`IQ4_XS` 39/40 持久 SoA 全量加速**：`persistent_slice_fused_moe_s8_kernel<23/12>`、`i8m_k128_kernel<23, ..., 1/2>` 纯 ALU 0-Spill 核（`STACK:0 / LOCAL:0`），`10,496/10,496` 专家常驻零驱逐、`arena` 零缩水。
2. **`360/360` `Q8_0` Dual-Plane SoA 解锁**：临时重排缓冲由 `24 MiB → 32 MiB`，完整纳入 30 层 `attn_qkv_gate` (`25.5 MiB`)，`STRATA_Q8_V70` 回退彻底清零。
3. **Wave 2 `dense_q8_soa_dp4a_smem_kernel` & Wave 4 零显存借用冷 KV 池**：`STRATA_PF_COLD_BORROW=1` 借用 `124.1 MiB` 闲置 `gu_..mqx_` 作为 `119,460` 行聚合冷搬运池（0 B 额外常驻显存），配合 8-aligned 自适应切分消除长上下文 PCIe UVA 随机读断崖。
4. **MTP `blk.40` 8K 滑窗 QSA 越界与路由 NaN 修复**：`10 QSA layers, 325.0 MiB`（省下 `32.5 MiB`），路由核 NaN 安全钳制（严格 `REG:44 STACK:0 LOCAL:0`）。
5. **共享 `prompt_arena_base_` 归还清零修复（根治 `$$$` / `'!'` 坍缩）**：
   - `Wave 4` 借用收尾（`engine/src/poly/qwen4.cpp`）与 `Engine::release_vision_arena()`（`engine/src/poly/engine.cpp`）在归还 `prompt_arena_base_` 时执行 `cudaMemsetAsync(..., 0, ..., cs(st_))`（~0.2 ms），彻底消除 `STRATA_KQ_SOA=1` 跨请求复用区残留 NaN。
6. **Route C 进程内 GPU 视觉（0 MiB 额外常驻显存）** & **对齐双卡思考/防循环策略**（`reasoning_budget_tokens=0, answer_room=true, min_max_tokens=98304, T=0.7/pp=0.4`）。

---

## 实测验收数据（1× RTX 2080 Ti 22GB，`GSQ-RCO-Q4_K_S` + 4-bit MTP）

### 长上下文 `128K → 256K → 512K` 连跑（`BORROW=1, CS=40960`, `10,496/10,496`, `arena=16610→16610`, `vpool_min=196 MiB`）

| 上下文 | Prompt Toks | 优化前 PF (`tok/s`) | **v0.7 PF (`tok/s`)** | 加速比 | 耗时 | `T=0.7` 解码 (`ms/r`) | 3-Needle 召回 | `rep8` |
| :---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| **128K** | `130,560` | `2,898.9` | **`4,032.6`** | **`1.39×`** | `32.38s` | **`181.3`** (`14.65`) | **3/3** | `0.1508` |
| **256K** | `261,632` | `1,621.4` | **`3,440.9`** | **`2.12×`** | `76.04s` | **`171.0`** (`15.21`) | **3/3** | `0.1597` |
| **512K** | `523,776` | `1,201.1` | **`2,636.1`** | **`2.19×`** | `198.70s` | **`168.1`** (`16.08`) | **3/3** | `0.1257` |

### 短/中上下文、防工具死循环与 Route C 视觉验收
- **16K Cold PF**：`5,008.7 tok/s`（`3.17s`）
- **长文防复读 & 防工具死循环（Part 2）**：**3/3 PASS**（短工具 / 32K 工具链 / 80K 工具循环全部 `rep8=0.000/0.000`）
- **基础与奥赛智商阶梯（Part 3）**：`Q01–Q06`（`L1-Easy` → `L3-MedHard`，含 AIME 2026 P1–P3、CPA 2025）**6/6 PASS**
- **Route C GPU 视觉（`Q10_MM_GPU_VISION` HTTP）**：**PASS**（`0.91s`, `144 tok`, `colors=True/True/True shapes=True/True/True`, `vram=21769→21741(-28MiB)` 零泄漏）

预设配置见 [`presets/single_gpu_v07_gsq_q4ks.json`](presets/single_gpu_v07_gsq_q4ks.json)。
