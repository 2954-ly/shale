# Shale v0.7.0 — Single-GPU `GSQ-RCO-Q4_K_S` Edition (1× RTX 2080 Ti 22GB, `sm_75`)

> **📌 Track Notice / 版本路由（严格区分三套版本线）**
> - **🔵 Dual-GPU (2× RTX 2080 Ti 22GB + NVLink)**: Use **`v0.8.2-tp2`** (branch `main`, **Latest**).
> - **🟢 Single-GPU v0.6 (1× RTX 2080 Ti 22GB)**: Use branch **`single-gpu`** / tag **`v0.6.1-single-gpu`** (ONLY adapted for `GSQ-RCO IQ3_XXS` built-in MTP).
> - **🟠 Single-GPU v0.7 (本版 · 1× RTX 2080 Ti 22GB)**: Branch **`single-gpu-v0.7-gsq-q4ks`** / tag **`v0.7.0-single-gpu-gsq-q4ks`** (**`GSQ-RCO-Q4_K_S`** `39/40 IQ4_XS` 0-Spill + `360/360 Q8_0 SoA` + Wave 4 零显存借用 1M + Route C 进程内 GPU 视觉).

---

## Key Highlights (`v0.7.0-single-gpu-gsq-q4ks`, Stock 250W PL, 100% 0-Spill on `sm_75`)

1. **`IQ4_XS` 39/40 持久 SoA 全量加速（`STACK:0 / LOCAL:0`）**：
   - `persistent_slice_fused_moe_s8_kernel<23/12>`、`i8m_k128_kernel<23, ..., 1/2>` 纯 ALU 0-Spill 核，配合 `STRATA_LMHEAD_PRUNE_SM75=0` 实现 **`10,496/10,496` 专家常驻、`arena=16610→16610` 零缩水、0 驱逐**。
2. **`360/360 Q8_0` Dual-Plane SoA 全量解锁**：
   - 临时重排缓存由 `24 MiB → 32 MiB`，完整纳入 30 层 `attn_qkv_gate` (`25.5 MiB`)，`STRATA_Q8_V70` AoS 回退彻底消失，原 Top-1 热点 `i8m_kernel<8,8,64>` (`490.31 ms`) 被 `turing_h1688gemm_256x128` (`237.91 ms`) 替代。
3. **Wave 4 零显存借用冷 KV 池（`256K / 512K` 提速 `2.12×–2.19×`）**：
   - `STRATA_PF_COLD_BORROW=1` 借用 `124.1 MiB` 闲置 `gu_..mqx_` 作为 `119,460` 行（`29,865` 块）聚合冷搬运池（0 B 额外常驻显存），彻底消除长上下文 PCIe UVA 随机读断崖。
4. **三大关键稳定性修复（根治 IMA & `$$$` / `'!'` 坍缩）**：
   - **MTP `blk.40` 8K 滑窗 QSA 越界与路由 NaN 钳制**：`10 QSA layers, 325.0 MiB`（省下 `32.5 MiB`），3 个融合路由核严格 `REG:44 STACK:0 LOCAL:0`；
   - **共享 `prompt_arena_base_` 归还清零修复**：`Wave 4` 借用收尾（`engine/src/poly/qwen4.cpp`）与 `Engine::release_vision_arena()`（`engine/src/poly/engine.cpp`）归还时执行 `cudaMemsetAsync(..., 0, ..., cs(st_))`（~0.2 ms），彻底消除 `STRATA_KQ_SOA=1` 跨请求残留 NaN（同时修绿 `128K→256K→512K` 与 HTTP `Q10_MM_GPU_VISION`）。
5. **完整文档、预设配置与全部原始基准数据归档**：
   - [`MODELS.md`](https://github.com/2954-ly/shale/blob/single-gpu-v0.7-gsq-q4ks/MODELS.md)：模型下载直链、分片软链与文件说明；
   - [`BENCHMARK_REPRO_GUIDE.md`](https://github.com/2954-ly/shale/blob/single-gpu-v0.7-gsq-q4ks/BENCHMARK_REPRO_GUIDE.md)：完整配置项解释、推荐环境变量、启动命令与复现表；
   - [`presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json`](https://github.com/2954-ly/shale/blob/single-gpu-v0.7-gsq-q4ks/presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json)：无密钥标准预设；
   - [`benchmarks/single-gpu-v07-gsq-q4ks/`](https://github.com/2954-ly/shale/tree/single-gpu-v0.7-gsq-q4ks/benchmarks/single-gpu-v07-gsq-q4ks)：全部 14 份原始实测报告（`.md` / `.json` / `nsys` 剖面 / IMA 根因报告）。

---

## Verified Single-GPU Benchmarks (`1× RTX 2080 Ti 22GB`, Stock 250W, 0-Spill)

### 1. `16K → 512K` Cold Prefill & Decode Ladder (`BORROW=1, CS=40960`, `10,496/10,496`, `arena=16610→16610`, `vpool_min=196 MiB`)

| Context | Prompt Toks | Before Wave 4 PF | **v0.7 PF (`tok/s`)** | Speedup | Wall | `T=0.7` Decode (`ms/r`) | NIAH Recall | `rep8` |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| **`16K`** | `15,872` | `4,668.3` | **`5,008.7 – 5,107.7`** | `1.09×` | `3.17s` | **`242.1`** (`14.55`) | **`3/3`** | `0.160` |
| **`64K`** | `65,024` | — | **`4,537.9`** | — | `14.33s` | **`185.4`** (`14.22`) | **`3/3`** | `0.115` |
| **`128K`** | `130,560` | `2,898.9` | **`4,032.6`** | **`1.39×`** | `32.38s` | **`181.3`** (`14.65`) | **`3/3`** | `0.151` |
| **`256K`** | `261,632` | `1,621.4` | **`3,440.9`** | **`2.12×`** | `76.04s` | **`171.0`** (`15.21`) | **`3/3`** | `0.160` |
| **`512K`** | `523,776` | `1,201.1` | **`2,636.1`** | **`2.19×`** | `198.70s` | **`168.1`** (`16.08`) | **`3/3`** | `0.126` |

### 2. Core Peak, Daily, Anti-Loop & Vision Summary

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **`CODE16K` Peak (`T=0.0`, Wave 3 `F16ACC=3`)** | **`364.2 tok/s`** (`PF 5,107.7`) | `39/40` `IQ4_XS` + `360/360 Q8 SoA` |
| **Daily `T=0.7` Weighted (`ZH / CODE`)** | **`209.5 – 210.0 tok/s`** (`202.1 / 217.4`) | `vpool=302/302 MiB` (`GATE=PASS`) |
| **`80K` NIAH (`PF / DEC / Recall`)** | **`4,308.7 / 337.1 / 3/3`** | 1M `q8_0` KV |
| **Long-Context Anti-Loop (Part 2)** | **`3/3 PASS`** | Short / 32K / 80K tool chains (`rep8=0.000/0.000`) |
| **IQ Ladder (`Q01–Q06`, incl. AIME 2026 P1–P3, CPA 2025)** | **`6/6 PASS`** | `Q07–Q09` pre-fix pending optional re-run |
| **Route C GPU Vision (`Q10_MM_GPU_VISION` HTTP)** | **`0.91 s` (`PASS`)** | `colors/shapes=True`, `vram=21769→21741(-28MiB)` 0 leak |
