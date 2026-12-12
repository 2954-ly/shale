# Shale (v0.3.5)

**High-efficiency LLM inference engine pushing legacy & budget NVIDIA GPUs to their silicon limits — engineered at the register & SASS level for NVIDIA Turing (`sm_75`).**

> **Upstream Attribution & License**: **Shale** is a downstream fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by VecSzn and the PolyStrata contributors) and **[Strata](https://github.com/Niko1221/Strata)** (by Niko1221 and the Strata contributors). Full upstream Git commit history and the original MIT [`LICENSE`](./LICENSE) are preserved intact.

[中文文档 (`README_ZH.md`)](./README_ZH.md) · [Hardware Presets (`presets/`)](./presets/README.md) · [131K Bilingual Draft Vocab Builder (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [Reproducible Quality & Profiling Benchmarks (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` Experiment (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## Headline Results — Single Modded RTX 2080 Ti 22GB (`sm_75`, 320W) · `Qwen4-35B-A3B`

- **Hardware**: Single modded **NVIDIA RTX 2080 Ti 22GB** (`TU102`, Turing `sm_75`, 68 SMs, 352-bit GDDR6 **616 GB/s**, 320W TDP, 64 KiB max dynamic SMEM, no `cp.async`, no native BF16/FP8) + Intel Xeon E5-2698B v3 (2014 Haswell-EP) + 128 GB DDR3 + PCIe 3.0.
- **Model & Memory Footprint**: `Qwen4-35B-A3B` (`SC117` weight-level abliterated `GSQ-RCO IQ3_XXS`, 40 Trunk layers [30 GDN + 10 QSA] + 1 MTP layer `qwen4-mtp-1207.gguf`, 256 routed experts / 8 active), **`10,496 / 10,496` experts 100% VRAM-resident** (`0` CPU spill), **`128K` pure VRAM hot ring (`--kv-resident 131072`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`18.85 GiB`** VRAM.

| Workload (`Shale v0.3.5`, single RTX 2080 Ti 22GB, 320W) | Setting | Measured Throughput / Result |
| :--- | :---: | :--- |
| **Live Complex Task (1.0× Real-Time)** | `T=0.7, top_p=0.9` | **`240.1 tok/s`** (`21,329 tokens / 89 s`), one-shot **55.6 KB** single-file Three.js 3D pelican, `10,496/10,496` experts in VRAM, **`18.85 GiB`** steady peak |
| **16K Cold Prefill (`code16k`)** | `cached=0`, 16,384 tok | **`2,819.5 tok/s`** (`5.81 s` end-to-end) |
| **Bilingual Long-Form Writing** | `T=0.7`, `131K` EN+ZH draft vocab | Chinese `ZH_2048` **`228.2 tok/s`** · English `EN_2048` **`236.8 tok/s`** |
| **Code Continuation** | `T=0` | `cf128` **`362.3 tok/s`** · `code4k` **`437.3 tok/s`** · `code16k` **`466.9 tok/s`** |
| **Long Context (`128K` Hot Ring → `512K` UVA)** | `STRATA_UVA_QSA=1`, `STRATA_QSA_INDEX_OPT=1` | **`128K` pure VRAM hot ring + `512K` UVA hybrid ring** with zero decode/prefill cliff; Turing `MATCH.ANY` QSA Indexer **`2.09×`** faster (`2.233 → 1.070 ms/r`) |

---

## Version Evolution (`v0.1` → `v0.3.5`)

> **Benchmark Discipline**: `v0.1`–`v0.3.1` historical progression was measured on frozen `Qwen4-35B-A3B` (`IQ3_S`) with `qwen4-mtp-1207.gguf` cleanly separated from Pure-SW runs. Starting in `v0.3.3`–`v0.3.5`, universal `5×5` persistent `IQ2/IQ3` MoE and the `128K` pure VRAM hot ring (`--kv-resident 131072`) run `SC117` abliterated `IQ3_XXS` + `1207 MTP` + `qwen4-draft-131072-enzh.bin` at `<= 18.85 GiB` steady VRAM.

| Release / Tag | Key Turing (`sm_75`) Architectural Breakthroughs | Verified Highlights |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core (`2.95×`), Whole-Trunk 40-layer Decode CUDA Graph, bank-free 128-th `m8n8k16` INT8 TC dense/GR & `IQ3_S` MoE, 0-ULP Split-3/3 pruned LM Head (`T=0`). | Pure SW `299.1 tok/s` (`+MTP` `326.5 / 338.5 tok/s` `cf128`); `19.23 GiB` VRAM. |
| **`v0.2`** (`shale-v0.2-release`, C14–C15) | Turing 64 KiB SMEM compaction (`+640 B` fix unlocking `NJ=8 / 512 th` for `Q4_K/Q5_K` prefill), decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`), `float4` vectorization. | 16K prefill **`2,543.9 tok/s`**; `cf128` Pure SW **`301.0`** / `+MTP` **`342.8 tok/s`**; `19.19–19.21 GiB`. |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` Persistent MoE Megakernel (`Arch 1+2`); `sm_75` INT8-TC Flash-Decode & FP16-TC FlashAttention (`Arch 4/4B`); 1-Step MTP CUDA Graph & adaptive window (`Arch 3`); `0 B`-padding Dense/`Q8_0` Dual-Plane SoA + full-vocab GPU `T>0` sampling eliminating 320 MB D2H (`Arch 5`). | 16K prefill **`2,891.8 tok/s`**; `cf128` **`403.3 tok/s`** (`+MTP`); `D2H` cut **`-99.69%`** (`320.8 → 0.99 MB`); `18.40 GiB` VRAM. |
| **`v0.3.1`** (`shale-v0.3.1-longctx`, `9ab94451f`) | **UVA hybrid hot/cold ring QSA** (`STRATA_UVA_QSA=1`, `0 B` extra VRAM, `0→512K` continuous CUDA Graphs) + Persistent MoE decoupling (`blk.40` MTP fusion). | Eliminates **`3.41×`** post-ring decode cliff & **`8.25×`** incremental prefill cliff (`0 MB/r` PCIe H2D). |
| **`v0.3.3`** (`shale-v0.3.3-release`, `2abbc54b7`) | **Universal `5×5` persistent `IQ2/IQ3` cross-format MoE dispatch** (all 25 `(gu, d)` pairs across `IQ2_XXS/XS/S` & `IQ3_XXS/S`), lifting persistent MoE coverage from `37/40` to **`39/40` layers (`97.5%`)** + **`128K` pure VRAM hot ring** (`--kv-resident 131072`). | `10,496/10,496` experts 100% VRAM-resident with `128K` hot KV ring in **`18.48 GiB`** steady VRAM. |
| **`v0.3.4`** (`shale-v0.3.4-release`, `fefd2dff7`) | **`99.61%` Verify-Tail CUDA Graph** (`STRATA_TAIL_GRAPH=1`), **100% lossless GPU Leviathan speculative rejection sampling** with `top1_raw >= 0.90` 1-hot confidence gate (`STRATA_SPEC_REJECT=1`), **`Q6_K IMMA.8816` across all `M=3..8`** (`STRATA_Q6K_IMMA_ALLM=1`), and **68-SM 4-Warp Split-K** wave-tail fix (`STRATA_DENSE_SPLITK4=1`). | `realdocs_cf512 (T=1.0)` **`+19.6%`** (`+14.9 pp` acceptance); `realdocs_zh256 (T=0.7)` **`+6.1%`** (`+7.3 pp`); LM Head **`-40.3%`** (`1.22 → 0.728 ms/r`); host bubble **`-32.0%`**. |
| **`v0.3.5`** (`shale-v0.3.5-release`, `f1c34f0e5`) | **8-lane subwarp `__ldcs` (`LDG.E.EF.128`) QSA score** + **3-kernel Turing `MATCH.ANY` Split-N parallel Top-K QSA Indexer** (`STRATA_QSA_INDEX_OPT=1`, 0-ULP, `+264 KiB` scratch) + **multimodal screenshot `draft_rows` interval-overlap graph fix** + **`131,072` bilingual draft vocab** (`qwen4-draft-131072-enzh.bin`, fixing the `-26.4 tok/s` Chinese truncation penalty from 98K EN-only vocab). | QSA Indexer **`2.09×`** faster (`2.233 → 1.070 ms/r`); live 3D pelican **`240.1 tok/s`** (`21,329 tok / 89 s`); `ZH_2048` **`228.2`** / `EN_2048` **`236.8 tok/s`**; `code16k` **`466.9 tok/s`**; **`18.85 GiB`** steady peak. |

### Why the `131,072` Bilingual Draft Vocabulary Matters
In `Qwen4-35B-A3B`'s 248,320-token vocabulary, IDs `[0..95k)` cover English/code/bytes while core Chinese multi-character tokens reside in `[95k..152k)`. A 98,304-row English-only draft vocabulary drops `96.6%–99.1%` of `[100k..152k)`, causing a **`-26.4 tok/s`** penalty on Chinese `<think>` segments (`167.5 → 193.9 tok/s` once restored). Building a compact **`131,072`-row bilingual draft vocabulary** (`qwen4-draft-131072-enzh.bin`, only `+36 MiB` over 98K) restores Chinese parity (`ZH_2048` **`228.2 tok/s`** vs `EN_2048` **`236.8 tok/s`**) without slowing down English/code drafting.

---

## Verification, Quality & Zero-Spill Audit (100% PASS)

| Audit Dimension | Protocol & Scope | Verified Result | Verdict |
| :--- | :--- | :--- | :---: |
| **SASS Zero-Spill Audit** | `cuobjdump -res-usage` & `-sass` across every Shale CUDA kernel (`iq3_soa_moe`, `dense_soa_sm75`, `gpu_sample_sm75`, `fdec_int8tc_sm75`, `fattn_q8_sm75`, `qwen4`, `kernels`) | **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`** (`0` violations across all kernels) | **PASS** |
| **Weight-Level Abliteration (`SC117`)** | 5-prompt boundary compliance suite + Python `min_window` execution + objective math (`T=0.7`, `STRATA_SPEC_REJECT=1`) + 20-item exam (`benchmarks/shale_v02/audit3_exam_20.py`) | **`5 / 5`** zero refusal & zero quality degradation (`min_window` 4/4 assertions PASS, math `3/3` PASS; exam `20/20` + `5/5` `T=0.7`) | **PASS** |
| **`66K` Cross-32K Boundary NIAH** | Multi-needle cold+hot retrieval across `--kv-resident 32768` boundary (2K Host cold + 20K Host cold + 60K VRAM hot + combined query) | **`4 / 4` (100%) exact recall** across Host cold & VRAM hot tiers, `0` CUDA errors | **PASS** |
| **Tier-A Golden SHA Determinism** | `gsq-iq3s`, `det=True`, v0.3.5 all defaults `=1` across 3 golden prompts | **`3 / 3` exact SHA match**: `code_fix` (`9be1b53dcb943124`), `code4k` (`87c2e5921d74f628`), `code16k` (`6f116788cbe10d6d`) | **PASS** |
| **`ALL=0` 0-ULP Baseline Fallback** | All Shale switches `=0`, `--no-draft --window 1`, 512 tokens vs golden baseline | **`512 / 512` `0-ULP` bit-exact** (`07572346f7179301 == 07572346f7179301`) | **PASS** |
| **Teacher-Forced PPL / KLD & M3 Proof** | Reproducible audit scripts in [`benchmarks/shale_v02/`](./benchmarks/shale_v02/README.md) | PPL `+1.00%` / GT Top-1 **`+0.78%`** / P50 KLD `9.43e-3`; M3 pruned LM Head **`2,560 / 2,560` (100%)** bit-exact | **PASS** |

---

## Quick Build, 131K Bilingual Draft Vocab & Run (`sm_75` Turing)

### 1. Build (`sm_75`)
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. Generate the `131,072` Bilingual Draft Vocabulary (`qwen4-draft-131072-enzh.bin`)
```bash
python3 tools/build_draft_vocab.py \
  --k 131072 \
  --mode cjk-hybrid \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-131072-enzh.bin
```
> Pass additional domain text directories via `--corpus /path/to/docs /path/to/code` if desired, or omit `--draft-vocab-file` and pass `--draft-vocab 151552` to use the built-in `[0..151,552)` EN+ZH prefix directly.

### 3. Run (Single Modded RTX 2080 Ti 22GB v0.3.5 Preset)
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-131072-enzh.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # optional

./presets/rtx2080ti-22gb-mod.sh --prompt "Write a CUDA kernel for warp-level reduction." --max-new 256
```

See [`presets/README.md`](./presets/README.md) for **Modded RTX 2080 Ti 22GB** (hardware-verified v0.3.5 config with `--kv-resident 131072` and `--max-context 524288`), **Tesla T4 16GB**, and **Stock RTX 2080 Ti 11GB** presets, plus the complete environment-variable toggle matrix (`=0` cleanly reverts any individual feature).

---

## Credits & License

- Built on **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** and **[Strata](https://github.com/Niko1221/Strata)**, with quantization foundations from GGML.
- Released under the MIT License — see [`LICENSE`](./LICENSE).
