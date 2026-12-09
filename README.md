# Shale

**High-efficiency LLM inference engine pushing legacy & budget NVIDIA GPUs to their silicon limits — debuting on NVIDIA Turing (`sm_75`).**

> **Upstream Attribution & License**: **Shale** is a downstream fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by VecSzn and the PolyStrata contributors) and **[Strata](https://github.com/Niko1221/Strata)** (by Niko1221 and the Strata contributors). Full upstream Git commit history and the original MIT [`LICENSE`](./LICENSE) are preserved intact.

[中文文档 (`README_ZH.md`)](./README_ZH.md) · [Hardware Presets (`presets/`)](./presets/README.md) · [Reproducible Quality & Profiling Benchmarks (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` Experiment (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## Headline Results — Single Modded RTX 2080 Ti 22GB (`sm_75`) @ 524K Context

- **Hardware**: Single modded **NVIDIA RTX 2080 Ti 22GB** (`TU102`, Turing `sm_75`, 68 SMs, 352-bit GDDR6 **616 GB/s**, 64 KiB max dynamic SMEM, no `cp.async`, no native BF16/FP8) + Intel Xeon E5-2698B v3 (2014 Haswell-EP) + PCIe 3.0.
- **Model**: `Qwen4-35B-A3B` (`IQ3_S`, 40 Trunk layers [30 GDN + 10 QSA] + 1 MTP layer, 256 routed experts / 8 active, **10,496 / 10,496 experts 100% VRAM-resident**, **524,288 context** via 32K hot VRAM `q8_0` KV ring + 524K pinned host RAM).
- **Zero Register Spills**: Every Shale CUDA kernel audited with `cuobjdump -res-usage` at **`STACK == 0 && LOCAL == 0`**.

### Single-Card Performance Progression (Commit 8 → Commit 15 · `Shale v0.2`)

> **Benchmark Discipline**: Every **Pure SW** row uses the exact same frozen pre-Dec-7 `IQ3_S` GGUF and `--kv q8_0 --kv-resident 32768 --max-context 524288 --prompt-batch 2048 --lookup 3 --window 8 --vram-pool --expert-swaps 0 --cpu-share 0 --temperature 0 --seed 0 --draft-vocab-file qwen4-draft-98304.bin`. The official Dec-7 MTP sidecar (`qwen4-mtp-1207.gguf`, 464 MiB via `--draft-model`, zero change to main GGUF) is strictly separated in dedicated rows.

| Milestone / Release | Weight Regime | 4K / 16K Prefill (tok/s) | `code_fix128` (`T0`) Warm `--serve` (med / peak) | `realdocs code_fix` (`T1`, 512 tok) | `realdocs zh_qa` (`T1`, 256 tok) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Commit 8** (`fbefc8f51`, Q4_0 Draft Head) | Pure SW | `~1,567` / — | `~195` (CLI) | — | — | `19.24 GiB` |
| **Commit 9** (`75e4d83b9`, `sm_75` FP16 GDN TC) | Pure SW | `2,375.5` / `2,369.1` | `198.27` (CLI) | `160.84` (CLI) | `133.81` (CLI) | `19.24 GiB` |
| **Commit 10** (`e8f43380e`, Whole-Trunk CUDA Graph) | Pure SW | `~2,375` / `~2,369` | `226.83` med | — | — | `< 19.3 GiB` |
| **Commit 11** (`e94558f01`, Bank-Free INT8 TC Dense/GR) | Pure SW | `2,371.1` / `2,398.9` | `254.12` / `273.56` | `181.03` (CLI) | `148.23` (CLI) | `18.96 GiB` |
| **Commit 12** (`b6911b4e8`, `IQ3_S` MoE INT8 TC + K-Split) | Pure SW | `2,365.5` / `2,373.1` | `288.42–295.89` / `297.19` | `205.33` | `162.90` | `18.91 GiB` |
| **v0.1 · Commit 13** (`9dc8233b0`, Exact Split-3/3 LM Head) | Pure SW | `2,331.6` / `2,404.1` | `299.07` / `303.89` | `192.44` *(+2.7% vs C12)* | — | `19.23 GiB` |
| **v0.1 · Commit 13 + 1207 MTP** (`shale-v0.1-frozen`) | + 1207 MTP | `2,331.6` / `2,404.1` | `326.53` / `338.53` | `236.89` / `239.32` | `191.57` / `201.57` | `19.23 GiB` |
| **v0.2 · Commit 14+15** (`shale-v0.2-release`) | **Pure SW** | **`2,472.5` / `2,543.9`** *(pk `2,523`/`2,553`)* | **`300.95` / `302.02`** *(3/3 runs > 300)* | — | — | **`19.21 GiB`** |
| **v0.2 · Commit 14+15 + 1207 MTP** | **+ 1207 MTP** | **`2,472.5` / `2,543.9`** *(pk `2,523`/`2,553`)* | **`342.78` / `343.99`** (**`2.91 ms/tok`**) | **`242.43` / `257.44`** | **`205.50` / `208.11`** | **`19.19–19.21 GiB`** |

---

## End-to-End 4-Part Quality Audit (`Shale` vs Pre-C9 Golden Baseline)

All audit scripts are included in [`benchmarks/shale_v02/`](./benchmarks/shale_v02/README.md) so anyone can reproduce every number independently.

| Audit Dimension | Test Protocol | Baseline (Pre-C9 `T0`) | Full `Shale` (`v0.1` / `v0.2`) | Verdict |
| :--- | :--- | :---: | :---: | :---: |
| **0. Fallback & Single-Step Bit-Exactness** | Tier A 3/3 (`--lookup 0 --no-draft, GDN_TURING=0`) + All-Switches-Off 512-step check | 3/3 SHAs · `KLD=0` | **3/3 byte-identical** · **`512/512` (`KLD=0.000e+00`)** | **0-ULP PASS** |
| **1. Teacher-Forced PPL & KLD** ([`audit1_ppl_kld.py`](./benchmarks/shale_v02/audit1_ppl_kld.py)) | 2,048-tok mixed EN/CUDA/ZH prefill (`GDN_TURING=1`) + 512-tok continuation (`--top-probs 512`) | PPL `5.9294` · GT Top-1 `56.64%` | PPL `5.9889` (`+1.00%`) · **GT Top-1 `57.42%` (`+0.78%`)** · P50 KLD `9.43e-3` | **PASS (Lossless)** |
| **2. M3 Pruned LM Head Zero-Miss Proof** | `M=8` speculative verify, 10 diverse prompts × 256 tok (`M3=1` vs `M3=0`) | — | **`2,560 / 2,560` tokens (`100.00%`) bit-exact** (0 mis-pruned argmaxes) | **0-ULP PASS** |
| **3. 20-Item Objective Exam** ([`audit3_exam_20.py`](./benchmarks/shale_v02/audit3_exam_20.py)) | 10 unit-tested Python algorithmic coding + 10 exact-answer math/logic (`temp=0`) + 5-item `temp=0.7` | `20 / 20` | **`20 / 20`** (`v0.1` & `v0.2`, `10/10` Code + `10/10` Math) + **`5 / 5`** (`temp=0.7`) | **PASS** |
| **4. 39K Cross-32K Boundary NIAH** ([`audit4_niah_38k.py`](./benchmarks/shale_v02/audit4_niah_38k.py)) | `39,164`-tok prompt crossing `32,768` VRAM ring (Lazy KV Mirror flush + Host-RAM streaming; needles at 2K / 20K / 35K) | — | **`4 / 4` (100%) exact recall** · `19.16 GiB` VRAM · `10,496/10,496` experts · `0` CUDA errors | **PASS** |

---

## Quick Build & Run (`sm_75` Turing)

### 1. Build
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. Run (Single Modded RTX 2080 Ti 22GB Preset)
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-98304.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # optional

./presets/rtx2080ti-22gb-mod.sh --prompt "Write a CUDA kernel for warp-level reduction." --max-new 256
```

See [`presets/README.md`](./presets/README.md) for **Modded RTX 2080 Ti 22GB** (hardware-verified), **Tesla T4 16GB**, and **Stock RTX 2080 Ti 11GB** VRAM-budgeted configurations, as well as the full environment variable switch matrix (every `Shale` optimization can be individually toggled `=0` for strict fallback A/B testing).

---

## Core Turing (`sm_75`) Architecture Highlights

1. **Whole-Trunk 40-Layer Decode CUDA Graphs + Lazy `<32K` Hot-Ring KV Mirror (`STRATA_DECODE_GRAPH_SM75=1`)** — Eliminates 1,214 kernel launches/round and 28 ms `cudaMemGetInfo` stalls; cuts GPU idle gap from **19.6% → 3.4%–4.5%**.
2. **Bank-Free 128-Thread `m8n8k16` INT8 Tensor Core Suite (`STRATA_DECODE_KERNELS_SM75=1`, `STRATA_DECODE_P3_SM75=1`)** — Conflict-free `s_xq[8][8][9]` / `s_red[4][8][17]` tiling (`<= 59 regs`, `STACK == 0`, 100% occupancy) for dense `Q4_K/Q5_K/Q6_K`, GR projections, and `IQ3_S/IQ3_XXS` grouped MoE while keeping `m == 1` bit-exact.
3. **0-ULP Exact Two-Stage Split-3/3 Pruned LM Head (`STRATA_LMHEAD_PRUNE_SM75=1`)** — 219.8 MiB CTA-Tile-Major MSB `PlaneA` + exact per-256 residual L2 bound rejects **99.98%** of 248,320 rows inside the CUDA Graph (`1.051 → 0.546 ms/round`); strictly gated to `temperature == 0`, with unconditional full-vocabulary fallback to untouched `output.weight` for `temperature > 0`.
4. **Turing 64 KiB SMEM Compaction (`STRATA_PF_SM75_COMPACT=1`, Commit 14)** — Fixes a `+640 B` SMEM overflow (`66,176 > 65,536 B`) throttling `Q4_K/Q5_K` prefill, unlocking `NJ=8 / 512 th` (`1.45×–1.49×` `Q5_K` speedup, **`+5.8%–6.0%`** end-to-end prefill, 0-ULP bit-exact).
5. **Decode Glue Fusion & `float4` Vectorization (`STRATA_DECODE_V02_SM75=1`, Commit 15)** — `q4_gr_norm_v4_sm75` (`1.90×` faster, 0-ULP), fused single-block `route_and_group_sm75` (`-40` launches/round, 0-ULP), `q4_moe_combine_gr_write_v4_sm75` (0-ULP), and `q4_gr_down_q8_tc_splitk` (`rows >= 3`).
6. **v0.3 Silicon Research Bonus (`experiments/turing_int4_tc/`)** — Standalone TU102 native `IMMA.8832.S4.S4` + `LDSM.16.M88.4` prototype demonstrating **`126.3 TOPS`** pure INT4 (`STACK == 0`) and establishing Turing's `W4A8` vs `W4A4` cycle law.

---

## Credits & License

- Built on **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** and **[Strata](https://github.com/Niko1221/Strata)**, with quantization foundations from GGML.
- Released under the MIT License — see [`LICENSE`](./LICENSE).
