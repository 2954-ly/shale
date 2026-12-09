# Shale Hardware Presets (`sm_75` Turing)

> **Honesty & Verification Policy**: We strictly label which presets have been **locally benchmarked on physical hardware** vs. which are **VRAM-budgeted reference configurations** calculated from model/KV/expert memory footprints. We never fabricate throughput numbers for untested cards.

| Preset File | Target GPU (`sm_75`) | VRAM / Bandwidth | Status | Recommended Quant & Strategy |
| :--- | :--- | :---: | :---: | :--- |
| [`rtx2080ti-22gb-mod.sh`](./rtx2080ti-22gb-mod.sh) / [`.json`](./rtx2080ti-22gb-mod.json) | **Modded RTX 2080 Ti 22GB** | 22 GiB / 616 GB/s | **Hardware-Verified** | `Qwen4-35B-A3B` (`IQ3_S`), **10,496/10,496 experts 100% VRAM-resident**, 32K hot VRAM `q8_0` KV + 524K pinned RAM, peak `19.21–19.23 GiB`. |
| [`tesla-t4-16gb.sh`](./tesla-t4-16gb.sh) | **NVIDIA Tesla T4 16GB** | 16 GiB / 320 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_S` or `IQ2_S`) with `--vram-pool` dynamic expert streaming (`--kv-resident 8192`, disable M3 225 MiB index if tight on VRAM). |
| [`rtx2080ti-11gb.sh`](./rtx2080ti-11gb.sh) | **Stock RTX 2080 Ti 11GB** | 11 GiB / 616 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_S` / `IQ2_XXS`) with partial VRAM expert pool + CPU/PCIe expert offload (`--kv-resident 4096`, `STRATA_LMHEAD_PRUNE_SM75=0` to save 225 MiB for resident experts), or 7B–14B dense / smaller MoE models 100% in VRAM. |

## Environment Variable Reference

| Env Var | Default (`v0.1`) | Effect |
| :--- | :---: | :--- |
| `STRATA_PF_I8MMA_TURING` | `1` (recommended) | Turing `sm_75` INT8 TC prefill GEMM |
| `STRATA_Q8_V70` | `1` (recommended) | Vectorized `q8_0` KV attention |
| `STRATA_GDN_MMA_TURING` | `1` (recommended) | Turing FP16 dual-`m16n8k8` GDN prefill (`2.95×` GDN speedup) |
| `STRATA_DECODE_GRAPH_SM75` | `1` | Whole-Trunk 40-layer CUDA Graphs + Lazy `<32K` Hot-Ring KV Mirror |
| `STRATA_DECODE_KERNELS_SM75` | `1` | Bank-free 128-th `m8n8k16` INT8 TC dense & GR kernels |
| `STRATA_DECODE_P3_SM75` | `1` | `IQ3_S/XXS` grouped MoE INT8 TC + `n_out=2048` K-split |
| `STRATA_LMHEAD_PRUNE_SM75` | `1` | Exact Split-3/3 pruned LM Head (`temp==0` only; costs 225.6 MiB VRAM) |
| `STRATA_PF_SM75_COMPACT` | `1` *(v0.2)* | 64 KiB SMEM compaction unlocking `NJ=8 / 512 th` for `Q5_K/Q4_K` prefill (`=0` to disable) |
| `STRATA_DECODE_V02_SM75` | `1` *(v0.2)* | Decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`, `gr_down >= 3`) (`=0` to disable) |
