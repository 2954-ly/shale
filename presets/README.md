# Shale v0.3.5 Hardware Presets (`sm_75` Turing)

> **Honesty & Verification Policy**: We strictly label which presets have been **locally benchmarked on physical hardware** vs. which are **VRAM-budgeted reference configurations** calculated from model/KV/expert memory footprints. We never fabricate throughput numbers for untested cards. All paths use `/path/to/...` placeholders.

| Preset File | Target GPU (`sm_75`) | VRAM / Bandwidth | Status | Recommended Quant & Strategy |
| :--- | :--- | :---: | :---: | :--- |
| [`rtx2080ti-22gb-mod.sh`](./rtx2080ti-22gb-mod.sh) / [`.json`](./rtx2080ti-22gb-mod.json) | **Modded RTX 2080 Ti 22GB** | 22 GiB / 616 GB/s | **Hardware-Verified (`v0.3.5`)** | `Qwen4-35B-A3B` (`IQ3_XXS` / `IQ3_S`) + `qwen4-draft-131072-enzh.bin` + `1207 MTP`, **10,496/10,496 experts 100% VRAM-resident**, **`128K` pure VRAM hot ring (`--kv-resident 131072`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`18.85 GiB`**. |
| [`tesla-t4-16gb.sh`](./tesla-t4-16gb.sh) | **NVIDIA Tesla T4 16GB** | 16 GiB / 320 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_S` or `IQ2_S`) with `--vram-pool` dynamic expert streaming (`--kv-resident 8192`, disable M3 225 MiB index if tight on VRAM). |
| [`rtx2080ti-11gb.sh`](./rtx2080ti-11gb.sh) | **Stock RTX 2080 Ti 11GB** | 11 GiB / 616 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_S` / `IQ2_XXS`) with partial VRAM expert pool + CPU/PCIe expert offload (`--kv-resident 4096`, `STRATA_LMHEAD_PRUNE_SM75=0` to save 225 MiB for resident experts), or 7B–14B dense / smaller MoE models 100% in VRAM. |

> **Generating `qwen4-draft-131072-enzh.bin`**: Use [`tools/build_draft_vocab.py`](../tools/build_draft_vocab.py) to build the 131K EN+ZH bilingual draft vocabulary (fixing the `-26.4 tok/s` Chinese truncation penalty from 98K EN-only draft vocabularies), or omit `--draft-vocab-file` and pass `--draft-vocab 151552`.

## Environment Variable Reference (`v0.1` → `v0.3.5`)

Every Shale optimization can be individually disabled with `=0` for strict A/B testing (`ALL=0` matches the baseline `512/512` `0-ULP` bit-exact).

| Env Var | Default (`v0.3.5`) | Release | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_PF_I8MMA_TURING` | `1` | `v0.1` | Turing `sm_75` INT8 TC prefill GEMM |
| `STRATA_Q8_V70` | `1` | `v0.1` | Vectorized `q8_0` KV attention |
| `STRATA_GDN_MMA_TURING` | `1` | `v0.1` | Turing FP16 dual-`m16n8k8` GDN prefill (`2.95×` GDN speedup) |
| `STRATA_DECODE_GRAPH_SM75` | `1` | `v0.1` | Whole-Trunk 40-layer CUDA Graphs + Lazy Hot-Ring KV Mirror |
| `STRATA_DECODE_KERNELS_SM75` | `1` | `v0.1` | Bank-free 128-th `m8n8k16` INT8 TC dense & GR kernels |
| `STRATA_DECODE_P3_SM75` | `1` | `v0.1` | `IQ3_S/XXS` grouped MoE INT8 TC + `n_out=2048` K-split |
| `STRATA_LMHEAD_PRUNE_SM75` | `1` | `v0.1` | Exact Split-3/3 pruned LM Head (`temp==0` only; costs 225.6 MiB VRAM) |
| `STRATA_PF_SM75_COMPACT` | `1` | `v0.2` | 64 KiB SMEM compaction unlocking `NJ=8 / 512 th` for `Q5_K/Q4_K` prefill |
| `STRATA_DECODE_V02_SM75` | `1` | `v0.2` | Decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`, `gr_down >= 3`) |
| `STRATA_IQ3_SOA` / `STRATA_IQ2_SOA` | `1` | `v0.3` / `v0.3.3` | Tile-Local SoA + universal `5×5` persistent `IQ2/IQ3` MoE megakernel (`39/40` layers) |
| `STRATA_DENSE_SOA` / `STRATA_Q8_DENSE_SOA` | `1` | `v0.3` | `0 B`-padding `R_TILE=32` K-Quant/`IQ4_XS` & Dual-Plane `Q8_0` SoA dense kernels |
| `STRATA_GPU_SAMPLE` | `1` | `v0.3` | Full-vocab GPU `T > 0` sampling eliminating 320 MB D2H copies |
| `STRATA_UVA_QSA` | `1` | `v0.3.1` | UVA hybrid hot/cold ring QSA (`128K` VRAM hot ring + `512K` UVA, `0 B` extra VRAM, continuous CUDA Graphs) |
| `STRATA_SPEC_REJECT` | `1` | `v0.3.4` | 100% lossless GPU Leviathan speculative rejection sampling + `top1_raw >= 0.90` 1-hot confidence gate |
| `STRATA_TAIL_GRAPH` | `1` | `v0.3.4` | Verify-Tail CUDA Graph capturing `copy2 → output_rows → LM head → gpu_sample` (`99.61%` graphed) |
| `STRATA_Q6K_IMMA_ALLM` | `1` | `v0.3.4` | `Q6_K IMMA.8816` persistent LM Head across all `M=3..8` (`-40.3%` LM Head latency) |
| `STRATA_DENSE_SPLITK4` | `1` | `v0.3.4` | 68-SM deterministic 4-Warp Split-K wave-tail fix (`wq 8192×2048` `+13.1%–18.5%`) |
| `STRATA_QSA_INDEX_OPT` | `1` | `v0.3.5` | 8-lane subwarp `__ldcs` QSA score + 3-kernel Turing `MATCH.ANY` Split-N parallel Top-K (`2.09×`, 0-ULP) |
