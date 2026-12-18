# Shale v0.8.1-tp2 Hardware Presets (`sm_75` Turing)

> **Dual-GPU TP=2 Full Deployment & Verification Guide (ZH / AI-ready)**: [`TP2_DEPLOY_GUIDE_ZH.md`](./TP2_DEPLOY_GUIDE_ZH.md)

> **Honesty & Verification Policy**: We strictly label which presets have been **locally benchmarked on physical hardware** vs. which are **VRAM-budgeted reference configurations** calculated from model/KV/expert memory footprints. We never fabricate throughput numbers for untested cards. All paths use `/path/to/...` placeholders.

| Preset File | Target GPU (`sm_75`) | VRAM / Bandwidth | Status | Recommended Quant & Strategy |
| :--- | :--- | :---: | :---: | :--- |
| [`rtx2080ti-22gb-tp2-nvlink.sh`](./rtx2080ti-22gb-tp2-nvlink.sh) / [`.json`](./rtx2080ti-22gb-tp2-nvlink.json) | **2× Modded RTX 2080 Ti 22GB (NVLink TP=2)** | 44 GiB / 2× 616 GB/s *(stock clocks & stock 250W PL)* | **Hardware-Verified (`v0.8.1-tp2`)** | `Qwen4-35B-A3B` (`v4-Standard-Mixed-Q4_K_M` + 39G BF16 PLE) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`W=8`) or `MTP-1207 (W=16)` + `80,512` bilingual draft vocab, **10,240/10,240 experts 100% VRAM-resident**, **True `1M` full-VRAM `q8_0` KV (`19.4–20.4 GiB/card`)**, co-resident CUDA `strata-vision --gpu` (`819 MiB`), **`STRATA_GPU_SAMPLE=1` + `STRATA_TP2_GPU_SAMPLE=1` + `STRATA_SPEC_REJECT=1`**, `reasoning_budget_tokens: 32768`, `answer_room: true`, `min_max_tokens: 98304`, `presence_penalty: 0.4`. |
| [`rtx2080ti-22gb-mod.sh`](./rtx2080ti-22gb-mod.sh) / [`.json`](./rtx2080ti-22gb-mod.json) | **Modded RTX 2080 Ti 22GB** | 22 GiB / 616 GB/s *(sweet spot: 7400 MHz MEM / +90 MHz GR)* | **Hardware-Verified (`v0.6`)** | `Qwen4-35B-A3B` (`SC117` abliterated `GSQ-RCO IQ3_XXS`) + `qwen4-draft-80512-bilingual.bin` + `1207 MTP`, **10,496/10,496 experts 100% VRAM-resident**, **`256K` pure VRAM hot ring (`--kv-resident 262144`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`~21.0–21.3 GiB`**, `T=0.7, top_p=0.9`, `answer_room: false`, `min_max_tokens: 32768`. |
| [`tesla-t4-16gb.sh`](./tesla-t4-16gb.sh) | **NVIDIA Tesla T4 16GB** | 16 GiB / 320 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_XXS` / `IQ2_S`) with `--vram-pool` dynamic expert streaming (`--kv-resident 8192`, `STRATA_LMHEAD_PRUNE_SM75=0` to save 225 MiB for resident experts). |
| [`rtx2080ti-11gb.sh`](./rtx2080ti-11gb.sh) | **Stock RTX 2080 Ti 11GB** | 11 GiB / 616 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_XXS` / `IQ2_XXS`) with partial VRAM expert pool + CPU/PCIe expert offload (`--kv-resident 4096`, `STRATA_LMHEAD_PRUNE_SM75=0`), or 7B–14B dense / smaller MoE models 100% in VRAM. |

> **Generating `qwen4-draft-80512-bilingual.bin`**: Use [`tools/build_draft_vocab.py`](../tools/build_draft_vocab.py) with `--k 80512 --mode bilingual-balanced --wave-align 2176` to build the compact `80,512`-row wave-aligned EN+ZH+Code draft vocabulary (saving `84 MiB` VRAM and cutting Draft Head time by `-34.6%` vs 131K), or omit `--draft-vocab-file` and pass `--draft-vocab 151552`.

> **Quantized Model & Anti-Reasoning-Loop Notice**:
> - **Dual-GPU `v0.8.1-tp2` (`Q4_K_M`)**: Use `temperature: 0.7`, `top_p: 0.9`, `top_k: 20`, **`presence_penalty: 0.4`**, and `"reasoning_loop_recovery": "recover"` (verified cleanest on long 3D/code generation and DeepSeek Harness tasks).
> - **Single-GPU `v0.6.0` (`GSQ-RCO IQ3_XXS`)**: Match `GSQ-RCO IQ3_XXS` (`3.25 bpw` mixed-precision) with `T=0.7, top_p=0.9` and `"reasoning_loop_recovery": "recover"` (avoid high `presence_penalty` on aggressive 3-bit quants unless troubleshooting loops).

> **GPU Vision Tower (`"vision": { "gpu": true }`)**: Fully supported and hardware-verified on **Dual-GPU 44GB (`--tp 2`, `v0.8`)** — build `terminal/tools/vision` with `-DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75-real`, set `--vram-reserve-mib 1536`, and enable `"vision": { "gpu": true }` (`819 MiB` VRAM, `0.4 s` GPU load alongside `1M` full-VRAM `Q4_K_M` + `DFlash2-Q4`, pre-configured in [`rtx2080ti-22gb-tp2-nvlink.json`](./rtx2080ti-22gb-tp2-nvlink.json)). On **Single-Card 22GB**, keep `"vision": { "gpu": false }` (CPU vision) when running a `256K` hot ring + 100% resident experts to avoid OOM.

> **Preventing Thinking & Client Truncation (`reasoning_budget_tokens` + `answer_room` + `min_max_tokens`)**:
> - **Dual-GPU `v0.8.1-tp2` (Recommended Production Default — DO NOT copy old single-GPU `v0.6` settings!)**: Set `"reasoning_budget_tokens": 32768`, **`"answer_room": true`**, **`"min_max_tokens": 98304`**, and `"reasoning_loop_recovery": "recover"` in `rtx2080ti-22gb-tp2-nvlink.json` (and set your frontend/agent client to `contextWindow: 1048576`, `maxTokens: 131072`). Why? Setting `min_max_tokens: 32768` alongside `reasoning_budget_tokens: 32768` + `answer_room: false` lets 32K thinking consume the entire output budget and leaves zero room for complex code/HTML output!
> - **Single-GPU `v0.6.0` (`--tp 1`)**: Uses `"min_max_tokens": 32768` and `"answer_room": false` for `256K/512K` hybrid ring memory budgets.

> **Clock Sweet Spot (Modded 2080 Ti 22GB)**: In P2 compute state, `MEM=+1200` (~7,400 MHz effective) + `GR=+90 MHz` delivers the best sustained throughput without thermal throttling. Higher core offsets (`GR=+120 MHz`) hit 75–77°C under sustained load and throttle below `+90 MHz`.

## Environment Variable Reference (`v0.1` → `v0.6`)

Every Shale optimization can be individually disabled with `=0` for strict A/B testing (`ALL=0` cleanly reverts to the unmodified baseline).

### Core Baseline (`v0.1` → `v0.3.5`)

| Env Var | Default | Release | Effect |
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
| `STRATA_UVA_QSA` | `1` | `v0.3.1` | UVA hybrid hot/cold ring QSA (`256K` VRAM hot ring + `512K` UVA, `0 B` extra VRAM) |
| `STRATA_SPEC_REJECT` | `1` | `v0.3.4` | 100% lossless GPU Leviathan speculative rejection sampling + `0.90` 1-hot gate |
| `STRATA_TAIL_GRAPH` | `1` | `v0.3.4` | Verify-Tail CUDA Graph capturing `copy2 → output_rows → LM head → gpu_sample` |
| `STRATA_Q6K_IMMA_ALLM` | `1` | `v0.3.4` | `Q6_K IMMA.8816` persistent LM Head across all `M=3..8` |
| `STRATA_DENSE_SPLITK4` | `1` | `v0.3.4` | 68-SM deterministic 4-Warp Split-K wave-tail fix |
| `STRATA_QSA_INDEX_OPT` | `1` | `v0.3.5` | 8-lane subwarp `__ldcs` QSA score + 3-kernel Turing `MATCH.ANY` Split-N Top-K (`2.09×`) |

### Prefill Overhaul (`v0.4` · `M1–M15`, `2.11×` 16K Cold Prefill, `0 B` Extra VRAM)

| Env Var | Default | Milestone | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_PF_QSA_UNION` | `1` | `M1` | QSA Union SMEM bitmap sparse-page prefetch |
| `STRATA_PF_I8M_M2A` / `STRATA_PF_I8M_K128` | `1` | `M2` | Compact MoE task table + zero-spill `i8m_k128` (`NJ=8` 2-CTA / `NJ=2` 3-CTA) |
| `STRATA_PF_GDN_SM75` | `1` | `M3` | Turing `sm_75` 2-CTA/SM zero-spill GDN MMA kernel (`1.49×` GDN speedup) |
| `STRATA_PF_M4_FUSE` .. `STRATA_PF_M6_OPT` | `1` / `15` | `M4–M6` | Zero-ULP in-place GR/GDN `i8m` fusion, `gemm_f32_n1_v4`, `cublasSgemm`, 16 MB embed broadcast |
| `STRATA_PF_M7_OPT` / `STRATA_PF_M9_OPT` | `1` | `M7, M9` | Full-rate Turing FP16 TC for BF16 GEMM (`zero-VRAM xh_f16`) & QSA indexer score (`4.65×`) |
| `STRATA_PF_M8_OPT` | `7` | `M8` | Fused sliding-window `conv4+gdn_norm`, `mul_sigmoid_v4+i8m` & async DMA state D2H |
| `STRATA_PF_M10_FP16TC` | `1` | `M10` | Full-rate FP16TC dense K-quant & `Q8_0` SoA dequant + direct FP16 epilogue (`+421.7 tok/s`) |
| `STRATA_PF_M11_OPT` | `7` | `M11` | GR FP16 pipeline, `256/4` `down_inject` FP16TC split & `moe_sum` `mul_sigmoid` fusion |
| `STRATA_PF_M12_OPT` | `15` | `M12` | MoE `{32,64}` binning, `NJ=4`, SMEM codebooks & native `IQ1_M (T=29)` `i8m_k128` |
| `STRATA_PF_M13_OPT` | `15` | `M13` | Single-plane FP16TC GDN, `B.wqkv_gate`/`gdn_out_v4` direct FP16 & dead FP32 skip |
| `STRATA_PF_M14_OPT` | `7` | `M14` | MoE `dx_/gu_` FP16 128-bit dead-SMEM epilogue, `swiglu_f16` & Dual-KV `Bc=16` QSA Union |
| `STRATA_PF_M15_OPT` | `14` | `M15` | GDN `qkv_` FP16 direct, `B.wo` direct FP16→GR & half-size FP16 Embed H2D (`bit0` opt-in) |

### Decode & GPU Penalty Overhaul (`v0.5` · `D1–D6-D`)

| Env Var | Default | Milestone | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_DENSE_V05` | `1` | `D1` | Converged dense SoA Split-K 2W/16W & BF16 router Split-K |
| `STRATA_GR_V05` | `15` | `D2` | Fused GR down TC, deferred MoE+GR norm, multi-CTA `gate_mean` & SharedExp SwiGLU+Q8_1 |
| `STRATA_GDN_V05` | `1` | `D3` | Zero-snapshot GDN ping-pong state banks + lightweight 0-ULP replay |
| `STRATA_D4_V05` | `15` | `D4` | Single-graph GDN bank swap, `1× embed+at_` fusion, zero-memcpy tail, Layer-0 PLE overlap & spin sync |
| `STRATA_MOE_V05` | `1` | `D5` | Multi-CTA zeroing + SMEM bitmask dedup for `route_and_group_lpt` |
| `STRATA_D6B_V05` | `7` | `D6-B` | Fused K+V UVA ring store, 68-SM `fdec` Split-KV & `reduce+gate+Q8_1` fusion |
| `STRATA_GPU_PENALTY_V05` | `1` | `D6-D` | Zero-spill full-GPU sliding-window penalty kernel, Tail Graph mode 4 & lossless spec-reject under penalties |

### 512K Long-Context, Decode-Bubble & Draft-Head Overhaul (`v0.6` · `5,955 tok/s` 16K PF / `583.8 tok/s` Code / `510K` `3,988` PF & `188` DEC)

| Env Var | Default | Milestone | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_PF_LONGCTX_V06` | `3` | `v0.6` | `bit0`: 2-pass `float4` + `MATCH.ANY` SMEM QSA Top-K; `bit1`: L2-friendly multi-T FP16 TC QSA Score (`0-ULP`) |
| `STRATA_MOE_CTA_V06` | `1` | `v0.6` | Universal SM-aware persistent MoE CTA sizing (`2×SM@M2..6`, `3×SM@M7..8`) |
| `STRATA_PF_512K_V06` | `1` | `v0.6` | `bit0`: Coalesced 2KB/block UVA cold-KV burst staging pool (`+34.5%` 510K PF); `bit1` (`=3` opt-in): FP16 `idx_pool` (`-266 MiB` net VRAM) |
| `STRATA_DHQ4_FINALIZE_FAST` | `1` | `v0.6 A-1` | `O(1)` 1-hot early exit (`top1_raw >= 0.90`) + 4-pass `MATCH.ANY` Top-64 bitonic `spec_finalize` (`-34.6%` Draft Head time with `80,512` bilingual vocab) |
| `STRATA_DECODE_BUBBLE_V06` | `15` | `v0.6 A-2a` | Eliminate CUDA Graph recaptures (`room >= 2048`), RAM poll stalls & embed→L0 gap via `O(1)` flat caches |
| `STRATA_DEC_512K_V06` | `3` | `v0.6` | `0 B`-extra-VRAM per-layer GPU cross-step cold-block cache & 15-bit QSA Top-K for `256K–512K` decode (`188.0 tok/s` at `510K`) |
| `STRATA_BF16_GEMV_V06` | `3` | `v0.6 A-3a` | Low-register Split-K (`bit0`: `M2..8`) & `uint4` 4-row BF16 GEMV (`bit1`: `M1`) for `sm_75` |

### Dual-GPU NVLink TP=2 & GPU `T > 0` Sampling (`v0.8` → `v0.8.1-tp2`)

> **CRITICAL**: `python3 -m serve.server` does **NOT** read `STRATA_*` variables from the `.json` config file! Always export all `STRATA_*` variables in your launch script (see [`rtx2080ti-22gb-tp2-nvlink.sh`](./rtx2080ti-22gb-tp2-nvlink.sh) and [`TP2_DEPLOY_GUIDE_ZH.md`](./TP2_DEPLOY_GUIDE_ZH.md)).

| Env Var | Recommended | Release | Effect |
| :--- | :---: | :---: | :--- |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | `v0.8` | Deterministic GPU 0 / GPU 1 ordering matching `nvidia-smi topo -m` |
| `STRATA_Q8_OUTPUT_SOA` | `1` | `v0.8` | `Q8_0` output SoA layout for `sm_75` |
| `STRATA_KQ_SOA` | `1` | `v0.8` | `K/Q` SoA layout |
| `STRATA_MOE_DET` | `1` | `v0.8` | Deterministic MoE routing order across ranks |
| `STRATA_SUFFIX_CURSOR` | `0` | `v0.8` | **Must be `0` on TP=2** (disables legacy suffix cursor overhead) |
| `STRATA_PF_F16ACC_SM75` | `3` | `v0.8` | `sm_75` FP16-accum prefill Tensor Core path |
| `STRATA_TP2_HC_SPLIT` | `1` | `v0.8` | TP=2 HyperConnection shard split |
| `STRATA_TP2_MOE64` | `1` | `v0.8` | TP=2 64-expert-per-rank MoE dispatch |
| `STRATA_GR_UP_512` | `1` | `v0.8` | `512`-wide GR up-projection kernel |
| `STRATA_TP2_AG_SKIP_F32` | `1` | `v0.8` | Skip redundant FP32 cast on TP=2 AllGather (`wire=FP16`) |
| `STRATA_POLY_DF2_QUANT` | `q4_0` | `v0.8` | Quantize DFlash2 drafter weights to `Q4_0` on load (`570 MiB` VRAM, fastest) |
| `STRATA_DCUT` | `1` | `v0.8` | Dynamic DFlash2 block-window cutoff (`choose_block`) |
| `STRATA_DF2_BREAKER` | `0` | `v0.8` | **Must be `0`** (prevents false circuit-breaker pause during high-entropy CoT) |
| `STRATA_DCUT_SLOPE_FLOOR` | `0.03` | `v0.8` | TP=2 tuned D-cut slope floor (wider speculative acceptance window) |
| `STRATA_TP2_MOE_CTAS` | `102` | `v0.8` | TP=2 persistent MoE CTA count tuned for 68-SM RTX 2080 Ti |
| `STRATA_GPU_SAMPLE` | `1` | `v0.8.1-tp2` | **Must be `1`** — enables GPU `T > 0` sampler |
| `STRATA_TP2_GPU_SAMPLE` | `1` | `v0.8.1-tp2` | **Must be `1`** — enables TP=2 sharded-vocab GPU sampling + sliding penalties (`0-spill`, eliminates `7.95 MB/round` D2H logits copy & CPU sampling) |
| `STRATA_SPEC_REJECT` | `1` | `v0.8.1-tp2` | **Must be `1`** — enables 100% lossless Leviathan speculative rejection sampling on DFlash2 (`+6.5pp` acceptance on long code at `T=0.7`) |
