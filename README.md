# Shale — High-Performance Local LLM Engine for NVIDIA Turing (`sm_75`) RTX 2080 Ti 22GB

> **Version & Track Notice (Please pick the edition matching your GPU setup)**:
> - **Single-GPU Users (1× RTX 2080 Ti 22GB) → Stay on `v0.6.0` (`Single-GPU Edition`)**: `v0.8.0-tp2` is specifically a **Dual-GPU NVLink TP=2** release. **The Single-GPU track remains on `v0.6.0`** (`v0.8.0-tp2` preserves `--tp 1` zero-regression compatibility, but adds no single-GPU-only features; use `v0.6.0` if you need `--batch 8` concurrency).
> - **Dual-GPU Users (2× RTX 2080 Ti 22GB + NVLink) → Use `v0.8.1-tp2` (`Dual-GPU NVLink TP=2 Edition`)**: True NVLink P2P tensor parallelism, 44 GB full-VRAM `Q4_K_M`, true 1M context with zero host offload, and **TP=2 sharded-vocab GPU `T > 0` sampling + lossless Leviathan speculative rejection (`STRATA_TP2_GPU_SAMPLE=1`)** (`T=0.7` real coding reaches `369.5 tok/s`, `99.0%` of `T=0.0` `373.2 tok/s`; `T=1.0, top_k=0` accelerates `10.2×–13.7×`).
> - **Dual-GPU Deployment & Verification Guide (AI-ready)**: [`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md) (full `STRATA_*` env vars, native 39G BF16 PLE requirement, `answer_room: true` + `min_max_tokens: 98304`, CUDA GPU `strata-vision` build, and 5-point acceptance checklist).

---

## Edition Matrix: Single-GPU (`v0.6.0`) vs Dual-GPU (`v0.8.1-tp2`)

| Dimension | 🟢 **Single-GPU: `Shale v0.6.0`** | 🔵 **Dual-GPU: `Shale v0.8.1-tp2`** |
| :--- | :--- | :--- |
| **Target Hardware** | **1× RTX 2080 Ti 22GB** (`sm_75`) | **2× RTX 2080 Ti 22GB + NVLink NV2** (44 GB) |
| **Branch / Tag** | `exp-v05-decode-sm75` · `v0.6.0-single-gpu` | `main` / `exp-v08-tp2-nvlink` · `v0.8.1-tp2` |
| **Release Status** | **Latest Single-GPU Stable (unchanged in v0.8)** | **Latest Dual-GPU Sealed (Stock 250W · 100% 0-Spill)** |
| **Primary Model** | `Qwen4-35B-A3B` (`IQ3_XXS`) | `Qwen4-35B-A3B` (**`v4-Standard-Mixed-Q4_K_M`**, 4-bit) |
| **16K Cold Prefill** | `5,954.6 tok/s` | **`9,800.8 tok/s`** (`W=16`: `9,604.3` / `64K`: `8,975.1`) |
| **Peak Code Decode** | `583.8 tok/s` (`W=8`) | **`973.4 tok/s`** (`W=16 MTP`, single-task burst `700.7`) |
| **Daily Comprehensive** | `266 – 345 tok/s` | **`435 – 468 tok/s`** (`DFlash2-Q4`, 20 tasks in 8.5s) |
| **Max Context Tested** | **`510K`** Hybrid RAM (`3,987.8 PF / 188.0 DEC`) | **True `1M` (`1,048,192`) Full-VRAM 0-Swap** (`6,156.3 PF / 268.8 DEC`) |
| **Batch Concurrency** | ✅ `--batch 8` (`413.4 tok/s` agg, `3.29×`) | ⚠️ `--tp 2` is single-stream only (`--batch 0`) |
| **Quality & Stability** | `63K` KLD `100% Top-1` · 352K 3-Needle 3/3 | Final IQ20 **`19/20 PASS`** (`0 anomalies`) · `62K→5K` **`PASS_CLEAN`** |
| **Preset / Launch** | `presets/rtx2080ti-22gb-mod.json` (`--tp 1`) | `--tp 2 --kv q8_0 --vram-pool --prompt-batch 4096` |

---

## 🟢 Single-GPU Track: `Shale v0.6.0` (1× RTX 2080 Ti 22GB)
- Remains the recommended stable release for single-card 22GB users.
- Highlights: `5,955 tok/s` 16K cold prefill, `583.8 tok/s` code peak, `510K` hybrid long-context (`3,988 PF / 188 DEC`), `B=8` concurrent aggregate `413.4 tok/s`, and `min_max_tokens: 32768` anti-truncation.

## 🔵 Dual-GPU NVLink Track: `Shale v0.8.1-tp2` (2× RTX 2080 Ti 22GB NVLink)
- Built specifically for dual 2080 Ti 22GB with NVLink NV2 (stock 250W, zero overclocking, 100% 0-spill on all new/modified kernels).
- **`v0.8.1-tp2` Patch Highlights (TP=2 `T > 0` GPU Sampling & Spec-Reject)**:
  - Eliminates the per-round `7.95 MB` PCIe D2H full-vocab logits copy and single-threaded CPU penalty/sampling bottleneck on TP=2 via sharded on-GPU sliding penalties + Top-128 extraction (`2.1 KB/row`) + exact Rank-0 host merge + lossless Leviathan speculative rejection sampling for DFlash2 (`STRATA_GPU_SAMPLE=1` + `STRATA_TP2_GPU_SAMPLE=1` + `STRATA_SPEC_REJECT=1`; 8/8 kernels verified 0-spill on `sm_75`).
  - Hardware-verified on dual 2080 Ti NVLink (`Q4_K_M + DFlash2 W=8`, `n=3` real ~4,300-token coding HTTP): **`T=0.7, top_p=0.9, pp=0.4` reaches `369.5 tok/s` (`366.6` E2E, `65.85%` draft acc, `0/3` empty)** — matching `99.0%` of `T=0.0` (`373.2 tok/s`), and **`T=1.0, top_k=0` accelerates `10.2×–13.7×`** (`22.4 → 228–305 tok/s`); on `Q4_K_S + MTP`, `T=0.7 pp=0.4` improves **`+19.4%`**.
- Highlights:
  - **True NVLink P2P TP=2**: custom LL-AllReduce, lock-free DualSpin coordinator, 0-SM async 3-way prefill overlap, true `PB=4096`.
  - **0-Spill Turing Kernels**: register-butterfly `Q8_0 IMMA.8816` (`M5..16`), 4-warp low-reg `Q6_K IMMA` (`M2..16`), bit-shift single-read `M16 BF16 Split-K`, load-time `BF16→Q8_0 SoA GR`.
  - **Pure `Q4_K_M` Numbers**: `9,800.8 tok/s` 16K prefill, `973.4 tok/s` peak decode (`SHA16=a048525e58ee3635`), `435–468 tok/s` daily comprehensive, **True 1M (`1,048,192 tok`) Full-VRAM `q8_0` at `6,156.3 PF (170.3s) / 268.8 DEC` (`20.0/19.4 GB`, `58–61°C`)**, `19/20` IQ20 PASS, and DeepSeek Harness `62K→5K` auto-compaction **`PASS_CLEAN`**.
### Best Production Configuration (`v0.8.1-tp2` Dual-GPU — Anti-Truncation, Required Switches & Honest Speed Guide)

> **Full Step-by-Step AI-Ready Guide (ZH)**: [`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md) · **Ready-to-Use Presets**: [`presets/rtx2080ti-22gb-tp2-nvlink.sh`](./presets/rtx2080ti-22gb-tp2-nvlink.sh) / [`.json`](./presets/rtx2080ti-22gb-tp2-nvlink.json) · **Full Env Table**: [`presets/README.md`](./presets/README.md)

1. **Thinking Budget & Anti-Truncation Server JSON** *(do NOT copy single-GPU `v0.6`'s `answer_room: false` + `min_max_tokens: 32768` to dual-GPU)*:
   - `"reasoning_budget_tokens": 32768` (max thinking budget — prevents premature CoT truncation on hard coding/3D tasks)
   - `"answer_room": true` + `"min_max_tokens": 98304` + `"reasoning_loop_recovery": "recover"` (reserves full answer budget beyond 32K thinking & overrides small client 4K/8K defaults; optional opt-in `"reasoning_plan_loop_recovery": true` & `"content_loop_recovery": true` are also available for long Agent sessions to catch `"Let me ..."` planning loops without rebuilding the engine)
   - `"sampling": { "temperature": 0.7, "top_p": 0.9, "top_k": 20, "presence_penalty": 0.4 }`
   - `--vram-reserve-mib 1536` when enabling CUDA GPU vision (`"vision": { "gpu": true }`), or `256` for text-only
   - **Frontend / Agent Client Sync**: set `contextWindow: 1048576` and `maxTokens: 131072` (prevents early client compaction at 32K–40K).
2. **Required Environment Switches** *(`presets/rtx2080ti-22gb-tp2-nvlink.json` now embeds the full `"env"` block directly for `serve.server`; if using a custom JSON without `"env"`, export all `STRATA_*` variables in your launch script!)*:
   - **Critical `v0.8.1-tp2` `T > 0` switches**: `STRATA_GPU_SAMPLE=1`, `STRATA_TP2_GPU_SAMPLE=1`, `STRATA_SPEC_REJECT=1`
   - **Core TP=2 & DFlash2 switches**: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_TP2_HC_SPLIT=1`, `STRATA_TP2_MOE64=1`, `STRATA_GR_UP_512=1`, `STRATA_TP2_AG_SKIP_F32=1`, `STRATA_TP2_MOE_CTAS=102`, `STRATA_POLY_DF2_QUANT=q4_0`, `STRATA_DCUT=1`, `STRATA_DF2_BREAKER=0`, `STRATA_DCUT_SLOPE_FLOOR=0.03`, `STRATA_SUFFIX_CURSOR=0` (plus the `v0.1–v0.6` baseline switches in [`presets/rtx2080ti-22gb-tp2-nvlink.sh`](./presets/rtx2080ti-22gb-tp2-nvlink.sh)).
3. **Exact Verified Model & Asset Download URLs** *(no searching required — mirror: replace `huggingface.co` with `hf-mirror.com`)*:
   - **Main Model (`Q4_K_M`, 19.56 GB, recommended)**: https://huggingface.co/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf
   - **Native BF16 PLE (39.06 GB, 0 VRAM, safe on 46 GB+ RAM via `mmap`)**: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
   - **Fallback `PLE-Q8_0` (21.8 GB, for 32–48 GB RAM; avoid `PLE-Q4`)**: https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf
   - **DFlash2 Drafter (754 MB, required for daily TP=2)**: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 (`config.json` + `model.safetensors`)
   - **Optional MTP `W=16` Drafter**: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
   - **Optional GPU Vision `mmproj` (586 MB)**: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf
   - **Official Tokenizer**: https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `chat_template.jinja`)
   - **80,512 Bilingual Draft Vocab**: generated locally via `python3 tools/build_draft_vocab.py --tokenizer /path/to/tokenizer --k 80512 --mode bilingual-balanced --wave-align 2176 --out qwen4-draft-80512-bilingual.bin`
4. **Real-World Speed Expectations** (`NVLink NV2`, ~84 rounds/s):
   - **Real `T=0.7` Speed Ranges**: High-entropy ZH/chat Q&A (`50–55%` acc): **`250–300 tok/s`** · Long real coding (`65–75%` acc): **`350–450 tok/s`** (community verified `369.5 tok/s`) · `T=0.0` DFlash2 benchmark: **`435–468 tok/s`** · High-accept / `MTP W=16` peak: **`600–973 tok/s`** · `16K` prefill: **`8,200–9,800 tok/s`**.

- **Known Scope**: `--tp 2 --batch N` is not yet implemented for Rank-1 sync; use `v0.6.0` (`--tp 1 --batch 8`) for multi-slot batching.

## Credits
Built on the open-source **PolyStrata / Strata** engine architecture.
