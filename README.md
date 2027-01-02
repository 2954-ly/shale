# Shale — High-Performance Local LLM Engine for NVIDIA Turing (`sm_75`) RTX 2080 Ti 22GB

**English** · [简体中文](./README_ZH.md) · [Model & BF16 Table Manifest (`MODELS.md`)](./MODELS.md) · [Speed Reproduction (`BENCHMARK_REPRO_GUIDE.md`)](./BENCHMARK_REPRO_GUIDE.md) · [AI Agent Setup (`AGENTS.md`)](./AGENTS.md) · [Presets (`presets/`)](./presets/README.md) · [NemoChonk-Nano-95B-A7B Support Summary](./docs/NEMOCHONK-SUPPORT-SUMMARY.md)

> **📌 Quick Track Routing (Read Before Downloading)**
> - **🟢 Single-GPU (1× RTX 2080 Ti 22GB) → Use `v0.6.1-single-gpu` (branch `single-gpu`)**: Latest single-GPU stable hotfix, **ONLY adapted for `GSQ-RCO IQ3_XXS`** (no other quants adapted), with deterministic `T=0` decoding, `max_tokens <= 2048` compaction exemption, and `--batch 8` concurrency.
> - **🔵 Dual-GPU NVLink (2× RTX 2080 Ti 22GB + NVLink) → Use `v0.8.2-tp2` (branch `main`)**: Unified 0-spill binary supporting **all 3 verified models** (`v4-Q4_K_M` peak **`996.9 tok/s`**, `GSQ-RCO-Q4_K_S` 39/40 `IQ4_XS` built-in MTP **`958.8 tok/s`**, `v4-Q6_K` Plan-1 6-bit 1M **`913.6 tok/s`**) with true 1M context and co-resident CUDA GPU vision.
> - **⚡ Drafter Recommendation (Peak vs Daily)**: **Peak speeds (`913–997 tok/s`) are measured with `MTP W=16`**; for **daily coding, multi-task, and long-horizon work, the default `DFlash2 W=8` preset is recommended** (`396–452 tok/s` aggregate, steadier and easier to live with). See **[`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md)** to switch to `MTP W=16`.
> - **⚠️ Do NOT download a separate MTP file for `GSQ-RCO` models (`IQ3_XXS` / `Q4_K_S`)!** Their `blk.40` MTP draft weights are **already built into the main GGUF** (do NOT pass `--draft-model`). `qwen4-draft-80512-bilingual.bin` is a 315 KB locally generated draft vocabulary table, NOT an MTP model. See **[`MODELS.md`](./MODELS.md)**.
> - **🤖 Deploying with an AI Agent?** Point Claude Code / Cursor / Codex / `dsh` to **[`AGENTS.md`](./AGENTS.md)** and **[`presets/models.json`](./presets/models.json)** directly (do NOT run upstream PolyStrata's `START-HERE.bat` or `docs/AI_SETUP.md`).

---

## Edition Matrix: Single-GPU (`v0.6.1`) vs Dual-GPU (`v0.8.2-tp2`)

| Dimension | 🟢 **Single-GPU: `v0.6.1-single-gpu`** | 🔵 **Dual-GPU: `v0.8.2-tp2`** |
| :--- | :--- | :--- |
| **Target Hardware** | **1× RTX 2080 Ti 22GB** (`sm_75`) | **2× RTX 2080 Ti 22GB + NVLink NV2** (44 GB, stock 250W) |
| **Branch / Tag** | **`single-gpu`** · **`v0.6.1-single-gpu`** | **`main`** · **`v0.8.2-tp2`** |
| **Adapted Model(s)** | **`GSQ-RCO IQ3_XXS` ONLY** (built-in `blk.40` MTP) | **3 verified models**: `v4-Q4_K_M` / `GSQ-RCO-Q4_K_S` / `v4-Q6_K` |
| **Preset Folder** | [`presets/single-gpu/`](./presets/single-gpu/) | [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/) |
| **16K Cold Prefill** | `5,954.6 tok/s` | **`8,355 – 9,847 tok/s`** |
| **Peak Decode (`MTP W=16`)** | `583.8 tok/s` (`W=8`) | **`996.9`** (`v4-Q4_K_M`) / **`958.8`** (`GSQ-Q4_K_S`) / **`913.6`** (`v4-Q6_K`) |
| **Daily Decode (`DFlash2 W=8`)** | `266 – 345 tok/s` | **`396 – 452 tok/s`** (`294 – 349 tok/s` E2E on 75K AIME reasoning) |
| **True 1M Context (`q8_0`)** | **`510K`** UVA hybrid (`3,988 PF / 188 DEC`) | `Q4_K_M 6138/254` · `GSQ 6107/272` · `Q6_K 5559/194` |
| **GPU Vision (`strata-vision`)** | Keep `gpu: false` on 22GB single-GPU | ✅ Co-resident `gpu: true` (`0.53–0.71 s`, use `--vram-reserve-mib 1536`) |

See **[`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md)** for full speed reproduction commands and troubleshooting.

---

## NemoChonk-Nano-95B-A7B-Preview (`ncx` engine)

Added native support for the official **NemoChonk-Nano-95B-A7B-Preview** Strata packs and official **GSQ-RCO GGUF** builds (Mistral 5 NemoChonk architecture, 95B total / A7B active):

- **Packs / GGUF**: `NemoChonk-Nano-95B-A7B-Compact.strata` (35.53 GiB), `DMTP5.strata` (1.08 GB lossless drafter), `Vision.strata` (1.74 GB vision encoder), and the official ISTA-DASLab `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` (34.47 GiB), which can share the same Strata `DMTP5.strata` + `Vision.strata` packs; context up to **1,048,576 tokens**.
- **Windows build**: verified locally on Windows 10 x64 with **Visual Studio 2022 Build Tools** MSVC `19.44.35230.0` (toolset `14.44.35207`), **CUDA Toolkit 12.8** (`nvcc 12.8.61`), CMake + Ninja, `sm_75` (`75-real`). Build with `-DSTRATA_BUILD_NEMOCHONK=ON` (built binary: `strata-nemochonk.exe`).
- **Server integration**: NemoChonk kind/tokenizer/dialect, `NemochonkOutputParser` for `[TOOL_CALLS]NAME[ARGS]{json}` (streaming, typed JSON arguments, tool round trips), Vision image pipeline (`image=` GEN keys, `[IMG]` grid expansion), and forced DMTP-5 on Turing (`NCX_SPEC_MTP=1`, `NCX_DRAFT=1`, `NCX_SPEC_SAMPLED=1`).
- **Performance (2× RTX 2080 Ti 22 GB, SLI/NVLink, q8_0 KV, 256K context; cards capped 75°C / 1600 MHz)**:
  - 256K prompt probe (latest rerun): average decode **92.5 tok/s with DMTP-5 ON** vs **56.4 tok/s OFF** (+64.0%); draft accept 249/465 (53.5%).
  - 16K speed suite (latest rerun, 256K ctx): **87.2 tok/s decode**, 931.6 tok/s prefill, draft accept 192/407 (47.2%) with DMTP-5 forced.
  - Earlier 200K DMTP-5 run: 90.9 tok/s decode, 1071.6 tok/s prefill, draft 199/455 (43.7%).
- **Default / suggested profile JSON (2× RTX 2080 Ti 22 GB, 200K context, GPU Vision, no peer-pool)** — replace `<MODELS>` / `<SHALE>`:
  ```json
  {
    "arch": "nemochonk",
    "exe": "<SHALE>/build/nemochonk/ncx-strata/strata-nemochonk.exe",
    "gpu": [0, 1],
    "args": ["--model", "<MODELS>/NemoChonk-Nano-95B-A7B-Compact.strata",
             "--ctx", "200000", "--gpus", "2", "--gpu-ids", "0,1", "--kv", "q8_0"],
    "nemochonk_dmtp5": "<MODELS>/NemoChonk-Nano-95B-A7B-DMTP5.strata",
    "nemochonk_vision": "<MODELS>/NemoChonk-Nano-95B-A7B-Vision.strata",
    "nemochonk_vision_device": "gpu",
    "tokenizer": "<MODELS>/nemochonk-strata/tokenizer-serve",
    "model_name": "nemochonk-nano-95b-a7b-compact",
    "host": "127.0.0.1",
    "port": 8080,
    "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "reasoning_effort": "low",
    "reasoning_budget_tokens": 1536,
    "user_args": ["--vram-gib", "20.8",
                  "--dmtp5", "<MODELS>/NemoChonk-Nano-95B-A7B-DMTP5.strata"],
    "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "NCX_SPEC_MTP": "1", "NCX_DRAFT": "1", "NCX_SPEC_SAMPLED": "1"}
  }
  ```
  Why: GPU Vision takes 1.68 GiB VRAM; auto `--vram-gib` (19.75) is 0.79 GiB short for the 30.72 GiB direct-peer split (1.9 GiB vision hold double-count), so `--vram-gib 20.8` + 200K ctx makes `PEER EP-2 (P2P direct)` fit all experts (GPU0 10.81 + GPU1 19.91 GiB, 100% VRAM, load 28.2s, used 19.72/22 GiB) with decode **85.6 tok/s** (−1.8% vs CPU-vision peer), prefill **928.7**, draft 190/406 (46.8%); 512×512 image request prompt_ms 27–34 ms, wall 1.54–2.09s (`Red`). `--peer-pool` drops decode to 57.9 tok/s. **Thinking limit**: without `reasoning_effort`/`reasoning_budget_tokens`, NemoChonk defaults to high reasoning and image requests generated 5,850–6,405 thinking tokens (~110–120 s) before cancel; `reasoning_effort: "low"` + `reasoning_budget_tokens: 1536` (max ~18s at 85.6 tok/s; default image reasoning is 51 chars) makes a default image request finish in 1.6–2.1s. Per request override with `reasoning_effort` (`low`/`high`/`max`/`none`) or `reasoning_budget_tokens` (e.g. `64`; `0` = no default budget). Tested default image request (no reasoning override): wall 2.25s, 66-char reasoning, `Red`; full menu photo description (2,404 prompt tokens, 456 output tokens, max_tokens 600): prompt 1.24s, decode 8.48s, wall **18.75s** — image requests run with `draft_n=0` (DMTP5 off for image prefills). Details: [`docs/NEMOCHONK-SUPPORT-SUMMARY.md`](./docs/NEMOCHONK-SUPPORT-SUMMARY.md).
- **Official GSQ-RCO GGUF profile (IQ3_XXS + shared Strata DMTP5/Vision, 2× RTX 2080 Ti 22 GB, 200K, no peer-pool)** — replace `<MODELS>` / `<SHALE>`:
  ```json
  {
    "arch": "nemochonk",
    "exe": "<SHALE>/build/nemochonk/ncx-strata/strata-nemochonk.exe",
    "gpu": [0, 1],
    "args": [
      "--model", "<MODELS>/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
      "--ctx", "200000", "--gpus", "2", "--gpu-ids", "0,1", "--kv", "q8_0"
    ],
    "nemochonk_dmtp5": "<MODELS>/nemochonk-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata",
    "nemochonk_vision": "<MODELS>/nemochonk-strata/NemoChonk-Nano-95B-A7B-Vision.strata",
    "nemochonk_vision_device": "gpu",
    "tokenizer": "<MODELS>/nemochonk-strata/tokenizer-serve",
    "model_name": "nemochonk-nano-95b-a7b-preview-iq3_xxs",
    "host": "127.0.0.1",
    "port": 8080,
    "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "reasoning_effort": "low",
    "reasoning_budget_tokens": 1536,
    "user_args": [
      "--vram-gib", "20.8",
      "--dmtp5", "<MODELS>/nemochonk-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata"
    ],
    "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "NCX_SPEC_MTP": "1", "NCX_DRAFT": "1", "NCX_SPEC_SAMPLED": "1"}
  }
  ```
  Why: official GSQ-RCO IQ3_XXS GGUF (34.47 GiB) runs on ncx and can **share the same `DMTP5.strata` + `Vision.strata` packs**. Both `--dmtp5` and `--vram-gib 20.8` must be in **`user_args`**: on Turing the server drops a non-user `--dmtp5` (DMTP5 off by default) and strips generated memory flags. With both, `PEER EP-2 (P2P direct)` fits all experts (GPU0 10.60 + GPU1 19.89 GiB; plan 19.16/19.53 GiB; GPU used 17.93/22 GiB), GPU Vision uses 1.68 GiB and DMTP5 loads 64/512 experts (204 MiB, top_k=6). Use the official Strata `tokenizer-serve` template (handles both `tool_calls` shapes); the old preview tokenizer can return 500 with `UndefinedError: 'dict object' has no attribute 'function'`. Measured 200K / 1650 MHz / SLI P2P direct: speed suite **93.9 tok/s decode, 849.1 prefill**, TTFT 2.477 s, wall 8.0 s, draft 191/424 (45.0%); 4-prompt avg **114.0 tok/s** (short 128.0, coding 121.6, math 119.1, Cantonese 87.3), draft 258/521 (49.5%) = +10.5% vs Compact 200K 103.2; 512×512 red image → `Red` (wall 1.41 s, prompt 405 tokens, prompt_ms 40.9); text `17*23` → `391`; Cantonese with max_tokens ≥320 → `finish=stop` with a proper Cantonese answer (160-token prompt probe truncates in reasoning as expected). Image requests still use `draft_n=0`. Details: [`docs/NEMOCHONK-SUPPORT-SUMMARY.md`](./docs/NEMOCHONK-SUPPORT-SUMMARY.md).
- **Verified**: text/reasoning split, non-streaming/streaming tool calls, tool result round trip, Vision image query (128×128 red PNG → `Red`), 256K context load, MTP draft logging — re-verified on latest 256K rerun (max observed 51°C, 1590 MHz, 165 W / 180 W limit).
- **Limitations**: official NemoChonk `.strata` packs and official ISTA-DASLab GSQ-RCO GGUFs (e.g. `IQ3_XXS`) are supported (sharing Strata DMTP5/Vision packs works); raw/community GGUF IQ dtypes (e.g. `IQ4_XS`) are not; Turing DMTP-5 is forced/non-default; Vision supports CPU (1.75 GiB RAM) or GPU (1.68 GiB VRAM; both profiles use GPU with `--vram-gib 20.8`); uses a `SuffixDrafter` compatibility shim for Shale 0.1.66.

Full model support, performance tables, context/KV estimates and test cases: **[`docs/NEMOCHONK-SUPPORT-SUMMARY.md`](./docs/NEMOCHONK-SUPPORT-SUMMARY.md)**.

---

## Quick Start

1. **Build (`sm_75` Turing)**:
   ```bash
   git clone https://github.com/2954-ly/shale.git && cd shale
   # Single-GPU: git checkout single-gpu
   # Dual-GPU:   git checkout v0.8.2-tp2
   cmake -S engine -B build-shale-sm75 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75-real" \
     -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON
   cmake --build build-shale-sm75 --target strata-poly -j "$(nproc)"
   ```
2. **Download Models, BF16 Table & Build Draft Vocab**: Follow **[`MODELS.md`](./MODELS.md)** (verified direct HuggingFace + `hf-mirror.com` URLs for all models and the 39.06 GB BF16 N-gram/PLE table) or parse **[`presets/models.json`](./presets/models.json)**.
3. **Launch Server**: Use [`presets/single-gpu/`](./presets/single-gpu/) or [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/) (full `STRATA_*` env blocks are embedded directly inside every JSON preset). Step-by-step dual-GPU guide: [`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md).

---

## Loop-Guard Defaults & Client Vision Sync

- **Loop Guards (All Opt-In, OFF by Default)**: `terminal/serve/server.py` provides all 4 loop guards (`reasoning_loop_recovery`, `reasoning_plan_loop_recovery`, `content_loop_recovery`, `tool_loop_guard`) and every preset defaults all 4 to `false` so native model behavior is untouched unless you explicitly opt in via JSON.
- **Client Vision Config (DeepSeek Harness `dsh`)**: Enabling `"vision": { "gpu": true }` on the server is not enough on its own — your client model profile MUST also declare `input: ["text", "image"]` (plus `contextWindow: 1048576`, `maxTokens: 131072` on TP=2) so `read_image` is not rejected locally with `MODEL_DOES_NOT_SUPPORT_IMAGES`.

## Credits
Built on the open-source **PolyStrata / Strata** engine architecture. Upstream multi-language READMEs are archived under `docs/upstream_readmes/`.
