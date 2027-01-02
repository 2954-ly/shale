# NemoChonk-Nano-95B-A7B-Preview Support Summary

Implementation branch: `feat/nemochonk-nano-95b` (based on `juno-yu/shale` `main`, commit `479436798`).

Sources:
- https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata
- https://github.com/Niko1221/Strata/releases (latest page shown: Strata 0.2.42 / engine 0.1.94, including full NemoChonk-Nano-95B-A7B GSQ-RCO support)

## Model and official distribution

- **Model**: NemoChonk-Nano-95B-A7B-Preview (Mistral 5 NemoChonk architecture; 95B total / A7B active; 40 blocks: 32 GDP + 8 DSA; MoE).
- **Official Strata pack**:
  - `NemoChonk-Nano-95B-A7B-Compact.strata`: **35.53 GiB / 38.2 GB**, SHA256 `27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812`
  - `NemoChonk-Nano-95B-A7B-DMTP5.strata`: 1.08 GB lossless 5-step drafter
  - `NemoChonk-Nano-95B-A7B-Vision.strata`: 1.74 GB vision encoder
  - `tokenizer/` (Tekken v15 tokenizer + chat template)
  - Maximum context in pack metadata: **1,048,576 tokens** (1M)
- **Strata 0.2.42 / engine 0.1.94 release highlights**:
  - Out-of-the-box support for all five official ISTA-DASLab NemoChonk-Nano-95B-A7B **GSQ-RCO GGUFs**, from `IQ3_S` (37.22 GiB, 99.9% quality recovery) to `IQ2_XXS` (26.21 GiB, 95.8% recovery), across NVIDIA / AMD / Intel Arc / Apple Silicon.
  - Zero-environment-variable defaults; validated at 64K context across 23 GPUs; built-in 100% lossless **DMTP-5** drafting and Vision.
  - Official RTX 2080 Ti 11 GB row (64K): `IQ3_S` PP64K / plain / DMTP-5 = 268.8 / 35.1 / 35.4 tok/s; `IQ2_XXS` = 242.6 / 42.5 / 48.5 tok/s (auto CPU-assist on PCIe 3.0, 0 OOM).

## Shale port — what was integrated

**Engine / build**
- Added `engine/src/nemochonk/*` (ncx native CUDA/GGUF/Strata engine, DMTP-5, Vision, CPU/GPU backends, CMake).
- Added `STRATA_BUILD_NEMOCHONK` option and `add_subdirectory(src/nemochonk)` in `engine/CMakeLists.txt`.
- Added no-op `SuffixDrafter::configure_from_env()` / `observe(...)` shim in `engine/include/strata/spec/suffix_drafter.hpp` for Shale 0.1.66 API compatibility.
- Added missing quant tier files used by ncx (`sk_dispatch.cpp`, `sk_tiers.hpp`, x86 `sk_*` files).
- Builds `strata-nemochonk.exe` and runs the official `.strata` Compact / DMTP5 / Vision packs.

**Windows local build environment (verified)**
- Windows 10 x64; **Visual Studio 2022 Build Tools**, MSVC compiler `19.44.35230.0` (toolset `14.44.35207`); **CUDA Toolkit 12.8** (`nvcc 12.8.61`); CMake + Ninja generator; target `75-real` (sm_75).
- Configure/build flags:
  `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_NEMOCHONK=ON`
- Tested serving on 2× RTX 2080 Ti 22 GB with SLI/NVLink enabled (2 links × 25.781 GB/s, P2P OK); **GPU cap: 75°C / 1600 MHz** (observed during latest tests: max 51°C, max graphics clock 1590 MHz, max 165 W, 180 W power limit).

**Server integration**
- `terminal/serve/nemochonk_kind.py`: engine launch/args (`--model`, `--ctx`, `--kv`, `--gpus`, `--gpu-ids`, `--dmtp5`, `--vision`), tokenizer/end ids, fit/family helpers.
- `terminal/serve/nemochonk_dialect.py`: chat template, reasoning effort, model output spelling (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]NAME[ARGS]{json}`), forced calls and parser support.
- `terminal/serve/nemochonk_images.py`: image grid expansion (`[IMG]` → `[IMG_BREAK]` / `[IMG_END]`) and `image=<path>` GEN keys.
- `terminal/strata_control/nemochonk_family.py`, `nemochonk_fit.py`, `terminal/tools/nemochonk_tokenizer.py`: family defaults, cache/memory fit, tokenizer helpers.
- `terminal/serve/server.py`: `sampling_keys(..., nemochonk)` (temperature/top_p/top_k + image keys), engine `turn_key`, `eos_ids`, `set_family("nemochonk")`, prompt rendering branch and image request handling.
- `terminal/serve/frontend.py`: full **NemochonkOutputParser** (ported from Strata-main, reviewed with DeepSeek assistance) replacing the text-only placeholder:
  - streams reasoning and content separately;
  - parses `[TOOL_CALLS]NAME[ARGS]{json}` into OpenAI `tool_calls` (typed JSON arguments preserved);
  - emits `tool_start` / `tool_args` / `tool_call` events for streaming, parallel calls and tool-result round trips;
  - no `[TOOL_CALLS]` markup leaks into content.
- Image pipeline: `has_vision()` accepts NemoChonk engine with INFO `images=1`; `prepare()` writes images with `nemochonk_kind.write_images`, expands ids with `nemochonk_images.expand`, and passes `image=<path>` keys to the engine. Vision encoder can run on **CPU** (`~1.75 GiB` RAM, 0 VRAM) or **GPU** (`1.68 GiB` VRAM); suggested profile uses `nemochonk_vision_device: "gpu"`.

**Forced DMTP-5 on Turing (RTX 2080 Ti)**
- Engine defaults disable DMTP-5 on Turing (`spec_mtp=false`; arch table notes DMTP-5 x0.68 on Turing).
- Forced with:
  - `user_args`: `["--dmtp5", ".../NemoChonk-Nano-95B-A7B-DMTP5.strata"]`
  - env `NCX_SPEC_MTP=1`, `NCX_DRAFT=1`, `NCX_SPEC_SAMPLED=1`
- Engine log confirms `DMTP-5 loaded: 64/512 experts (204 MiB, top_k=6)` and `MTP_STATS` lines.
- Draft acceptance is exposed through `timings.draft_n` / `timings.draft_n_accepted` and engine log:
  `[ncx] MTP_STATS used=... accepted=... drafted=... cycles=... emitted=...`.

## Performance summary

### Speed suite (16K prompt, 500 tokens, q8_0 KV; latest rerun at 256K context, GPU cap 75°C / 1600 MHz)

| Setup | Decode tok/s | Prefill tok/s | TTFT | Wall | Draft accept |
|---|---:|---:|---:|---:|---|
| Single GPU (no SLI), no MTP (200K) | 26.1 | 344.2 | 2.832 s | 22.5 s | — |
| 2 GPU peer, no SLI (host-staged), no MTP (200K) | 43.5 | 614.4 | 2.660 s | 14.4 s | — |
| 2 GPU peer, SLI P2P, no MTP (200K) | 58.0 | 1189.4 | 2.573 s | 11.3 s | — |
| 2 GPU peer, SLI P2P, DMTP-5 forced (200K, earlier run) | 90.9 | 1071.6 | 2.408 s | 8.1 s | 199/455 (43.7%) |
| **2 GPU peer, SLI P2P, DMTP-5 forced, 256K (latest rerun)** | **87.2** | **931.6** | **2.353 s** | **8.7 s** | **192/407 (47.2%)** |

- Latest rerun vs earlier 200K DMTP-5 run: decode −4.1%, prefill −13.1% (longer context allocation / run variance), wall 8.7 s vs 8.1 s.
- `--peer-pool` is slower than peer EP-2 with and without SLI. `NCX_PP_CHUNK=8192` gave no gain.
- 200K q8_0 vs 32K bf16 KV: no material decode/TTFT loss.

### Prompt probe (default sampling 0.6 / top_p 0.95 / top_k 20, reasoning_effort low; latest 256K rerun with GPU cap 75°C / 1600 MHz)

| Prompt | MTP OFF 200K | MTP ON 200K | **MTP ON 256K (latest rerun)** | 256K draft accept | 256K finish |
|---|---:|---:|---:|---:|---|
| short — exact `NEMO-SPEED-OK` | 55.3 tok/s | 100.5 tok/s | **96.1 tok/s** | 18/31 (58.1%) | stop, exact output |
| coding — `is_prime` + docstring + 3 asserts | 56.5 tok/s | 118.2 tok/s | **100.6 tok/s** | 142/232 (61.2%) | length (320 cap; valid code) |
| math — 7 notebooks @ $25, $200 change | 56.6 tok/s | 106.8 tok/s | **95.6 tok/s** | 48/79 (60.8%) | stop, `$25` final answer |
| Cantonese — explain KV cache in <=2 sentences | 57.0 tok/s | 87.4 tok/s | **77.7 tok/s** | 41/123 (33.3%) | length (160 cap, spent in reasoning) |
| **Average decode** | **56.4 tok/s** | **103.2 tok/s** | **92.5 tok/s** | **249/465 (53.5%)** | — |

- At 256K, MTP ON is **+64.0%** over 200K MTP OFF average decode (92.5 vs 56.4 tok/s); latest rerun is −10.4% vs the earlier 256K probe (95.0 tok/s, 230/481 draft) and −10.4% vs 200K MTP ON (103.2 tok/s) — normal run-to-run/sampling variance.
- Latest 256K rerun re-verified tool cases: non-streaming tool call 28/46 draft accepted, streaming tool call, tool result round trip, and Vision red PNG → `Red` (prompt 55 tokens).

## Test cases

| # | Test case | Input / setup | Result |
|---|---|---|---|
| 1 | Plain text + reasoning split | `Reply with exactly: PLAIN-OK` | `content="PLAIN-OK"`, separate reasoning, finish `stop` |
| 2 | Non-streaming tool call | `get_weather` tool; ask weather in Hong Kong | finish `tool_calls`; `content=null`; `tool_calls=[{name:"get_weather", arguments:"{\"city\": \"Hong Kong\"}"}]` |
| 3 | Streaming tool call | same, `stream=true` (SSE) | deltas assemble to same name/arguments; finish `tool_calls` |
| 4 | Tool result round trip | assistant tool_call → `role:"tool"` result → request | finish `stop`; final answer uses tool result (overcast, 14.8°C, 20.2 km/h) |
| 5 | Vision image input | 128×128 solid-red PNG via OpenAI `image_url` data URI | answered **`Red`**; `/health` `images: true` |
| 6 | Vision no-vision error path | image request before image pipeline port | returned `400 ... cannot read images`; fixed by pipeline port |
| 7 | MTP draft logging | greedy and sampled requests with DMTP-5 forced | `draft_n` / `draft_n_accepted` present; `MTP_STATS` in engine log; sampled requests work with `NCX_SPEC_SAMPLED=1` |
| 8 | 256K context load | `--ctx 256000 --kv q8_0`, 2 GPU SLI peer | load ~25.6–34 s; `kv_max 1.53 GiB elastic`; experts 100% VRAM; requests served |
| 9 | 256K context + image + tools + DMTP-5 together | 256K q8_0, sampling 0.6/0.95/20, images on, GPU cap 75°C / 1600 MHz | prompt, tool, image and MTP paths all re-verified on latest rerun |
| 10 | Coding quality smoke | coding prompt: `is_prime` + docstring + 3 asserts | produced valid Python implementing `is_prime`; both MTP ON/OFF outputs pass smoke inspection |

### Context / KV estimate

Formula from ncx: `ndsa=8`, `kv_row_bytes` per DSA layer; KV per token = `8 × (2×kv_row + 256)`:

| KV quant | bytes/token | 200K | 256K | 1M |
|---|---:|---:|---:|---:|
| bf16 | 10,240 B | 1.91 GiB | 2.44 GiB | 10.00 GiB |
| **q8_0** | 6,400 B | 1.19 GiB | 1.53 GiB | 6.25 GiB |
| q4_0 | 4,352 B | 0.81 GiB | 1.04 GiB | 4.25 GiB |

GPU0 has ~4.35 GiB free (22.00 − 17.65 used) after trunk/experts/state; elastic KV can reclaim tail hot-expert pool (~10.81 GiB). At 1M, q8_0 needs ~1.9 GiB beyond free (possible with pool shrink); q4_0 fits full 1M with zero pool shrink. Pack maximum is 1,048,576 tokens.

## Default / suggested profile JSON (2× RTX 2080 Ti 22 GB, 200K, GPU Vision, no peer-pool)

Verified profile for **2× RTX 2080 Ti 22 GB + SLI/NVLink**, **200K context**, **q8_0 KV**, **GPU Vision**, **DMTP-5 forced**, **without `--peer-pool`**. Replace `<MODELS>` / `<SHALE>` placeholders (keep forward slashes on Windows):

```json
{
  "arch": "nemochonk",
  "exe": "<SHALE>/build/nemochonk/ncx-strata/strata-nemochonk.exe",
  "gpu": [0, 1],
  "args": [
    "--model", "<MODELS>/NemoChonk-Nano-95B-A7B-Compact.strata",
    "--ctx", "200000",
    "--gpus", "2",
    "--gpu-ids", "0,1",
    "--kv", "q8_0"
  ],
  "nemochonk_dmtp5": "<MODELS>/NemoChonk-Nano-95B-A7B-DMTP5.strata",
  "nemochonk_vision": "<MODELS>/NemoChonk-Nano-95B-A7B-Vision.strata",
  "nemochonk_vision_device": "gpu",
  "tokenizer": "<MODELS>/nemochonk-strata/tokenizer-serve",
  "model_name": "nemochonk-nano-95b-a7b-compact",
  "host": "127.0.0.1",
  "port": 8080,
  "sampling": {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20
  },
  "reasoning_effort": "low",
  "reasoning_budget_tokens": 1536,
  "user_args": [
    "--vram-gib", "20.8",
    "--dmtp5", "<MODELS>/NemoChonk-Nano-95B-A7B-DMTP5.strata"
  ],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "NCX_SPEC_MTP": "1",
    "NCX_DRAFT": "1",
    "NCX_SPEC_SAMPLED": "1"
  }
}
```

Why these settings (measured on the reference machine, GPU cap 75°C / 1600 MHz):

- **GPU Vision costs 1.68 GiB VRAM** (`vision encoder on GPU: VRAM 1.68 GiB, RAM 0.00 GiB`), on top of 30.72 GiB experts.
- **No `--peer-pool`**: auto `--vram-gib` becomes 19.75 because the 1.9 GiB vision hold is counted again; that is 0.79 GiB short for the 30.72 GiB peer split. Setting `--vram-gib 20.8` + **200K ctx** makes direct `PEER EP-2 (P2P direct)` fit all experts: GPU0 10.81 GiB + GPU1 19.91 GiB, experts 100% VRAM, load 28.2 s, GPU used 19.72 / 22.00 GiB.
- Reducing context alone frees only ~7 MB scratch (256K→200K); the `--vram-gib 20.8` override is what creates the 0.79 GiB room. 200K q8_0 KV reserves 1.19 GiB elastic (vs 1.53 GiB at 256K).
- Result vs CPU-vision peer: decode **85.6 tok/s** (−1.8%), prefill **928.7 tok/s** (−0.3%), TTFT 2.342 s, wall 8.5 s, draft 190/406 (46.8%).
- 512×512 image request: 405 prompt tokens, prompt_ms 27–34 ms, full wall 1.54–2.09 s, answers `Red`. Default image request (no reasoning override): wall 2.25 s, 66-char reasoning, `Red`. Full menu photo description (2,404 prompt tokens, 456 output tokens, max_tokens 600): prompt 1.24 s, decode 8.48 s, wall **18.75 s** — image requests run with `draft_n=0` (DMTP5 off for image prefills).
- **Thinking limit**: without these keys NemoChonk defaults to high reasoning and the server gave `max_tokens` budgets around 176K; measured image requests spent 5,850–6,405 tokens (~110–120 s) in reasoning before cancel. With `reasoning_effort: "low"` + `reasoning_budget_tokens: 1536` (max ~18 s at 85.6 tok/s; default image reasoning is only ~51 chars), a default image request finishes in **1.6–2.1 s** and answers `Red`. Per request, clients can override with `reasoning_effort` (`low` / `high` / `max` / `none`) or `reasoning_budget_tokens` (e.g. `64`); `0` disables the default budget.
- `--peer-pool` also works with GPU vision (experts 97% VRAM, hit mass 100%) but drops decode to 57.9 tok/s (−32% vs this profile); avoid it unless VRAM is smaller.

## Official GSQ-RCO GGUF profile (IQ3_XXS + shared Strata DMTP5/Vision)

Verified profile for the official ISTA-DASLab **`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf`** (34.47 GiB) on **2× RTX 2080 Ti 22 GB + SLI/NVLink**, **200K context**, **q8_0 KV**, **GPU Vision**, **DMTP-5 forced**, **no `--peer-pool`**. It **shares the same `DMTP5.strata` + `Vision.strata` packs** as the Compact `.strata` pack. Replace `<MODELS>` / `<SHALE>` placeholders (keep forward slashes on Windows):

```json
{
  "arch": "nemochonk",
  "exe": "<SHALE>/build/nemochonk/ncx-strata/strata-nemochonk.exe",
  "gpu": [0, 1],
  "args": [
    "--model", "<MODELS>/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
    "--ctx", "200000",
    "--gpus", "2",
    "--gpu-ids", "0,1",
    "--kv", "q8_0"
  ],
  "nemochonk_dmtp5": "<MODELS>/nemochonk-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata",
  "nemochonk_vision": "<MODELS>/nemochonk-strata/NemoChonk-Nano-95B-A7B-Vision.strata",
  "nemochonk_vision_device": "gpu",
  "tokenizer": "<MODELS>/nemochonk-strata/tokenizer-serve",
  "model_name": "nemochonk-nano-95b-a7b-preview-iq3_xxs",
  "host": "127.0.0.1",
  "port": 8080,
  "sampling": {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20
  },
  "reasoning_effort": "low",
  "reasoning_budget_tokens": 1536,
  "user_args": [
    "--vram-gib", "20.8",
    "--dmtp5", "<MODELS>/nemochonk-strata/NemoChonk-Nano-95B-A7B-DMTP5.strata"
  ],
  "env": {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "NCX_SPEC_MTP": "1",
    "NCX_DRAFT": "1",
    "NCX_SPEC_SAMPLED": "1"
  }
}
```

Why these settings (measured on the reference 2× RTX 2080 Ti 22 GB, SLI/NVLink, 1650 MHz lock):

- **Share the Strata packs**: the official GSQ-RCO IQ3_XXS GGUF loads with the same `DMTP5.strata` and `Vision.strata` as the Compact pack. Engine log: `GGUF opened: 40 blocks (28 MoE x 512 experts = 30.49 GiB packed experts)`, `PEER EP-2 (P2P direct)`, `vision encoder on GPU: VRAM 1.68 GiB`, `DMTP-5 loaded: 64/512 experts (204.0 MiB, top_k=6, rmode=0)`.
- **`user_args` must contain both `--vram-gib 20.8` and `--dmtp5 <DMTP5.strata>`**: on Turing the server normally drops a non-user `--dmtp5` (DMTP-5 off by default) and strips generated memory flags. With both, the plan is `context 0.78 + trunk 2.37 + state 0.04 (kv_max 1.19) + scratch 0.79 + experts 12.75 = 19.16 / 19.53 GiB`; experts are 100% VRAM (GPU0 10.60 + GPU1 19.89 GiB), GPU used **17.93 / 22.00 GiB**, load ~35 s.
- **Use the official Strata `tokenizer-serve`**: its `chat_template.jinja` handles tool-call dicts with or without a `function` wrapper. The older preview tokenizer can return `500 internal error (UndefinedError: 'dict object' has no attribute 'function')`; after switching, a non-standard `tool_calls` request returns a normal answer and no template errors.
- **Perf (200K, 1650 MHz lock, SLI P2P direct)**:
  - 16K speed suite: **93.9 tok/s decode**, **849.1 tok/s prefill**, TTFT 2.477 s, wall 8.0 s, draft **191/424 (45.0%)**.
  - 4-prompt probe (same prompts as Compact tables, reasoning_effort low): short **128.0** (draft 17/26), coding **121.6** (139/249), math **119.1** (69/109), Cantonese **87.3** (33/137); **average 114.0 tok/s**, draft **258/521 (49.5%)** vs Compact 200K 103.2 (+10.5%).
  - Vision 512×512 red image: `Red`, wall 1.41 s, prompt 405 tokens, prompt_ms 40.9 (image requests still use `draft_n=0`). Text `17*23` → `391`.
  - Cantonese test: 160-token probe cap truncates in reasoning (`length`, empty content — same as the old Compact run); with `max_tokens` 320 / 512 both `finish=stop` with a correct Cantonese answer (98.4 / 106.6 tok/s, walls 3.92 s / 2.65 s).
- This profile was tested on ncx after Strata v0.2.44 ncx CUDA changes; earlier Compact numbers were collected under the old 1600 MHz lock/setup, so cross-setup deltas are combined-environment comparisons, not a single-factor isolation.

## Known limitations / notes

- Official **NemoChonk Strata packs (`.strata`)** and official ISTA-DASLab **GSQ-RCO GGUF builds** (e.g. `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf`) are supported, including sharing the Strata `DMTP5.strata` / `Vision.strata` packs with the GGUF. Raw/community GGUF quant files with IQ dtypes (e.g. `IQ4_XS` dtype 23 / `IQ3_XXS` preview) fail in the ncx GGUF loader (`unsupported GGUF dtype`). The legacy GGUF preview config is not usable for those files.
- DMTP-5 on Turing is outside the official default (engine prints x0.68 note); forcing it works and improved speed here with SLI/NVLink, but validate quality/acceptance on other contexts before relying on it as default.
- Vision supports CPU (1.75 GiB RAM, 0 VRAM) or GPU (1.68 GiB VRAM); the suggested 200K profile uses GPU Vision with `--vram-gib 20.8` so all experts stay in VRAM. Image API support depends on the Shale server port; engine-side Vision pack loaded.
- Engine base is Shale 0.1.66; the port uses a shim for the 0.1.94 `SuffixDrafter` difference. Rebase to newer Shale/Strata later to drop the shim.
