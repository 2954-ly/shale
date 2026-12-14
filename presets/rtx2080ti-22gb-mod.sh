#!/usr/bin/env bash
# Shale v0.3.5 Preset: Modded NVIDIA RTX 2080 Ti 22GB (sm_75, 616 GB/s, 320W)
# Status: HARDWARE-VERIFIED on physical RTX 2080 Ti 22GB + Xeon E5-2698B v3
# Verified footprint (Qwen4-35B-A3B SC117 IQ3_XXS + 1207 MTP + 131K EN/ZH draft vocab):
#   10,496 / 10,496 routed experts 100% VRAM-resident, 128K pure VRAM hot ring + 512K UVA hybrid ring,
#   steady peak 18.85 GiB, 0 CPU spill.
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-131072-enzh.bin}"
MTP_SIDECAR="${MTP_SIDECAR:-}" # Optional: /path/to/qwen4-mtp-1207.gguf

# Shale v0.1 / v0.2 Turing (sm_75) baseline switches
export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_GDN_MMA_TURING=1
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_LMHEAD_PRUNE_SM75=1
export STRATA_PF_SM75_COMPACT=1
export STRATA_DECODE_V02_SM75=1

# Shale v0.3.1 -> v0.3.5 default switches (set any to 0 to cleanly A/B revert)
export STRATA_UVA_QSA=1
export STRATA_SPEC_REJECT=1
export STRATA_TAIL_GRAPH=1
export STRATA_Q6K_IMMA_ALLM=1
export STRATA_DENSE_SPLITK4=1
export STRATA_QSA_INDEX_OPT=1

EXTRA_ARGS=()
if [[ -n "${MTP_SIDECAR}" ]]; then
  EXTRA_ARGS+=(--draft-model "${MTP_SIDECAR}")
fi

# Default non-greedy sampling avoids 256K+ greedy loops; pass --temperature 0 to override for deterministic runs.
exec "${SHALE_BIN}" \
  --model "${MODEL_PATH}" \
  --kv q8_0 \
  --kv-resident 131072 \
  --max-context 524288 \
  --prompt-batch 2048 \
  --lookup 3 \
  --window 8 \
  --vram-pool \
  --expert-swaps 0 \
  --cpu-share 0 \
  --draft-vocab-file "${DRAFT_VOCAB}" \
  --temperature 0.7 \
  --top-p 0.9 \
  "${EXTRA_ARGS[@]}" \
  "$@"
