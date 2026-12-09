#!/usr/bin/env bash
# Shale Preset: Modded NVIDIA RTX 2080 Ti 22GB (sm_75, 616 GB/s)
# Status: HARDWARE-VERIFIED on physical RTX 2080 Ti 22GB + Xeon E5-2698B v3
# Verified footprint: 10,496 / 10,496 routed experts 100% VRAM-resident, peak 19.21–19.23 GiB, 0 CPU spill.
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-98304.bin}"
MTP_SIDECAR="${MTP_SIDECAR:-}" # Optional: /path/to/qwen4-mtp-1207.gguf

export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_GDN_MMA_TURING=1
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_LMHEAD_PRUNE_SM75=1
export STRATA_PF_SM75_COMPACT=1
export STRATA_DECODE_V02_SM75=1

EXTRA_ARGS=()
if [[ -n "${MTP_SIDECAR}" ]]; then
  EXTRA_ARGS+=(--draft-model "${MTP_SIDECAR}")
fi

exec "${SHALE_BIN}" \
  --model "${MODEL_PATH}" \
  --kv q8_0 \
  --kv-resident 32768 \
  --max-context 524288 \
  --prompt-batch 2048 \
  --lookup 3 \
  --window 8 \
  --vram-pool \
  --expert-swaps 0 \
  --cpu-share 0 \
  --draft-vocab-file "${DRAFT_VOCAB}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
