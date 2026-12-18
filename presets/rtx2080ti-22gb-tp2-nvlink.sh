#!/usr/bin/env bash
# Shale v0.8.1-tp2 Preset: Dual Modded NVIDIA RTX 2080 Ti 22GB NVLink TP=2 (sm_75, 44 GiB VRAM, stock 250W PL)
# Status: HARDWARE-VERIFIED on physical 2x RTX 2080 Ti 22GB (NVLink NV2, stock clocks / stock 250W PL)
# Verified footprint (Qwen4-35B-A3B v4-Standard-Mixed-Q4_K_M + external 39G BF16 PLE + DFlash2-Q4 / MTP-1207):
#   10,240 / 10,240 routed experts 100% VRAM-resident across 2 GPUs (7.8 GiB/card),
#   True 1M (1,048,576) full-VRAM q8_0 KV cache (19.4-20.4 GiB/card, 58-61C, 0 CPU spill).
#   Peak 16K Cold PF: 10,007.3 tok/s (IQ3 Bare) / 9,800.8 tok/s (Q4 Bare) |
#   Peak Code Decode (W=16): 929.9-973.4 tok/s (100% bit-exact vs --tp 1) |
#   All-Round 13-Task Mean (DFlash2-Q4): 443.7 tok/s (6-task core 467.7 tok/s) |
#   1M Full-VRAM Ladder (Phase 6F, DFlash2-Q4): 6,156.3 tok/s PF (170.3s) / 268.8 tok/s DEC |
#   20-Task IQ Benchmark: 19/20 PASS (MTP W=16, 0 anomalies) / 18/20 PASS (DFlash2-Q4, 0 anomalies).
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-tp2/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf}"
PLE_GGUF="${PLE_GGUF:-/path/to/Qwen4-35B-A3B-PLE-00002-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-80512-bilingual.bin}"
DFLASH2_DIR="${DFLASH2_DIR:-/path/to/dflash2}"        # Recommended all-round & 1M long-context drafter
MTP_SIDECAR="${MTP_SIDECAR:-}"                         # Optional: set & unset DFLASH2_DIR for W=16 peak code / 19/20 IQ

export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Shale v0.1 -> v0.6 Turing (sm_75) baseline switches
export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_GDN_MMA_TURING=1
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_LMHEAD_PRUNE_SM75=1
export STRATA_PF_SM75_COMPACT=1
export STRATA_DECODE_V02_SM75=1
export STRATA_UVA_QSA=1
export STRATA_SPEC_REJECT=1
export STRATA_TAIL_GRAPH=1
export STRATA_Q6K_IMMA_ALLM=1
export STRATA_DENSE_SPLITK4=1
export STRATA_QSA_INDEX_OPT=1
export STRATA_DENSE_V05=1
export STRATA_GR_V05=15
export STRATA_GDN_V05=1
export STRATA_D4_V05=15
export STRATA_MOE_V05=1
export STRATA_D6B_V05=7
export STRATA_GPU_PENALTY_V05=1
export STRATA_PF_LONGCTX_V06=3
export STRATA_MOE_CTA_V06=1
export STRATA_PF_512K_V06=15
export STRATA_DHQ4_FINALIZE_FAST=1
export STRATA_DECODE_BUBBLE_V06=15
export STRATA_DEC_512K_V06=3
export STRATA_BF16_GEMV_V06=3

# Shale v0.7/v0.8 Dual-GPU NVLink TP=2 switches (all 0-spill verified on sm_75)
export STRATA_Q8_OUTPUT_SOA=1
export STRATA_KQ_SOA=1
export STRATA_MOE_DET=1
export STRATA_SUFFIX_CURSOR=0
export STRATA_PF_F16ACC_SM75=3
export STRATA_TP2_HC_SPLIT=1
export STRATA_TP2_MOE64=1
export STRATA_GR_UP_512=1
export STRATA_TP2_AG_SKIP_F32=1
export STRATA_POLY_DF2_QUANT=q4_0
export STRATA_DCUT=1
export STRATA_DF2_BREAKER=0
export STRATA_DCUT_SLOPE_FLOOR=0.03
export STRATA_TP2_MOE_CTAS=102

# Shale v0.8.1-tp2 Dual-GPU T>0 sharded-vocab GPU sampler + lossless Leviathan spec-reject (8/8 kernels 0-spill)
export STRATA_GPU_SAMPLE=1
export STRATA_TP2_GPU_SAMPLE=1

DRAFT_ARGS=()
if [[ -n "${MTP_SIDECAR}" ]]; then
  DRAFT_ARGS+=(--draft-model "${MTP_SIDECAR}" --window 16)
elif [[ -n "${DFLASH2_DIR}" ]]; then
  DRAFT_ARGS+=(--dflash2 "${DFLASH2_DIR}" --window 8)
else
  DRAFT_ARGS+=(--window 1)
fi

PLE_ARGS=()
if [[ -n "${PLE_GGUF}" ]]; then
  PLE_ARGS+=(--ple-gguf "${PLE_GGUF}")
fi

exec "${SHALE_BIN}" \
  --tp 2 \
  --model "${MODEL_PATH}" \
  "${PLE_ARGS[@]}" \
  --kv q8_0 \
  --vram-pool \
  --max-context 1048576 \
  --vram-reserve-mib 256 \
  --prompt-batch 4096 \
  --lookup 3 \
  --expert-swaps 0 \
  --cpu-share 0 \
  --draft-vocab-file "${DRAFT_VOCAB}" \
  --temperature 0.7 \
  --top-p 0.9 \
  "${DRAFT_ARGS[@]}" \
  "$@"
