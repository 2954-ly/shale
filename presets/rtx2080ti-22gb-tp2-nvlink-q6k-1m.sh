#!/usr/bin/env bash
# Shale v0.8.2 Preset: Dual Modded NVIDIA RTX 2080 Ti 22GB NVLink TP=2 (sm_75, 44 GiB VRAM, stock 250W PL)
# Target Model: Qwen4-35B-A3B v4-Standard-Mixed-Q6_K (26.15 GiB) + external 39G BF16 PLE + DFlash2-Q4 / MTP-1207
# Status: HARDWARE-VERIFIED Plan 1 (Lossless Q8_0 KV + 256K VRAM Hot Ring + 1M UVA Cold Zone + GPU Cold-Block Cache)
# Verified Metrics (HEAD=4f038ad, 0-spill 40/40 persistent MoE, 10240/10240 experts 0-eviction):
#   - 1M VRAM footprint: GPU0 20,306 MiB / GPU1 19,702 MiB (~2.2 GiB headroom for GPU vision)
#   - 16K..1M NIAH 3-Needle Recall (Cold 15% / Mid 50% / Hot 85%): 14/14 PASS (3/3 across T=0.0 EVEN & T=0.7 ODD)
#   - 16K Cold PF / Decode: 8,560.5 tok/s / 271.4-396.9 tok/s (DFlash2-Q4, COMP13 396.9 tok/s; MTP W=16 CODE16K 894.8 tok/s)
#   - 768K Cold PF / Decode: 6,115.8-6,275.2 tok/s / 215.5-305.3 tok/s
#   - 1M (1,047,680 tok) Cold PF / Decode: 5,430.6-5,483.9 tok/s (191-193s) / 179.1-260.9 tok/s
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-tp2/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf}"
PLE_GGUF="${PLE_GGUF:-/path/to/Qwen4-35B-A3B-BF16-PLE-00002-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-80512-bilingual.bin}"
DFLASH2_DIR="${DFLASH2_DIR:-/path/to/dflash2}"
MTP_SIDECAR="${MTP_SIDECAR:-}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
export STRATA_MOE_CTA_V06=2
export STRATA_PF_512K_V06=15
export STRATA_DHQ4_FINALIZE_FAST=1
export STRATA_DECODE_BUBBLE_V06=15
export STRATA_DEC_512K_V06=3
export STRATA_BF16_GEMV_V06=3
export STRATA_Q8_OUTPUT_SOA=1
export STRATA_KQ_SOA=1
export STRATA_MOE_DET=1
export STRATA_SUFFIX_CURSOR=0
export STRATA_PF_F16ACC_SM75=3
export STRATA_PF_F16ACC_MIN_N=256
export STRATA_TP2_HC_SPLIT=1
export STRATA_TP2_MOE64=1
export STRATA_GR_UP_512=1
export STRATA_GR_UP_TC_512=1
export STRATA_GR_DOWN_SPLITS=16
export STRATA_TP2_AG_SKIP_F32=1
export STRATA_TP2_FO_F16=1
export STRATA_TP2_F16W_CACHE=1
export STRATA_TP2_DRAFT_HEAD_SPLIT=1
export STRATA_TP2_ASYNC_NVLINK=1
export STRATA_TP2_GR_DIRECT_F16=1
export STRATA_TP2_GR_LO_F16=1
export STRATA_GR_BF16_TC=1
export STRATA_TP2_BEHIND_STATES=1
export STRATA_Q8_SOA_SMEM=1
export STRATA_GR_BF16_TO_Q8=1
export STRATA_Q6K_M8_4W=1
export STRATA_Q6K_M16_4W=1
export STRATA_SHEXP_M16=1
export STRATA_Q8_IMMA_BFLY=1
export STRATA_BF16_M16=0
export STRATA_BF16_M16_U4=0
export STRATA_POLY_DF2_QUANT=q4_0
export STRATA_DCUT=1
export STRATA_DF2_BREAKER=0
export STRATA_DCUT_SLOPE_FLOOR=0.03
export STRATA_SPEC_ALPHA=0.84
export STRATA_TP2_MOE_CTAS=102
export STRATA_TP2_MTP=1
export STRATA_GPU_SAMPLE=1
export STRATA_TP2_GPU_SAMPLE=1
export STRATA_TP2_TOPK32_1PASS=1
export STRATA_TP2_MTP_SPEC=1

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
  --kv-resident 262144 \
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
