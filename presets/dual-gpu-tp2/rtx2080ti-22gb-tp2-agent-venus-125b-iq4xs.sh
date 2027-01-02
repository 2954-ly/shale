#!/usr/bin/env bash
# Shale v0.9.0-venus-125b-tp2 Preset: 2x RTX 2080 Ti 22GB NVLink TP=2 (sm_75, stock 250W PL, >= 94 GiB RAM)
# Model: Agent-Venus-125BA6B-IQ4_XS (125B MoE, 6B Active) — 0% 2-bit Plan-A ColdQ3K SoA32 + 512K UVA KV + DFlash2 W=8
# Verified Champion Metrics (Strict T=1.0, top_p=0.95, top_k=20, presence_penalty=0.15, VmSwap=0 kB, 0-Spill sm_75):
#   - 39K–40K 0% 2-bit Prefill : 3,574 – 3,617 tok/s (Engine)
#   - 5-Q Strict T=1.0 Decode  : 142.5 tok/s avg (AIME 173.9 / CHESS 155.7 / CODE_ZH 153.1 / Rebound 176.2 tok/s)
#   - 502K / 512K Ultra Context: 2,719.0 tok/s PF | 113.6 tok/s DEC | 4/4 Deep Needles (100%) | VmSwap=0 kB
#   - 128K Compaction + Tools  : 6/6 Canaries | cjk_24_rep=0.0 | 0 garble | Post-compaction tool call 149.8 tok/s
#
# PCIe Topology Tip:
#   If your motherboard has asymmetric PCIe slots (e.g. one x16 CPU lane + one x4 chipset lane),
#   set CUDA_VISIBLE_DEVICES so Rank 0 is ALWAYS the PCIe x16 GPU (hosts DFlash2 & NVLink proxy relay)!
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Agent-Venus-125BA6B-IQ4_XS/Agent-Venus-125BA6B-IQ4_XS-00001-of-00003.gguf}"
DFLASH2_DIR="${DFLASH2_DIR:-/path/to/Qwen3.8-Flash-Next-DFlash2}"
DRAFT_VOCAB="${DRAFT_VOCAB:-./presets/dual-gpu-tp2/draft_tile32_96k_v2.bin}"
EXPERT_PROFILE="${EXPERT_PROFILE:-./presets/dual-gpu-tp2/agent_venus_profile_v1.txt}"
CACHE_DIR="${CACHE_DIR:-./cache/venus_q2_cache_active}"
CUDA_DEV="${CUDA_DEV:-0,1}"        # Put your PCIe x16 GPU FIRST (e.g. CUDA_DEV=1,0 if GPU 1 is x16!)
MAX_CTX="${MAX_CTX:-524288}"       # 512K native UVA hybrid KV (65K VRAM resident + 512K pinned RAM)
WARM_MIB="${WARM_MIB:-13312}"      # Symmetric 13312 MiB/GPU (11,968 Warm SoA32 experts/GPU)
CACHE_BIAS="${CACHE_BIAS:-2.50}"

if [[ ! -x "${SHALE_BIN}" ]]; then
  echo "[ERROR] Missing strata-poly binary: ${SHALE_BIN}" >&2
  exit 1
fi
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "[ERROR] Missing Agent-Venus-125BA6B-IQ4_XS shard-1 GGUF: ${MODEL_PATH}" >&2
  exit 1
fi
mkdir -p "${CACHE_DIR}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_DEV}"

# Plan-A 0% 2-bit ColdQ3K SoA32 + Turing INT8/FP16 Tensor Core Prefill
export STRATA_PF_I8MMA_TURING=1
export STRATA_GDN_MMA_TURING=1
export STRATA_PF_F16ACC_SM75=3
export STRATA_PF_F16ACC_YTMP_MAX_MIB=4
export STRATA_PF_F16ACC_MIN_N=256
export STRATA_PF_I8M_K128=125
export STRATA_PF_Q2_I4TC=2
export STRATA_PF_Q2_SOA64=1
export STRATA_PF_Q2_MIN_N=16
export STRATA_PF_Q2_STAGE_CAP=1
export STRATA_PF_COLD_Q2_MIRROR=0
export STRATA_PF_USE_COLD_Q3K=1
export STRATA_PF_WARM_VRAM=1
export STRATA_PF_WARM_Q2=0
export STRATA_PF_Q5_FP16TC=1
export STRATA_PF_GR_F16_Q5=1
export STRATA_PF_M14_OPT=5          # IMPORTANT: keep bit 1 OFF (prevents FP16 SwiGLU Gate overflow on Q3_K/IQ4_XS)
export STRATA_PF_M15_OPT=14
export STRATA_PF_PACE_MODE=1
export STRATA_PF_LAYER_KV_STAGE=1
export STRATA_PF_XLAYER_PINGPONG=1
export STRATA_PF_READ_ROWS_2X=1
export STRATA_PF_EAGER_MARK_PIN=6
export STRATA_PF_STREAM_PRIO=1
export STRATA_PF_PIPE_EMBED=1
export STRATA_PF_YTMP=4
export STRATA_PF_DF2_STAY_BF16=1
export STRATA_PF_SM75_COMPACT=1
export STRATA_PF_LONGCTX_V06=3
export STRATA_PF_512K_V06=15
export STRATA_DEC_512K_V06=3
export STRATA_READ_RES_BF16=1
export STRATA_READ_RES_BF16_DIRECT=1
export STRATA_READ_RES_Q8=1

# Wave 70I + P6 Turing 0-Spill Decode (96L hc_*_up Dual-Plane Q8_0 SoA320 INT8 TC)
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_DECODE_V02_SM75=1
export STRATA_DECODE_BUBBLE_V06=15
export STRATA_DENSE_V05=1
export STRATA_DENSE_SPLITK4=1
export STRATA_GR_V05=15
export STRATA_GDN_V05=1
export STRATA_D4_V05=15
export STRATA_MOE_V05=1
export STRATA_D6B_V05=7
export STRATA_GPU_PENALTY_V05=1
export STRATA_GPU_SAMPLE=1
export STRATA_TP2_GPU_SAMPLE=1
export STRATA_Q8_OUTPUT_SOA=1
export STRATA_Q8_SOA_SMEM=1
export STRATA_IQ4NL_Q8_SOA=1
export STRATA_Q8_IMMA_BFLY=0
export STRATA_LMHEAD_PRUNE_SM75=1
export STRATA_UVA_QSA=1
export STRATA_QSA_INDEX_OPT=1
export STRATA_POLY_QSA_PA=1
export STRATA_SPEC_REJECT=1
export STRATA_POLY_DF2_QUANT=q4_0
export STRATA_DF2_HEAD_Q4=1
export STRATA_DHQ4_FINALIZE_FAST=1

# Tier-1 Warm VRAM + P5 ColdQ3K SoA32 + Zero-CPU GPU Cold Takeover
export STRATA_VRAM_WARM_MIB="${WARM_MIB}"
export STRATA_VRAM_WARM_Q3K_SOA32=1
export STRATA_VRAM_WARM_DOWN_Q40_SOA32=1
export STRATA_COLD_AOS_Q3K_MIRROR=1
export STRATA_COLD_AOS_Q3K_PIN_DMA=1
export STRATA_COLD_AOS_Q3K_MLOCK=0
export STRATA_COLD_Q3K_SOA32=1
export STRATA_POLY_MIRROR=0
export STRATA_WARM_SWAP=0
export STRATA_GPU_COLD_TAKEOVER=1
export STRATA_GPU_ZERO_SYNC_MOE=0
export STRATA_IMM_STEAL_MAX=64
export STRATA_DEF_STEAL_OVERLAP=1
export STRATA_MLOCK_PLE=0
export STRATA_PLE_WARM_SYNC=0
export STRATA_PROFILE_READONLY=1
export STRATA_Q2_CACHE_DIR="${CACHE_DIR}"

# TP=2 NVLink Proxy Relay (ColdQ3K + HRes H2D + HRes D2H + Dual Residual Streams)
export STRATA_TP2_HC_SPLIT=1
export STRATA_TP2_HC_SPLIT0_PCT=50
export STRATA_TP2_PF_AR_F32=1
export STRATA_TP2_PF_RELAY_PCT="${PF_RELAY_PCT:-65}"
export STRATA_TP2_PF_HRES_RELAY_PCT="${PF_HRES_RELAY_PCT:-80}"
export STRATA_TP2_PF_HRES_D2H_RELAY_PCT="${PF_HRES_D2H_RELAY_PCT:-80}"
export STRATA_PF_DUAL_RS=1

DF2_ARGS=()
if [[ -s "${DFLASH2_DIR}/model.safetensors" ]]; then
  DF2_ARGS+=(--dflash2 "${DFLASH2_DIR}" --window 8)
  [[ -s "${DRAFT_VOCAB}" ]] && DF2_ARGS+=(--draft-vocab-file "${DRAFT_VOCAB}")
fi

exec "${SHALE_BIN}" \
  --model "${MODEL_PATH}" \
  --tp 2 \
  "${DF2_ARGS[@]}" \
  --kv q8_0 \
  --vram-pool \
  --max-context "${MAX_CTX}" \
  --kv-resident 65536 \
  --vram-reserve-mib 640 \
  --prompt-batch 4096 \
  --prompt-cache-every 12288 \
  --threads 14 \
  --stage-ring 1 \
  --defer-rank 10 \
  --cpu-share 0 \
  --ram-experts-mib -1 \
  --expert-profile "${EXPERT_PROFILE}" \
  --expert-swaps 0 \
  --cache-bias "${CACHE_BIAS}" \
  --temperature 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --presence-penalty 0.15 \
  "$@"
