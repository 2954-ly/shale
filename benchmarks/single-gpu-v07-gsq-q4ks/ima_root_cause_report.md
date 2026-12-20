# GSQ-RCO-Q4_K_S `IQ4_XS` 39/40 IMA 一口气根因诊断报告

- Timestamp: `2026-12-20 01:20:33`
- Exact Layer Binary Search: **First failing MAX_LAYER = blk.40 | Single-layer blk.40 only = FAIL (ERR cudaMemGetInfo: an illegal memory access was encountered)**

## Stage A：零重编运行时矩阵（N=16000 多样 token, GEN=128）

| Case | Status | Wall (s) | Persist | Toks | Detail |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `A0_baseline_repro` | **FAIL** | 18.6 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A1_qwen4_graphs_0` | **FAIL** | 18.4 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A2_window_1` | **PASS** | 18.9 | `39/40` | 128 | `DONE 128 16000 3606.7 1140.1 length 0 0 0 40960 40960 0 0 0.0 16000 0` |
| `A3_window_2` | **FAIL** | 18.5 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A4_bubble_0` | **FAIL** | 18.5 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A5_tail_graph_0` | **FAIL** | 18.5 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A6_moe_cta_0` | **FAIL** | 18.1 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A7_pf_f16_m14_0` | **FAIL** | 18.6 | `39/40` | 26 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
| `A8_v05_all_0` | **FAIL** | 18.5 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |

## Stage B：按类型过滤 + 逐层二分 + Sync 探针

| Case | Status | Wall (s) | Persist | Toks | Detail |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `B0_sync_probe_nograph` | **FAIL** | 18.6 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
  - `[IMA_PROBE] BAD_GROUP il=40 n=1 gu=12 dn=12 pos=16033 U=2 wc=0 id0=256 w0=0 e0=256 n0=4`
  - `strata-poly: cudaMemGetInfo: an illegal memory access was encountered`
| `B1_no_gu23` | **FAIL** | 18.6 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
  - `strata-poly: cudaMemGetInfo: an illegal memory access was encountered`
| `B2_no_dn23` | **FAIL** | 18.6 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
  - `strata-poly: cudaMemGetInfo: an illegal memory access was encountered`
| `B3_only_23_23` | **PASS** | 19.4 | `39/40` | 128 | `DONE 128 16000 3771.9 709.4 length 71 113 0 54720 54720 0 0 0.0 16000 0` |
| `B4_no_blk40` | **PASS** | 19.3 | `39/40` | 128 | `DONE 128 16000 3788.7 743.6 length 65 119 0 58560 58560 0 0 0.0 16000 0` |
| `B5_no_cross` | **FAIL** | 18.7 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
  - `strata-poly: cudaMemGetInfo: an illegal memory access was encountered`
| `B6_only_cross` | **PASS** | 18.8 | `39/40` | 128 | `DONE 128 16000 3677.1 741.1 length 65 112 0 56320 56320 0 0 0.0 16000 0` |
| `B7_no_23_any` | **FAIL** | 18.5 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
  - `strata-poly: cudaMemGetInfo: an illegal memory access was encountered`
| `B_bsearch_le_20` | **PASS** | 18.8 | `39/40` | 128 | `DONE 128 16000 3690.3 676.4 length 73 124 0 57600 57600 0 0 0.0 16000 0` |
| `B_bsearch_le_30` | **PASS** | 18.8 | `39/40` | 128 | `DONE 128 16000 3682.9 739.0 length 65 119 0 58560 58560 0 0 0.0 16000 0` |
| `B_bsearch_le_35` | **PASS** | 19.0 | `39/40` | 128 | `DONE 128 16000 3694.0 744.1 length 64 122 0 59840 59840 0 0 0.0 16000 0` |
| `B_bsearch_le_38` | **PASS** | 18.9 | `39/40` | 128 | `DONE 128 16000 3712.1 735.8 length 65 123 0 59840 59840 0 0 0.0 16000 0` |
| `B_bsearch_le_39` | **PASS** | 18.9 | `39/40` | 128 | `DONE 128 16000 3693.4 726.8 length 65 119 0 58560 58560 0 0 0.0 16000 0` |
| `B_only_layer_40` | **FAIL** | 18.6 | `39/40` | 34 | `ERR cudaMemGetInfo: an illegal memory access was encountered` |
  - `strata-poly: cudaMemGetInfo: an illegal memory access was encountered`
