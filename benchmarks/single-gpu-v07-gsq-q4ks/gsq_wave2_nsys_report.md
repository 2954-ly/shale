# Single-GPU `GSQ-RCO-Q4_K_S` Wave 2 Node-Level `nsys` 热点剖面报告

- Timestamp: `2026-12-20 02:21:44`
- Capture wall: `25.2s` | `DONE 256 16000 3360.4 1271.9 length 171 266 0 112320 112320 0 0 0.0 16000 0`

## 0. 运行日志摘要
- `strata-poly: Arch 5A/5C repacked 13 K-quant/IQ4_XS (output.soa=1) + 360 Q8_0 Dual-Plane SoA matrices (0 B padding, <=32 MiB transient scratch)`
- `strata serve: prompt 16 tokens = 0 reused + 16 read in 155 ms (103.0 tok/s), 3 generated in 41 ms (73.4 tok/s), drafts accepted 1 of 8`
- `strata serve: prompt 16000 tokens = 0 reused + 16000 read in 3360 ms (4761.4 tok/s), 256 generated in 1272 ms (201.3 tok/s), drafts accepted 171 of 266`

## 1. Decode 节点级热点（决定 Wave 3 解码刀口）
### Decode W=8 (`CODE16K_T0` 256 tok, True `--cuda-graph-trace=node`)
(empty)

## 2. 16K Cold Prefill 热点（决定 Wave 3 预填充刀口）
### 16K Cold Prefill (`PB=1024`, `F16ACC=1`)
- Window GPU kernel sum: **`4369.71 ms`** | Span wall: **`4757.55 ms`** | Launches: `119668`

| Category | GPU ms | % GPU | Calls | Avg us |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill_I8MMA** | `1109.97` | `25.4%` | 5224 | `212.5` |
| **GEMM_BF16_TC** | `737.51` | `16.9%` | 17161 | `43.0` |
| **GR_ShExp** | `655.87` | `15.0%` | 30286 | `21.7` |
| **Dense_Q8** | `449.13` | `10.3%` | 14462 | `31.1` |
| **Attn_QSA** | `407.07` | `9.3%` | 13059 | `31.2` |
| **MoE** | `392.38` | `9.0%` | 11984 | `32.7` |
| **GDN** | `303.84` | `7.0%` | 10459 | `29.1` |
| **Other** | `168.76` | `3.9%` | 12048 | `14.0` |
| **Dense_KQ_SoA** | `104.98` | `2.4%` | 3720 | `28.2` |
| **MTP_Head_Sample** | `40.22` | `0.9%` | 1265 | `31.8` |

| # | Kernel (demangled) | Shape | GPU ms | % GPU | Calls | Avg us |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `turing_h1688gemm_256x128_ldg8_tn` | `g=(48,8) b=256` | `237.91` | `5.4%` | 450 | `528.7` |
| 2 | `<unnamed>::fattn_q8_fp16tc_qsa_union_m14_sm75_kernel<(int)256, (int)8, (i...` | `g=(128,2) b=128` | `230.41` | `5.3%` | 130 | `1772.4` |
| 3 | `<unnamed>::gdn_single_sm75_2cta_f16<(bool)1>` | `g=(128,1) b=32` | `153.62` | `3.5%` | 480 | `320.0` |
| 4 | `<unnamed>::persistent_slice_fused_moe_s8_kernel<(int)23, (int)23, (bool)1>` | `g=(136,1) b=32` | `139.76` | `3.2%` | 1738 | `80.4` |
| 5 | `q4_gr_norm_v4_f16_inj4_sm75_kernel<(bool)1, (bool)0, (bool)0>` | `g=(4096,1) b=256` | `121.12` | `2.8%` | 570 | `212.5` |
| 6 | `turing_h1688gemm_128x256_ldg8_stages_32x1_tn` | `g=(16,4) b=256` | `103.23` | `2.4%` | 600 | `172.0` |
| 7 | `q4_gr_norm_v4_f16_inj4_sm75_kernel<(bool)1, (bool)1, (bool)0>` | `g=(4096,1) b=256` | `101.97` | `2.3%` | 600 | `170.0` |
| 8 | `q4_gr_up_gate_mean_i8m_sm75_kernel<(bool)0, (bool)1, (bool)1, (bool)0>` | `g=(64,16) b=256` | `90.17` | `2.1%` | 600 | `150.3` |
| 9 | `turing_s1688gemm_fp16_128x128_ldg8_tn` | `g=(4,8) b=128` | `84.39` | `1.9%` | 1650 | `51.1` |
| 10 | `<unnamed>::dense_q8_soa_dequant_f16_kernel` | `g=(3072,1) b=256` | `82.48` | `1.9%` | 480 | `171.8` |
| 11 | `q4_gr_up_gate_mean_i8m_sm75_kernel<(bool)1, (bool)1, (bool)1, (bool)1>` | `g=(64,16) b=256` | `81.06` | `1.9%` | 600 | `135.1` |
| 12 | `turing_s1688gemm_fp16_128x128_ldg8_stages_32x1_tn` | `g=(2,8) b=128` | `80.76` | `1.8%` | 1200 | `67.3` |
| 13 | `<unnamed>::persistent_slice_fused_moe_s8_kernel<(int)23, (int)12, (bool)1>` | `g=(136,1) b=32` | `63.62` | `1.5%` | 790 | `80.5` |
| 14 | `turing_s1688gemm_fp16_256x128_ldg8_tn` | `g=(32,8) b=256` | `63.32` | `1.4%` | 165 | `383.7` |
| 15 | `q4_gr_down_q8_soa_tc_fused_sm75_kernel` | `g=(17,16) b=128` | `63.02` | `1.4%` | 6880 | `9.2` |
| 16 | `<unnamed>::dense_q8_soa_imma_bfly_m8_kernel<(bool)0>` | `g=(384,1) b=128` | `62.98` | `1.4%` | 868 | `72.6` |
| 17 | `<unnamed>::moe_sum_v4_sm75_kernel<(int)8, (bool)1, (bool)1>` | `g=(2,1024) b=256` | `57.00` | `1.3%` | 600 | `95.0` |
| 18 | `<unnamed>::conv4_silu_gdn_norm_fused_kernel<(int)64, (bool)1, (bool)1>` | `g=(64,16) b=128` | `51.07` | `1.2%` | 450 | `113.5` |
| 19 | `q4_gr_up_q8_soa_tc_fused_sm75_kernel` | `g=(64,1) b=256` | `50.46` | `1.2%` | 6880 | `7.3` |
| 20 | `<unnamed>::swiglu_clamp_i8_rows_kernel` | `g=(8192,1) b=256` | `46.99` | `1.1%` | 600 | `78.3` |

## 3. `GSQ-RCO-Q4_K_S` 全部非 MoE 2D 稠密矩阵量化清单
| Canonical 2D Matrix Name | Type | Shape | Count |
| :--- | :---: | :---: | :---: |
| `blk.X.ffn_gate_inp.weight` | `F32` | `[2048, 256]` | 41 |
| `blk.X.ffn_down_shexp.weight` | `Q8_0` | `[512, 2048]` | 40 |
| `blk.X.ffn_gate_shexp.weight` | `Q8_0` | `[2048, 512]` | 40 |
| `blk.X.ffn_up_shexp.weight` | `Q8_0` | `[2048, 512]` | 40 |
| `blk.X.hc_attn_down_inject.weight` | `Q8_0` | `[8192, 260]` | 40 |
| `blk.X.hc_attn_up.weight` | `Q8_0` | `[256, 8192]` | 40 |
| `blk.X.hc_ffn_down_inject.weight` | `Q8_0` | `[8192, 260]` | 40 |
| `blk.X.hc_ffn_up.weight` | `Q8_0` | `[256, 8192]` | 40 |
| `blk.X.attn_qkv_gate.weight` | `Q8_0` | `[2048, 12288]` | 30 |
| `blk.X.ssm_beta_alpha.weight` | `BF16` | `[2048, 64]` | 30 |
| `blk.X.ssm_conv1d.weight` | `F32` | `[4, 8192]` | 30 |
| `blk.X.ssm_out.weight` | `Q8_0` | `[4096, 2048]` | 30 |
| `blk.X.indexer.k_proj.weight` | `BF16` | `[2048, 128]` | 11 |
| `blk.X.indexer.q_proj.weight` | `BF16` | `[2048, 512]` | 11 |
| `blk.X.attn_k.weight` | `BF16` | `[2048, 512]` | 10 |
| `blk.X.attn_output.weight` | `Q8_0` | `[4096, 2048]` | 10 |
| `blk.X.attn_q.weight` | `Q8_0` | `[2048, 8192]` | 10 |
| `blk.X.attn_v.weight` | `BF16` | `[2048, 512]` | 10 |
| `blk.X.attn_k.weight` | `Q4_K` | `[2048, 512]` | 1 |
| `blk.X.attn_output.weight` | `Q4_K` | `[4096, 2048]` | 1 |
| `blk.X.attn_q.weight` | `Q4_K` | `[2048, 8192]` | 1 |
| `blk.X.attn_v.weight` | `Q4_K` | `[2048, 512]` | 1 |
| `blk.X.ffn_down_shexp.weight` | `Q4_K` | `[512, 2048]` | 1 |
| `blk.X.ffn_gate_shexp.weight` | `Q4_K` | `[2048, 512]` | 1 |
| `blk.X.ffn_up_shexp.weight` | `Q4_K` | `[2048, 512]` | 1 |
| `blk.X.hc_attn_down_inject.weight` | `Q4_K` | `[8192, 260]` | 1 |
| `blk.X.hc_attn_up.weight` | `Q4_K` | `[256, 8192]` | 1 |
| `blk.X.hc_ffn_down_inject.weight` | `Q4_K` | `[8192, 260]` | 1 |
| `blk.X.hc_ffn_up.weight` | `Q4_K` | `[256, 8192]` | 1 |
| `blk.X.nextn.eh_proj.weight` | `Q4_K` | `[4096, 2048]` | 1 |
| `blk.X.nextn.hc_head_down.weight` | `Q4_K` | `[8192, 256]` | 1 |
| `blk.X.nextn.hc_head_up.weight` | `Q4_K` | `[256, 8192]` | 1 |
| `blk.X.ple_conv1d.weight` | `BF16` | `[4, 8192]` | 1 |
| `blk.X.ple_key.weight` | `BF16` | `[2048, 8192]` | 1 |
| `blk.X.ple_value.weight` | `BF16` | `[2048, 2048]` | 1 |
| `output.weight` | `Q6_K` | `[2048, 248320]` | 1 |
| `output_hc_down.weight` | `BF16` | `[8192, 256]` | 1 |
| `output_hc_up.weight` | `BF16` | `[256, 8192]` | 1 |
| `token_embd.weight` | `BF16` | `[2048, 248320]` | 1 |
