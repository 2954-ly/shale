# Tensor Core scoring for Qwen4 QSA decode

Set `STRATA_QSA_SCORE_TC=1` before startup to request Tensor Core scoring.
An unset, empty or unrecognized value, including 0, keeps the original scorer.
`STRATA_PF_512K_V06` still selects the index pool and score representation.

- INT8 keys use IMMA with the same query packing as the DP4A scorer.
- FP16 keys use HMMA. Rounding queries to half and changing the summation
  order can change rankings and generated text.

The path requires a single sm_75 device, tiled index scoring, four 128-wide
heads, four tokens per block, 1–8 rows and at most 65,536 blocks. FP32 keys,
TP=2 and unsupported calls retain the existing scorer. To compare against the
old implementation, toggle only `STRATA_QSA_SCORE_TC` and keep the index pool,
KV format and tiled prefill settings fixed.
