# Eight-warp MoE Gate/Up on Turing

Set `STRATA_MOE_GATE_UP_SM75=1` in the preset environment and restart.
Unset the variable or set it to 0 to return to the default kernel.

The path requires deterministic INT32 accumulation, eight selected experts,
eight slices and 2–8 rows on sm_75. It supports a subset of IQ weight pairs.
One-row decode, the four-slice TP=2 layout and the 128-slot LPT layout keep
the existing kernel. The startup message reports when an eligible call is seen.

For a comparison, keep the model, prompt, verification window, speculative
schedule and temperature fixed. Compare generated tokens and decode time
separately from prefill. Include 1, 8 and 9 rows to exercise both boundaries.
