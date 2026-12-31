# Qwen4 verification graph options on Turing

Each switch defaults to off. Set one at a time in the preset environment
and restart the engine. The supported path uses a single sm_75 GPU and
4–8 rows during graph capture. TP=2 keeps the existing implementations.

- `STRATA_Q4_ROUTE_SHARED_SM75=1` combines routing with shared expert
  projections. It requires resident experts, persistent MoE, LPT grouping
  and compatible Q8 shared weights.
- `STRATA_Q4_FRONT_SM75=1` fuses eligible GDN gate and convolution work
  and combines attention normalization, RoPE and Q8_0 KV writes.
- `STRATA_Q4_RESIDUAL_SM75=1` enables cooperative residual projection
  where the runtime supports cooperative launch and the weights match.

Check the log for the active stages. Compare each option to the disabled
configuration with identical prompts and fixed speculation before combining
them. No eight-warp Gate/Up override is required.
