# Register sign expansion for MoE prefill

Set `STRATA_PF_MOE_V07=1` before startup to expand signs in registers in
eligible sm_75 K128 prefill kernels. The default is 0. Only bit 0 is used.
IQ3_S uses the nonzero grid path. IQ2_S and IQ2_XS use a zero-safe variant.
Scale calculations stay unchanged.

For comparisons, check the actual tensor types and K128 dispatch. A model
can contain multiple quantization formats. Use the same prompt batch size,
measure prefill separately and compare deterministic output with the switch off.
