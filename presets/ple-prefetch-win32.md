# Windows prefetch for prompt embeddings and Qwen4 PLE

Set `STRATA_PLE_PREFETCH` in the engine environment before startup.

| Value | Behavior |
| --- | --- |
| 0 or unset | Keep existing per-token PLE prefetch |
| 1 | Batch prompt embedding and PLE page requests |
| 2 | Look ahead to later chunks during multi-chunk text reads |
| 3 | Combine batching and lookahead |

The background worker waits for the first chunk, skips image-bearing reads
and stops when the read ends. Rows outside successfully submitted batches
retain the existing per-token PLE fallback. The startup warmer is unchanged.
A successful prefetch request does not guarantee page residency.

Compare cold and warm mappings separately. Record host memory, hard faults,
time to first token and prefill time under the same prompt batch size.
