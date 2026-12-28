# sence4910/shale — downstream deep-optimization fork

This fork is a **downstream experiment line** on top of
[**2954-ly/shale**](https://github.com/2954-ly/shale) (`main` / `v0.8.2-tp2`, the
`sm_75` 2× RTX 2080 Ti 22 GB dual-GPU track). `main` here follows upstream untouched;
our work lives on the **`q3-opt`** branch.

It carries 12 additional commits from our lab, aimed at one serving profile:

| | |
|---|---|
| Model | **SC117 `Qwen4-35B-A3B-abliterated-GSQ-RCO IQ3_XXS`** (`Qwen4exp`, 41 layers incl. MTP `blk.40`) |
| Hardware | 2× RTX 2080 Ti 22 GB (Turing `sm_75`), **layer split 23** (layers 0–22 / 23–39+MTP) |
| Runtime | `--batch 4 --batch-mtp --lookup 3 --window 16`, `--max-context 262144`, `--kv q8_0`, `--vram-pool`, `--expert-swaps 0` |
| PLE / N-gram | external **BF16** table (`--ple-gguf`, 39.06 GB) — not the IQ4_NL / Q8 table shipped with some quants |
| Host RAM | 128 GB; conversation cache 32 GiB (`--conversation-cache-mib 32768 --conversation-cache-slots 512 --conversation-cache-min-free-mib 8192`) |
| Sampling | temperature 1.0, top-p 0.95, top-k 20, min-p 0.0 (exactness verified with greedy `temp 0` for exactness) |

## Branch, tags, lineage

- `q3-opt` — our line: **`upstream/main` + our commits** (12 feature commits + one merge with the docs commit added upstream since our base). Fork parent: `2954-ly/shale` main @ `47943679`.
- `iq-prefill` — separate IQ-prefill experiment line (not part of the deployed profile).
- Tags: `p0m`, `v2`, `v2.1`, `v3`, `v3-moe-kernel`, `q3-opt-r7`, `q3-opt-r8`, `q3-opt-r9`, `q3-opt-r10`.

Lineage: `simplexai-labs/PolyStrata` main @ `df2c3ff3` (2026-12-04) → `2954-ly/shale`
`v0.8.2-tp2` track (147 commits, base `3364154b`) → our 12 commits:

| Tag | Commit | Area | Summary |
|---|---|---|---|
| `p0m` | `c8ef569c` | base | `src-p0m`: v0.6.0 + our 2-lane / coalesce / batch-spec + p0/p1 prefills |
| `v2` | `09b9b6f4` | merge | merge `v0.8.2-tp2` + layer-split SoA + BCO/`reads_by_layer` fixes + batch-MTP/spec-reject stack + prefill piece merge |
| `v2.1` | `7c0e24d2` | QSA | QSA record-bound hardening (upstream semantics) + `--window 16 --draft-vocab-file` |
| `v3` | `4cb8d684` | decode | GSQ decode-latency & dense optimizations (env-gated: GDN switches, dense PF2 / Q8_L1) |
| — | `9c886f54` | stability | dedicated pinned staging buffers for the last card's pipeline step (draft H2D race fix) |
| — | `565a02af` | scheduler | prefill priority — no decode steps while a prompt is read |
| — | `84525209` | cache | take a batch slot's prompt up from its prompt-end state |
| — | `91fce91f` | snapshot | working-tree snapshot of Q3 rounds 3–6 (pre `q3-opt`) |
| `q3-opt-r7` | `73ee2429` | checkpoint | parked-row (conversation-cache prompt-end) save made async: own 16-thread touch pool + THP + preallocated pinned staging; GDN wide state kernels; exact `temp>0` LM-head prune (**off by default**) |
| `q3-opt-r8` | `8e030e88` | MoE / dense | MoE `M_TOK=3` specialization (single-stream `rows=3`); dense `sk16w` weight preload (`Q4_K`, `M=8`) |
| `q3-opt-r9` | `cd2bd789` | GDN | stage-2 fusion: `gdn_norm` + `gdn_gates` + `gdn_state_seqs_wide` in one launch |
| `q3-opt-r10` | `f7dd9cb3` | PLE | PLE-table disk access scheduling: `MADV_RANDOM` + per-token `MADV_WILLNEED` prefetch; PLE warmer opt-out |

## Results (T1 profile above; `run_acceptance.py`, 2×2080 Ti)

| Metric | round-5 baseline (`d653b6ab`) | after **R9** (`0af0789d`) | note |
|---|---|---|---|
| golden (6 prompts, greedy 64 tok, incl. 16K prompt) | reference | **6/6 byte-identical** | content/reasoning/finish/usage |
| prefill 16K tok/s | 8690.9 | 8637.3 | parity; prefill A/B old vs new: −0.05% |
| prefill 32K tok/s | — | 8637.1 | ratio 100.0% |
| single stream 16K, 1024 tok | 186.6 tok/s | 178.7 tok/s | difference = MTP draft acceptance randomness; cost per round unchanged (11.9 ms) |
| 4×16K concurrent | agg 490.8 (mean 122.70) | **agg 503.7** (mean 125.92, min 124.5) | +2.6% |
| 4×28K concurrent | mean 117.1 (min 113.8, drop 4.56%) | **mean 120.38** (min 117.3, drop 4.41%) | +2.8% |
| 4×262K distinct prompts | 147.336 s | 147.908 s | parity (+0.4%); zero spill |

Additional measurements:

- **R7 async checkpoint** (130,573-token prompt, greedy 64 tok): decode 560.4 ms → **283–299 ms** cold (2.5×), 226–227 ms warm; wall 16.98 s → 16.53–16.72 s.
- **R8** MoE `M_TOK=3`: hot-row microbench −7.7%…−12.2%; single-stream E2E +0.3…+0.6%. Dense `sk16w` preload: `Q4_K` `M=8` microbench −7%, E2E <0.1%.
- **R9** GDN fusion A/B (same binary): 4×16K aggregate +1.1%; 4×28K mean +1.9% (noisy).
- **R10** PLE access scheduling: 16K cold prefill **5.8 s → 4.2 s (−28%)**, disk read 6.2 GB → 0.34 GB; warm-table prefill ~8.6–8.9K tok/s with `STRATA_PLE_PREFETCH=0`.

### Negative results (documented so nobody redoes them)

- dense 2-CTA split-K for `splitk16w_fullx`: slower on 5/6 shapes (+2.4%…+19%) — not adopted.
- LM-head batching: single-stream exposes 1 head call/step (6.3% of decode); in concurrent steps the head is hidden (dev0 busy 97–96%) — nothing to batch. Exact prune stays off by default: top-K survivors are usually 3.5K–248K and the overflow path costs 11.6–22.8 ms.
- join-gap reorder (`step_last_launch` / `pipe_root`): real gap is 0.16–0.20 ms/step (2.7% of a round); reorder A/B was −1.3% (4×16K) / −2.8% (4×28K) — reverted.
- P2P direct-read for the last pipeline step: ≤+1.8% upper bound — not done.

## Environment switches added / used

All default to the tested setting; `=0` restores the upstream path.

| Switch | Default | Effect |
|---|---|---|
| `STRATA_LMHEAD_PRUNE_SM75` | off (unset/`0`) | exact top-K LM-head prune for `temp==0` on `Q6_K` output; bit-exact |
| `STRATA_MOE_MTOK3` | on | MoE `M_TOK=3` down-pipeline specialization; `=0` fallback |
| `STRATA_DENSE_SK16_PRELOAD` | auto | `Q4_K` `sk16w` weight preload; `0` off / `1` force |
| `STRATA_GDN_SEQS_FUSE` | on | GDN stage-2 (norm+gates+state) single launch; `0` old path |
| `STRATA_PLE_PREFETCH` | on | per-token `MADV_RANDOM` + `MADV_WILLNEED` for the PLE table; `0` old path |
| `STRATA_PLE_WARM` | on | background PLE-table warmer; `0` leaves the table to demand paging |
| `STRATA_GDN_*`, `STRATA_DENSE_V3_PF2`, `STRATA_Q8_L1` | base-profile values | v3 env-gated decode/dense switches (see commit `4cb8d684`) |

A sanitized example of the full serve config (all 50 env vars + args, paths replaced)
is in [`examples/q3-opt/sc117-iq3xxs.json`](./examples/q3-opt/sc117-iq3xxs.json).

## Build

Verified on the dev box from a clean checkout of `q3-opt` (2026-12-28; no `ninja` installed there — the
existing build used `Unix Makefiles` + `gcc-14`/`g++-14` + CUDA 13.0, so that is what is reproduced here):

```bash
git checkout q3-opt
cmake -S engine -B build-shale-sm75 -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14
cmake --build build-shale-sm75 --target strata-poly -j "$(nproc)"
```

(Upstream's README uses `-G Ninja`; use that if you have ninja installed — it is equivalent.)
The rebuild is **not byte-identical** to the binary used for the numbers below (same size, different hash;
build non-determinism / build-time differences). Rebuild and re-run your own benchmark before trusting
numbers on another box.

## Caveats

- Everything here is tuned for **one profile** (SC117 IQ3_XXS + 2×2080 Ti + the config above). Other quants (`Q4_K_S`, `Q4_K_M`, `IQ3_S`, `IQ4_XS`) auto-route through the same quant-family kernels and were smoke-tested only; decode is bandwidth-bound so the Q4 family pays ~11–15% vs IQ3_XXS.
- The tables above compare our later rounds to **our own round-5 baseline** (`d653b6ab`) — there is **no upstream-vs-fork A/B** on the same model/profile yet (upstream's README headline numbers are for its 3 verified models / its own prompt configs and are not directly comparable). Treat the deltas as "what R7–R10 add on top of our line", not as "fork vs upstream".
- Exactness checks ("golden") are model-specific: regenerate references before trusting another model.
- `2954-ly/shale` may move; future merges/rebases are untested beyond the docs merge included here.
- Our detailed lab notes (Chinese; measurements, configs, evidence paths, dead ends) live in the development workspace, not in this repo.

## 中文摘要

这是 **2954-ly/shale**（`v0.8.2-tp2`，2×2080Ti 22G `sm_75` 双卡线）的下游实验分支：`main` 保持上游不动，我们的 12 个 commit 在 **`q3-opt`** 分支（`q3-opt-r7…r10` 等 tag）。内容：对话缓存 prompt 末行保存异步化（R7，长上下文 decode 560→283ms ≈2.5×）、GDN 宽 state 与二阶段融合（R7/R9）、MoE `M_TOK=3` 与 dense `sk16w` 预载（R8）、PLE 表按需分页调度（R10，冷 prefill 16K 5.8→4.2s）、精确 LM-head 剪枝（默认关）。实测（SC117 IQ3_XXS，4×16K 聚合 490.8→503.7、4×28K 均值 117.1→120.4、4×262K 147.9s、golden 6/6 一致）。完整配置见 `examples/q3-opt/`；中文实验笔记在开发工作区，未入库。
