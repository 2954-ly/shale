# Shale v0.7 单卡 `GSQ-RCO-Q4_K_S` (`IQ4_XS` 39/40) vs `v4-Q4_K_M` 同机对拍报告

- Binary: `/home/qingxuan/models-qwen4/research/build-v07-q4km/strata-poly`
- Timestamp: `2026-12-20 01:36:22`

## 1. 显存零缩水门禁、持久核覆盖与核心吞吐总表

| Arm | Model / Drafter (`kv-res`) | Persist | `arena` (Init→Min) | `vpool` (Min/End) | Gate | 16K Cold PF | CODE16K DEC (`ms/r`, SHA) | Daily T=0.7 加权 | 中文 T=0.7 | 代码 T=0.7 | 80K NIAH (PF/DEC/Recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (gsq_q4ks_soa0)** | `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` / `builtin_blk40` (`16384`) | `None` | `None→None` | `None/None` | **PASS** | `4312.3` | `249.2` (`19.38`, `71dad4e7a9bc6ce8`) | (parity-only) | (parity-only) | (parity-only) | - |
| **2 (gsq_q4ks_16k_builtin)** | `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` / `builtin_blk40` (`16384`) | `39/40` | `16610→16586` | `0/0` | **FAIL** | `4610.7` | `305.1` (`17.48`, `af42fb9cda25d08d`) | **198.5** (2.46 t/r) | 190.6 (59.1%) | 207.2 (62.6%) | 4022.0/307.0/3/3 |
| **3 (gsq_q4ks_16k_ext4mtp)** | `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` / `qwen4-mtp-1207.gguf` (`16384`) | `39/40` | `16610→16584` | `0/0` | **FAIL** | `4565.9` | `305.6` (`17.45`, `af42fb9cda25d08d`) | **206.6** (2.67 t/r) | 186.6 (56.9%) | 231.2 (66.7%) | 3995.0/298.2/3/3 |
| **4 (v4_q4km_baseline)** | `Qwen4-35B-A3B-v4-Standard-Mi` / `qwen4-mtp-1207.gguf` (`32768`) | `40/40` | `16270→16270` | `464/464` | **PASS** | `4896.1` | `464.4` (`15.75`, `574eac5f50c100a3`) | **223.2** (2.69 t/r) | 205.4 (58.6%) | 244.3 (64.0%) | 4427.6/322.0/3/3 |

## 2. 关键核验结论

- **IQ4_XS SoA 0-ULP 一致性（Arm 2 vs Arm 1）**：`af42fb9cda25d08d` vs `71dad4e7a9bc6ce8` → **`MISMATCH!`**，CODE16K 解码 `249.2 -> 305.1 tok/s` (`+22.4%`)，持久核 `39/40`。
- **`GSQ-RCO-Q4_K_S` (Arm 2) vs `v4-Q4_K_M` (Arm 4)**：16K Cold PF `4610.7` vs `4896.1` (`-5.8%`)，Daily T=0.7 加权 `198.5` vs `223.2` (`-11.1%`)。
