# Shale v0.7 单卡 `GSQ-RCO-Q4_K_S` Wave 4 长上下文预填充提速报告（0-VRAM 借用 115 MiB 111K 冷搬运池）

- Timestamp: `2026-12-20 09:07:16`
- Binary: `/home/qingxuan/models-qwen4/research/build-v07-q4km/strata-poly`

## `w4_borrow1_cs40960` (`CS=40960`, `BORROW=1`)
- Borrow Log: `strata-poly: Wave 4 zero-VRAM prefill cold-KV borrow active (124.1 MiB idle gu_..mqx_ -> 119460 rows / 29865 blocks vs 40960 perm rows, 0 B extra VRAM)`
- Gate: `experts=10496/10496` | `arena=16610→16610` | `vpool_min=196 MiB` | **PASS** | `all_3of3=True`

| 上下文 | Prompt Toks | 冷预填充 (`tok/s`) | 耗时 | `T=0.7` 解码 (`tok/s`) | `ms/r` | 召回 | `rep8` | 显存 / 温度 |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **128K** | `130,560` | **`4032.6`** | `32.38s` | **`181.3`** | `14.65` | **3/3** | `0.1508` | `21857M / 65°C` |
| **256K** | `261,632` | **`3440.9`** | `76.04s` | **`171.0`** | `15.21` | **3/3** | `0.1597` | `21784M / 75°C` |
| **512K** | `523,776` | **`2636.1`** | `198.70s` | **`168.1`** | `16.08` | **3/3** | `0.1257` | `21798M / 77°C` |

