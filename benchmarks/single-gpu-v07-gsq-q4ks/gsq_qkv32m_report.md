# Shale v0.7 单卡 `GSQ-RCO-Q4_K_S` 360/360 Q8_0 SoA 解锁实测报告（`attn_qkv_gate` 25.5 MiB 全量入核）

- Binary: `/home/qingxuan/models-qwen4/research/build-v07-q4km/strata-poly`
- Timestamp: `2026-12-20 02:21:15`
- Scope: **100% `GSQ-RCO-Q4_K_S` + 4-bit MTP (`PB=1024`, `kv=16384`, `1M`, `F16ACC=1`, `39/40` 持久核)**

| Arm | 配置 (`BFLY / SMEM`) | Persist | `arena` (Init→Min) | `vpool` (Min/End) | Gate | 16K Cold PF | CODE16K DEC (`ms/r`, SHA) | Daily T=0.7 加权 | 中文 / 代码 T=0.7 | 80K NIAH (PF/DEC/Recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (gsq_qkv32m_bfly1)** | `BFLY=1, SMEM=1` | `39/40` | `16610→16602` | `0/0` | **FAIL** | **`4955.2`** | **`220.7`** (`13.65`, `b2fc0fdbebb78f52`) | **204.7** (2.48 t/r) | 195.3 / 215.1 | 4308.7/337.1/3/3 |
| **2 (gsq_qkv32m_bfly0)** | `BFLY=0, SMEM=1` | `39/40` | `16610→16538` | `0/0` | **FAIL** | **`4699.5`** | **`205.6`** (`13.84`, `a61c4e82453a109a`) | **195.3** (2.48 t/r) | 178.7 / 215.3 | 4260.6/339.4/3/3 |
