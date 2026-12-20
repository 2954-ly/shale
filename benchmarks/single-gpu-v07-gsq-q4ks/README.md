# Shale v0.7.0 Single-GPU `GSQ-RCO-Q4_K_S` Raw Benchmark Reports

全部原始实测报告（`1× RTX 2080 Ti 22GB`, `sm_75`, 默频 `250W`）：

- [`gsq_wave4_longctx_report.md`](gsq_wave4_longctx_report.md) / [`.json`](gsq_wave4_longctx_report.json) — Wave 4 `128K→256K→512K` 零显存借用冷 KV 池终验（`3/3 PASS`, `arena=16610→16610`, `vpool_min=196 MiB`）
- [`gsq_full_cert_1m_and_iq_report.md`](gsq_full_cert_1m_and_iq_report.md) / [`.json`](gsq_full_cert_1m_and_iq_report.json) — Route C HTTP GPU 视觉 (`Q10`) + `Q01` 修复后复验（`2/2 PASS`, `-28 MiB` 0 泄漏）
- [`gsq_wave3_report.md`](gsq_wave3_report.md) / [`.json`](gsq_wave3_report.json) — Wave 3 4 组零缩水终验（`4/4 GATE=PASS`, `PF 5107.7`, `CODE16K 364.2`）
- [`gsq_qkv32m_report.md`](gsq_qkv32m_report.md) / [`.json`](gsq_qkv32m_report.json) — `360/360 Q8_0 SoA` 解锁对比（`BFLY=1` vs `0`）
- [`gsq_turbo_wave2_report.md`](gsq_turbo_wave2_report.md) / [`.json`](gsq_turbo_wave2_report.json) — Wave 2 4 组纯 GSQ 冲速实测
- [`gsq_q4ks_ab_report.md`](gsq_q4ks_ab_report.md) / [`.json`](gsq_q4ks_ab_report.json) — `GSQ-RCO-Q4_K_S` vs `v4-Q4_K_M` 同机 A/B 对拍
- [`gsq_wave2_nsys_report.md`](gsq_wave2_nsys_report.md) — `nsys` 节点级热点剖面报告（定位 `attn_qkv_gate` 25.5 MiB 退化）
- [`ima_root_cause_report.md`](ima_root_cause_report.md) — `blk.40` 8K 滑窗 QSA 越界与路由 NaN 根因诊断报告
