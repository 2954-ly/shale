# Shale v0.7 单卡 `GSQ-RCO-Q4_K_S` 综合大考报告（`16K -> 1M` 全梯度 + 长文防复读/防工具循环 + 从易到难智商实测）

- Timestamp: `2026-12-20 09:01:35`
- Binary: `/home/qingxuan/models-qwen4/research/build-v07-q4km/strata-poly`
- Config: **`GSQ-RCO-Q4_K_S` + 4-bit MTP (`W=8`, `PB=1024`, `kv=16384`, `CS=40960`, `F16ACC=1`, `BFLY=1`, `Q8_SMEM=1`, `39/40` 持久核 + `360/360` Q8_0 SoA)**
- Thinking & Anti-Loop Preset（严格对齐双卡仓库）: `reasoning_budget_tokens=0, answer_room=True, min_max_tokens=98304, T=0.7, top_p=0.9, top_k=20, presence_penalty=0.4, reasoning_loop_recovery='recover', reasoning_plan_loop_recovery=True, content_loop_recovery=True`

## Part 3：从易到难智商阶梯 + Route C 视觉终检（**2/2 PASS**，无上限自然思考）

| 难度 | 题目 ID | 结果 | 耗时 | 生成 Toks | 思考字数 | `rep8` (正文/思考) | 判分详情 |
| :---: | :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `L1-Easy` | `Q01_L1_EASY_ARITH` | **PASS** | `1.45s` | `362` | `121` | `0.000/0.000` | `matched=108` |
| `Multimodal` | `Q10_MM_GPU_VISION` | **PASS** | `0.91s` | `144` | `136` | `0.000/0.000` | `colors=True/True/True shapes=True/True/True | vram=21769->21741(-28MiB)` |

