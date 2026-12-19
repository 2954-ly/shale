# Shale（页岩）— 面向 NVIDIA Turing (`sm_75`) RTX 2080 Ti 22GB 的极速本地大模型引擎

> **版本路线声明（请按你的显卡数量对号入座）**：
> - **单卡用户（1× RTX 2080 Ti 22GB）请使用 `v0.6.0`（单卡稳定版）**：本仓库 `v0.8.0-tp2` 为**双卡 NVLink TP=2 专属大版本**，**单卡端仍维持在 `v0.6.0` 未改动**（`v0.8.0-tp2` 仅保证 `--tp 1` 零回退兼容，未新增单卡专属加速，且单卡 `--batch 8` 多并发请继续使用 `v0.6.0`）。
> - **双卡用户（2× RTX 2080 Ti 22GB + NVLink）请使用 `v0.8.1-tp2`（双卡 NVLink 版）**：真 P2P 张量并行、44 GB 全显存跑高精 `Q4_K_M`、真 1M 上下文，并新增 **双卡分片 GPU `T > 0` 采样与 DFlash2 无损拒绝采样**（`T=0.7` 长代码实测 `369.5 tok/s`，达 `T=0.0` 的 `99%`；`T=1.0, top_k=0` 提速 `10.2×–13.7×`）。
> - **双卡部署必读（可直接喂给你的 AI 一键配置与验收）**：[`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md)（含完整 `STRATA_*` 环境变量、原生 39G BF16 PLE 要求、`answer_room: true` + `min_max_tokens: 98304` 防截断配置、GPU 视觉塔编译与 5 项硬验收）。

---

## 版本矩阵：单卡版 vs 双卡版（一目了然）

| 维度 | 🟢 **单卡版：`Shale v0.6.0`** | 🔵 **双卡版：`Shale v0.8.1-tp2`** |
| :--- | :--- | :--- |
| **适用硬件** | **1× RTX 2080 Ti 22GB** (`sm_75`) | **2× RTX 2080 Ti 22GB + NVLink NV2** (44 GB) |
| **对应分支 / Tag** | 分支 `exp-v05-decode-sm75` · Tag `v0.6.0-single-gpu` | 分支 `main` / `exp-v08-tp2-nvlink` · Tag `v0.8.1-tp2` |
| **当前状态** | **单卡最新稳定版（未随 v0.8 变更）** | **双卡最新封板版（默频 250W · 100% 0-Spill）** |
| **主力推荐模型** | `Qwen4-35B-A3B` (`IQ3_XXS`) | `Qwen4-35B-A3B` (**`v4-Standard-Mixed-Q4_K_M`**, 4-bit) |
| **16K 冷预填充** | `5,954.6 tok/s` | **`9,800.8 tok/s`** (`W=16`: `9,604.3` / `64K`: `8,975.1`) |
| **代码峰值解码** | `583.8 tok/s` (`W=8`) | **`973.4 tok/s`** (`W=16 MTP`, 单题爆发 `700.7`) |
| **日常综合解码** | `266 – 345 tok/s` | **`435 – 468 tok/s`** (`DFlash2-Q4`, 20 题 8.5s 跑完) |
| **极限长上下文** | **`510K`** 混合内存 (`3,987.8 PF / 188.0 DEC`) | **真 `1M` (`1,048,192`) 全显存 0 换页** (`6,156.3 PF / 268.8 DEC`, `20G/卡`) |
| **多并发 (`--batch`)** | ✅ 支持 `--batch 8`（聚合 `413.4 tok/s`, `3.29×`） | ⚠️ `--tp 2` 仅限单流极速（`--batch 0`），暂不支持并发槽位 |
| **质量与稳定性** | `63K` KLD `100% Top-1` · 352K 3 针 NIAH 3/3 | 20 题终检 **`19/20 PASS`** (`0 异常`) · 62K→5K 自动压缩 **`PASS_CLEAN`** |
| **推荐预设 / 启动** | `presets/rtx2080ti-22gb-mod.json` (`--tp 1`) | `--tp 2 --kv q8_0 --vram-pool --prompt-batch 4096` |

---

## 🟢 单卡版：`Shale v0.6.0`（1× RTX 2080 Ti 22GB）

> **说明**：单卡版本自 `v0.6.0` 封板后保持稳定，未在 `v0.8.0-tp2` 中进行单卡功能更新。单卡玩家直接拉取 `v0.6.0-single-gpu` 即可获得最稳定的单卡体验与 `--batch 8` 多并发支持。

### 单卡实测核心数据（`IQ3_XXS` + `512K` 混合上下文）
- **16K 冷预填充**：`5,954.6 tok/s`（2.75 秒读完 16K）
- **单流解码**：`CODE_16K` 峰值 `583.8 tok/s` · `CODE_EDIT` `574.4 tok/s` · 中文长写 `288.6 tok/s`
- **510K 长文阶梯**：`16K 5,495/262` · `128K 5,021/290` · `256K 4,660/210` · `510K 3,988/188`
- **多并发聚合 (`--batch 8`)**：`413.4 tok/s`（相对单流 `3.29×`，数学 8/8 全对）
- **防客户端截断**：内置 `min_max_tokens: 32768` 配置，彻底解决前端默认 4K/8K 截断

---

## 🔵 双卡版：`Shale v0.8.1-tp2`（2× RTX 2080 Ti 22GB NVLink）

> **说明**：专为 **2× 2080 Ti 22GB + NVLink**（44 GB 总显存，默频 250W 零超频）打造的真张量并行版本，主打 **4-bit 高精度 `Q4_K_M` + 真 1M 全显存零换页 + `T > 0` 双卡 GPU 采样加速 + 全新增核 100% 0-Spill**。

### `v0.8.1-tp2` 更新亮点（修复双卡 `T > 0` 采样掉速）
- **双卡分片 GPU `T > 0` 采样 + 滑窗惩罚 + 无损拒绝采样**：消除旧版 TP=2 在 `T > 0` 下每轮 `7.95 MB` 全词表 PCIe D2H 拷贝与 CPU 串行采样/惩罚瓶颈；两张卡各自在 GPU 内完成滑窗惩罚与 Top-128 候选提取（仅回传 `2.1 KB/row`），Rank-0 微秒级精确归并并接入 DFlash2 数学无损 Leviathan 拒绝采样（`STRATA_GPU_SAMPLE=1` + `STRATA_TP2_GPU_SAMPLE=1` + `STRATA_SPEC_REJECT=1`，8/8 核通过 `sm_75` 严格 0-Spill 审计）。
- **社区物理双卡实测（`2× RTX 2080 Ti 22GB NVLink`）**：
  - `Q4_K_M + DFlash2 W=8` 真实长代码 HTTP 多轮均值（`n=3`，约 4,300 tokens）：**`T=0.7, top_p=0.9, pp=0.4` 达 `369.5 tok/s`（端到端 `366.6 tok/s`，接受率 `65.85%`，`0/3` 空正文）**，追平 `T=0.0`（`373.2 tok/s`）的 **`99.0%`**；
  - 固定 512-token 门禁：`T=0.3/0.6/0.7` 单轮耗时从 `13.8–14.4 ms` 压平至 **`11.5–12.0 ms`**（齐平 `T=0.0`），**`T=1.0, top_k=0` 暴涨 `10.2×–13.7×`**（`22.4 → 228–305 tok/s`）；
  - `GSQ-RCO-Q4_K_S + MTP`：`T=0.7, pp=0.4` 实测提速 **`+19.4%`**（`186.3 → 222.5 tok/s`），所有温度档质量 100% PASS。

### 双卡核心特性（相比 `v0.6.0` 新增）
1. **真 NVLink P2P TP=2 通信层**：自研低延迟 `LL-AllReduce` + 无锁 `DualSpin` 双卡协调器 + 0-SM 异步 NVLink 三路重叠预填充 + 真 `PB=4096` 块对齐。
2. **全套 0-Spill Turing 算子栈**：零 `sw_a` 寄存器蝶形 `Q8_0 IMMA.8816` (`M5..16`)、4-Warp 低寄存器 `Q6_K IMMA` (`M2..16`, ~57r)、位运算单读 `M16 BF16 Split-K GEMV`、加载期 `BF16 → Q8_0 SoA GR`。
3. **双投机模式自由切换**：
   - **峰值模式 (`MTP W=16`)**：解锁 `W=1..16` 验证窗口与 128 槽 LPT 去重 MoE，峰值 **`973.4 tok/s`**，20 题质检 **`19/20 PASS`**；
   - **日常模式 (`DFlash2-Q4`)**：Rank-0 独占块并行草稿器（0 NVLink 草稿通信）+ TP=2 专属 D-cut 调优（`slope=0.03`），日常综合 **`435–468 tok/s`**，1M 解码 **`268.8 tok/s`**。
4. **真 1M 全显存长上下文与长会话稳定性**：
   - `16K → 1M (1,048,192 tok)` 预热零污染实测（0 前缀复用真冷 PF）：`16K 8,985 / 336` · `64K 8,975 / 309` · `128K 8,643 / 286` · `256K 8,074 / 340` · `512K 7,304 / 229` · **`1M 6,156.3 PF (170.3s) / 268.8 DEC`**（`20.0G / 19.4G` 显存，`58–61°C`，0 换页）。
   - **DeepSeek Harness 62K → 5K 自动压缩**：强触前缀复用与 GDN 状态回滚，热/冷对照 **100% `PASS_CLEAN`**（`rep8=0.021`，0 工具死循环）。

### 双卡 `v0.8.1-tp2` 最佳生产配置一览（必看，避免踩坑掉速/降智/截断）

> **完整一步步可复制给 AI 执行的部署指南**：[`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md) ｜ **现成预设**：[`presets/rtx2080ti-22gb-tp2-nvlink.sh`](./presets/rtx2080ti-22gb-tp2-nvlink.sh) & [`.json`](./presets/rtx2080ti-22gb-tp2-nvlink.json)

#### 1. 服务端 JSON 黄金参数（最大思考 + 防截断 + 最稳采样）
> **切勿把旧版单卡 `v0.6` 的 `answer_room: false` + `min_max_tokens: 32768` 套用到双卡上**，否则 32K 思考直接吃光回复空间导致代码/3D 任务写不出来！

| 配置项 | 推荐值 | 作用与必改原因 |
| :--- | :--- | :--- |
| `reasoning_budget_tokens` | **`32768`** | **最大思考预算（32K）**，复杂算法/3D/工程任务不提前腰斩推理（设 `0` 则不限制，但复杂任务易失控；生产推荐 `32768`） |
| `answer_room` | **`true`** | **必须开启！** 强制在思考预算之外为最终正文/代码预留独立输出空间 |
| `min_max_tokens` | **`98304`** | **必须 ≥ `98304`**（自动把前端默认发来的 4K/8K/16K `max_tokens` 抬升到 96K，彻底消除长代码截断） |
| `reasoning_loop_recovery` | **`"recover"`** | 自动检测并跳出大段重复思考死循环（长 Agent 会话若遇“Let me…”规划空转或正文循环，还可按需开启社区新增的 opt-in 开关 `"reasoning_plan_loop_recovery": true` 与 `"content_loop_recovery": true`，默认关闭，零性能损耗） |
| `sampling` | `temperature: 0.7`, `top_p: 0.9`, `top_k: 20`, **`presence_penalty: 0.4`** | 双卡 `Q4_K_M` 实测长代码与 3D 几何最稳组合 |
| `--vram-reserve-mib` | **`1536`**（开 GPU 视觉）/ `256`（纯文本） | 给 `strata-vision --gpu`（819 MiB）预留安全余量，防止挤出专家 |
| **前端客户端同步配置** | `contextWindow: 1048576`, `maxTokens: 131072` | WorkBuddy / DeepSeek Harness / OpenWebUI 必须同步调大，否则前端会在 32K–40K 提前自动压缩把需求压没 |

#### 2. 必开环境变量开关（极其重要！）
> **推荐做法**：最新版 [`presets/rtx2080ti-22gb-tp2-nvlink.json`](./presets/rtx2080ti-22gb-tp2-nvlink.json) 已内置完整的 `"env": { "STRATA_*": ... }` 块（`serve.server` 启动子进程 `strata-poly` 时会自动注入）；若自定义了不含 `"env"` 的 JSON，则必须在启动脚本（如 `start-shale.sh`）里全部 `export`，漏导任何核心开关都会掉回 `~133–235 tok/s`。

- **v0.8.1-tp2 最关键的 3 个 `T > 0` 提速开关（必开）**：
  - `export STRATA_GPU_SAMPLE=1`（启用 GPU `T > 0` 采样）
  - `export STRATA_TP2_GPU_SAMPLE=1`（启用双卡分片 GPU 采样 + 滑窗惩罚，消除每轮 `7.95 MB` D2H 拷贝与 CPU 瓶颈）
  - `export STRATA_SPEC_REJECT=1`（启用 DFlash2 数学无损 Leviathan 拒绝采样，长代码 `T=0.7` 接受率提升 `+6.5pp`）
- **双卡 TP=2 & DFlash2 核心开关（必按值设置）**：
  - `export CUDA_DEVICE_ORDER=PCI_BUS_ID`
  - `export STRATA_TP2_HC_SPLIT=1`、`STRATA_TP2_MOE64=1`、`STRATA_GR_UP_512=1`、`STRATA_TP2_AG_SKIP_F32=1`、`STRATA_TP2_MOE_CTAS=102`
  - `export STRATA_POLY_DF2_QUANT=q4_0`、`STRATA_DCUT=1`、`STRATA_DF2_BREAKER=0`（防高熵思考误熔断）、`STRATA_DCUT_SLOPE_FLOOR=0.03`、`STRATA_SUFFIX_CURSOR=0`
  - 以及 `v0.1 → v0.6` 基础 Turing 开关（完整 44 行清单见 [`presets/rtx2080ti-22gb-tp2-nvlink.sh`](./presets/rtx2080ti-22gb-tp2-nvlink.sh) 和 [`presets/README.md`](./presets/README.md)）。

#### 3. 全套模型权重精确下载地址（含国内镜像直链，不用满网乱搜）

| 组件 | 推荐文件（大小） | 国内镜像直链（`hf-mirror.com`） | HF 原站 |
| :--- | :--- | :--- | :--- |
| **双卡主干模型（首选）** | `Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf` (`19.56 GB`) | https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf | [HF](https://huggingface.co/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf) |
| **外置 PLE（首选无损 BF16）** | `Qwen4-35B-A3B-ngram-BF16.gguf` (`39.06 GB`，46G+内存放NVMe零OOM) | https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf | [HF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf) |
| **外置 PLE（备选小内存 Q8_0）** | `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21.8 GB`，**禁用 `PLE-Q4`**) | https://hf-mirror.com/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf | [HF](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf) |
| **DFlash2 草稿头（必装）** | `config.json` + `model.safetensors` (`754 MB`) | https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json <br> https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors | [HF Repo](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **备选 MTP W=16 草稿头** | `mtp-Qwen4-35B-A3B-Q4_K.gguf` | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf) |
| **GPU 视觉权重（可选）** | `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MB`) | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf | [HF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) |
| **官方 Tokenizer** | `tokenizer.json` / `tokenizer_config.json` / `vocab.json` / `merges.txt` / `chat_template.jinja` | https://hf-mirror.com/Qwen/Qwen4-35B-A3B/tree/main | [HF](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main) |
| **80,512 双语草稿词表** | `qwen4-draft-80512-bilingual.bin` | 本地仓库一键生成：`python3 tools/build_draft_vocab.py --tokenizer /path/to/tokenizer --k 80512 --mode bilingual-balanced --wave-align 2176 --out qwen4-draft-80512-bilingual.bin` | — |

*(完整一键 `curl` 下载脚本见 [`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md#2-全套模型与外置权重精确下载地址直接复制即可下载拒绝满网乱搜)。)*

#### 4. 真实日常速度预期（诚实口径，不混淆 `T=0.0` 与 `T=0.7`）
- **满血双卡（`~84 轮/秒`，NVLink `NV2`）不同任务真实速度区间**：
  - 中文自由聊天 / 高熵长问答（`T=0.7`，接受率 `50%–55%`）：**`250 – 300 tok/s`**
  - 真实中长代码生成（`T=0.7`，接受率 `65%–75%`）：**`350 – 450 tok/s`**（社区实测 `369.5 tok/s`）
  - 基准综合（`T=0.0` 贪心，DFlash2）：**`435 – 468 tok/s`**
  - 高结构化代码 / `MTP W=16` 峰值（接受率 `85%+`）：**`600 – 973 tok/s`**
  - `16K` 冷预填充：**`8,200 – 9,800 tok/s`** ｜ 真 `1M` 全显存预填充 / 解码：**`6,156 / 268.8 tok/s`**

### 双卡已知边界（诚实标注）
- 当前 `--tp 2` 专注单流极限性能，连续批处理 `--tp 2 --batch N` 尚未接通 Rank-1 同步；需要多并发服务请使用单卡 `v0.6.0`（`--tp 1 --batch 8`）。

---

## 致谢
基于开源 **PolyStrata / Strata** 引擎架构深度定制，感谢上游与开源社区贡献。
