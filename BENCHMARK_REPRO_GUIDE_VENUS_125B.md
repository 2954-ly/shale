# Shale v0.9.0-venus-125b-tp2 — Agent-Venus-125BA6B (IQ4_XS) 双卡 NVLink 复测与调优说明

本说明针对 **`venus-125b-tp2` 分支（`v0.9.0-venus-125b-tp2`）**，在 **`2× RTX 2080 Ti 22GB + NVLink NV2`（44 GiB VRAM，原厂 250W 功耗墙，94+ GiB 主机内存）** 上以 **0% 2-bit（Plan-A ColdQ3K SoA32）+ 零 CPU MoE + 512K UVA 混合 KV** 运行 **`Agent-Venus-125BA6B-IQ4_XS`**（蚂蚁集团 `inclusionAI / Venus` 团队基于 `Qwen3.8-Flash-Next` 125B-A6B 后训练强化的多模态 Agent 模型）。

> **全套权重与组件直链（含 `hf-mirror.com` 一键下载脚本）**：见 **[`MODELS.md`](./MODELS.md)** 第 0 节与 **[`presets/models.json`](./presets/models.json)**：
> - 主干 3 分片（`94.45 GiB`，内置 N-gram/PLE）：`bartowski/Agent-Venus-125BA6B-GGUF`（`Agent-Venus-125BA6B-IQ4_XS-00001..00003-of-00003.gguf`）
> - 视觉权重（`862 MiB`）：`bartowski/Agent-Venus-125BA6B-GGUF`（`mmproj-Agent-Venus-125BA6B-f16.gguf`）
> - 同源 125B DFlash2（`1.12 GiB`）：`incoai/Qwen3.8-Flash-Next-DFlash2`（`config.json` + `model.safetensors`）
> - 官方 Tokenizer（5 文件）：`inclusionAI/Agent-Venus-125BA6B`
> - 仓库自带：`presets/dual-gpu-tp2/draft_tile32_96k_v2.bin`、`presets/dual-gpu-tp2/agent_venus_profile_v1.txt`

---

## 一、必须严格遵守的采样参数（防乱码 / 防复读 / 防降智）

> **⚠️ 请全体客户端与 API 调用方严格锁定以下采样参数，切勿随意调高温度或关闭惩罚！**

| 参数 | 推荐锁定值 | 说明 |
| :--- | :---: | :--- |
| **`temperature`** | **`1.0`** | 经过全量 5 题 + 512K + 128K Compaction 严测的最佳平衡点；**切勿设 `> 1.0`**（易触发长代码语法漂移/胡言乱语），日常任务亦不建议强设 `0.0`（易陷局部复读） |
| **`top_p`** | **`0.95`** | 配合 `T=1.0` 截断尾部噪声概率，**禁止设为 `1.0`** |
| **`top_k`** | **`20`** | 严格抑制低概率错字与符号漂移，**禁止关闭（`0`）或拉得过大** |
| **`presence_penalty`** | **`0.15`** | 长思考与长上下文压缩后零复读核心护栏；**禁止设 `> 0.5`**（会导致逻辑断裂/跳词）或 `0.0` |
| **`penalty_last_n`** | **`512`** | 仅惩罚近 512 token 窗口，不误伤长上下文锚点召回 |
| **`reasoning_effort`** | **`high`** | 复杂工程/数理/审计默认 `high`；简单问答可按需切 `low`/`medium` |

---

## 二、官方实测总成绩（2× RTX 2080 Ti 22GB NVLink，PCIe Gen3 x16 + x4 非对称实机，原厂 250W，严格 `T=1.0`）

### 1. 解码与长代码速度（`DFlash2 W=8`, `cache-bias=2.50`, 0% 2-bit, 0-Spill）

| 测试项 | 实测速度 (Engine / E2E) | DFlash2 接受率 | 质量与健康度 |
| :--- | :---: | :---: | :--- |
| **5 题严格 `T=1.0` 综合均速** | **`142.5 tok/s`** | `56% – 82%` | 0 `<think>` 泄露，0 复读 |
| — `AIME` 数学推理 | **`173.9 tok/s`** | `80.3%` | 完整推理 |
| — `CHESS` 逻辑推演 | **`155.7 tok/s`** | `81.8%` | 完整推演 |
| — `CODE_ZH` 中文代码 | **`153.1 tok/s`** | `71.7%` | 完整代码 |
| — `TECH_ZH` 技术架构 | **`128.3 tok/s`** | `56.4%` | 完整输出 |
| **热回弹单题峰值 (`Rebound`)** | **`176.2 / 174.4 tok/s`** | **`84.3%`** | `w68_prof 18.57 ms/rd` |
| **10K 超长前端代码生成（10,058 tok）** | **`136.5 / 136.4 tok/s`** | **`75.2%`** | `73.7s` 自然 `stop` 完结 |

### 2. `0K → 512K` 全梯度长上下文衰减曲线与多针召回（`--max-context 524288`, `kv-resident=65536`）

| 真实上下文长度 | 预填充 (Engine / E2E) | 解码 (Engine / E2E) | Draft 接受率 | TTFT | 多针 / 学科答题验证 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`0.1K` (145 tok)** | — | **`160.0 / 158.5 tok/s`** | 68.5% | 1.68s | 基线 |
| **`20K` (19,735 tok)** | `3,447.9 / 3,404.1 tok/s` | `101.3 / 100.7 tok/s` | 49.0% | 5.80s | 0 报错 |
| **`39K–40K` (39,212–40,455 tok)** | **`3,617.2 / 3,595.9 tok/s`** | **`124.5 – 131.9 tok/s`** | 60.7%–71.7% | 10.91s | 金丝雀 `100%` 命中 |
| **`64K` (63,786 tok)** | **`3,527.4 tok/s`** | **`151.5 tok/s`** | **77.9%** | 18.1s | 热传导建模 + 检索 **`2/2` 全中** |
| **`128K` (127,371 tok, 2× VRAM)** | **`3,348.4 tok/s`** | **`111.7 tok/s`** | 60.8% | 38.0s | 前/中/后安全三针 **`3/3` 全中** |
| **`256K` (254,675 tok, 4× VRAM)** | **`3,106.6 / 3,100.7 tok/s`** | **`105.7 / 105.5 tok/s`** | 56.8% | 82.1s | `VmSwap = 0 kB`，0 报错 |
| **`502K` (502,321 tok, 7.66× VRAM)** | **`2,719.0 / 2,714.9 tok/s`** | **`113.6 / 113.2 tok/s`** | **64.1%** | 185.0s | 5/36/69/95% 四针 **`4/4` 全中**，`VmSwap=0 kB` |

### 3. 128K 上下文压缩（Compaction）防复读与防乱码专项验收

| 验收环节 | 输入 → 输出 | 速度 | 金丝雀保真 | 复读 (`cjk_24` / `uniq_24`) | 乱码 (`U+FFFD`/控制符/异常符) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. 128K 压缩摘要** | `127,268 → 1,351 tok` (`stop`) | PF **`3,264.1`** / DEC **`120.8 tok/s`** | **6/6 全保真** | **`0.0` / `1.0`** | **`0 / 0 / 0`** |
| **2. 丢弃 128K 原历史 → 续跑工具调用** | `1,232 → 220 tok` (`tool_calls`) | DEC **`149.8 tok/s`** | **6/6 参数精确命中** | **`0.0` / `1.0`** | **`0 / 0 / 0`** |
| **3. 压缩后续写长中文复盘报告** | `1,043 → 1,400 tok` | DEC `94.6 tok/s` | 自然引用 5/6 | **`0.0` / `1.0`** | **`0 / 0 / 0`** |

---

## 三、本版本核心工程升级（相对 `v0.8.2-tp2`）

1. **全链路 0% 2-bit Plan-A + ColdQ3K 原地 SoA32 转置（P5）**：启动时 14 线程原地将 12,608 个冷专家转置为 `Q3_K_SoA32 + Q4_0_SoA32`（0 额外内存、无需重建冷缓存），预填充全部切入 `soa=6` INT8 Tensor Core，单层 GDN 压至 `17.3 ms`、QSA 压至 `22.4 ms`。
2. **非对称 PCIe 三路 NVLink Proxy Relay（P2/P3B/P5）**：针对消费级双卡主板常见 `x16 + x4` 拓扑，用 Rank 0 (x16) 经 NVLink P2P（`lo_p` + `4 MiB` 分片）并发中继 Rank 1 (x4) 的 **ColdQ3K 权重 H2D（65%）+ 残差 HRes H2D（80%）+ 残差 HRes D2H（80%）**，并配双残差流 `rs_`/`rs1_` 与首轮 `il<=3` 懒分配死锁守卫，40K 预填充由 `2,786` 飙升至 **`3,617 tok/s` (+29.2%)**。
3. **Wave 70I + P6 Turing 0-Spill 解码加速核**：将 96 层 `hc_*_up`（`hc_lr=320`）由 AoS Q8_0 升格为 Dual-Plane Q8_0 SoA 并接入 Turing `m16n8k32` INT8 Tensor Core 融合核；配合增量 `q4_qsa_pa_dequant` 消除 83%–88% 冗余 QSA KV 反量化，5 题严格 `T=1.0` 解码均速飙至 **`142.5 tok/s`**（Rebound **`176.2 tok/s`**）。
4. **三项编译硬门禁全部通过**：`tmac_test: PASS`、`quant_selftest: 0 failures -> PASS`、`cuobjdump LOCAL:[1-9] == 0`（全工程 0 寄存器溢出）。

---

## 四、编译与三门禁自检命令

```bash
git clone -b venus-125b-tp2 https://github.com/2954-ly/shale.git
cd shale

cmake -S engine -B build-shale-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly tmac_test quant_selftest -j "$(nproc)"

# 三门禁自检
./build-shale-sm75/tmac_test
./build-shale-sm75/quant_selftest
test "$(cuobjdump --dump-resource-usage build-shale-sm75/strata-poly | grep -E 'LOCAL:[1-9]' | wc -l)" -eq 0
```
