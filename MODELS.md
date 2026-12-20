# Shale v0.7.0（单卡 `GSQ-RCO-Q4_K_S`）模型与外置权重说明（`MODELS.md`）

> **⚠️ 版本路由（与双卡版及单卡 `v0.6` 严格区分）**
>
> | 版本线 | 分支 | Tag / Release | 硬件 / 目标模型 |
> | :--- | :--- | :--- | :--- |
> | **🔵 双卡版（Latest）** | `main` | `v0.8.2-tp2` | 2× RTX 2080 Ti 22GB + NVLink（`v4-Q4_K_M` / `GSQ-RCO-Q4_K_S` / `v4-Q6_K`） |
> | **🟢 单卡 `v0.6`** | `single-gpu` / `v0.6.1-t0-det` | `v0.6.1-single-gpu` | 1× RTX 2080 Ti 22GB（仅适配 `GSQ-RCO IQ3_XXS` 内置 MTP） |
> | **🟠 单卡 `v0.7`（本分支）** | **`single-gpu-v0.7-gsq-q4ks`** | **`v0.7.0-single-gpu-gsq-q4ks`** | **1× RTX 2080 Ti 22GB（`GSQ-RCO-Q4_K_S` 39/40 `IQ4_XS` 0-Spill + 1M `q8_0` KV）** |

---

## 一、本版必下 / 可选文件清单（精确直链，含国内镜像 `hf-mirror.com`）

| 文件名 | 类型 | 大小 | 国内镜像直链（`hf-mirror.com`） | HuggingFace 原站 | 备注 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf`** | **必下** | `20.92 GB` | https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf | [HF 直链](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf) | 主干权重（**已内置 `blk.40` MTP**） |
| **`Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf`** | **必下（可软链共享）** | `39.06 GB` | 软链至 BF16 N-gram / PLE 表格（若本机已有 `v0.6`/`v0.8` 共享 `00002` 表格直接 `ln -sf` 即可） | — | BF16 N-gram / PLE 表，**禁用 Q4 PLE** |
| **`qwen4-mtp-1207.gguf`**（可选外挂 4-bit MTP） | 可选 | `465 MB` | —（本版默认推荐配置使用外挂 4-bit MTP；也可省略直接用内置 `blk.40`） | — | 与内置 `blk.40` 相比 `CODE16K` 对拍一致，日常 `T=0.7` 吞吐更高 |
| **`qwen4-draft-80512-bilingual.bin`** | 推荐 | `315 KB` | 装好官方 `tokenizer/` 后用仓库 `tools/build_draft_vocab.py` 5 秒本地生成 | — | **不是 MTP 模型**，仅为双语草稿词表 |
| **`mmproj-Qwen4-35B-A3B-Q8_0.gguf`** | 可选（识图） | `586 MB` | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf | [HF 直链](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | **Route C 进程内 GPU 视觉**（0 MiB 额外常驻显存） |

### 配套预设配置
- 规范路径：[`presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json`](presets/single-gpu-v07/rtx2080ti-22gb-v07-gsq-q4ks-1m.json)
- 兼容别名：[`presets/single_gpu_v07_gsq_q4ks.json`](presets/single_gpu_v07_gsq_q4ks.json)
- **注意**：预设中已完整列出推荐环境变量（`recommended_env`），部署时将 `exe`、`args` 路径、`tokenizer` 与 `api_key` 替换为本机路径即可；**`STRATA_LMHEAD_PRUNE_SM75=0` 为硬要求**（设为 `1` 会多占 `225.6 MiB` 导致无法常驻 `10,496/10,496` 与 `39/40` 持久 SoA）。
