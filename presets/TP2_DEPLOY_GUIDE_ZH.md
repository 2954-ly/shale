# Shale v0.8.1-tp2（双卡 2× RTX 2080 Ti 22GB NVLink）AI 自动部署与验收指南

> **直接把本文件全文发给你的本地 AI，让它严格按以下 6 步自动配置、重启并跑完验收。**
> **严禁把旧版单卡 `v0.6` 的 `answer_room: false` + `min_max_tokens: 32768` 或量化版 `PLE-Q4.gguf` 套用到双卡 `v0.8.1-tp2` 上。**

---

## 1. 拉取正确分支并编译主引擎 + CUDA GPU 视觉塔

```bash
# 仓库与分支（双卡专属轨）
git clone https://github.com/2954-ly/shale.git
cd shale
git checkout v0.8.1-tp2   # 或 main / exp-v08-tp2-nvlink

# 编译主引擎（sm_75 图灵架构）
cmake -S engine -B build-shale-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly -j $(nproc)

# 编译 CUDA GPU 视觉塔（仅需 ~15 秒，双卡 44GB 同驻仅占 819 MiB 显存）
cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75-real"
cmake --build build-vision --target strata-vision -j $(nproc)

# 确认 serve.server 依赖的 jinja2 >= 3.1（低于 3.1 会导致 Qwen4 模板报 No filter named 'items'）
python3 -c "import jinja2; print(jinja2.__version__)"
```

---

## 2. 全套模型与外置权重精确下载地址（直接复制即可下载，拒绝满网乱搜）

| 组件 | 文件名 / 大小 | 国内镜像直链（`hf-mirror.com`，推荐） | HuggingFace 原站直链 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **主干模型（主力首选）** | `Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf` (`19.56 GB`) | https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf | https://huggingface.co/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf | 双卡最强平衡（同仓库另有 `v4.2-Uncensored-Mixed-Q4_K_M.gguf`） |
| **主干备选（单卡 / 小显存 3-bit）** | `Qwen4-35B-A3B-v4-Standard-Mixed-IQ3_S.gguf` (`15.43 GB`) | https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-IQ3_S.gguf | https://huggingface.co/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-IQ3_S.gguf | 适合单卡 22GB；双卡强烈推荐用上面 `Q4_K_M` |
| **外置 PLE（首选：原生无损 BF16）** | `Qwen4-35B-A3B-ngram-BF16.gguf` (`39.06 GB`) | https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf | https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf | **防降智核心！** 仅走主机内存 `mmap` 占 0 字节显存；46G+ 内存放 NVMe 由 `qwen4.cpp:2192` 自动保护零 OOM |
| **外置 PLE（备选：小内存 Q8_0）** | `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21.8 GB`) | https://hf-mirror.com/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf | https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf | 适合 32–48 GB 内存想全锁进 RAM 的机器；**严禁用 11.5G 的 `PLE-Q4.gguf`** |
| **DFlash2 草稿头（双卡必装）** | `config.json` (`2.1 KB`) + `model.safetensors` (`754 MB`) | https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json <br> https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json <br> https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors | 放进同一个 `dflash2/` 目录，配 `--dflash2 /path/to/dflash2 --window 8` |
| **备选草稿头（MTP W=16 代码峰值）** | `mtp-Qwen4-35B-A3B-Q4_K.gguf` | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf | 可替代 DFlash2 跑 `--draft-model ... --window 16` |
| **GPU 视觉投影权重（可选）** | `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MB`) | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf | 开启 `"vision": { "gpu": true }` 必配 |
| **官方 Tokenizer 目录** | `tokenizer.json` / `tokenizer_config.json` / `vocab.json` / `merges.txt` / `chat_template.jinja` | https://hf-mirror.com/Qwen/Qwen4-35B-A3B/tree/main | https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main | 核对特殊 ID：`eos=248046`、`pad=248044`、`<think>=248068`、`</think>=248069` |
| **80,512 双语草稿词表** | `qwen4-draft-80512-bilingual.bin` (`~315 KB`) | 本地仓库一键生成（无需外网下载） | 本地仓库一键生成 | `python3 tools/build_draft_vocab.py --tokenizer /path/to/tokenizer --k 80512 --mode bilingual-balanced --wave-align 2176 --out qwen4-draft-80512-bilingual.bin` |

> **一键下载脚本参考（国内镜像 `hf-mirror.com`，支持断点续传）**：
> ```bash
> MODELS_DIR="${MODELS_DIR:-$HOME/qwen4/models}"
> mkdir -p "$MODELS_DIR/dflash2" "$MODELS_DIR/tokenizer"
> # 主干 Q4_K_M (19.56 GB)
> curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf" \
>   "https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf"
> # 原生 BF16 PLE (39.06 GB；32G小内存可改下 PLE-Q8_0.gguf 21.8 GB)
> curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-ngram-BF16.gguf" \
>   "https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
> # DFlash2 草稿头 (754 MB)
> curl -fL -C - -o "$MODELS_DIR/dflash2/config.json" "https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json"
> curl -fL -C - -o "$MODELS_DIR/dflash2/model.safetensors" "https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors"
> # GPU 视觉权重 (586 MB，可选)
> curl -fL -C - -o "$MODELS_DIR/mmproj-Qwen4-35B-A3B-Q8_0.gguf" "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
> # 官方 Tokenizer 5 个文件
> for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
>   curl -fL -C - -o "$MODELS_DIR/tokenizer/$f" "https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/$f"
> done
> ```

---

## 3. 启动脚本 `start-shale.sh` 与 JSON `"env"` 环境变量说明

> **重要**：最新版 [`presets/rtx2080ti-22gb-tp2-nvlink.json`](./rtx2080ti-22gb-tp2-nvlink.json) 已直接在 JSON 内置完整的 `"env": { "STRATA_*": ... }` 块（`serve.server` 启动 `strata-poly` 子进程时会自动注入）。如果你自定义了不含 `"env"` 块的 JSON，则必须在下方启动脚本里显式导出全部 `STRATA_*` 变量，否则图灵 `sm_75` 融合核与 TP=2 DFlash2 加速无法生效，速度会掉回 ~133 tok/s。

```bash
#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Shale v0.1 -> v0.6 Turing (sm_75) 基础开关
export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_GDN_MMA_TURING=1
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_LMHEAD_PRUNE_SM75=1
export STRATA_PF_SM75_COMPACT=1
export STRATA_DECODE_V02_SM75=1
export STRATA_UVA_QSA=1
export STRATA_SPEC_REJECT=1
export STRATA_TAIL_GRAPH=1
export STRATA_Q6K_IMMA_ALLM=1
export STRATA_DENSE_SPLITK4=1
export STRATA_QSA_INDEX_OPT=1
export STRATA_DENSE_V05=1
export STRATA_GR_V05=15
export STRATA_GDN_V05=1
export STRATA_D4_V05=15
export STRATA_MOE_V05=1
export STRATA_D6B_V05=7
export STRATA_GPU_PENALTY_V05=1
export STRATA_PF_LONGCTX_V06=3
export STRATA_MOE_CTA_V06=1
export STRATA_PF_512K_V06=15
export STRATA_DHQ4_FINALIZE_FAST=1
export STRATA_DECODE_BUBBLE_V06=15
export STRATA_DEC_512K_V06=3
export STRATA_BF16_GEMV_V06=3

# Shale v0.8 / v0.8.1 双卡 NVLink TP=2 + DFlash2-Q4 + GPU T>0 采样专属开关（全部 0-spill 实测验证）
export STRATA_Q8_OUTPUT_SOA=1
export STRATA_KQ_SOA=1
export STRATA_MOE_DET=1
export STRATA_SUFFIX_CURSOR=0
export STRATA_PF_F16ACC_SM75=3
export STRATA_TP2_HC_SPLIT=1
export STRATA_TP2_MOE64=1
export STRATA_GR_UP_512=1
export STRATA_TP2_AG_SKIP_F32=1
export STRATA_POLY_DF2_QUANT=q4_0
export STRATA_DCUT=1
export STRATA_DF2_BREAKER=0
export STRATA_DCUT_SLOPE_FLOOR=0.03
export STRATA_TP2_MOE_CTAS=102
export STRATA_GPU_SAMPLE=1
export STRATA_TP2_GPU_SAMPLE=1

cd /path/to/shale/terminal
exec env PYTHONPATH=. python3 -m serve.server \
  --engine strata \
  --config /path/to/shale-tp2.json \
  --port 8080
```

---

## 4. 服务端配置文件 `shale-tp2.json`（修正截断与采样参数）

> **三大必改点（修复“思考吃光上限导致写不出 3D 代码”）**：
> - `answer_room` 必须是 **`true`**（绝不能设 `false`）
> - `min_max_tokens` 必须是 **`98304`**（绝不能与 `reasoning_budget_tokens: 32768` 同设为 `32768`，否则 32K 思考直接吃光回复空间）
> - `presence_penalty` 设为 **`0.4`**（双卡 Q4_K_M 实测长代码与 3D 几何最稳参数）
> - 开启 GPU 视觉时，`--vram-reserve-mib` 必须设为 **`1536`**（确保给 `strata-vision --gpu` 留足显存，不挤出专家）

```json
{
  "exe": "/path/to/shale/build-shale-sm75/strata-poly",
  "args": [
    "--tp", "2",
    "--model", "/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf",
    "--ple-gguf", "/path/to/Qwen4-35B-A3B-BF16-PLE-00002-of-00002.gguf",
    "--dflash2", "/path/to/dflash2",
    "--draft-vocab-file", "/path/to/qwen4-draft-80512-bilingual.bin",
    "--lookup", "3",
    "--window", "8",
    "--kv", "q8_0",
    "--vram-pool",
    "--max-context", "1048576",
    "--vram-reserve-mib", "1536",
    "--prompt-batch", "4096",
    "--expert-swaps", "0",
    "--cpu-share", "0"
  ],
  "cwd": "/path/to/models",
  "tokenizer": "/path/to/qwen4/tokenizer",
  "model_name": "qwen4-35b-a3b-shale-v08-tp2",
  "host": "0.0.0.0",
  "port": 8080,
  "cors_origins": ["*"],
  "sampling": {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "presence_penalty": 0.4
  },
  "reasoning_budget_tokens": 32768,
  "answer_room": true,
  "min_max_tokens": 98304,
  "reasoning_loop_recovery": "recover",
  "vision": {
    "exe": "/path/to/shale/build-vision/bin/strata-vision",
    "mmproj": "/path/to/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
    "model": "/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf",
    "gpu": true,
    "max_tokens": 1024
  }
}
```

---

## 5. 前端 / Agent 客户端同步修改（极其容易漏掉！）

无论使用 DeepSeek Harness (`dsh`)、OpenWebUI 还是其他客户端，**必须同步把对应模型的客户端配置改为**：
- `contextWindow`: **`1048576`**（若仍保留旧值 `65536/131072`，复杂 3D 任务写到 30K–40K 时会触发前端自动压缩，直接把用户原始需求压没导致质量崩盘！）
- `maxTokens`: **`131072`**
- `input`: `["text", "image"]`
- `compat.requiresReasoningContentOnAssistantMessages`: `true`

---

## 6. 部署后必须全部通过的 5 项硬验收

请本地 AI 重启服务后**依次检查以下 5 项，任意一项不达标即立刻定位修复**：

1. **NVLink 拓扑核验**：执行 `nvidia-smi topo -m`，确认 GPU0 与 GPU1 之间显示 **`NV2`**（若显示 `PHB`/`NODE`/`SYS`，说明未走 NVLink 桥，吞吐会严重下降）。
2. **启动日志四连核验**（检查 `serve.log`）：
   - 出现 `mounted external PLE GGUF zero-copy`（且确认指向的是 **39G 原生 BF16 PLE** 而非 `PLE-Q4`）；
   - 出现 `DFlash2 drafter loaded (Q4_0, 5 layers, block=8, ...)`（确认草稿头生效）；
   - 出现 `Arch 5B STRATA_GPU_SAMPLE=1 GPU T>0 TP=2 sharded-vocab sampler ready`（确认 `v0.8.1-tp2` 双卡 GPU `T > 0` 采样器生效）；
   - 出现 `Shale v0.8 TP=2 active (GPU 0 + GPU 1, NVLink P2P, wire=FP16): GPU0 10240/10240 experts (7.8 GiB), GPU1 10240/10240 experts (7.8 GiB)`（确认全专家 0 换页）；
   - 若开启视觉，出现 `strata-vision: own tower ... loaded in ... s, on the GPU` 且 `/health` 返回 `"images": true`。
3. **显存核验**：`nvidia-smi` 双卡显存稳态约 **`19–21 GiB / 22 GiB`**（无 OOM、无 CPU 换页）。
4. **速度核验（按真实场景对号入座，不再混淆 `T=0.0` 与 `T=0.7`）**：发送一个 500–1000+ token 的代码生成请求，检查 `serve.log` 里的 `strata serve:` 行：
   - 必须看到较高的 `drafts accepted`（中文问答约 `50%–55%`，长代码通常 `65%–85%`）；
   - **`v0.8.1-tp2` 满血双卡 (`~84 轮/秒`) 的合理日常速度区间 (`T=0.7, pp=0.4`)**：
     - 自由中文问答 / 高熵思考段：**`250–300 tok/s`**（社区实测 `263–268 tok/s`）；
     - 真实中长代码生成（~4,300 tokens）：**`350–450 tok/s`**（社区实测 `369.5 tok/s`，追平 `T=0.0` 的 `99%`）；
     - 高结构化代码 / `MTP W=16` 峰值：**`600–970 tok/s`**；`16K` 预填充 **`8,200–9,800 tok/s`**。
   - **若 `T=0.7` 依然停在 `~130 tok/s` 或 `~200–235 tok/s`**：99% 是漏导了 `STRATA_*` 环境变量（尤其是 `STRATA_GPU_SAMPLE=1` + `STRATA_TP2_GPU_SAMPLE=1` + `STRATA_SPEC_REJECT=1`）、没挂上 `DFlash2` 或未走 NVLink `NV2`。
5. **无截断核验**：确认长代码响应以 `finish_reason: "stop"` 正常结束，不触发 `length` 截断，且不要在测试请求里硬传过小的 `reasoning_budget_tokens`（如 `256`）以免强切思考导致空正文。
