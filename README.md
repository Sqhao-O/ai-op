# AI OP Agent — Linux 无头 GPU 服务器动漫 OP 批量转 AI 娘自动化流水线

基于开源项目 [`lshhhhhhh/ai-school-op`](https://www.bilibili.com/video/BV1Nfag6xEHQ/) 二次开发的 **Headless Linux GPU Server · Agent-First · 跨番剧角色资产复用** 自动化生产系统（`op-agent`）。

纯 CLI 架构（`--json` 结构化协议，无冗余 Web Server），深度聚焦本地 **ComfyUI MiniMax H3**（`Ref2VA` / `FL2VA` / `I2VA` / 多段 I2V）与**宿主 AI Agent 协同**。提供「原片路径 + 原作角色与目标 AI 娘映射」，即可全闭环自主完成：**单卡利用率探测调优 → 服装包批量生成与暂存质检 → 自动切镜/超长镜自动拆分/无损微调 → 识人排片 → 官方 H3 提示词 SSoT 编译校验 → 阶段分组常驻渲染与温控保护 → SSIM 抄原片预警 + VLM/Agent 自动审片自愈 → 零帧误差无损拼接与静态 HTML 报告 → 多引擎超分 / 外部超分桥接 / 局部打补丁 → 超分后矢量防乱码字幕合成 → 4K 双 1080p 对比成片**。

---

## 核心架构升级

| 核心能力 | 实现方式 |
|---|---|
| **1. 单卡 GPU 利用率深度调优** | 新增 `op-agent tune` 启动前自动探测显存、GPU 架构与 ComfyUI 节点能力并生成调优建议；渲染按阶段分组（`ref2va → fl2va → i2v_fallback`），同阶段模型常驻显存不反复卸载（仅跨阶段 / OOM / 温控暂停时释放），配合 `ThreadPoolExecutor` 实现 CPU 前后处理与 GPU 渲染流水线重叠。 |
| **2. 宿主 Agent 优先统一生图 + 双层角色库质检门禁** | 生图/重绘默认优先级 `host_agent → gemini → openai → comfyui`，支持宿主 Agent（如 Nano Banana / Codex 生图）无缝接管；统一居中 cover-crop 零拉伸；新增 `char generate-pack` 批量生成整套番剧服装包至 `_staging/<variant>/` 并输出并排质检图，`approve-variant / reject-variant` 审核通过后才正式入库；支持 `--style-ref-frame` 画风对齐与 `char add-ref` 多视角辅图（`char@variant:side`）。 |
| **3. 精细切镜、超长镜自动拆分与防乱码字幕策略** | `slice` 支持可选 `scenedetect`、闪帧抑制、超过 H3 362 帧上限的镜头自动拆分及切点前后验证条（`cut_boundaries/`）；新增 `edit-cuts` 增量无损拆/并/移/删切点；全链路贯通 `text_policy`（`ncop_skip` / `keep` / `erase` / `replace_overlay`），`replace_overlay` 下让 H3 擦除旧字幕、超分后由 `overlay-credits` 叠加高清矢量 RGBA 字幕，彻底杜绝扩散乱码。 |
| **4. H3 提示词单一事实来源（SSoT）+ FL2VA 全协议支持** | 内置 `skills/h3-prompt-writing/` 官方规范与 59 镜黄金范例库，支持 `Ref2VA`、`I2VA` 及完整官方对齐头 **`FL2VA`（首尾帧参考）** 校验；磁盘 `prompts/shot_XXX_<mode>.txt` 为 SSoT，`render` 严格校验绝不静默覆盖；新增 `export-prompt-context` 一键导出宿主 Agent 写词上下文，重试失败时原地外科手术式追加 1 句英文对比修补。 |
| **5. 自适应质检网格、SSIM 防抄袭预警与精简自愈** | 自动生成 3–6 帧自适应对比网格并计算 `ssim_mean`（`>= 0.90` 自动标记 `copy_risk`）与黑帧占比；连续身份失败达阈值时默认进入 `fallback_recommended`，由宿主 Agent 按镜头特点选择 `fl2va` / `i2v_fallback` / `i2v_segments`（或通过 `--fallback-policy auto_fl2va|auto_i2v` 自动切换）；支持 `op-agent approve --attempt N` 随时回滚锁定任意历史尝试。 |
| **6. 无损音轨、多引擎超分、外部超分桥接与 4K 对比** | 音轨优先无损流复制并强制校验总帧数与 `audio_stream_sha256`；超分支持显存自适应分块 **SeedVR2**、高速本地 **ComfyUI 2D 动漫模型**（`comfy_model`，如 AnimeJaNai）与镜头级 **Real-CUGAN**；支持 `--export-master` / `--import-upscaled` / `--patch-shots` 无缝对接 Topaz Astra 2 等外部超分与单镜热补丁；内置 `op-agent compare --layout 4k` 输出 `3840x2160` 左右双 1080p 对比成片。 |

旧脚本到新架构的映射关系见 [docs/architecture-migration.md](docs/architecture-migration.md)。

---

## 快速开始（Linux GPU 服务器）

### 1. 安装依赖与环境配置

```bash
pip install -e .
# Linux NVIDIA 服务器推荐安装 pynvml 零开销温控；如需 PySceneDetect 可追加 scenedetect：
pip install -e ".[gpu]"

cp .env.example .env
# 编辑 .env 配置 COMFYUI_URL、IMAGE_BACKEND_PRIORITY、可选 API Key 及 GPU 温度阈值
```

验证系统依赖、GPU 与内置 18 位 AI 娘资产库：

```bash
op-agent status --check-gpu --check-comfy --json
op-agent char list --json
```

### 2. 全链路生产流程（CLI 或交由 AI Agent 自主编排）

```bash
# 0) 按需批量生成新番剧服装包 -> 查看并排质检图 -> 审核入库
op-agent char generate-pack idol \
  --chars deepseek,gemini,claude \
  --outfit-desc "sparkling pastel anime idol stage dress with pleated skirt and white boots" \
  --outfit-zh "星芒偶像演出服" \
  --style-ref-frame /data/style_keyframe.png \
  --json
op-agent char approve-variant deepseek@idol --normalize --json

# 1) 初始化隔离项目 + 单卡 GPU / ComfyUI 能力探测与调优
op-agent init \
  --project demo_op \
  --source /data/anime_ncop.mp4 \
  --text-policy ncop_skip \
  --map "blue_heroine|blue-haired girl with ribbon=deepseek@idol" \
  --map "orange_heroine|shy red-orange haired girl=claude@idol" \
  --map "tanned_heroine|athletic short-haired girl=gemini@idol" \
  --json
op-agent tune --project demo_op --apply --json

# 2) 自动切镜（超 362 帧自动拆分 + 导出三帧拼图与切点验证条），必要时无损微调切点
op-agent slice --project demo_op --json
# op-agent edit-cuts --project demo_op --split-shot 004:192 --json

# 3) 自动识人排片（宿主 Agent 看图模式或 VLM API）
op-agent auto-cast --project demo_op --export-manifest --json
op-agent auto-cast --project demo_op --apply-decisions projects/demo_op/runtime/cast_decisions.json --json
# 可选手动覆盖（含多视角辅图、FL2VA、多段 I2V、合镜等）：
op-agent set-shot --project demo_op --shots 001,012 --mode passthrough --json

# 4) H3 提示词 SSoT（推荐导出上下文给宿主 Agent 编写，或先用编译器生成基线）
op-agent export-prompt-context --project demo_op --top-k 2 --json
op-agent compile-prompts --project demo_op --json
op-agent validate-prompt --file projects/demo_op/prompts/shot_002_ref2va.txt --mode ref2va --json

# 5) Dry-run 预检 -> 阶段分组无头渲染（模型常驻 + CPU-GPU 重叠 + 温控保护）
op-agent render --project demo_op --dry-run --json
op-agent render --project demo_op --json

# 6) 自适应质检 + SSIM 防抄袭预警 + Ref2VA -> FL2VA / I2V 精简自愈
op-agent auto-qa --project demo_op --export-pending --json
op-agent auto-qa --project demo_op --apply-review projects/demo_op/runtime/qa_reviews.json --json
# 支持回滚并锁定任意历史尝试：
# op-agent approve --project demo_op --shot 004 --attempt 1 --json

# 7) 零帧误差无损拼接 + 原音轨 SHA-256 校验 + 静态 HTML 审片汇总报告
op-agent assemble --project demo_op --comparison --json

# 8) 超分出片（SeedVR2 / ComfyUI Anime 模型 / Real-CUGAN，或 --export-master / --import-upscaled / --patch-shots）
op-agent upscale --project demo_op --target 1080p --backend seedvr2 --json
# op-agent upscale --project demo_op --target 1080p --backend comfy_model --json

# 9) 超分后矢量防乱码字幕叠加 + 4K (3840x2160) 双 1080p 左右对比成片
op-agent overlay-credits --project demo_op --json
op-agent compare --project demo_op --layout 4k --json
```

---

## 目录结构

```text
op_agent/                 核心无头生产引擎与 Agent-First CLI (`op-agent`)
library/characters/       全局可复用 `char_id@variant` 双层角色资产库（含 _staging 质检区与多视角辅图）
skills/h3-prompt-writing/ 内置 MiniMax H3 官方提示词规范（SKILL.md / base-en.txt / ref-en.txt）
workflows/                参数化 ComfyUI 模板（Ref2VA / FL2VA / I2VA / Kontext & Qwen Redraw / SeedVR2 / Anime Upscale）
prompts/                  原项目 59 个已验证过审 H3 提示词 + index.csv（Few-Shot 黄金范例库）
projects/                 多番剧隔离项目工作区（按 project_id 隔离）
scripts/                  资产迁移与维护脚本（migrate_cast_to_library.py）
tests/                    单元测试与真实 FFmpeg 端到端验证套件
cast/ data/ docs/         原始 18 位校服立绘、分镜计划与实战踩坑记录（docs/01~04 + 架构映射表）
SKILL.md / AGENTS.md      AI Agent 自主编排操作手册与仓库级工程规范
```

---

## 内置 18 位 `@school` AI 娘角色库

继承并拆分解耦了原 `ai-school-op` 的全部 18 位 AI 娘立绘与外观锚点：`gpt`、`deepseek`、`gemini`、`claude`、`minimax`、`kimi`、`grok`、`qwen`、`mistral`、`perplexity`、`glm`、`doubao`、`copilot`、`llama`、`ernie`、`hunyuan`、`cohere`、`spark`。详见 [cast/README.md](cast/README.md) 与 [library/characters/index.json](library/characters/index.json)。

---

## 版权与致谢

- 原始工程与实战踩坑记录源自 [`lshhhhhhh/ai-school-op`](https://www.bilibili.com/video/BV1Nfag6xEHQ/)（《败犬女主太多了！》AI 校园版 OP），本仓库保留其人设图、过审提示词范例与 `docs/01`–`04` 文档，不包含任何受版权保护的原作画面或音乐。
- MiniMax H3 提示词规范来源于官方仓库 [`MiniMax-AI/MiniMax-H3`](https://github.com/MiniMax-AI/MiniMax-H3)。
- 代码采用 MIT 许可（见 [LICENSE](LICENSE)）；人设图、提示词与文档沿用 CC BY-NC 4.0。使用 MiniMax H3 模型前请自行遵守其社区许可协议。
