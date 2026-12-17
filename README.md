# AI OP Agent — Linux 无头 GPU 服务器动漫 OP 批量转 AI 娘自动化流水线

基于开源项目 [`lshhhhhhh/ai-school-op`](https://www.bilibili.com/video/BV1Nfag6xEHQ/) 二次开发的 **Headless Linux GPU Server · Agent-First · 跨番剧角色资产复用** 自动化生产系统（`op-agent`）。

只需通过自然语言或一条 YAML/CLI 指令提供「原片路径 + 原作角色与目标 AI 娘映射」，AI Agent 即可全闭环自主完成：**自动切镜 → 识人排片 → MiniMax H3 官方规范提示词编译 → ComfyUI 无头渲染与 GPU 温控保护 → VLM/Agent 自动审片 → `Ref2VA → I2V 首帧重绘` 自动降级自愈 → 零帧误差拼接铺音轨 → 静态 HTML 质检报告 → SeedVR2 / Real-CUGAN 超分出片**。

---

## 核心架构升级

| 核心能力 | 实现方式 |
|---|---|
| **1. 内置 MiniMax H3 官方提示词规范 + 59 镜黄金范例库** | 完整内置 `skills/h3-prompt-writing/` 官方规范（`SKILL.md`、`base-en.txt`、`ref-en.txt`）并索引 `prompts/` 下 59 个已验证过审提示词；强制校验 `Ref2VA` 严格 6 段式与 `I2VA` 对齐头 + 3 段式结构、`<Picture N>` 顺序绑定与英文双引号 `"..."` 原样文字替换，彻底杜绝 H3 照抄原片。 |
| **2. `char_id@variant` 双层跨番剧角色资产库** | `library/characters/<char_id>/` 将固定五官发型锚点（`core_appearance_en`）与场景服装变体（`variants/<variant>.png` + `outfit_en`）完全解耦。已内置迁移原仓全部 18 位 `@school` AI 娘；支持 `op-agent char generate-variant gemini@idol --outfit-desc "..."` 自动生成并永久复用新服装变体。 |
| **3. `Ref2VA → I2V 首帧重绘` 自动降级自愈闭环** | 泛化原 `revise_041_043_i2v.py` 经验为通用 `i2v_fallback` 模式（抽清晰首帧 → 图像编辑重绘换人 → H3 `I2VA` 图生视频 → 可选尾部 `xfade` 溶解过渡）。审片状态机默认跑 `ref2va`；第 1 次身份失败自动换种子 + 外科手术式追加 1 句对比修补；连续达到阈值（默认 2 次）自动降级为 `i2v_fallback`。 |
| **4. Linux 无头服务器解耦 + 硬件保护** | 彻底移除所有 Windows 路径、桌面依赖与单番剧硬编码；多项目完全隔离于 `projects/<project_id>/`；`pynvml`（自动回退 `nvidia-smi`）实时温控降频保护、ComfyUI 断连指数退避重连、作业接管与镜头级幂等断点续跑、精确分数帧率（如 `24000/1001`）零帧误差对齐。 |
| **5. Agent-First `--json` 工具链** | 所有子命令支持 `--json` 干净结构化输出（无进度条污染上下文，日志全写文件），并提供仓库级 [`SKILL.md`](SKILL.md) 与 [`AGENTS.md`](AGENTS.md) 供 Claude Code / Codex / 自动化 Bot 开箱即用。 |

旧脚本到新架构的完整映射关系见 [docs/architecture-migration.md](docs/architecture-migration.md)。

---

## 快速开始（Linux GPU 服务器）

### 1. 安装依赖与环境配置

```bash
pip install -e .
# 如需在 Linux NVIDIA 服务器上使用零开销 NVML 温控：
pip install -e ".[gpu]"

cp .env.example .env
# 编辑 .env 配置 COMFYUI_URL、可选 VLM_API_KEY / IMAGE_API_KEY 及 GPU 温度阈值
```

验证系统依赖与内置 18 位 AI 娘资产库：

```bash
op-agent status --check-gpu --check-comfy --json
op-agent char list --json
```

### 2. 一键式生产流程（命令行或交由 AI Agent 自动执行）

```bash
# 1) 初始化隔离项目（或使用 --config project.example.yaml）
op-agent init \
  --project demo_op \
  --source /data/anime_ncop.mp4 \
  --map "blue_heroine|blue-haired girl with ribbon=deepseek@school" \
  --map "orange_heroine|shy red-orange haired girl=claude@school" \
  --map "tanned_heroine|athletic short-haired girl=gemini@school" \
  --json

# 2) 自动切镜并导出每镜「首/中/尾三帧拼接缩略图」
op-agent slice --project demo_op --json

# 3) 自动识人排片（VLM 自动扫描，或 --export-manifest / --apply-decisions 由宿主 Agent 看图排片）
op-agent auto-cast --project demo_op --json
# 手动批量调整/合并镜头（可选）：
op-agent set-shot --project demo_op --shots 001,012 --mode passthrough --json

# 4) 批量编译并严格校验官方 MiniMax H3 提示词
op-agent compile-prompts --project demo_op --json

# 5) Dry-run 预检 -> 提交服务器 ComfyUI 渲染（自动生成三栏对比质检拼图）
op-agent render --project demo_op --dry-run --json
op-agent render --project demo_op --json

# 6) VLM 自动审片 + 自动重跑 + Ref2VA -> I2V 首帧重绘自动降级闭环
op-agent auto-qa --project demo_op --auto-heal --max-rounds 4 --json

# 7) 零帧误差无损拼接 + 原音轨校验 + 静态 HTML 审片汇总报告
op-agent assemble --project demo_op --comparison --json

# 8) 服务器超分出片（默认 SeedVR2 1080p=3B / 4k=7B，保留 passthrough 原生清晰度；可选 --backend realcugan）
op-agent upscale --project demo_op --target 1080p --backend seedvr2 --json
```

### 3. 按需动态扩展新服装变体

当新番剧需要某位 AI 娘穿偶像服、奇幻铠甲或私服时，一条命令基于角色固定五官锚点自动生成并永久入库复用：

```bash
op-agent char generate-variant gemini@idol \
  --outfit-desc "sparkling blue-violet idol stage dress with four-point star ribbons and white stage boots" \
  --outfit-zh "蓝紫星芒偶像演出服" \
  --json
```

---

## 目录结构

```text
op_agent/                 核心无头生产引擎与 Agent-First CLI (`op-agent`)
library/characters/       全局可复用 `char_id@variant` 双层角色资产库（已内置 18 位 @school AI 娘）
skills/h3-prompt-writing/ 内置 MiniMax H3 官方提示词规范（SKILL.md / base-en.txt / ref-en.txt）
workflows/                参数化 ComfyUI API 模板（Ref2VA / I2VA / First-Frame Redraw / SeedVR2）
prompts/                  原项目 59 个已验证过审 H3 提示词 + index.csv（Few-Shot 黄金范例库）
projects/                 多番剧隔离项目工作区（按 project_id 隔离）
scripts/                  资产迁移与维护脚本（migrate_cast_to_library.py）
tests/                    单元测试与真实 FFmpeg 端到端 dry-run 验证套件
cast/ data/ docs/         原始 18 位校服立绘、分镜计划与实战踩坑记录（docs/01~04 + 架构映射表）
SKILL.md / AGENTS.md      AI Agent 自主编排操作手册与仓库级规范
```

---

## 内置 18 位 `@school` AI 娘角色库

继承并拆分解耦了原 `ai-school-op` 的全部 18 位 AI 娘立绘与外观锚点：`gpt`、`deepseek`、`gemini`、`claude`、`minimax`、`kimi`、`grok`、`qwen`、`mistral`、`perplexity`、`glm`、`doubao`、`copilot`、`llama`、`ernie`、`hunyuan`、`cohere`、`spark`。详见 [cast/README.md](cast/README.md) 与 [library/characters/index.json](library/characters/index.json)。

---

## 版权与致谢

- 原始工程与实战踩坑记录源自 [`lshhhhhhh/ai-school-op`](https://www.bilibili.com/video/BV1Nfag6xEHQ/)（《败犬女主太多了！》AI 校园版 OP），本仓库保留其人设图、过审提示词范例与 `docs/01`–`04` 文档，不包含任何受版权保护的原作画面或音乐。
- MiniMax H3 提示词规范来源于官方仓库 [`MiniMax-AI/MiniMax-H3`](https://github.com/MiniMax-AI/MiniMax-H3)。
- 代码采用 MIT 许可（见 [LICENSE](LICENSE)）；人设图、提示词与文档沿用 CC BY-NC 4.0。使用 MiniMax H3 模型前请自行遵守其社区许可协议。
