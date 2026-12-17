# 原脚本 -> Agent 驱动新架构映射表

本文档记录将原仓库（基于 `lshhhhhhh/ai-school-op` 的 Windows 本地单番剧脚本集）重构为 **Linux 无头 GPU 服务器 + Agent-First 多番剧自动化流水线（`op_agent`）** 的完整模块映射关系。

## 1. 核心模块映射总览

| 原仓库脚本 / 文件 | 原有职责与局限 | 新架构对应模块 / CLI | 核心升级点 |
|---|---|---|---|
| `pipelines/anime_op/prepare_school_full_op.py` | 切分候选镜、导单张缩略图、硬编码 Windows 字体与路径 | `op_agent/slicer.py`<br>`op-agent init` / `op-agent slice` | 跨平台 FFmpeg 探测、按帧号精确切镜、每镜生成「首/中/尾」三帧 Contact Sheet 及分页总览图，面向多模态 Agent 低 Token 识图 |
| `pipelines/anime_op/plan_school_full_op.py` | 写死 18 人映射与 81 镜计划、旧版非标准 H3 提示词模板 | `op_agent/cast_library.py`<br>`op_agent/auto_cast.py`<br>`op_agent/prompt_compiler.py`<br>`op-agent auto-cast` / `set-shot` / `compile-prompts` | `char_id@variant` 双层全局角色资产库；支持 VLM 自动识人排片与宿主 Agent 决策导入；内置 MiniMax 官方 `h3-prompt-writing` 6 段式/3 段式编译器 + 59 镜 Few-Shot 黄金库 + 强制结构校验器 |
| `pipelines/anime_op/op_graph.py` | 硬编码 DeepSeek 换人提示词与 ComfyUI 节点构造 | `op_agent/workflows.py`<br>`workflows/h3_ref2va_video_edit.json`<br>`workflows/h3_i2v_first_frame.json`<br>`workflows/first_frame_redraw.json` | 全面参数化 JSON 模板加载与动态改写，支持 0–9 张参考图动态挂载、Ref2VA/I2VA/首帧重绘/SeedVR2 统一构建 |
| `pipelines/anime_op/op_pipeline.py` | 本地单机 24fps 串行渲染、依赖 `C:\Program Files\ffmpeg` 与 `ctypes.windll` | `op_agent/ffmpeg_utils.py`<br>`op_agent/comfy_client.py`<br>`op_agent/renderer.py`<br>`op-agent render` | 无头 Linux 兼容、精确保留源分数帧率（如 `24000/1001`）、支持本地或远端 ComfyUI API 上传/拉取产物、断连自动重连、镜头级 SHA-256 幂等断点续跑 |
| `pipelines/anime_op/gpu_guard.py` | Windows 后台独立进程监控温度/400W 功耗墙 | `op_agent/gpu_guard.py` | `pynvml` 优先 + `nvidia-smi` 回退；超温自动暂停冷却恢复（非硬崩），硬阈值触发安全锁并仅中断自有任务；跨平台 `fcntl`/`msvcrt` 文件锁 |
| `pipelines/anime_op/render_school_full_op.py` | A/B 批量串行渲染主控，硬编码 `school_full_op_v1` | `op_agent/renderer.py`<br>`op-agent render` | 多项目隔离 `projects/<project_id>/`；渲染完自动生成「原片 / 立绘 / 生成」三栏 QA 对比拼图；支持 `--dry-run` 全链路校验 |
| `pipelines/anime_op/revise_school_shot_prompt.py`<br>`pipelines/anime_op/overnight_queue.py`<br>`pipelines/anime_op/overnight_collect.py`<br>`pipelines/anime_op/revise_school_shots_024_026.py` | 人工写修订提示词后排夜间队列重跑；多镜头合并单元剪辑点找回 | `op_agent/auto_qa.py`<br>`op_agent/renderer.py`<br>`op_agent/slicer.py` (`cut_selection`)<br>`op-agent auto-qa` | 将「一次只加一句 + 对比句 + 换种子」固化为 VLM 自动审片自愈闭环；内置通用合并单元 17 帧块对齐与 `cut_selection` 真实剪辑点自动找回 |
| `pipelines/anime_op/revise_041_043_i2v.py` | 针对 041_043 镜头的硬编码首帧 I2V + 后期溶解特例脚本 | `op_agent/i2v_fallback.py`<br>`op_agent/auto_qa.py` | 抽象为通用降级模式 `i2v_fallback`（抽首帧 -> 重绘换人 -> H3 `I2VA` 3 段式生成 -> 可选尾部溶解）；`Ref2VA` 连续身份替换失败达阈值（默认 2 次）自动触发 |
| `pipelines/anime_op/build_imagegen_props.py` | 081–083 道具静帧硬编码封装 | `op_agent/renderer.py` (`static_card` 模式) | 通用 `static_card` 镜头渲染：支持外部/本地生图或指定图片按精确帧数静止封装并保留原音轨 |
| `pipelines/anime_op/review_school_op.py`<br>`pipelines/anime_op/review_school_op.html` | 本地人工网页审片服务（端口 8766，硬编码路径） | `op_agent/auto_qa.py` + `op_agent/assembler.py`<br>`op-agent auto-qa` / `op-agent assemble` | Agent/VLM 自动三栏拼图质检闭环 + 导出可离线查看/端口转发抽检的静态 `output/qa_report.html` 审片报告 |
| `pipelines/anime_op/assemble_full_op_native.py`<br>`pipelines/anime_op/build_topaz_master.py`<br>`pipelines/anime_op/build_comparison_video.py`<br>`pipelines/anime_op/build_teaser_001_020.py` | 硬编码 2181 帧拼接、ProRes 母带、4K 左右对比视频 | `op_agent/assembler.py`<br>`op-agent assemble` | 动态校验全片 `approved` 镜头 SHA-256、总帧数零误差对齐、无损铺回原音轨（含音频包哈希校验）、自动生成原生版 + 1080p 超分母带 + 可选左右对比视频 |
| `pipelines/anime_op/try_seedvr2_1080p.py`<br>`pipelines/anime_op/upscale_4k_seedvr2_7b.py`<br>`pipelines/anime_op/upscale_4k_test.py` | 试验性质的 SeedVR2 / AnimeJaNai / Real-CUGAN 超分脚本 | `op_agent/upscaler.py`<br>`workflows/seedvr2_upscale.json`<br>`op-agent upscale` | 默认对接服务器本地/远端 ComfyUI `SeedVR2`（支持按镜分段 + 重叠交叉溶解防跨剪辑点污染与防爆显存），可选 Linux `realcugan-ncnn-vulkan` CLI，一键输出 1080p/4K BT.709 成片 |
| `pipelines/anime_op/seedance_school_op.py`<br>`pipelines/anime_op/export_opensource.py` | 云端探索脚本 / 一次性开源打包脚本 | 已移除（不进入生产主链路） | 保持核心生产代码纯粹、零 Windows 耦合与零隐私路径泄露 |

## 2. 资产与规范目录升级

| 目录 | 作用 |
|---|---|
| `skills/h3-prompt-writing/` | 内置 MiniMax H3 官方提示词规范（`SKILL.md`、`references/base-en.txt`、`references/ref-en.txt`），由 `op_agent/prompt_compiler.py` 与 `op_agent/prompt_validator.py` 强制执行 |
| `prompts/` + `prompts/index.csv` | 保留原仓库已过审的 59 个 H3 提示词（共 63 个文本文件）作为 Few-Shot 黄金范例库，由编译器按镜头人数/字幕/多镜特征动态检索 |
| `library/characters/<char_id>/` | 跨番剧全局可复用双层角色库：`character.json`（固定五官发型 `core_appearance_en`）+ `variants/<variant>.png`（场景服装变体），支持 `char_id@variant` 语法与一键生成新服装变体 |
| `projects/<project_id>/` | 多番剧完全隔离的项目工作区：`project.yaml`、`shot_plan.json`、`shots_raw/`、`prompts/`、`renders/`、`qa_grids/`、`output/`、`runtime/` |
| `workflows/` | 参数化 ComfyUI API JSON 模板：`h3_ref2va_video_edit.json`、`h3_i2v_first_frame.json`、`first_frame_redraw.json`、`seedvr2_upscale.json` |
| `SKILL.md` & `AGENTS.md` | 仓库级 AI Agent 操作手册与 SOP，支持自然语言驱动全闭环 |
