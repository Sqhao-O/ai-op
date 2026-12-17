---
name: anime-op-to-ai-girls
description: >-
  Headless Linux GPU Server, Agent-First production pipeline (`op-agent`) that converts any anime OP video into an
  AI-girl parody OP using local ComfyUI MiniMax H3 (Ref2VA + FL2VA + I2VA / multi-segment I2V fallback), a dual-layer
  reusable `char_id@variant` character library with staging QA gates, Host-Agent-first image generation, Prompt SSoT,
  SSIM/VLM/Agent QA review, lossless frame-exact audio-locked assembly, multi-engine super-resolution (SeedVR2 /
  ComfyUI Anime models / Real-CUGAN / external upscaler bridge), post-upscale vector credits overlay, and 4K comparison.
---

# Anime OP -> AI Girls Automated Production Skill (`op-agent`)

This skill gives an AI Agent end-to-end autonomous control over the headless Linux GPU server video production pipeline in this repository.

## 0. Hard Engineering Rules (Read Before Running Any Command)

1. **Always pass `--json` on every `op-agent` invocation.**
   - Stdout returns a single structured JSON envelope (`ok`, `command`, `project_id`, `data`, `artifacts`, `warnings`, `error`).
   - Detailed logs go to `projects/<project_id>/runtime/op_agent.log` — stdout never emits progress bars.
   - This repository is intentionally pure CLI (no interactive Web UI server); use static read-only `output/qa_report.html` for post-assembly review.
2. **Never hardcode local paths or single-anime assumptions.**
   - Every anime OP lives isolated under `projects/<project_id>/`.
   - Every AI girl lives globally under `library/characters/<char_id>/`, addressed as `char_id@variant` (with optional angle refs `char_id@variant:side` / `:back`).
3. **Host-Agent-First Image Backends (`host_agent -> gemini -> openai -> comfyui`).**
   - When `redraw_backend` or `char` backend resolves to `host_agent`, `op-agent` emits a structured task manifest under `projects/<id>/runtime/image_tasks/` (or `_staging/<variant>/`).
   - As the Host Agent, generate/edit the requested PNG using your native multimodal image tool (e.g. Nano Banana / Codex image generation) and save to the exact `output_path` listed in the manifest, then resume the next `op-agent` step.
4. **H3 Prompt Single Source of Truth (SSoT) & Strict Official Formats.**
   - Local ComfyUI has NO official MiniMax prompt rewriter. Casual short prompts cause H3 to copy the original anime character.
   - **Preferred authoring loop**: run `op-agent export-prompt-context`, inspect the shot's contact sheet + cast specs + Top-K matched golden prompts from `prompts/` + official spec in `skills/h3-prompt-writing/`, write `projects/<id>/prompts/shot_XXX_<mode>.txt` directly, and check it with `op-agent validate-prompt`. (`compile-prompts` provides a fast deterministic baseline when needed.)
   - `op-agent render` treats on-disk prompt files as SSoT and validates them strictly — it NEVER silently overwrites your prompt.
   - **`Ref2VA`** (Video Edit): exact 6 sections in order (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`); `<Video 1>` + ordered `<Picture 1..N>`; no legacy `text_replacements:` section; all visible text quoted verbatim `"..."`.
   - **`I2VA`** (First-Frame Fallback): exact line 1:
     `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
     + blank line + `integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`; concrete motion verbs; never mentions `<Video 1>`.
   - **`FL2VA`** (First+Last Keyframe Fallback): exact line 1:
     `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced; at X.XX seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.`
     + blank line + the same 3 sections; concrete motion verbs; never mentions `<Video 1>`.
5. **Anti-Garble Credits Rule (`text_policy`).**
   - Diffusion models garble CJK/small staff credits. When replacing credits (`--text-policy replace_overlay`), H3 prompts MUST instruct the model to **cleanly erase** the original staff credits (leaving clean animated background), and crisp vector RGBA credits are composited **post-upscale** via `op-agent overlay-credits`.
6. **Lean Self-Healing QA Policy (`Ref2VA -> FL2VA / I2V / Multi-Segment I2V`).**
   - Default mode is `ref2va`. QA grids adapt to 3–6 frames and compute programmatic `ssim_mean` (`copy_risk=true` when `>= 0.90`) and `black_frame_ratio`.
   - On identity failure #1 (`ref2va_failures < fallback_threshold`, default `2`): mutate seed (`+1009`) and patch the on-disk prompt **in-place** with **ONLY ONE surgical English contrast sentence** (`retry_ref2va`).
   - At `fallback_threshold`: default `fallback_policy="recommend"` marks the shot `fallback_recommended` so the Host Agent chooses the best strategy (`fl2va` for start+end locked transitions, `i2v_fallback` for single-frame redraw, or `i2v_segments` for multi-beat fast motion). Passing `recommended_fallback_mode` in the review JSON or `--fallback-policy auto_fl2va|auto_i2v` switches automatically.
   - Use `op-agent approve --project <id> --shot <id> --attempt <N>` anytime to lock a superior earlier attempt.
   - At `attempts >= max_total_attempts` (default `4`): mark `needs_human` without blocking the rest of the OP.

---

## 1. End-to-End Autonomous Playbook

When a user gives a natural-language request such as:
> "用 `deepseek`、`gemini`、`claude` 把 `/data/my_op.mp4` 替换成偶像服 AI 娘 OP，补上新 staff 字幕，并跑出 1080p 成片和 4K 双屏对比"

Execute this sequence:

### Step 0 — Server Readiness & Single-GPU Utilization Profiling
```bash
op-agent status --check-gpu --check-comfy --json
```
*(Run `op-agent tune --project my_anime_op --apply --json` right after `init` to probe VRAM, GPU architecture, ComfyUI nodes/models, and persist optimal single-GPU residency, overlap, and SeedVR2 chunk settings into `project.yaml` and `runtime/gpu_tuning.json`.)*

### Step 1 — Inspect Library, Batch-Generate Costume Packs & Pass Staging QA
```bash
# List existing characters & variants (run `op-agent char migrate --json` first if empty)
op-agent char list --json
op-agent char show deepseek@school --json

# Batch-generate a new anime costume pack into _staging/<variant>/ (Host-Agent first; produces side-by-side QA sheet)
op-agent char generate-pack idol \
  --chars deepseek,gemini,claude \
  --outfit-desc "sparkling pastel anime idol stage dress with pleated skirt, ribbon tie, white boots" \
  --outfit-zh "星芒偶像舞台演出服" \
  --style-ref-frame /data/style_keyframe.png \
  --json

# Inspect generated images / QA review sheet, then promote approved portraits into character.json:
op-agent char approve-variant deepseek@idol --normalize --json
op-agent char approve-variant gemini@idol --normalize --json
# Reject bad outputs cleanly without polluting character.json:
op-agent char reject-variant claude@idol --reason "wrong hair color" --json

# Optional: attach side/back/closeup auxiliary reference images for tricky angles (`deepseek@idol:side`)
op-agent char add-ref deepseek@idol --angle side --image /data/deepseek_idol_side.png --json
```

### Step 2 — Initialize Isolated Project, Audio Master & GPU Tuning
```bash
op-agent init \
  --project my_anime_op \
  --source /data/my_op.mp4 \
  --text-policy ncop_skip \
  --map "blue_hair_girl|blue-haired heroine with ribbon=deepseek@idol" \
  --map "pink_hair_girl|short-haired athletic heroine=gemini@idol" \
  --map "orange_hair_girl|shy red-orange haired girl=claude@idol" \
  --json

# Profile GPU & ComfyUI and apply single-GPU tuning to project.yaml
op-agent tune --project my_anime_op --apply --json
```
*(Or use `--config project.yaml` for declarative cast mappings + `global_credits`.)*

### Step 3 — Slice Shots, Auto-Split `>362f` & Verify Cut Boundaries
```bash
op-agent slice --project my_anime_op --json
# Optional PySceneDetect detector:
# op-agent slice --project my_anime_op --use-scenedetect --json
```
- Automatically suppresses flash-frame false cuts and splits any shot exceeding MiniMax H3's 362-frame ceiling.
- Exports per-shot 3-frame contact sheets (`shots_raw/contact_sheets/`) and cut-boundary verification strips (`shots_raw/cut_boundaries/`).
- Fix any missed or slightly shifted cut non-destructively (re-slicing ONLY affected shots, preserving completed renders/prompts):
```bash
op-agent edit-cuts --project my_anime_op --split-shot 004:192 --json
op-agent edit-cuts --project my_anime_op --merge-shots 008-009 --json
op-agent edit-cuts --project my_anime_op --adjust-cut 120:124 --json
op-agent edit-cuts --project my_anime_op --delete-cut 240 --json
```

### Step 4 — Auto-Cast Characters & Apply Shot Overrides
- **Host Multimodal Agent (recommended, zero extra VLM API key):**
  ```bash
  op-agent auto-cast --project my_anime_op --export-manifest --json
  # Inspect contact sheets & overview sheets, review `merge_suggestions`, write decisions JSON, then apply:
  op-agent auto-cast --project my_anime_op --apply-decisions projects/my_anime_op/runtime/cast_decisions.json --json
  ```
- **Or Automated VLM API (`VLM_API_KEY` set):**
  ```bash
  op-agent auto-cast --project my_anime_op --batch-size 4 --json
  ```
- **Manual / Structural Overrides (`set-shot`):**
  ```bash
  # Cast, extra angle refs, mode, text action, or multi-shot merge (<= 362f)
  op-agent set-shot --project my_anime_op --shots 002 --cast deepseek@idol,claude@idol --extra-refs deepseek@idol:side --mode ref2va --json
  op-agent set-shot --project my_anime_op --shots 001,015 --mode passthrough --json
  op-agent set-shot --project my_anime_op --merge 024-026 --json

  # Configure FL2VA or multi-segment I2V when needed:
  op-agent set-shot --project my_anime_op --shots 009 --mode fl2va --fl2va-first /path/first.png --fl2va-last /path/last.png --json
  op-agent set-shot --project my_anime_op --shots 011 --mode i2v_fallback --i2v-segments-json '[{"start_rel":0,"end_rel":36},{"start_rel":36,"end_rel":72}]' --json
  ```

### Step 5 — Author / Compile & Validate Official H3 Prompts (Prompt SSoT)
- **Recommended (Host Agent authors high-precision H3 prompts using bundled spec + Few-Shot examples):**
  ```bash
  op-agent export-prompt-context --project my_anime_op --top-k 2 --json
  # Read context JSON + shot contact sheets, write projects/my_anime_op/prompts/shot_XXX_<mode>.txt, then validate:
  op-agent validate-prompt --file projects/my_anime_op/prompts/shot_002_ref2va.txt --mode ref2va --expected-pictures 2 --json
  op-agent validate-prompt --file projects/my_anime_op/prompts/shot_009_fl2va.txt --mode fl2va --expected-duration 3.0 --json
  ```
- **Or Deterministic Compiler Baseline (skips existing on-disk prompts unless `--overwrite`):**
  ```bash
  op-agent compile-prompts --project my_anime_op --json
  ```

### Step 6 — Stage-Grouped Headless Render (Preflight -> Live GPU)
```bash
# 1) Preflight dry-run: validates Prompt SSoT, 17k+5 grids, and generates ComfyUI workflow JSONs
op-agent render --project my_anime_op --dry-run --json

# 2) Live GPU render (stage-grouped ref2va -> fl2va -> i2v_fallback, models kept resident, CPU-GPU overlap, GPUGuard)
op-agent render --project my_anime_op --json
```
*(If a shot in `fl2va` / `i2v_fallback` / `static_card` returns `status: awaiting_host_agent_image`, generate the image(s) listed in `pending_image_tasks`, save to their `output_path`, and re-run `op-agent render --project my_anime_op --shots <id> --json`.)*

### Step 7 — Adaptive QA, SSIM Copy-Risk Check & Lean Self-Healing
- **Host-Agent Visual QA Loop (recommended):**
  ```bash
  op-agent auto-qa --project my_anime_op --export-pending --json
  # Inspect each shot's `qa_grid_path`, `metrics.ssim_mean`, and `copy_risk` flag.
  # Write reviews JSON (include `recommended_fallback_mode`: "fl2va" | "i2v_fallback" | "i2v_segments" if fallback needed) and apply:
  op-agent auto-qa --project my_anime_op --apply-review projects/my_anime_op/runtime/qa_reviews.json --json

  # If any shot entered `fallback_recommended`, pick mode via `set-shot --mode fl2va|i2v_fallback`, author/compile its prompt, then re-render:
  op-agent render --project my_anime_op --shots <comma_separated_needs_rerun> --force --json

  # Roll back and lock a better historical attempt anytime:
  op-agent approve --project my_anime_op --shot 004 --attempt 1 --note "Attempt 1 had cleanest face" --json
  ```
- **Or Automated VLM Healing Loop (`VLM_API_KEY` set):**
  ```bash
  op-agent auto-qa --project my_anime_op --auto-heal --fallback-policy auto_fl2va --max-rounds 4 --json
  ```

### Step 8 — Lossless Assembly & Static HTML QA Report
```bash
# Frame-exact concat + bit-locked lossless audio SHA-256 verification + output/qa_report.html
op-agent assemble --project my_anime_op --comparison --comparison-layout 540p --json
```
Inspect `projects/my_anime_op/output/qa_report.html` over SSH port-forward:
```bash
python3 -m http.server 8765 -d projects/my_anime_op
# ssh -L 8765:127.0.0.1:8765 user@gpu-server -> http://127.0.0.1:8765/output/qa_report.html
```

### Step 9 — Multi-Engine Super-Resolution, Post-Upscale Credits & 4K Comparison
```bash
# Option A: Local SeedVR2 (VRAM-adaptive chunks; shot-aware preserves native crispness of passthrough shots)
op-agent upscale --project my_anime_op --target 1080p --backend seedvr2 --json

# Option B: Fast Local ComfyUI Anime 2D Linework Model (e.g. 2x_AnimeJaNai_HD_V3_Compact.pth)
op-agent upscale --project my_anime_op --target 1080p --backend comfy_model --json

# Option C: Real-CUGAN CLI (shot-aware)
op-agent upscale --project my_anime_op --target 1080p --backend realcugan --json

# Option D: External Commercial Upscaler Bridge (e.g. Topaz Astra 2) + Shot-Level Patching
op-agent upscale --project my_anime_op --export-master --master-format h264_bt709 --json
# ... run external upscaler ...
op-agent upscale --project my_anime_op --import-upscaled /data/my_op_topaz_1080p.mp4 --import-label topaz --json
# Re-render & patch ONLY selected shots later without re-upscaling the whole OP:
op-agent upscale --project my_anime_op --patch-shots 005,012 --base-video projects/my_anime_op/output/my_anime_op_upscaled_topaz.mp4 --backend comfy_model --json

# Composite crisp zero-garble vector RGBA staff credits post-upscale (preserves exact frames & audio SHA-256)
op-agent overlay-credits --project my_anime_op --json

# Build final 4K (3840x2160) dual-1080p Original vs AI Girl OP comparison video
op-agent compare --project my_anime_op --layout 4k --json
```

---

## 2. Error Recovery & Operational Guardrails

- **`GPU_SAFETY_STOP` (exit code 3)**: The GPU hit `GPU_HARD_STOP_TEMP_C` (default 87°C) or hardware thermal throttling. Check cooling/fans, let GPU cool, then delete `projects/<id>/runtime/STOP_GPU_GUARD.json` before resuming `op-agent render` (completed shots are skipped automatically).
- **Interrupted long run / SSH drop**: Safe to run inside `tmux` / `systemd`. Re-running `op-agent render --project <id> --json` automatically adopts in-flight ComfyUI jobs via `submission.json` and skips finished shots.
- **Model residency & OOM**: Models stay loaded across consecutive shots of the same stage to maximize single-GPU throughput; `op-agent` automatically calls `/free` on stage boundaries, thermal cooldowns, or OOM retries.
- **Shot > 362 frames**: `op-agent slice` automatically splits shots exceeding MiniMax H3's 362-frame ceiling (`17*21 + 5`). Use `op-agent edit-cuts` to fine-tune split boundaries non-destructively.
- **SSIM `copy_risk` warning**: If `metrics.ssim_mean >= 0.90` on a `ref2va` shot, inspect the QA grid carefully — H3 likely copied the original character instead of swapping them.
