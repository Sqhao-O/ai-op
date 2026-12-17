---
name: anime-op-to-ai-girls
description: >-
  Headless Linux GPU Server, Agent-First production pipeline (`op-agent`) that converts any anime OP video into an
  AI-girl parody OP using MiniMax H3 (Ref2VA + automatic I2VA first-frame redraw fallback), a dual-layer reusable
  `char_id@variant` character library, VLM/Host-Agent QA review, lossless frame-exact audio-locked assembly, and
  ComfyUI SeedVR2 / Real-CUGAN super-resolution. Use whenever the user asks to swap anime OP characters into AI girls,
  add costume variants, compile/validate MiniMax H3 prompts, run headless ComfyUI batch rendering, auto-QA, assemble, or upscale.
---

# Anime OP -> AI Girls Automated Production Skill (`op-agent`)

This skill gives an AI Agent end-to-end autonomous control over the headless Linux GPU server video production pipeline in this repository.

## 0. Hard Engineering Rules (Read Before Running Any Command)

1. **Always pass `--json` on every `op-agent` invocation.**
   - Stdout returns a single structured JSON envelope (`ok`, `command`, `project_id`, `data`, `artifacts`, `warnings`, `error`).
   - Detailed logs go to `projects/<project_id>/runtime/op_agent.log` — stdout never emits progress bars.
2. **Never hardcode local paths or single-anime assumptions.**
   - Every anime OP lives isolated under `projects/<project_id>/`.
   - Every AI girl lives globally under `library/characters/<char_id>/` and is addressed as `char_id@variant` (e.g. `deepseek@school`, `gemini@idol`, `claude@armor`).
3. **Never write casual short prompts for local ComfyUI MiniMax H3.**
   - Local ComfyUI has NO official MiniMax prompt rewriter. Casual prompts cause H3 to copy the original anime character instead of replacing them.
   - Always compile via `op-agent compile-prompts` and validate via `op-agent validate-prompt` against the bundled official spec in `skills/h3-prompt-writing/` (`SKILL.md`, `references/base-en.txt`, `references/ref-en.txt`) + the 59 validated golden examples in `prompts/`.
4. **Enforce strict H3 prompt structures:**
   - **`Ref2VA` (Video Edit)**: MUST contain the exact 6 sections in order:
     1. `subject_definitions` (binds `<Video 1>`, `<Picture 1>`..`<Picture N>` in screen/appearance order, optional `<Audio 1>`)
     2. `summary` (begins with `[video editing + reference generation]` or `[video editing]` + `The target video is an edited version of <Video 1>.`)
     3. `retention_analysis` (official markers: `fully_preserved`, `partially_preserved`, `attribute_transfer`, `weak_reference`)
     4. `detailed_description` (1–2 style sentences BEFORE `[Shot 1]`, no timestamp on `[Shot 1]`, `At MM:SS.mmm` on subsequent shots)
     5. `overall_soundscape`
     6. `non_diegetic_music`
     - **Forbidden**: legacy `text_replacements:` section. All visible replacement subtitles/credits MUST be wrapped verbatim in English double quotes `"..."` inside the official sections.
   - **`I2VA` (First-Frame Fallback)**: MUST start with exact line 1:
     `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
     followed by a blank line and the exact 3 sections:
     1. `integrated_multimodal_description` (starts with `[Shot 1]`, describes concrete forward motion & camera behavior from `<Picture 1>` — never a static poster description, never mentions `<Video 1>`)
     2. `overall_soundscape` (explicitly write `N/A` if silent)
     3. `non_diegetic_music` (explicitly write `N/A` if silent)
5. **Automatic `Ref2VA -> I2V First-Frame Redraw` Self-Healing Policy:**
   - Default mode is `ref2va`.
   - On QA identity failure #1 (`ref2va_failures < fallback_threshold`, default `2`): mutate seed (`+1009`) and append **ONLY ONE surgical English sentence** ("一次只加一句") contrasting the AI girl against the leaked original character; never rewrite the whole prompt.
   - When consecutive Ref2VA identity failures reach `fallback_threshold` (default `2`): the state machine **automatically switches the shot to `i2v_fallback`** (extract clear source first frame -> redraw replacing original character with bound AI girl -> render H3 `MiniMaxH3ImageToVideo` with validated I2VA prompt -> optional tail dissolve -> exact frame recovery).
   - If `attempts >= max_total_attempts` (default `4`): mark `needs_human` and surface in the final report without blocking the rest of the OP.

---

## 1. End-to-End Autonomous Playbook

When a user gives a natural-language request such as:
> "用 `deepseek`、`gemini`、`claude` 把 `/data/my_op.mp4` 替换成校园 AI 娘 OP 并跑出 1080p 成片"

Execute this exact 8-step sequence:

### Step 1 — Inspect Library & Generate Missing Costume Variants
```bash
# Check available characters and costume variants
op-agent char list --json

# Inspect a specific character asset
op-agent char show deepseek@school --json

# If the user asks for an outfit not yet in library/characters/<char_id>/variants/ (e.g. idol, armor, casual, swimsuit):
op-agent char generate-variant gemini@idol \
  --outfit-desc "sparkling pastel blue-violet anime idol stage dress with star ribbons, pleated skirt, white boots" \
  --outfit-zh "蓝紫星芒偶像舞台演出服" \
  --json
```
*(If `library/characters/` is empty on a fresh checkout, run `op-agent char migrate --json` first to unpack the 18 built-in `@school` AI girls.)*

### Step 2 — Check Server Readiness (Optional but Recommended)
```bash
op-agent status --check-gpu --check-comfy --json
```

### Step 3 — Initialize Isolated Project & Extract Audio Master
Either pass mappings directly via `--map` or pass a declarative `--config project.yaml`:
```bash
op-agent init \
  --project my_anime_op \
  --source /data/my_op.mp4 \
  --map "blue_hair_girl|blue-haired heroine with ribbon=deepseek@school" \
  --map "pink_hair_girl|short-haired athletic heroine=gemini@school" \
  --map "orange_hair_girl|shy red-orange haired girl=claude@school" \
  --json
```

### Step 4 — Slice Shots & Build 3-Frame Contact Sheets
```bash
op-agent slice --project my_anime_op --json
```
Outputs `shot_plan.json`, per-shot raw clips, 3-frame (`START | MIDDLE | END`) contact sheets in `shots_raw/contact_sheets/`, and paginated overview sheets.

### Step 5 — Auto-Cast Characters per Shot
Choose whichever mode fits the environment:
- **Mode A (Automated VLM API configured via `VLM_API_KEY`):**
  ```bash
  op-agent auto-cast --project my_anime_op --batch-size 4 --json
  ```
- **Mode B (Host Multimodal Agent inspects contact sheets directly — zero extra API key needed):**
  ```bash
  op-agent auto-cast --project my_anime_op --export-manifest --json
  # Read the exported manifest + inspect overview/contact sheet images, write decisions JSON, then apply:
  op-agent auto-cast --project my_anime_op --apply-decisions projects/my_anime_op/runtime/cast_decisions.json --json
  ```
- **Manual Overrides / Multi-Shot Merging (`<= 362` frames):**
  ```bash
  # Override cast or mark pure scenery as passthrough
  op-agent set-shot --project my_anime_op --shots 002,003 --cast deepseek@school,claude@school --mode ref2va --json
  op-agent set-shot --project my_anime_op --shots 001,015 --mode passthrough --json
  # Merge rapid cuts sharing the same continuous subject into one multi-shot H3 unit
  op-agent set-shot --project my_anime_op --merge 024-026 --json
  ```

### Step 6 — Compile & Strictly Validate Official MiniMax H3 Prompts
```bash
op-agent compile-prompts --project my_anime_op --json
```
Every compiled prompt is automatically checked against `op_agent/prompt_validator.py`. To validate a hand-edited prompt file:
```bash
op-agent validate-prompt --file projects/my_anime_op/prompts/shot_004_ref2va.txt --mode ref2va --expected-pictures 2 --json
```

### Step 7 — Headless Render + Auto-QA + Self-Healing Loop
1. **Dry-run preflight** (always safe to run first to verify all H3 17k+5 grids, prompts, and workflow JSONs):
   ```bash
   op-agent render --project my_anime_op --dry-run --json
   ```
2. **Live GPU rendering** (guarded by `GPUGuard` thermal pause/cooldown + idempotent resume):
   ```bash
   op-agent render --project my_anime_op --json
   ```
3. **Automated QA + Self-Healing** (inspects 3-row QA comparison grids, retries Ref2VA with 1-sentence surgical fix, and automatically downgrades stubborn shots to `i2v_fallback`):
   - With `VLM_API_KEY`:
     ```bash
     op-agent auto-qa --project my_anime_op --auto-heal --max-rounds 4 --json
     ```
   - Or Host-Agent visual QA loop (inspect each `qa_grid_path` image directly):
     ```bash
     op-agent auto-qa --project my_anime_op --export-pending --json
     # Write reviews JSON and apply:
     op-agent auto-qa --project my_anime_op --apply-review projects/my_anime_op/runtime/qa_reviews.json --json
     # Re-render any shots listed in `data.needs_rerun` (automatically uses updated prompt/seed or `i2v_fallback`):
     op-agent render --project my_anime_op --shots <comma_separated_needs_rerun> --force --json
     ```

### Step 8 — Lossless Assembly, Static HTML QA Report & 1080p/4K Upscaling
```bash
# Frame-exact concat + audio stream SHA-256 verification + output/qa_report.html
op-agent assemble --project my_anime_op --comparison --json

# Super-resolution via local ComfyUI SeedVR2 (default: 1080p uses 3B, 4k uses 7B; keeps passthrough native crispness)
op-agent upscale --project my_anime_op --target 1080p --backend seedvr2 --json
# Optional Real-CUGAN CLI backend:
# op-agent upscale --project my_anime_op --target 1080p --backend realcugan --json
```
To inspect `projects/my_anime_op/output/qa_report.html` remotely on a headless server:
```bash
python3 -m http.server 8765 -d projects/my_anime_op
# SSH port-forward: ssh -L 8765:127.0.0.1:8765 user@gpu-server -> http://127.0.0.1:8765/output/qa_report.html
```

---

## 2. Error Recovery & Operational Guardrails

- **`GPU_SAFETY_STOP` (exit code 3)**: The GPU hit `GPU_HARD_STOP_TEMP_C` (default 87°C) or hardware thermal throttling. Check cooling/fans, let GPU cool, then delete `projects/<id>/runtime/STOP_GPU_GUARD.json` before resuming `op-agent render` (already completed shots are skipped automatically).
- **Interrupted long run / SSH drop**: Safe to run inside `tmux` / `systemd`. Re-running `op-agent render --project <id> --json` automatically adopts in-flight ComfyUI jobs via `submission.json` and skips finished shots.
- **Shot > 362 frames**: MiniMax H3's hard latent frame ceiling is `362` (`17*21 + 5`). Split long shots via `op-agent slice --cuts ...` before compiling/rendering.
- **Strict verification of visible text**: Always verify that any anime opening credits or title cards to replace are quoted verbatim (`"..."`) in prompts and have clear spatial/orientation cues (vertical `90° CW` vs upright kanji vs horizontal).
