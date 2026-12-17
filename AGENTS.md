# AGENTS.md — Repository Engineering & Autonomous Agent Guide

This repository implements an **Agent-First, Headless Linux GPU Server, Cross-Anime Reusable "Anime OP -> AI Girl" Production Pipeline (`op_agent`)**, evolved from `lshhhhhhh/ai-school-op`.

## Repository Layout

| Path | Role |
|---|---|
| `op_agent/` | Core cross-platform Python package (Linux-first, zero Windows hardcoding) & `op-agent` CLI |
| `library/characters/<char_id>/` | Dual-layer reusable character asset library (`character.json`, `variants/<variant>.png`, `_staging/<variant>/` QA gate, auxiliary angle refs `char_id@variant:angle`) |
| `skills/h3-prompt-writing/` | Bundled official MiniMax H3 prompt-writing specification (`SKILL.md`, `references/base-en.txt`, `references/ref-en.txt`) |
| `prompts/` | 59 validated Few-Shot golden H3 prompts + `index.csv` (read-only reference library) |
| `workflows/` | Parameterized ComfyUI API templates (`h3_ref2va_video_edit.json`, `h3_fl2va_first_last.json`, `h3_i2v_first_frame.json`, `first_frame_redraw.json`, `qwen_image_edit.json`, `seedvr2_upscale.json`, `comfy_anime_upscale.json`) |
| `projects/<project_id>/` | Isolated per-anime workspaces (`project.yaml`, `shot_plan.json`, `shots_raw/` + `cut_boundaries/`, `prompts/`, `renders/`, `qa_grids/`, `output/`, `runtime/` + `image_tasks/`) |
| `scripts/migrate_cast_to_library.py` | Idempotent one-shot migration tool converting legacy `cast/` + `data/full_plan.json` -> `library/characters/` (`@school`) |
| `cast/`, `data/`, `docs/` | Preserved original Makeine cast portraits, reference plan, and production lessons (`docs/01`–`04`, `docs/architecture-migration.md`) |
| `tests/` | Automated unit tests + synthetic-FFmpeg end-to-end `--dry-run` verification suite |

## Mandatory Coding & Agent Invariants

1. **Headless Linux First (Pure CLI — No Web UI Server)**:
   - NEVER add an interactive Web UI server. Keep pure `op-agent --json` CLI + static read-only `output/qa_report.html`.
   - NEVER hardcode `C:\Program Files\ffmpeg\bin`, Windows font paths, or project-specific directories like `assets/anime_op/school_full_op_v1/`.
   - Always resolve binaries (`ffmpeg`, `ffprobe`, `realcugan-ncnn-vulkan`) and fonts via `RuntimeConfig` (`.env` / `config.yaml` / `PATH` / `fc-match`).
   - Advisory locks use `fcntl.flock` on POSIX (with conditional `msvcrt` fallback only when `os.name == "nt"` for local dev testing).
2. **Clean Agent JSON Contract**:
   - Every CLI subcommand supports `--json` (accepted before OR after the subcommand name).
   - Never print progress bars, spinners, or raw log lines to `stdout`. Logs go to `projects/<project_id>/runtime/op_agent.log` (or `stderr` when `--json` is omitted).
3. **Official MiniMax H3 Prompt Compliance & Single Source of Truth (SSoT)**:
   - All `Ref2VA` prompts MUST pass `validate_ref2va_prompt` (exact 6 sections: `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`; `<Video 1>` + ordered `<Picture 1..N>`; quoted visible text `"..."`; no `text_replacements:`).
   - All `I2VA` prompts MUST pass `validate_i2va_prompt` (exact alignment header + blank line + `integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`; concrete motion verbs; no `<Video 1>`).
   - All `FL2VA` prompts MUST pass `validate_fl2va_prompt` (exact dual-frame alignment line `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced; at X.XX seconds into the target video, <Picture 2> (from [Shot 1]) is fully referenced.` + blank line + the same 3 sections; concrete motion verbs; no `<Video 1>`).
   - **Prompt SSoT**: On-disk `projects/<id>/prompts/shot_XXX_<mode>.txt` is the single source of truth. `render` reads and strictly validates the prompt file without silently overwriting Host-Agent-authored prompts.
4. **Unified Image Backends (Host-Agent First) & Zero Aspect Distortion**:
   - Default image generation/editing priority is `host_agent -> gemini -> openai -> comfyui`.
   - Portrait normalization and keyframe sizing MUST use center cover-crop (`ImageOps.fit`), never stretched `resize`.
   - New costume variants stage into `_staging/<variant>/` with a QA review sheet and only promote into `character.json` upon `char approve-variant`.
5. **Single-GPU Utilization & Thermal Safety**:
   - Run `op-agent tune --project <id> --apply --json` to probe VRAM, GPU architecture, and ComfyUI node capabilities.
   - `render` groups shots by stage (`ref2va` -> `fl2va` -> `i2v_fallback` -> `passthrough`/`static_card`), keeps models resident between consecutive shots of the same stage (`unload_between_shots=False`), and overlaps CPU pre/post work with GPU rendering (`pipeline_overlap=True`), unloading only on stage switch, OOM, or thermal pause.
6. **Frame-Exact Audio-Locked Alignment & Anti-Garble Credits Policy**:
   - Preserve exact fractional frame rates (e.g. `24000/1001`) and zero frame drift across H3's `17k + 5` latent grid stretch/recover cycle; auto-split shots exceeding 362 frames during `slice`.
   - Extract and remux lossless stream-copied original audio; verify exact total frame counts and `audio_stream_sha256` on assembly, upscaling, external import, and credit overlay.
   - Under `text_policy: replace_overlay`, instruct H3 to cleanly **erase** old staff credits rather than diffuse garbled CJK text, then composite crisp vector RGBA credits post-upscale via `op-agent overlay-credits`.
7. **Lean Self-Healing QA State Machine**:
   - Adaptive 3–6 frame QA grids include programmatic `ssim_mean` (`copy_risk` when `>= 0.90`) and `black_frame_ratio`.
   - `ref2va` -> QA fail #1 (`< fallback_threshold`) -> mutate seed + patch on-disk prompt in-place with 1 surgical English contrast sentence (`retry_ref2va`).
   - Consecutive Ref2VA identity failures `>= fallback_threshold` (default `2`) -> default `fallback_policy="recommend"` transitions to `fallback_recommended` so the Host Agent chooses `fl2va` / `i2v_fallback` / `i2v_segments` (or switches directly when `recommended_fallback_mode` or `--fallback-policy auto_fl2va|auto_i2v` is provided).
   - `op-agent approve --project <id> --shot <id> --attempt <N>` locks any historical attempt.
   - Attempts `>= max_total_attempts` (default `4`) -> `needs_human`.

## Quick Verification Commands

```bash
# Run full unit + synthetic-FFmpeg CLI E2E test suite
python -m unittest discover -s tests -v

# Check character library & runtime health
python -m op_agent char list --json
python -m op_agent status --check-gpu --json
```

For full autonomous execution SOPs, read [SKILL.md](SKILL.md).
