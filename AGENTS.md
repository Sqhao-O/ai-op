# AGENTS.md — Repository Engineering & Autonomous Agent Guide

This repository implements an **Agent-First, Headless Linux GPU Server, Cross-Anime Reusable "Anime OP -> AI Girl" Production Pipeline (`op_agent`)**, evolved from `lshhhhhhh/ai-school-op`.

## Repository Layout

| Path | Role |
|---|---|
| `op_agent/` | Core cross-platform Python package (Linux-first, zero Windows hardcoding) & `op-agent` CLI |
| `library/characters/<char_id>/` | Dual-layer reusable character asset library (`character.json` + `variants/<variant>.png`), addressed via `char_id@variant` |
| `skills/h3-prompt-writing/` | Bundled official MiniMax H3 prompt-writing specification (`SKILL.md`, `references/base-en.txt`, `references/ref-en.txt`) |
| `prompts/` | 59 validated Few-Shot golden H3 prompts + `index.csv` (read-only reference library) |
| `workflows/` | Parameterized ComfyUI API templates (`h3_ref2va_video_edit.json`, `h3_i2v_first_frame.json`, `first_frame_redraw.json`, `seedvr2_upscale.json`) |
| `projects/<project_id>/` | Isolated per-anime workspaces (`project.yaml`, `shot_plan.json`, `shots_raw/`, `prompts/`, `renders/`, `qa_grids/`, `output/`, `runtime/`) |
| `scripts/migrate_cast_to_library.py` | Idempotent one-shot migration tool converting legacy `cast/` + `data/full_plan.json` -> `library/characters/` (`@school`) |
| `cast/`, `data/`, `docs/` | Preserved original Makeine cast portraits, reference plan, and production lessons (`docs/01`–`04`, `docs/architecture-migration.md`) |
| `tests/` | Automated unit tests + synthetic-FFmpeg end-to-end `--dry-run` verification suite |

## Mandatory Coding & Agent Invariants

1. **Headless Linux First**:
   - NEVER hardcode `C:\Program Files\ffmpeg\bin`, Windows font paths, or project-specific directories like `assets/anime_op/school_full_op_v1/`.
   - Always resolve binaries (`ffmpeg`, `ffprobe`, `realcugan-ncnn-vulkan`) and fonts via `RuntimeConfig` (`.env` / `config.yaml` / `PATH` / `fc-match`).
   - Advisory locks use `fcntl.flock` on POSIX (with conditional `msvcrt` fallback only when `os.name == "nt"` for local dev testing).
2. **Clean Agent JSON Contract**:
   - Every CLI subcommand supports `--json` (accepted before OR after the subcommand name).
   - Never print progress bars, spinners, or raw log lines to `stdout`. Logs go to `projects/<project_id>/runtime/op_agent.log` (or `stderr` when `--json` is omitted).
3. **Official MiniMax H3 Prompt Compliance**:
   - All `Ref2VA` prompts MUST pass `validate_ref2va_prompt` (exact 6 sections: `subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`; `<Video 1>` + ordered `<Picture 1..N>`; quoted visible text `"..."`; no `text_replacements:`).
   - All `I2VA` prompts MUST pass `validate_i2va_prompt` (exact alignment header + blank line + `integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`; concrete motion verbs; no `<Video 1>`).
4. **Frame-Exact Audio-Locked Alignment**:
   - Preserve exact fractional frame rates (e.g. `24000/1001`) and zero frame drift across H3's `17k + 5` latent grid stretch/recover cycle.
   - Verify exact total frame counts and `audio_stream_sha256` on assembly and upscaling.
5. **Self-Healing QA State Machine**:
   - `ref2va` -> QA fail #1 (`< fallback_threshold`) -> mutate seed + append 1 surgical English contrast sentence (`retry_ref2va`).
   - Consecutive Ref2VA identity failures `>= fallback_threshold` (default `2`) -> automatic downgrade to `i2v_fallback` (keyframe extract -> redraw -> validated I2VA -> optional tail dissolve -> exact frame alignment).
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
