"""Generalized Ref2VA -> I2V First-Frame Redraw fallback mode (abstracted from legacy 041_043 experience).

Flow:
1. Extract clear source keyframe PNG from the shot.
2. Redraw the keyframe replacing original character(s) with target AI girl portrait(s) via Image Edit API or local ComfyUI workflow.
3. Compile & strictly validate the official 3-section MiniMax H3 I2VA prompt (NO <Video 1>).
4. Submit to ComfyUI `MiniMaxH3ImageToVideo` workflow (`workflows/h3_i2v_first_frame.json`).
5. Align exact shot frame count at source fractional FPS; optionally apply tail dissolve into original frames.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .cast_library import CharacterLibrary, ResolvedCharacter, _generate_image_openai_edit
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    apply_tail_dissolve,
    extract_frame_png,
    extract_shot_clip,
    probe_video,
    recover_h3_frames,
    uniform_frame_selection,
)
from .gpu_guard import GPUGuard
from .models import ShotUnit
from .prompt_compiler import compile_first_frame_redraw_prompt, compile_i2va_prompt
from .utils import sha256_file, utc_now_iso, write_json
from .workflows import build_h3_i2v_workflow, build_redraw_workflow

logger = logging.getLogger("op_agent.i2v_fallback")


def _select_clear_keyframe_index(shot: ShotUnit) -> int:
    # Prefer frame 0 (or frame 1 if shot is >= 6 frames to avoid fade-from-black transition edge)
    return 1 if shot.frames >= 6 else 0


def render_i2v_fallback_shot(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    lib: CharacterLibrary,
    cast_mapping_index: dict[str, dict[str, Any]],
    fps_str: str,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    redraw_backend: str = "auto",  # auto | openai | comfyui
    custom_first_frame: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the full generic `i2v_fallback` workflow for a difficult shot (supports `--dry-run`)."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    steps = int(render_cfg["steps"])

    resolved_cast: list[ResolvedCharacter] = [lib.resolve(ref) for ref in shot.cast]
    src_descs: list[str] = []
    for idx, rc in enumerate(resolved_cast):
        if idx < len(shot.source_characters) and shot.source_characters[idx].strip():
            src_descs.append(shot.source_characters[idx].strip())
        elif rc.ref in cast_mapping_index:
            src_descs.append(cast_mapping_index[rc.ref].get("source_appearance_en", f"character #{idx + 1}"))
        else:
            src_descs.append(f"character #{idx + 1}")

    # Step 1: Ensure source clip & extract keyframe
    source_clip = Path(shot.raw_clip_path)
    if not source_clip.is_file():
        extract_shot_clip(
            cfg,
            Path(project_spec["source_video"]),
            source_clip,
            shot.start_frame,
            shot.end_frame,
            fps_str,
            width=width,
            height=height,
            crf=14,
        )

    keyframe_idx = _select_clear_keyframe_index(shot)
    source_kf_png = attempt_dir / "source_first_frame.png"
    if not source_kf_png.is_file():
        extract_frame_png(cfg, source_clip, keyframe_idx, source_kf_png)

    # Step 2: Build first-frame redraw prompt & compile/validate official 3-section I2VA prompt
    redraw_prompt = compile_first_frame_redraw_prompt(shot, resolved_cast, src_descs)
    redraw_prompt_path = attempt_dir / "redraw_prompt.txt"
    redraw_prompt_path.write_text(redraw_prompt + "\n", encoding="utf-8")

    i2va_prompt, validation = compile_i2va_prompt(shot, resolved_cast)
    if not validation.valid:
        raise ValueError(f"Shot {shot.id} I2VA prompt failed strict validation: {validation.errors}")
    i2va_prompt_path = attempt_dir / "prompt_i2va.txt"
    i2va_prompt_path.write_text(i2va_prompt, encoding="utf-8")

    redrawn_kf_png = attempt_dir / "redrawn_first_frame.png"
    chosen_redraw = redraw_backend
    if chosen_redraw == "auto":
        chosen_redraw = "openai" if cfg.llm.image_api_key else "comfyui"

    prefix_base = f"op_agent/{project_spec['project_id']}/shot_{shot.id}/attempt_{attempt_no}_i2v"
    redraw_wf = build_redraw_workflow(
        cfg=cfg,
        source_image_name=source_kf_png.name,
        ref_image_names=[rc.image_path.name for rc in resolved_cast],
        prompt=redraw_prompt,
        filename_prefix=f"{prefix_base}_redraw",
        seed=shot.current_seed + 17,
        width=width,
        height=height,
    )
    i2v_wf = build_h3_i2v_workflow(
        cfg=cfg,
        prompt=i2va_prompt,
        first_frame_image_name=redrawn_kf_png.name,
        filename_prefix=prefix_base,
        width=width,
        height=height,
        length=shot.model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
    )
    redraw_wf_path = write_json(attempt_dir / "redraw_workflow.json", redraw_wf)
    i2v_wf_path = write_json(attempt_dir / "i2v_workflow.json", i2v_wf)

    if dry_run:
        return {
            "dry_run": True,
            "mode": "i2v_fallback",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen_redraw,
            "source_keyframe": str(source_kf_png),
            "redraw_prompt_path": str(redraw_prompt_path),
            "redraw_workflow_path": str(redraw_wf_path),
            "prompt_path": str(i2va_prompt_path),
            "workflow_path": str(i2v_wf_path),
            "prompt_validation": validation.to_dict(),
            "seed": shot.current_seed,
            "model_frames": shot.model_frames,
        }

    # Live execution: Step 2 -> Redraw first frame
    if custom_first_frame and custom_first_frame.is_file():
        import shutil

        shutil.copy2(custom_first_frame, redrawn_kf_png)
    elif not redrawn_kf_png.is_file():
        if chosen_redraw == "openai":
            _generate_image_openai_edit(
                api_base=cfg.llm.image_api_base,
                api_key=cfg.llm.image_api_key,
                model=cfg.llm.image_model,
                reference_images=[source_kf_png, *[rc.image_path for rc in resolved_cast]],
                prompt=redraw_prompt,
                output_path=redrawn_kf_png,
                size="1536x1024",
                timeout=cfg.llm.timeout_sec,
            )
        elif chosen_redraw == "comfyui":
            if comfy_client is None:
                raise RuntimeError("ComfyUI client is required for comfyui redraw backend")
            staged_src = comfy_client.upload_file(source_kf_png)
            staged_refs = [comfy_client.upload_file(rc.image_path) for rc in resolved_cast]
            live_redraw_wf = build_redraw_workflow(
                cfg=cfg,
                source_image_name=staged_src,
                ref_image_names=staged_refs,
                prompt=redraw_prompt,
                filename_prefix=f"{prefix_base}_redraw",
                seed=shot.current_seed + 17,
                width=width,
                height=height,
            )
            write_json(redraw_wf_path, live_redraw_wf)
            res_img = comfy_client.submit_and_wait(
                live_redraw_wf,
                gpu_guard=gpu_guard,
                submission_record_path=attempt_dir / "redraw_submission.json",
                poll_interval=cfg.gpu.poll_interval_sec,
                timeout=cfg.gpu.job_timeout_sec,
            )
            comfy_client.download_first_output(res_img, redrawn_kf_png, extensions=(".png", ".jpg", ".webp"))
        else:
            raise ValueError(f"Unsupported redraw backend: {chosen_redraw}")

    # Live execution: Step 3 -> ComfyUI H3 Image-to-Video
    if comfy_client is None:
        raise RuntimeError("ComfyUI client is required to run H3 I2VA generation")
    staged_kf = comfy_client.upload_file(redrawn_kf_png)
    live_i2v_wf = build_h3_i2v_workflow(
        cfg=cfg,
        prompt=i2va_prompt,
        first_frame_image_name=staged_kf,
        filename_prefix=prefix_base,
        width=width,
        height=height,
        length=shot.model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
    )
    write_json(i2v_wf_path, live_i2v_wf)

    raw_mp4 = attempt_dir / "raw_h3_i2v.mp4"
    if not raw_mp4.is_file():
        res_vid = comfy_client.submit_and_wait(
            live_i2v_wf,
            gpu_guard=gpu_guard,
            submission_record_path=attempt_dir / "i2v_submission.json",
            poll_interval=cfg.gpu.poll_interval_sec,
            timeout=cfg.gpu.job_timeout_sec,
        )
        comfy_client.download_first_output(res_vid, raw_mp4, extensions=(".mp4",))

    # Step 4: Exact frame alignment (plus optional tail dissolve back to source frames)
    aligned_mp4 = attempt_dir / "aligned.mp4"
    if shot.dissolve_tail:
        d_start = int(shot.dissolve_tail["start_frame"])
        d_end = int(shot.dissolve_tail["end_frame"])
        src_from = int(shot.dissolve_tail.get("source_from", d_end))
        head_frames = min(src_from + 1, shot.frames)
        head_sel = list(range(head_frames))
        head_mp4 = attempt_dir / "i2v_head.mp4"
        recover_h3_frames(cfg, raw_mp4, head_mp4, head_sel, fps_str, width=width, height=height)
        apply_tail_dissolve(
            cfg,
            head_mp4,
            source_clip,
            aligned_mp4,
            total_frames=shot.frames,
            dissolve_start=d_start,
            dissolve_end=d_end,
            source_from=src_from,
            fps_str=fps_str,
            work_dir=attempt_dir,
        )
    else:
        raw_info = probe_video(cfg, raw_mp4)
        # Keep natural pacing from frame 0 when H3 output >= shot.frames; otherwise uniformly resample
        if raw_info.frames >= shot.frames:
            selection = list(range(shot.frames))
        else:
            selection = uniform_frame_selection(shot.frames, raw_info.frames)
        recover_h3_frames(cfg, raw_mp4, aligned_mp4, selection, fps_str, width=width, height=height)

    aligned_info = probe_video(cfg, aligned_mp4)
    if aligned_info.frames != shot.frames:
        raise RuntimeError(f"I2V fallback frame mismatch for {shot.id}: expected {shot.frames}, got {aligned_info.frames}")

    return {
        "dry_run": False,
        "mode": "i2v_fallback",
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "redraw_backend": chosen_redraw,
        "source_keyframe": str(source_kf_png),
        "redrawn_keyframe": str(redrawn_kf_png),
        "prompt_path": str(i2va_prompt_path),
        "workflow_path": str(i2v_wf_path),
        "raw_video_path": str(raw_mp4),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "seed": shot.current_seed,
        "completed_at": utc_now_iso(),
    }
