"""Generalized H3 Keyframe Fallback & FL2VA Engine (`i2v_fallback`, multi-segment I2V, and `fl2va`).

Supports:
1. Single-segment `i2v_fallback`: sharp source first frame -> Host-Agent/API/ComfyUI redraw -> I2VA prompt SSoT -> H3 I2V -> exact alignment (+ optional tail dissolve).
2. Multi-segment `i2v_fallback` (`shot.i2v_segments`): generalizes legacy 041_043 multi-beat I2V redraw + H3 concat + optional tail dissolve.
3. `fl2va` (First+Last Frame): sharp source first & last frames -> redraw both -> FL2VA prompt SSoT -> H3 `MiniMaxH3ImageToVideo(first_frame, last_frame)` -> exact uniform alignment.
"""

from __future__ import annotations

import logging
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

from .cast_library import CharacterLibrary, ResolvedCharacter
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    apply_tail_dissolve,
    extract_clear_frame,
    extract_frame_png,
    extract_shot_clip,
    probe_video,
    recover_h3_frames,
    run_cmd,
    snap_h3_frames,
    uniform_frame_selection,
)
from .gpu_guard import GPUGuard
from .image_backends import execute_image_task, normalize_image_aspect_ratio, resolve_image_backend
from .models import ShotUnit
from .prompt_compiler import (
    FewShotLibrary,
    compile_first_frame_redraw_prompt,
    compile_i2va_prompt,
    load_or_compile_prompt_ssot,
)
from .utils import sha256_file, utc_now_iso, write_json
from .workflows import build_h3_fl2va_workflow, build_h3_i2v_workflow, build_redraw_workflow

logger = logging.getLogger("op_agent.i2v_fallback")


def _resolve_source_descs(
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    cast_mapping_index: dict[str, dict[str, Any]],
) -> list[str]:
    src_descs: list[str] = []
    for idx, rc in enumerate(resolved_cast):
        if idx < len(shot.source_characters) and shot.source_characters[idx].strip():
            src_descs.append(shot.source_characters[idx].strip())
        elif rc.ref in cast_mapping_index:
            src_descs.append(cast_mapping_index[rc.ref].get("source_appearance_en", f"character #{idx + 1}"))
        else:
            src_descs.append(f"character #{idx + 1}")
    return src_descs


def _ensure_source_clip(
    cfg: RuntimeConfig,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    fps_str: str,
    width: int,
    height: int,
) -> Path:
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
    return source_clip


def _concat_segment_clips(
    cfg: RuntimeConfig,
    segment_paths: list[Path],
    out_path: Path,
    fps_str: str,
    expected_frames: int,
) -> Path:
    concat_txt = out_path.with_suffix(".concat.txt")
    lines = [f"file '{p.resolve().as_posix()}'" for p in segment_paths]
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_txt,
            "-r",
            fps_str,
            "-frames:v",
            expected_frames,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
    )
    info = probe_video(cfg, out_path)
    if info.frames != expected_frames:
        raise RuntimeError(f"Multi-segment I2V concat frame mismatch: expected {expected_frames}, got {info.frames}")
    return out_path


def render_fl2va_shot(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    lib: CharacterLibrary,
    cast_mapping_index: dict[str, dict[str, Any]],
    few_shot: FewShotLibrary,
    fps_str: str,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    redraw_backend: str = "auto",
    tuning: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute First+Last Frame (`fl2va`) H3 generation with Host-Agent-first keyframe redraw and prompt SSoT."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    steps = int(render_cfg["steps"])
    fps_float = float(Fraction(fps_str))
    text_policy = str(project_spec.get("text_policy", ""))

    model_frames = snap_h3_frames(shot.frames)
    shot.model_frames = model_frames
    source_clip = _ensure_source_clip(cfg, project_spec, shot, fps_str, width, height)

    # Extract sharpest non-black first and last keyframes from source clip
    src_first_png = attempt_dir / "source_first_frame.png"
    src_last_png = attempt_dir / "source_last_frame.png"
    if not src_first_png.is_file():
        extract_clear_frame(cfg, source_clip, src_first_png, which="first", window=min(5, shot.frames))
    if not src_last_png.is_file():
        extract_clear_frame(cfg, source_clip, src_last_png, which="last", window=min(5, shot.frames))

    # Load or scaffold FL2VA prompt (Single Source of Truth)
    fl2va_prompt, validation, resolved_cast, ssot_prompt_path, prompt_src = load_or_compile_prompt_ssot(
        cfg,
        paths,
        lib,
        shot,
        cast_mapping_index,
        few_shot,
        mode_override="fl2va",
        text_policy=text_policy,
        fps_float=fps_float,
    )
    attempt_prompt_path = attempt_dir / "prompt_fl2va.txt"
    attempt_prompt_path.write_text(fl2va_prompt, encoding="utf-8")

    src_descs = _resolve_source_descs(shot, resolved_cast, cast_mapping_index)
    first_redraw_prompt = compile_first_frame_redraw_prompt(
        shot, resolved_cast, src_descs, frame_role="first", text_policy=text_policy
    )
    last_redraw_prompt = compile_first_frame_redraw_prompt(
        shot, resolved_cast, src_descs, frame_role="last", text_policy=text_policy
    )
    (attempt_dir / "redraw_first_prompt.txt").write_text(first_redraw_prompt + "\n", encoding="utf-8")
    (attempt_dir / "redraw_last_prompt.txt").write_text(last_redraw_prompt + "\n", encoding="utf-8")

    redrawn_first = Path(shot.fl2va_first_frame) if shot.fl2va_first_frame else (attempt_dir / "redrawn_first_frame.png")
    redrawn_last = Path(shot.fl2va_last_frame) if shot.fl2va_last_frame else (attempt_dir / "redrawn_last_frame.png")
    chosen_redraw = resolve_image_backend(cfg, requested=redraw_backend, allow_host_agent=True)

    prefix_base = f"op_agent/{project_spec['project_id']}/shot_{shot.id}/attempt_{attempt_no}_fl2va"
    fl2va_wf = build_h3_fl2va_workflow(
        cfg=cfg,
        prompt=fl2va_prompt,
        first_frame_image_name=redrawn_first.name,
        last_frame_image_name=redrawn_last.name,
        filename_prefix=prefix_base,
        width=width,
        height=height,
        length=model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
        tuning=tuning,
    )
    wf_path = write_json(attempt_dir / "fl2va_workflow.json", fl2va_wf)

    if dry_run:
        return {
            "dry_run": True,
            "mode": "fl2va",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen_redraw,
            "source_first_frame": str(src_first_png),
            "source_last_frame": str(src_last_png),
            "target_first_frame": str(redrawn_first),
            "target_last_frame": str(redrawn_last),
            "prompt_path": str(ssot_prompt_path),
            "prompt_source": prompt_src,
            "workflow_path": str(wf_path),
            "prompt_validation": validation.to_dict(),
            "seed": shot.current_seed,
            "model_frames": model_frames,
        }

    # Execute first & last keyframe redraws via unified image backend (Host-Agent first!)
    pending_tasks: list[dict[str, Any]] = []
    for role, src_kf, dst_kf, rprompt, seed_off in (
        ("first", src_first_png, redrawn_first, first_redraw_prompt, 17),
        ("last", src_last_png, redrawn_last, last_redraw_prompt, 29),
    ):
        task_res = execute_image_task(
            cfg=cfg,
            task_id=f"shot_{shot.id}_a{attempt_no}_fl2va_{role}",
            purpose=f"fl2va_{role}_keyframe_redraw",
            prompt=rprompt,
            reference_images=[src_kf, *[rc.image_path for rc in resolved_cast]],
            output_path=dst_kf,
            task_manifest_path=paths.image_tasks_dir / f"shot_{shot.id}_fl2va_{role}.json",
            width=width,
            height=height,
            backend=chosen_redraw,
            allow_host_agent=True,
            reuse_existing=True,
            seed=shot.current_seed + seed_off,
            comfy_filename_prefix=f"{prefix_base}_redraw_{role}",
            comfy_client=comfy_client,
            extra_manifest_meta={"shot_id": shot.id, "role": role, "mode": "fl2va"},
        )
        if task_res["status"] == "pending_host_agent":
            pending_tasks.append(task_res)

    if pending_tasks:
        return {
            "dry_run": False,
            "status": "pending_host_agent",
            "mode": "fl2va",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen_redraw,
            "pending_image_tasks": pending_tasks,
            "prompt_path": str(ssot_prompt_path),
        }

    # Submit to ComfyUI MiniMax H3 FL2VA (stage="h3")
    if comfy_client is None:
        raise RuntimeError("ComfyUI client is required to run H3 FL2VA generation")
    comfy_client.ensure_stage("h3")
    staged_first = comfy_client.upload_file(redrawn_first)
    staged_last = comfy_client.upload_file(redrawn_last)
    live_wf = build_h3_fl2va_workflow(
        cfg=cfg,
        prompt=fl2va_prompt,
        first_frame_image_name=staged_first,
        last_frame_image_name=staged_last,
        filename_prefix=prefix_base,
        width=width,
        height=height,
        length=model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
        tuning=tuning,
    )
    write_json(wf_path, live_wf)

    raw_mp4 = attempt_dir / "raw_h3_fl2va.mp4"
    gpu_metrics: dict[str, Any] = {}
    if not raw_mp4.is_file():
        res_vid = comfy_client.submit_and_wait(
            live_wf,
            gpu_guard=gpu_guard,
            submission_record_path=attempt_dir / "fl2va_submission.json",
            poll_interval=cfg.gpu.poll_interval_sec,
            timeout=cfg.gpu.job_timeout_sec,
            stage="h3",
        )
        gpu_metrics = {
            "gpu_util_avg_pct": res_vid.gpu_util_avg_pct,
            "gpu_util_peak_pct": res_vid.gpu_util_peak_pct,
            "elapsed_sec": round(res_vid.elapsed_sec, 2),
        }
        comfy_client.download_first_output(res_vid, raw_mp4, extensions=(".mp4",))

    raw_info = probe_video(cfg, raw_mp4)
    selection = uniform_frame_selection(shot.frames, raw_info.frames)
    aligned_mp4 = attempt_dir / "aligned.mp4"
    recover_h3_frames(cfg, raw_mp4, aligned_mp4, selection, fps_str, width=width, height=height)
    aligned_info = probe_video(cfg, aligned_mp4)
    if aligned_info.frames != shot.frames:
        raise RuntimeError(f"FL2VA frame mismatch for {shot.id}: expected {shot.frames}, got {aligned_info.frames}")

    return {
        "dry_run": False,
        "status": "completed",
        "mode": "fl2va",
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "redraw_backend": chosen_redraw,
        "redrawn_first_frame": str(redrawn_first),
        "redrawn_last_frame": str(redrawn_last),
        "prompt_path": str(ssot_prompt_path),
        "prompt_source": prompt_src,
        "workflow_path": str(wf_path),
        "raw_video_path": str(raw_mp4),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "gpu_metrics": gpu_metrics,
        "seed": shot.current_seed,
        "completed_at": utc_now_iso(),
    }


def _render_multi_segment_i2v(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    source_clip: Path,
    resolved_cast: list[ResolvedCharacter],
    src_descs: list[str],
    fps_str: str,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    chosen_redraw: str,
    tuning: dict[str, Any] | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Execute generalized multi-segment I2V (like 041_043's multi-beat redraw + concat + optional tail dissolve)."""
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    steps = int(render_cfg["steps"])
    text_policy = str(project_spec.get("text_policy", ""))

    segments = shot.i2v_segments
    seg_reports: list[dict[str, Any]] = []
    pending_tasks: list[dict[str, Any]] = []
    seg_video_paths: list[Path] = []
    total_seg_frames = 0

    for seg_idx, seg in enumerate(segments, start=1):
        seg_start = int(seg["start_frame"])
        seg_end = int(seg["end_frame"])
        seg_frames = seg_end - seg_start
        if seg_frames <= 0:
            raise ValueError(f"Invalid i2v_segment #{seg_idx} for shot {shot.id}: {seg_start}..{seg_end}")
        total_seg_frames += seg_frames
        seg_dir = attempt_dir / f"seg_{seg_idx:02d}"
        seg_dir.mkdir(parents=True, exist_ok=True)
        seg_model_frames = snap_h3_frames(seg_frames)

        src_kf = seg_dir / "source_first_frame.png"
        if not src_kf.is_file():
            extract_frame_png(cfg, source_clip, max(0, min(shot.frames - 1, seg_start)), src_kf)

        seg_shot = ShotUnit.from_dict(shot.to_dict())
        seg_shot.frames = seg_frames
        seg_shot.model_frames = seg_model_frames
        if seg.get("description_en"):
            seg_shot.description_en = str(seg["description_en"])
        if seg.get("camera_motion_en"):
            seg_shot.camera_motion_en = str(seg["camera_motion_en"])

        redraw_prompt = compile_first_frame_redraw_prompt(
            seg_shot, resolved_cast, src_descs, frame_role="segment", text_policy=text_policy
        )
        (seg_dir / "redraw_prompt.txt").write_text(redraw_prompt + "\n", encoding="utf-8")

        if seg.get("prompt_path") and Path(seg["prompt_path"]).is_file():
            seg_prompt = Path(seg["prompt_path"]).read_text(encoding="utf-8-sig").strip() + "\n"
            from .prompt_validator import validate_i2va_prompt

            seg_val = validate_i2va_prompt(seg_prompt)
            if not seg_val.valid:
                raise ValueError(f"Segment {seg_idx} I2VA prompt invalid: {seg_val.errors}")
        else:
            seg_prompt, seg_val = compile_i2va_prompt(seg_shot, resolved_cast, text_policy=text_policy)
        seg_prompt_path = seg_dir / "prompt_i2va.txt"
        seg_prompt_path.write_text(seg_prompt, encoding="utf-8")

        redrawn_kf = Path(seg["first_frame"]) if seg.get("first_frame") else (seg_dir / "redrawn_first_frame.png")
        prefix = f"op_agent/{project_spec['project_id']}/shot_{shot.id}/attempt_{attempt_no}_seg_{seg_idx:02d}"
        seg_wf = build_h3_i2v_workflow(
            cfg=cfg,
            prompt=seg_prompt,
            first_frame_image_name=redrawn_kf.name,
            filename_prefix=prefix,
            width=width,
            height=height,
            length=seg_model_frames,
            seed=shot.current_seed + seg_idx * 31,
            steps=steps,
            sampler_name=render_cfg.get("sampler_name", "res_multistep"),
            scheduler=render_cfg.get("scheduler", "simple"),
            tuning=tuning,
        )
        seg_wf_path = write_json(seg_dir / "i2v_workflow.json", seg_wf)
        seg_reports.append(
            {
                "segment": seg_idx,
                "frames": seg_frames,
                "model_frames": seg_model_frames,
                "source_keyframe": str(src_kf),
                "target_keyframe": str(redrawn_kf),
                "prompt_path": str(seg_prompt_path),
                "workflow_path": str(seg_wf_path),
                "prompt_validation": seg_val.to_dict(),
            }
        )
        if dry_run:
            continue

        task_res = execute_image_task(
            cfg=cfg,
            task_id=f"shot_{shot.id}_a{attempt_no}_i2v_seg{seg_idx:02d}",
            purpose="i2v_segment_keyframe_redraw",
            prompt=redraw_prompt,
            reference_images=[src_kf, *[rc.image_path for rc in resolved_cast]],
            output_path=redrawn_kf,
            task_manifest_path=paths.image_tasks_dir / f"shot_{shot.id}_i2v_seg{seg_idx:02d}.json",
            width=width,
            height=height,
            backend=chosen_redraw,
            allow_host_agent=True,
            reuse_existing=True,
            seed=shot.current_seed + seg_idx * 31 + 17,
            comfy_filename_prefix=f"{prefix}_redraw",
            comfy_client=comfy_client,
            extra_manifest_meta={"shot_id": shot.id, "segment": seg_idx},
        )
        if task_res["status"] == "pending_host_agent":
            pending_tasks.append(task_res)

    if dry_run:
        return {
            "dry_run": True,
            "mode": "i2v_fallback",
            "multi_segment": True,
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen_redraw,
            "segments": seg_reports,
            "prompt_validation": {"valid": all(s["prompt_validation"]["valid"] for s in seg_reports)},
            "seed": shot.current_seed,
        }

    if pending_tasks:
        return {
            "dry_run": False,
            "status": "pending_host_agent",
            "mode": "i2v_fallback",
            "multi_segment": True,
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen_redraw,
            "pending_image_tasks": pending_tasks,
        }

    if comfy_client is None:
        raise RuntimeError("ComfyUI client is required for multi-segment I2V")
    comfy_client.ensure_stage("h3")

    for seg_idx, seg_rep in enumerate(seg_reports, start=1):
        seg_dir = attempt_dir / f"seg_{seg_idx:02d}"
        redrawn_kf = Path(seg_rep["target_keyframe"])
        staged_kf = comfy_client.upload_file(redrawn_kf)
        seg_prompt = Path(seg_rep["prompt_path"]).read_text(encoding="utf-8")
        prefix = f"op_agent/{project_spec['project_id']}/shot_{shot.id}/attempt_{attempt_no}_seg_{seg_idx:02d}"
        live_wf = build_h3_i2v_workflow(
            cfg=cfg,
            prompt=seg_prompt,
            first_frame_image_name=staged_kf,
            filename_prefix=prefix,
            width=width,
            height=height,
            length=int(seg_rep["model_frames"]),
            seed=shot.current_seed + seg_idx * 31,
            steps=steps,
            sampler_name=render_cfg.get("sampler_name", "res_multistep"),
            scheduler=render_cfg.get("scheduler", "simple"),
            tuning=tuning,
        )
        write_json(Path(seg_rep["workflow_path"]), live_wf)
        raw_seg = seg_dir / "raw_h3_i2v.mp4"
        if not raw_seg.is_file():
            res_vid = comfy_client.submit_and_wait(
                live_wf,
                gpu_guard=gpu_guard,
                submission_record_path=seg_dir / "i2v_submission.json",
                poll_interval=cfg.gpu.poll_interval_sec,
                timeout=cfg.gpu.job_timeout_sec,
                stage="h3",
            )
            comfy_client.download_first_output(res_vid, raw_seg, extensions=(".mp4",))

        raw_info = probe_video(cfg, raw_seg)
        seg_n = int(seg_rep["frames"])
        sel = list(range(seg_n)) if raw_info.frames >= seg_n else uniform_frame_selection(seg_n, raw_info.frames)
        aligned_seg = seg_dir / "aligned_seg.mp4"
        recover_h3_frames(cfg, raw_seg, aligned_seg, sel, fps_str, width=width, height=height)
        seg_video_paths.append(aligned_seg)

    concat_head = attempt_dir / "multi_seg_concat.mp4"
    _concat_segment_clips(cfg, seg_video_paths, concat_head, fps_str, total_seg_frames)

    aligned_mp4 = attempt_dir / "aligned.mp4"
    if shot.dissolve_tail:
        apply_tail_dissolve(
            cfg,
            concat_head,
            source_clip,
            aligned_mp4,
            total_frames=shot.frames,
            dissolve_start=int(shot.dissolve_tail["start_frame"]),
            dissolve_end=int(shot.dissolve_tail["end_frame"]),
            source_from=int(shot.dissolve_tail.get("source_from", shot.dissolve_tail["end_frame"])),
            fps_str=fps_str,
            work_dir=attempt_dir,
        )
    else:
        if total_seg_frames != shot.frames:
            raise RuntimeError(
                f"Multi-segment total frames ({total_seg_frames}) != shot.frames ({shot.frames}) without dissolve_tail"
            )
        shutil.copy2(concat_head, aligned_mp4)

    return {
        "dry_run": False,
        "status": "completed",
        "mode": "i2v_fallback",
        "multi_segment": True,
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "redraw_backend": chosen_redraw,
        "segments": seg_reports,
        "prompt_path": seg_reports[0]["prompt_path"],
        "workflow_path": seg_reports[0]["workflow_path"],
        "raw_video_path": str(concat_head),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "seed": shot.current_seed,
        "completed_at": utc_now_iso(),
    }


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
    few_shot: FewShotLibrary | None = None,
    fps_str: str,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    redraw_backend: str = "auto",  # auto | host_agent | gemini | openai | comfyui
    custom_first_frame: Path | None = None,
    tuning: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute single-segment or multi-segment `i2v_fallback` with Host-Agent-first redraw & prompt SSoT."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    steps = int(render_cfg["steps"])
    fps_float = float(Fraction(fps_str))
    text_policy = str(project_spec.get("text_policy", ""))

    resolved_cast: list[ResolvedCharacter] = [lib.resolve(ref) for ref in shot.cast]
    src_descs = _resolve_source_descs(shot, resolved_cast, cast_mapping_index)
    source_clip = _ensure_source_clip(cfg, project_spec, shot, fps_str, width, height)
    chosen_redraw = resolve_image_backend(cfg, requested=redraw_backend, allow_host_agent=True)

    # Multi-segment I2V path (generalized 041_043)
    if shot.i2v_segments:
        return _render_multi_segment_i2v(
            cfg=cfg,
            paths=paths,
            project_spec=project_spec,
            shot=shot,
            attempt_no=attempt_no,
            attempt_dir=attempt_dir,
            source_clip=source_clip,
            resolved_cast=resolved_cast,
            src_descs=src_descs,
            fps_str=fps_str,
            comfy_client=comfy_client,
            gpu_guard=gpu_guard,
            chosen_redraw=chosen_redraw,
            tuning=tuning,
            dry_run=dry_run,
        )

    # Single-segment I2V path
    source_kf_png = attempt_dir / "source_first_frame.png"
    if not source_kf_png.is_file():
        extract_clear_frame(cfg, source_clip, source_kf_png, which="first", window=min(5, shot.frames))

    redraw_prompt = compile_first_frame_redraw_prompt(
        shot, resolved_cast, src_descs, frame_role="first", text_policy=text_policy
    )
    redraw_prompt_path = attempt_dir / "redraw_prompt.txt"
    redraw_prompt_path.write_text(redraw_prompt + "\n", encoding="utf-8")

    fs_lib = few_shot or FewShotLibrary(cfg.prompts_fewshot_dir)
    i2va_prompt, validation, resolved_cast, ssot_prompt_path, prompt_src = load_or_compile_prompt_ssot(
        cfg,
        paths,
        lib,
        shot,
        cast_mapping_index,
        fs_lib,
        mode_override="i2v_fallback",
        text_policy=text_policy,
        fps_float=fps_float,
    )
    i2va_prompt_path = attempt_dir / "prompt_i2va.txt"
    i2va_prompt_path.write_text(i2va_prompt, encoding="utf-8")

    redrawn_kf_png = attempt_dir / "redrawn_first_frame.png"
    model_frames = snap_h3_frames(shot.frames)
    shot.model_frames = model_frames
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
        length=model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
        tuning=tuning,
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
            "prompt_path": str(ssot_prompt_path),
            "prompt_source": prompt_src,
            "workflow_path": str(i2v_wf_path),
            "prompt_validation": validation.to_dict(),
            "seed": shot.current_seed,
            "model_frames": model_frames,
        }

    # Live execution: Step 2 -> Redraw first frame via unified image backend (Host-Agent first)
    if custom_first_frame and custom_first_frame.is_file():
        normalize_image_aspect_ratio(custom_first_frame, redrawn_kf_png, width, height)
    else:
        task_res = execute_image_task(
            cfg=cfg,
            task_id=f"shot_{shot.id}_a{attempt_no}_i2v_first",
            purpose="i2v_first_frame_redraw",
            prompt=redraw_prompt,
            reference_images=[source_kf_png, *[rc.image_path for rc in resolved_cast]],
            output_path=redrawn_kf_png,
            task_manifest_path=paths.image_tasks_dir / f"shot_{shot.id}_i2v_first.json",
            width=width,
            height=height,
            backend=chosen_redraw,
            allow_host_agent=True,
            reuse_existing=True,
            seed=shot.current_seed + 17,
            comfy_filename_prefix=f"{prefix_base}_redraw",
            comfy_client=comfy_client,
            extra_manifest_meta={"shot_id": shot.id, "mode": "i2v_fallback"},
        )
        if task_res["status"] == "pending_host_agent":
            return {
                "dry_run": False,
                "status": "pending_host_agent",
                "mode": "i2v_fallback",
                "shot_id": shot.id,
                "attempt_no": attempt_no,
                "redraw_backend": chosen_redraw,
                "pending_image_tasks": [task_res],
                "prompt_path": str(ssot_prompt_path),
            }

    # Live execution: Step 3 -> ComfyUI H3 Image-to-Video (stage="h3")
    if comfy_client is None:
        raise RuntimeError("ComfyUI client is required to run H3 I2VA generation")
    comfy_client.ensure_stage("h3")
    staged_kf = comfy_client.upload_file(redrawn_kf_png)
    live_i2v_wf = build_h3_i2v_workflow(
        cfg=cfg,
        prompt=i2va_prompt,
        first_frame_image_name=staged_kf,
        filename_prefix=prefix_base,
        width=width,
        height=height,
        length=model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
        tuning=tuning,
    )
    write_json(i2v_wf_path, live_i2v_wf)

    raw_mp4 = attempt_dir / "raw_h3_i2v.mp4"
    gpu_metrics: dict[str, Any] = {}
    if not raw_mp4.is_file():
        res_vid = comfy_client.submit_and_wait(
            live_i2v_wf,
            gpu_guard=gpu_guard,
            submission_record_path=attempt_dir / "i2v_submission.json",
            poll_interval=cfg.gpu.poll_interval_sec,
            timeout=cfg.gpu.job_timeout_sec,
            stage="h3",
        )
        gpu_metrics = {
            "gpu_util_avg_pct": res_vid.gpu_util_avg_pct,
            "gpu_util_peak_pct": res_vid.gpu_util_peak_pct,
            "elapsed_sec": round(res_vid.elapsed_sec, 2),
        }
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
        "status": "completed",
        "mode": "i2v_fallback",
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "redraw_backend": chosen_redraw,
        "source_keyframe": str(source_kf_png),
        "redrawn_keyframe": str(redrawn_kf_png),
        "prompt_path": str(ssot_prompt_path),
        "prompt_source": prompt_src,
        "workflow_path": str(i2v_wf_path),
        "raw_video_path": str(raw_mp4),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "gpu_metrics": gpu_metrics,
        "seed": shot.current_seed,
        "completed_at": utc_now_iso(),
    }
