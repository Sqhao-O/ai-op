"""Batch H3 prompt compilation (`compile-prompts`) and idempotent headless rendering (`render`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .auto_cast import expand_shot_selector
from .cast_library import CharacterLibrary, _generate_image_openai_edit
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    align_merged_cut_selection,
    build_qa_comparison_grid,
    build_still_clip,
    extract_frame_png,
    extract_shot_clip,
    mux_shot_audio,
    probe_video,
    recover_h3_frames,
    snap_h3_frames,
    stretch_for_h3,
    uniform_frame_selection,
)
from .gpu_guard import GPUGuard
from .i2v_fallback import render_i2v_fallback_shot
from .models import AttemptRecord, ShotUnit
from .prompt_compiler import FewShotLibrary, compile_shot_prompt
from .utils import file_lock, read_json, read_yaml, sha256_file, utc_now_iso, write_json
from .workflows import build_h3_ref2va_workflow, build_redraw_workflow

logger = logging.getLogger("op_agent.renderer")


def _cast_mapping_index(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["target_ref"]: m for m in plan.get("cast_mappings", []) if m.get("target_ref")}


def compile_project_prompts(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    use_llm: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compile and strictly validate H3 prompts for all active shots (`ref2va` and `i2v_fallback`)."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = _cast_mapping_index(plan)

    all_ids = [s["id"] for s in plan["shots"]]
    target_ids = set(expand_shot_selector(shots_selector, all_ids)) if shots_selector else set(all_ids)

    compiled: list[dict[str, Any]] = []
    skipped: list[str] = []

    for idx, raw_shot in enumerate(plan["shots"]):
        if raw_shot["id"] not in target_ids:
            continue
        shot = ShotUnit.from_dict(raw_shot)
        if shot.mode in ("passthrough", "static_card"):
            skipped.append(shot.id)
            continue

        prompt_file = paths.prompts_dir / f"shot_{shot.id}_{shot.mode}.txt"
        if prompt_file.is_file() and not overwrite and shot.status in ("prompt_ready", "approved"):
            skipped.append(shot.id)
            continue

        prompt, report, resolved_cast = compile_shot_prompt(
            cfg, lib, shot, cmap, few_shot, use_llm=use_llm
        )
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(prompt, encoding="utf-8")
        shot.prompt_path = str(prompt_file)
        if shot.status == "pending":
            shot.status = "prompt_ready"

        plan["shots"][idx] = shot.to_dict()
        compiled.append(
            {
                "shot_id": shot.id,
                "mode": shot.mode,
                "cast": [rc.ref for rc in resolved_cast],
                "prompt_path": str(prompt_file),
                "validation": report.to_dict(),
            }
        )

    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)

    return {
        "project_id": project_id,
        "compiled_count": len(compiled),
        "skipped_count": len(skipped),
        "few_shot_library_size": len(few_shot.examples),
        "compiled": compiled,
    }


def _render_ref2va_shot(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    lib: CharacterLibrary,
    cmap: dict[str, dict[str, Any]],
    few_shot: FewShotLibrary,
    fps_str: str,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    dry_run: bool,
) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    steps = int(render_cfg["steps"])

    # Always ensure prompt is compiled & strictly validated before hitting GPU
    prompt, validation, resolved_cast = compile_shot_prompt(cfg, lib, shot, cmap, few_shot, use_llm=False)
    prompt_path = attempt_dir / "prompt_ref2va.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    # Prepare stretched H3 reference video on 17k+5 grid
    model_frames = snap_h3_frames(shot.frames)
    shot.model_frames = model_frames
    ref_video = attempt_dir / f"reference_{model_frames}f.mp4"
    if not ref_video.is_file():
        stretch_for_h3(
            cfg,
            Path(project_spec["source_video"]),
            ref_video,
            shot.start_frame,
            shot.end_frame,
            model_frames,
            width,
            height,
        )

    prefix = f"op_agent/{project_spec['project_id']}/shot_{shot.id}/attempt_{attempt_no}_ref2va"
    wf = build_h3_ref2va_workflow(
        cfg=cfg,
        prompt=prompt,
        video_name=ref_video.name,
        ref_image_names=[rc.image_path.name for rc in resolved_cast],
        filename_prefix=prefix,
        width=width,
        height=height,
        length=model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
    )
    wf_path = write_json(attempt_dir / "workflow_ref2va.json", wf)

    if dry_run:
        return {
            "dry_run": True,
            "mode": "ref2va",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "seed": shot.current_seed,
            "model_frames": model_frames,
            "cast": [rc.ref for rc in resolved_cast],
            "prompt_path": str(prompt_path),
            "workflow_path": str(wf_path),
            "prompt_validation": validation.to_dict(),
        }

    if comfy_client is None:
        raise RuntimeError("ComfyUI client required for live Ref2VA rendering")

    # Stage video and character reference portraits in Picture order
    staged_video = comfy_client.upload_file(ref_video)
    staged_refs = [comfy_client.upload_file(rc.image_path) for rc in resolved_cast]
    live_wf = build_h3_ref2va_workflow(
        cfg=cfg,
        prompt=prompt,
        video_name=staged_video,
        ref_image_names=staged_refs,
        filename_prefix=prefix,
        width=width,
        height=height,
        length=model_frames,
        seed=shot.current_seed,
        steps=steps,
        sampler_name=render_cfg.get("sampler_name", "res_multistep"),
        scheduler=render_cfg.get("scheduler", "simple"),
    )
    write_json(wf_path, live_wf)

    raw_mp4 = attempt_dir / "raw_h3.mp4"
    if not raw_mp4.is_file():
        run_res = comfy_client.submit_and_wait(
            live_wf,
            gpu_guard=gpu_guard,
            submission_record_path=attempt_dir / "submission.json",
            poll_interval=cfg.gpu.poll_interval_sec,
            timeout=cfg.gpu.job_timeout_sec,
        )
        comfy_client.download_first_output(run_res, raw_mp4, extensions=(".mp4",))

    # Recover exact source frame count; for merged units auto-relocate drifted cuts via scene scores
    if shot.internal_cuts:
        edges = [0, *sorted(shot.internal_cuts), shot.frames]
        counts = [b - a for a, b in zip(edges, edges[1:])]
        planned_cuts = [round(c * (model_frames - 1) / max(1, shot.frames - 1)) for c in sorted(shot.internal_cuts)]
        selection, detected_cuts, _ = align_merged_cut_selection(cfg, raw_mp4, counts, planned_cuts, model_frames)
        write_json(
            attempt_dir / "detected_cuts.json",
            {"planned_model_cuts": planned_cuts, "detected_model_cuts": detected_cuts, "selection": selection},
        )
    else:
        selection = uniform_frame_selection(shot.frames, model_frames)

    aligned_mp4 = attempt_dir / "aligned.mp4"
    if not aligned_mp4.is_file():
        recover_h3_frames(cfg, raw_mp4, aligned_mp4, selection, fps_str, width=width, height=height)

    info = probe_video(cfg, aligned_mp4)
    if info.frames != shot.frames:
        raise RuntimeError(f"Aligned Ref2VA frame count mismatch for {shot.id}: expected {shot.frames}, got {info.frames}")

    write_json(
        attempt_dir / "timing.json",
        {
            "source_interval": [shot.start_frame, shot.end_frame],
            "target_frames": shot.frames,
            "model_frames": model_frames,
            "selection": selection,
        },
    )

    return {
        "dry_run": False,
        "mode": "ref2va",
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "seed": shot.current_seed,
        "model_frames": model_frames,
        "prompt_path": str(prompt_path),
        "workflow_path": str(wf_path),
        "raw_video_path": str(raw_mp4),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "completed_at": utc_now_iso(),
    }


def _render_static_card_shot(
    *,
    cfg: RuntimeConfig,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    fps_str: str,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    redraw_backend: str,
    dry_run: bool,
) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    width = int(project_spec["render"]["width"])
    height = int(project_spec["render"]["height"])
    source_clip = Path(shot.raw_clip_path)
    if not source_clip.is_file():
        extract_shot_clip(
            cfg, Path(project_spec["source_video"]), source_clip, shot.start_frame, shot.end_frame, fps_str, width=width, height=height
        )
    ref_frame = attempt_dir / "source_card_ref.png"
    if not ref_frame.is_file():
        extract_frame_png(cfg, source_clip, max(0, (shot.frames - 1) // 2), ref_frame)

    card_png = Path(shot.static_card_image) if shot.static_card_image else (attempt_dir / "static_card.png")
    prompt = shot.static_card_prompt or f"Redesign anime title/prop card from Image 1 cleanly. {shot.description_en}"

    if dry_run:
        return {
            "dry_run": True,
            "mode": "static_card",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "card_image": str(card_png),
            "prompt": prompt,
        }

    if not card_png.is_file():
        chosen = redraw_backend if redraw_backend != "auto" else ("openai" if cfg.llm.image_api_key else "comfyui")
        if chosen == "openai":
            _generate_image_openai_edit(
                api_base=cfg.llm.image_api_base,
                api_key=cfg.llm.image_api_key,
                model=cfg.llm.image_model,
                reference_images=[ref_frame],
                prompt=prompt,
                output_path=card_png,
                size="1536x1024",
                timeout=cfg.llm.timeout_sec,
            )
        elif chosen == "comfyui" and comfy_client is not None:
            staged = comfy_client.upload_file(ref_frame)
            wf = build_redraw_workflow(
                cfg=cfg,
                source_image_name=staged,
                ref_image_names=[staged],
                prompt=prompt,
                filename_prefix=f"op_agent/{project_spec['project_id']}/shot_{shot.id}/static_card",
                seed=shot.current_seed,
                width=width,
                height=height,
            )
            res = comfy_client.submit_and_wait(wf, gpu_guard=gpu_guard, poll_interval=cfg.gpu.poll_interval_sec)
            comfy_client.download_first_output(res, card_png, extensions=(".png", ".jpg", ".webp"))
        else:
            raise RuntimeError(f"Static card image missing for shot {shot.id} and no image generation backend available")

    aligned_mp4 = attempt_dir / "aligned.mp4"
    build_still_clip(cfg, card_png, aligned_mp4, shot.frames, fps_str, width, height)
    return {
        "dry_run": False,
        "mode": "static_card",
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "card_image": str(card_png),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "completed_at": utc_now_iso(),
    }


def render_project(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    redraw_backend: str = "auto",
) -> dict[str, Any]:
    """Render eligible shots with GPU guard, idempotent resume, and automatic 3-row QA comparison grid generation."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = _cast_mapping_index(plan)
    fps_str = str(plan["fps"])
    width = int(project_spec["render"]["width"])
    height = int(project_spec["render"]["height"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    all_ids = [s["id"] for s in plan["shots"]]
    target_ids = set(expand_shot_selector(shots_selector, all_ids)) if shots_selector else set(all_ids)

    comfy_client = None if dry_run else ComfyClient(cfg.comfy)
    gpu_guard = None if dry_run else GPUGuard(cfg.gpu, paths.runtime_dir)

    rendered_summary: list[dict[str, Any]] = []
    skipped: list[str] = []

    with file_lock(paths.runtime_dir / "worker.lock"):
        for idx, raw_shot in enumerate(plan["shots"]):
            if raw_shot["id"] not in target_ids:
                continue
            shot = ShotUnit.from_dict(raw_shot)

            # Idempotent resume: skip already approved or rendered shots unless forced / retrying
            if not force and not dry_run:
                if shot.status == "approved" and shot.approved_video and Path(shot.approved_video).is_file():
                    skipped.append(shot.id)
                    continue
                if shot.status == "rendered" and shot.attempts:
                    last_clip = Path(shot.attempts[-1].get("aligned_video_path", ""))
                    if last_clip.is_file():
                        skipped.append(shot.id)
                        continue
                if shot.status == "needs_human":
                    skipped.append(shot.id)
                    continue

            # Ensure source clip exists for passthrough and QA grid comparison
            source_clip = Path(shot.raw_clip_path) if shot.raw_clip_path else (paths.shots_raw_dir / f"shot_{shot.id}.mp4")
            shot.raw_clip_path = str(source_clip)
            if not source_clip.is_file():
                extract_shot_clip(
                    cfg, Path(project_spec["source_video"]), source_clip, shot.start_frame, shot.end_frame, fps_str, width=width, height=height, crf=14
                )

            attempt_no = len(shot.attempts) + 1
            attempt_dir = paths.renders_dir / f"shot_{shot.id}" / f"attempt_{attempt_no:02d}_{shot.mode}"

            if shot.mode == "passthrough":
                if dry_run:
                    rendered_summary.append({"shot_id": shot.id, "mode": "passthrough", "dry_run": True, "clip": str(source_clip)})
                    continue
                clip_sha = sha256_file(source_clip)
                shot.approved_attempt = 0
                shot.approved_video = str(source_clip)
                shot.approved_sha256 = clip_sha
                shot.status = "approved"
                plan["shots"][idx] = shot.to_dict()
                write_json(paths.shot_plan_json, plan)
                rendered_summary.append({"shot_id": shot.id, "mode": "passthrough", "status": "approved", "video": str(source_clip)})
                continue

            if shot.mode == "static_card":
                res = _render_static_card_shot(
                    cfg=cfg,
                    project_spec=project_spec,
                    shot=shot,
                    attempt_no=attempt_no,
                    attempt_dir=attempt_dir,
                    fps_str=fps_str,
                    comfy_client=comfy_client,
                    gpu_guard=gpu_guard,
                    redraw_backend=redraw_backend,
                    dry_run=dry_run,
                )
            elif shot.mode == "i2v_fallback":
                res = render_i2v_fallback_shot(
                    cfg=cfg,
                    paths=paths,
                    project_spec=project_spec,
                    shot=shot,
                    attempt_no=attempt_no,
                    attempt_dir=attempt_dir,
                    lib=lib,
                    cast_mapping_index=cmap,
                    fps_str=fps_str,
                    comfy_client=comfy_client,
                    gpu_guard=gpu_guard,
                    redraw_backend=redraw_backend,
                    dry_run=dry_run,
                )
            else:
                res = _render_ref2va_shot(
                    cfg=cfg,
                    paths=paths,
                    project_spec=project_spec,
                    shot=shot,
                    attempt_no=attempt_no,
                    attempt_dir=attempt_dir,
                    lib=lib,
                    cmap=cmap,
                    few_shot=few_shot,
                    fps_str=fps_str,
                    comfy_client=comfy_client,
                    gpu_guard=gpu_guard,
                    dry_run=dry_run,
                )

            if dry_run:
                rendered_summary.append(res)
                continue

            aligned_path = Path(res["aligned_video_path"])
            # Mux shot preview with original audio if available
            if audio_master and audio_master.is_file():
                mux_shot_audio(
                    cfg, aligned_path, audio_master, attempt_dir / "preview_with_audio.mp4", shot.start_seconds, shot.end_seconds
                )

            # Generate 3-row QA comparison grid (Source / AI Girl Portraits / Rendered Output)
            ref_pairs = [(f"<Picture {i}> {lib.resolve(ref).ref}", lib.resolve(ref).image_path) for i, ref in enumerate(shot.cast, 1)]
            qa_grid_path = paths.qa_grids_dir / f"shot_{shot.id}_attempt_{attempt_no:02d}.jpg"
            build_qa_comparison_grid(
                cfg,
                shot_id=shot.id,
                attempt_no=attempt_no,
                mode=shot.mode,
                source_clip=source_clip,
                rendered_clip=aligned_path,
                ref_images=ref_pairs,
                out_path=qa_grid_path,
            )

            rec = AttemptRecord(
                attempt_no=attempt_no,
                mode=shot.mode,
                seed=shot.current_seed,
                prompt_path=res.get("prompt_path", ""),
                workflow_path=res.get("workflow_path", ""),
                raw_video_path=res.get("raw_video_path", ""),
                aligned_video_path=str(aligned_path),
                aligned_video_sha256=res["aligned_video_sha256"],
                qa_grid_path=str(qa_grid_path),
                extra={k: v for k, v in res.items() if k in ("redrawn_keyframe", "card_image", "redraw_backend")},
                created_at=utc_now_iso(),
            )
            shot.attempts.append(rec.to_dict())
            shot.status = "rendered"
            plan["shots"][idx] = shot.to_dict()
            plan["updated_at"] = utc_now_iso()
            write_json(paths.shot_plan_json, plan)

            rendered_summary.append(
                {
                    "shot_id": shot.id,
                    "mode": shot.mode,
                    "attempt_no": attempt_no,
                    "status": shot.status,
                    "aligned_video": str(aligned_path),
                    "qa_grid": str(qa_grid_path),
                }
            )

    return {
        "project_id": project_id,
        "dry_run": dry_run,
        "processed_count": len(rendered_summary),
        "skipped_count": len(skipped),
        "shots": rendered_summary,
    }
