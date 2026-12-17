"""Batch H3 prompt compilation (`compile-prompts`) and GPU-overlapped headless rendering (`render`)."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from .auto_cast import expand_shot_selector
from .cast_library import CharacterLibrary
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    align_merged_cut_selection,
    build_qa_comparison_grid,
    build_still_clip,
    compute_black_frame_ratio,
    compute_clip_ssim,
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
from .i2v_fallback import render_fl2va_shot, render_i2v_fallback_shot
from .image_backends import execute_image_task, resolve_image_backend
from .models import AttemptRecord, ShotUnit
from .prompt_compiler import FewShotLibrary, compile_shot_prompt, load_or_compile_prompt_ssot
from .utils import file_lock, read_json, read_yaml, sha256_file, utc_now_iso, write_json
from .workflows import build_h3_ref2va_workflow

logger = logging.getLogger("op_agent.renderer")


def _cast_mapping_index(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["target_ref"]: m for m in plan.get("cast_mappings", []) if m.get("target_ref")}


def _load_project_tuning(paths: ProjectPaths, project_spec: dict[str, Any]) -> dict[str, Any]:
    render_tuning = project_spec.get("render", {}).get("tuning")
    if isinstance(render_tuning, dict) and render_tuning:
        return dict(render_tuning)
    if paths.gpu_tuning_json.is_file():
        try:
            data = read_json(paths.gpu_tuning_json)
            rec = data.get("recommended_render") or data.get("recommendations")
            if isinstance(rec, dict):
                return dict(rec)
        except Exception:
            pass
    return {}


def _resolve_extra_ref_images(lib: CharacterLibrary, shot: ShotUnit) -> list[tuple[str, Path]]:
    """Resolve optional auxiliary angle/detail refs (`char@variant:angle` or file paths)."""
    extras: list[tuple[str, Path]] = []
    for spec in shot.extra_refs:
        cleaned = str(spec).strip()
        if not cleaned:
            continue
        direct = Path(cleaned)
        if direct.is_file():
            extras.append((direct.name, direct.resolve()))
            continue
        resolved, img_path, angle = lib.resolve_image_ref(cleaned)
        label = f"{resolved.ref}:{angle}" if angle else resolved.ref
        extras.append((label, img_path))
    return extras


def compile_project_prompts(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    use_llm: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compile and strictly validate H3 prompts for all active shots (`ref2va`, `fl2va`, `i2v_fallback`)."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = _cast_mapping_index(plan)
    fps_float = float(Fraction(str(plan["fps"])))
    text_policy = str(plan.get("text_policy") or project_spec.get("text_policy") or "ncop_skip")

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
        if prompt_file.is_file() and not overwrite:
            # Respect existing on-disk prompt files as Single Source of Truth unless --overwrite is explicit
            if shot.prompt_source in ("host_agent", "manual") or shot.status in ("prompt_ready", "approved"):
                skipped.append(shot.id)
                continue

        extra_refs = _resolve_extra_ref_images(lib, shot) if shot.mode == "ref2va" else []
        prompt, report, resolved_cast = compile_shot_prompt(
            cfg,
            lib,
            shot,
            cmap,
            few_shot,
            use_llm=use_llm,
            text_policy=text_policy,
            fps_float=fps_float,
            extra_ref_count=len(extra_refs),
        )
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(prompt, encoding="utf-8")
        shot.prompt_path = str(prompt_file)
        shot.prompt_source = "vlm" if use_llm else "template"
        if shot.status == "pending":
            shot.status = "prompt_ready"

        plan["shots"][idx] = shot.to_dict()
        compiled.append(
            {
                "shot_id": shot.id,
                "mode": shot.mode,
                "cast": [rc.ref for rc in resolved_cast],
                "extra_refs": [lbl for lbl, _ in extra_refs],
                "prompt_path": str(prompt_file),
                "prompt_source": shot.prompt_source,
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


def _prepare_ref2va_inputs(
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
    fps_float: float,
    comfy_client: ComfyClient | None,
    dry_run: bool,
) -> dict[str, Any]:
    """CPU/IO prep stage (prompt SSoT load + H3 17k+5 stretch + ComfyUI upload); safe to run in background overlap thread."""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    text_policy = str(project_spec.get("text_policy", ""))

    extra_refs = _resolve_extra_ref_images(lib, shot)
    prompt, validation, resolved_cast, ssot_prompt_path, prompt_src = load_or_compile_prompt_ssot(
        cfg,
        paths,
        lib,
        shot,
        cmap,
        few_shot,
        mode_override="ref2va",
        text_policy=text_policy,
        fps_float=fps_float,
        extra_ref_count=len(extra_refs),
    )
    attempt_prompt_path = attempt_dir / "prompt_ref2va.txt"
    attempt_prompt_path.write_text(prompt, encoding="utf-8")

    all_ref_paths: list[Path] = [rc.image_path for rc in resolved_cast] + [ep for _, ep in extra_refs]
    if len(all_ref_paths) > 9:
        raise ValueError(
            f"Shot {shot.id} binds {len(all_ref_paths)} total reference images (cast + extra_refs), exceeding H3 max 9."
        )

    model_frames = snap_h3_frames(shot.frames)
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

    staged_video = ref_video.name
    staged_refs = [p.name for p in all_ref_paths]
    if not dry_run and comfy_client is not None:
        staged_video = comfy_client.upload_file(ref_video)
        staged_refs = [comfy_client.upload_file(p) for p in all_ref_paths]

    return {
        "prompt": prompt,
        "validation": validation,
        "resolved_cast": resolved_cast,
        "extra_refs": extra_refs,
        "ssot_prompt_path": ssot_prompt_path,
        "attempt_prompt_path": attempt_prompt_path,
        "prompt_source": prompt_src,
        "model_frames": model_frames,
        "ref_video": ref_video,
        "staged_video": staged_video,
        "staged_refs": staged_refs,
    }


def _finalize_rendered_shot_cpu(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    source_clip: Path,
    aligned_path: Path,
    ref_pairs: list[tuple[str, Path]],
    audio_master: Path | None,
    gpu_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CPU post-processing (audio preview mux + SSIM/black-frame pre-checks + adaptive QA grid); safe to run overlapped."""
    if audio_master and audio_master.is_file():
        mux_shot_audio(
            cfg, aligned_path, audio_master, attempt_dir / "preview_with_audio.mp4", shot.start_seconds, shot.end_seconds
        )

    ssim_metrics = compute_clip_ssim(cfg, source_clip, aligned_path)
    black_metrics = compute_black_frame_ratio(cfg, aligned_path)
    metrics: dict[str, Any] = {
        **ssim_metrics,
        **black_metrics,
        **(gpu_metrics or {}),
    }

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
        internal_cuts=shot.internal_cuts or None,
        metrics=metrics,
    )
    return {
        "qa_grid_path": str(qa_grid_path),
        "metrics": metrics,
        "aligned_video_sha256": sha256_file(aligned_path),
    }


def _recover_ref2va_cpu(
    *,
    cfg: RuntimeConfig,
    shot: ShotUnit,
    attempt_dir: Path,
    raw_mp4: Path,
    model_frames: int,
    fps_str: str,
    width: int,
    height: int,
) -> Path:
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
    return aligned_mp4


def _render_static_card_shot(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    shot: ShotUnit,
    attempt_no: int,
    attempt_dir: Path,
    fps_str: str,
    comfy_client: ComfyClient | None,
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
    chosen = resolve_image_backend(cfg, requested=redraw_backend, allow_host_agent=True)

    if dry_run:
        return {
            "dry_run": True,
            "mode": "static_card",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen,
            "card_image": str(card_png),
            "prompt": prompt,
        }

    task_res = execute_image_task(
        cfg=cfg,
        task_id=f"shot_{shot.id}_a{attempt_no}_static_card",
        purpose="static_title_or_prop_card",
        prompt=prompt,
        reference_images=[ref_frame],
        output_path=card_png,
        task_manifest_path=paths.image_tasks_dir / f"shot_{shot.id}_static_card.json",
        width=width,
        height=height,
        backend=chosen,
        allow_host_agent=True,
        reuse_existing=True,
        seed=shot.current_seed,
        comfy_filename_prefix=f"op_agent/{project_spec['project_id']}/shot_{shot.id}/static_card",
        comfy_client=comfy_client,
        extra_manifest_meta={"shot_id": shot.id, "mode": "static_card"},
    )
    if task_res["status"] == "pending_host_agent":
        return {
            "dry_run": False,
            "status": "pending_host_agent",
            "mode": "static_card",
            "shot_id": shot.id,
            "attempt_no": attempt_no,
            "redraw_backend": chosen,
            "pending_image_tasks": [task_res],
        }

    shot.static_card_image = str(card_png.resolve())
    aligned_mp4 = attempt_dir / "aligned.mp4"
    build_still_clip(cfg, card_png, aligned_mp4, shot.frames, fps_str, width, height)
    return {
        "dry_run": False,
        "status": "completed",
        "mode": "static_card",
        "shot_id": shot.id,
        "attempt_no": attempt_no,
        "redraw_backend": chosen,
        "card_image": str(card_png),
        "aligned_video_path": str(aligned_mp4),
        "aligned_video_sha256": sha256_file(aligned_mp4),
        "completed_at": utc_now_iso(),
    }


def _stage_sort_key(mode: str) -> int:
    """Group consecutive H3 shots together so single-GPU VRAM residency stays hot without stage thrashing."""
    return {
        "passthrough": 0,
        "static_card": 1,
        "ref2va": 2,
        "fl2va": 3,
        "i2v_fallback": 4,
    }.get(mode, 5)


def render_project(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    redraw_backend: str = "auto",
) -> dict[str, Any]:
    """Render eligible shots with stage grouping, CPU-GPU overlap, Prompt SSoT, and programmatic QA pre-checks."""
    paths = ProjectPaths.for_project(cfg, project_id)
    paths.ensure_dirs()
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = _cast_mapping_index(plan)
    fps_str = str(plan["fps"])
    fps_float = float(Fraction(fps_str))
    render_cfg = project_spec["render"]
    width = int(render_cfg["width"])
    height = int(render_cfg["height"])
    steps = int(render_cfg["steps"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None
    tuning = _load_project_tuning(paths, project_spec)

    all_ids = [s["id"] for s in plan["shots"]]
    target_ids = set(expand_shot_selector(shots_selector, all_ids)) if shots_selector else set(all_ids)

    comfy_client = None if dry_run else ComfyClient(cfg.comfy)
    gpu_guard = None if dry_run else GPUGuard(cfg.gpu, paths.runtime_dir)

    rendered_summary: list[dict[str, Any]] = []
    pending_host_tasks: list[dict[str, Any]] = []
    skipped: list[str] = []

    with file_lock(paths.runtime_dir / "worker.lock"):
        # Build ordered work queue grouped by model stage (passthrough -> static_card -> ref2va -> fl2va -> i2v_fallback)
        queue: list[tuple[int, ShotUnit]] = []
        for idx, raw_shot in enumerate(plan["shots"]):
            if raw_shot["id"] not in target_ids:
                continue
            shot = ShotUnit.from_dict(raw_shot)
            if not force and not dry_run:
                if shot.status == "approved" and shot.approved_video and Path(shot.approved_video).is_file():
                    skipped.append(shot.id)
                    continue
                if shot.status == "rendered" and shot.attempts:
                    last_clip = Path(shot.attempts[-1].get("aligned_video_path", ""))
                    if last_clip.is_file():
                        skipped.append(shot.id)
                        continue
                if shot.status in ("needs_human", "fallback_recommended"):
                    skipped.append(shot.id)
                    continue
            queue.append((idx, shot))

        if not dry_run:
            queue.sort(key=lambda item: (_stage_sort_key(item[1].mode), item[0]))

        use_overlap = (not dry_run) and bool(cfg.comfy.pipeline_overlap)
        prep_pool = ThreadPoolExecutor(max_workers=1) if use_overlap else None
        post_pool = ThreadPoolExecutor(max_workers=1) if use_overlap else None
        inflight_prep: dict[str, Future[dict[str, Any]]] = {}
        inflight_post: list[tuple[int, ShotUnit, int, dict[str, Any], Future[dict[str, Any]]]] = []

        def _flush_completed_post(wait_all: bool = False) -> None:
            nonlocal inflight_post
            still_running = []
            for p_idx, p_shot, p_att, p_res, fut in inflight_post:
                if wait_all or fut.done():
                    post_out = fut.result()
                    rec = AttemptRecord(
                        attempt_no=p_att,
                        mode=p_shot.mode,
                        seed=p_shot.current_seed,
                        prompt_path=p_res.get("prompt_path", ""),
                        workflow_path=p_res.get("workflow_path", ""),
                        raw_video_path=p_res.get("raw_video_path", ""),
                        aligned_video_path=post_out["aligned_video_path"],
                        aligned_video_sha256=post_out["aligned_video_sha256"],
                        qa_grid_path=post_out["qa_grid_path"],
                        metrics=post_out["metrics"],
                        extra={
                            k: v
                            for k, v in p_res.items()
                            if k in ("redrawn_keyframe", "redrawn_first_frame", "redrawn_last_frame", "card_image", "redraw_backend", "prompt_source")
                        },
                        created_at=utc_now_iso(),
                    )
                    p_shot.attempts.append(rec.to_dict())
                    p_shot.status = "rendered"
                    plan["shots"][p_idx] = p_shot.to_dict()
                    plan["updated_at"] = utc_now_iso()
                    write_json(paths.shot_plan_json, plan)
                    rendered_summary.append(
                        {
                            "shot_id": p_shot.id,
                            "mode": p_shot.mode,
                            "attempt_no": p_att,
                            "status": p_shot.status,
                            "aligned_video": post_out["aligned_video_path"],
                            "qa_grid": post_out["qa_grid_path"],
                            "metrics": post_out["metrics"],
                        }
                    )
                else:
                    still_running.append((p_idx, p_shot, p_att, p_res, fut))
            inflight_post = still_running

        try:
            for q_pos, (idx, shot) in enumerate(queue):
                _flush_completed_post(wait_all=False)

                source_clip = Path(shot.raw_clip_path) if shot.raw_clip_path else (paths.shots_raw_dir / f"shot_{shot.id}.mp4")
                shot.raw_clip_path = str(source_clip)
                if not source_clip.is_file():
                    extract_shot_clip(
                        cfg, Path(project_spec["source_video"]), source_clip, shot.start_frame, shot.end_frame, fps_str, width=width, height=height, crf=14
                    )

                attempt_no = len(shot.attempts) + 1
                attempt_dir = paths.renders_dir / f"shot_{shot.id}" / f"attempt_{attempt_no:02d}_{shot.mode}"

                # 1. Passthrough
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

                # 2. Static card
                if shot.mode == "static_card":
                    res = _render_static_card_shot(
                        cfg=cfg,
                        paths=paths,
                        project_spec=project_spec,
                        shot=shot,
                        attempt_no=attempt_no,
                        attempt_dir=attempt_dir,
                        fps_str=fps_str,
                        comfy_client=comfy_client,
                        redraw_backend=redraw_backend,
                        dry_run=dry_run,
                    )
                    if dry_run:
                        rendered_summary.append(res)
                        continue
                    if res.get("status") == "pending_host_agent":
                        pending_host_tasks.append(res)
                        continue
                    ref_pairs: list[tuple[str, Path]] = []
                    post = _finalize_rendered_shot_cpu(
                        cfg=cfg,
                        paths=paths,
                        shot=shot,
                        attempt_no=attempt_no,
                        attempt_dir=attempt_dir,
                        source_clip=source_clip,
                        aligned_path=Path(res["aligned_video_path"]),
                        ref_pairs=ref_pairs,
                        audio_master=audio_master,
                    )
                    rec = AttemptRecord(
                        attempt_no=attempt_no,
                        mode=shot.mode,
                        seed=shot.current_seed,
                        aligned_video_path=res["aligned_video_path"],
                        aligned_video_sha256=post["aligned_video_sha256"],
                        qa_grid_path=post["qa_grid_path"],
                        metrics=post["metrics"],
                        extra={"card_image": res.get("card_image", ""), "redraw_backend": res.get("redraw_backend", "")},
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
                            "aligned_video": res["aligned_video_path"],
                            "qa_grid": post["qa_grid_path"],
                            "metrics": post["metrics"],
                        }
                    )
                    continue

                # 3. FL2VA (First+Last Frame) or I2V Fallback
                if shot.mode in ("fl2va", "i2v_fallback"):
                    if shot.mode == "fl2va":
                        res = render_fl2va_shot(
                            cfg=cfg,
                            paths=paths,
                            project_spec=project_spec,
                            shot=shot,
                            attempt_no=attempt_no,
                            attempt_dir=attempt_dir,
                            lib=lib,
                            cast_mapping_index=cmap,
                            few_shot=few_shot,
                            fps_str=fps_str,
                            comfy_client=comfy_client,
                            gpu_guard=gpu_guard,
                            redraw_backend=redraw_backend,
                            tuning=tuning,
                            dry_run=dry_run,
                        )
                    else:
                        res = render_i2v_fallback_shot(
                            cfg=cfg,
                            paths=paths,
                            project_spec=project_spec,
                            shot=shot,
                            attempt_no=attempt_no,
                            attempt_dir=attempt_dir,
                            lib=lib,
                            cast_mapping_index=cmap,
                            few_shot=few_shot,
                            fps_str=fps_str,
                            comfy_client=comfy_client,
                            gpu_guard=gpu_guard,
                            redraw_backend=redraw_backend,
                            tuning=tuning,
                            dry_run=dry_run,
                        )
                    if dry_run:
                        rendered_summary.append(res)
                        continue
                    if res.get("status") == "pending_host_agent":
                        pending_host_tasks.append(res)
                        continue
                    ref_pairs = [(f"<Picture {i}> {lib.resolve(ref).ref}", lib.resolve(ref).image_path) for i, ref in enumerate(shot.cast, 1)]
                    aligned_p = Path(res["aligned_video_path"])
                    if post_pool is not None:
                        def _post_keyframe_job(
                            _shot=shot,
                            _att=attempt_no,
                            _dir=attempt_dir,
                            _src=source_clip,
                            _al=aligned_p,
                            _refs=ref_pairs,
                            _gm=res.get("gpu_metrics"),
                        ) -> dict[str, Any]:
                            out = _finalize_rendered_shot_cpu(
                                cfg=cfg,
                                paths=paths,
                                shot=_shot,
                                attempt_no=_att,
                                attempt_dir=_dir,
                                source_clip=_src,
                                aligned_path=_al,
                                ref_pairs=_refs,
                                audio_master=audio_master,
                                gpu_metrics=_gm,
                            )
                            out["aligned_video_path"] = str(_al)
                            return out

                        inflight_post.append((idx, shot, attempt_no, res, post_pool.submit(_post_keyframe_job)))
                    else:
                        post = _finalize_rendered_shot_cpu(
                            cfg=cfg,
                            paths=paths,
                            shot=shot,
                            attempt_no=attempt_no,
                            attempt_dir=attempt_dir,
                            source_clip=source_clip,
                            aligned_path=aligned_p,
                            ref_pairs=ref_pairs,
                            audio_master=audio_master,
                            gpu_metrics=res.get("gpu_metrics"),
                        )
                        rec = AttemptRecord(
                            attempt_no=attempt_no,
                            mode=shot.mode,
                            seed=shot.current_seed,
                            prompt_path=res.get("prompt_path", ""),
                            workflow_path=res.get("workflow_path", ""),
                            raw_video_path=res.get("raw_video_path", ""),
                            aligned_video_path=str(aligned_p),
                            aligned_video_sha256=post["aligned_video_sha256"],
                            qa_grid_path=post["qa_grid_path"],
                            metrics=post["metrics"],
                            extra={k: v for k, v in res.items() if k in ("redrawn_keyframe", "redrawn_first_frame", "redrawn_last_frame", "redraw_backend", "prompt_source")},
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
                                "aligned_video": str(aligned_p),
                                "qa_grid": post["qa_grid_path"],
                                "metrics": post["metrics"],
                            }
                        )
                    continue

                # 4. Ref2VA (with CPU-GPU pre-stretch/upload overlap & post-processing overlap)
                if shot.id in inflight_prep:
                    prep = inflight_prep.pop(shot.id).result()
                else:
                    prep = _prepare_ref2va_inputs(
                        cfg=cfg,
                        paths=paths,
                        project_spec=project_spec,
                        shot=shot,
                        attempt_no=attempt_no,
                        attempt_dir=attempt_dir,
                        lib=lib,
                        cmap=cmap,
                        few_shot=few_shot,
                        fps_float=fps_float,
                        comfy_client=comfy_client,
                        dry_run=dry_run,
                    )

                shot.model_frames = int(prep["model_frames"])
                prefix = f"op_agent/{project_spec['project_id']}/shot_{shot.id}/attempt_{attempt_no}_ref2va"
                wf = build_h3_ref2va_workflow(
                    cfg=cfg,
                    prompt=prep["prompt"],
                    video_name=prep["staged_video"],
                    ref_image_names=prep["staged_refs"],
                    filename_prefix=prefix,
                    width=width,
                    height=height,
                    length=shot.model_frames,
                    seed=shot.current_seed,
                    steps=steps,
                    sampler_name=render_cfg.get("sampler_name", "res_multistep"),
                    scheduler=render_cfg.get("scheduler", "simple"),
                    tuning=tuning,
                )
                wf_path = write_json(attempt_dir / "workflow_ref2va.json", wf)

                if dry_run:
                    rendered_summary.append(
                        {
                            "dry_run": True,
                            "mode": "ref2va",
                            "shot_id": shot.id,
                            "attempt_no": attempt_no,
                            "seed": shot.current_seed,
                            "model_frames": shot.model_frames,
                            "cast": [rc.ref for rc in prep["resolved_cast"]],
                            "extra_refs": [lbl for lbl, _ in prep["extra_refs"]],
                            "prompt_path": str(prep["ssot_prompt_path"]),
                            "prompt_source": prep["prompt_source"],
                            "workflow_path": str(wf_path),
                            "prompt_validation": prep["validation"].to_dict(),
                        }
                    )
                    continue

                # Pre-stretch + pre-upload the NEXT Ref2VA shot while the GPU renders the current shot!
                if prep_pool is not None and q_pos + 1 < len(queue):
                    _, next_shot = queue[q_pos + 1]
                    if next_shot.mode == "ref2va" and next_shot.id not in inflight_prep:
                        next_att = len(next_shot.attempts) + 1
                        next_dir = paths.renders_dir / f"shot_{next_shot.id}" / f"attempt_{next_att:02d}_{next_shot.mode}"
                        inflight_prep[next_shot.id] = prep_pool.submit(
                            _prepare_ref2va_inputs,
                            cfg=cfg,
                            paths=paths,
                            project_spec=project_spec,
                            shot=next_shot,
                            attempt_no=next_att,
                            attempt_dir=next_dir,
                            lib=lib,
                            cmap=cmap,
                            few_shot=few_shot,
                            fps_float=fps_float,
                            comfy_client=comfy_client,
                            dry_run=False,
                        )

                if comfy_client is None:
                    raise RuntimeError("ComfyUI client required for live Ref2VA rendering")

                raw_mp4 = attempt_dir / "raw_h3.mp4"
                gpu_metrics: dict[str, Any] = {}
                if not raw_mp4.is_file():
                    run_res = comfy_client.submit_and_wait(
                        wf,
                        gpu_guard=gpu_guard,
                        submission_record_path=attempt_dir / "submission.json",
                        poll_interval=cfg.gpu.poll_interval_sec,
                        timeout=cfg.gpu.job_timeout_sec,
                        stage="h3",
                    )
                    gpu_metrics = {
                        "gpu_util_avg_pct": run_res.gpu_util_avg_pct,
                        "gpu_util_peak_pct": run_res.gpu_util_peak_pct,
                        "elapsed_sec": round(run_res.elapsed_sec, 2),
                    }
                    comfy_client.download_first_output(run_res, raw_mp4, extensions=(".mp4",))

                ref_pairs = [
                    (f"<Picture {i}> {rc.ref}", rc.image_path) for i, rc in enumerate(prep["resolved_cast"], 1)
                ] + [
                    (f"<Picture {len(prep['resolved_cast']) + j}> {lbl}", ep)
                    for j, (lbl, ep) in enumerate(prep["extra_refs"], 1)
                ]
                res_meta = {
                    "prompt_path": str(prep["ssot_prompt_path"]),
                    "prompt_source": prep["prompt_source"],
                    "workflow_path": str(wf_path),
                    "raw_video_path": str(raw_mp4),
                }

                def _post_ref2va_job(
                    _shot=shot,
                    _att=attempt_no,
                    _dir=attempt_dir,
                    _raw=raw_mp4,
                    _mf=shot.model_frames,
                    _src=source_clip,
                    _refs=ref_pairs,
                    _gm=gpu_metrics,
                ) -> dict[str, Any]:
                    al = _recover_ref2va_cpu(
                        cfg=cfg,
                        shot=_shot,
                        attempt_dir=_dir,
                        raw_mp4=_raw,
                        model_frames=_mf,
                        fps_str=fps_str,
                        width=width,
                        height=height,
                    )
                    out = _finalize_rendered_shot_cpu(
                        cfg=cfg,
                        paths=paths,
                        shot=_shot,
                        attempt_no=_att,
                        attempt_dir=_dir,
                        source_clip=_src,
                        aligned_path=al,
                        ref_pairs=_refs,
                        audio_master=audio_master,
                        gpu_metrics=_gm,
                    )
                    out["aligned_video_path"] = str(al)
                    return out

                if post_pool is not None:
                    inflight_post.append((idx, shot, attempt_no, res_meta, post_pool.submit(_post_ref2va_job)))
                else:
                    post_out = _post_ref2va_job()
                    rec = AttemptRecord(
                        attempt_no=attempt_no,
                        mode=shot.mode,
                        seed=shot.current_seed,
                        prompt_path=res_meta["prompt_path"],
                        workflow_path=res_meta["workflow_path"],
                        raw_video_path=res_meta["raw_video_path"],
                        aligned_video_path=post_out["aligned_video_path"],
                        aligned_video_sha256=post_out["aligned_video_sha256"],
                        qa_grid_path=post_out["qa_grid_path"],
                        metrics=post_out["metrics"],
                        extra={"prompt_source": res_meta["prompt_source"]},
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
                            "aligned_video": post_out["aligned_video_path"],
                            "qa_grid": post_out["qa_grid_path"],
                            "metrics": post_out["metrics"],
                        }
                    )

            _flush_completed_post(wait_all=True)
        finally:
            if prep_pool is not None:
                prep_pool.shutdown(wait=True)
            if post_pool is not None:
                post_pool.shutdown(wait=True)

    return {
        "project_id": project_id,
        "dry_run": dry_run,
        "processed_count": len(rendered_summary),
        "pending_host_agent_count": len(pending_host_tasks),
        "skipped_count": len(skipped),
        "shots": rendered_summary,
        "pending_host_agent_tasks": pending_host_tasks,
    }
