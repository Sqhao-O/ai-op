"""Project initialization and frame-accurate anime OP shot slicing + 3-frame contact sheet generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .cast_library import CharacterLibrary
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    build_overview_contact_sheets,
    build_shot_contact_sheet,
    detect_scene_cuts,
    extract_audio_master,
    extract_shot_clip,
    probe_video,
    snap_h3_frames,
)
from .models import CastMappingEntry, ShotUnit
from .utils import read_json, read_yaml, safe_slug, sha256_file, utc_now_iso, write_json, write_yaml

logger = logging.getLogger("op_agent.slicer")


def parse_cli_mapping_spec(spec: str) -> CastMappingEntry:
    """Parse `--map 'source_desc=char_id@variant'` or `'source_name|appearance=char_id@variant'`."""
    if "=" not in spec:
        raise ValueError(f"Mapping must use 'source=char_id@variant' format, got: {spec!r}")
    left, right = spec.split("=", 1)
    if "|" in left:
        src_name, src_app = left.split("|", 1)
    else:
        src_name, src_app = left.strip(), left.strip()
    return CastMappingEntry(
        source_name=src_name.strip(),
        source_appearance_en=src_app.strip(),
        target_ref=right.strip(),
    )


def init_project(
    cfg: RuntimeConfig,
    *,
    project_id: str,
    source_video: Path | None = None,
    config_yaml: Path | None = None,
    mappings: list[CastMappingEntry] | None = None,
    width: int = 1024,
    height: int = 576,
    steps: int = 20,
    scene_threshold: float = 0.24,
    min_shot_frames: int = 5,
    fallback_threshold: int = 2,
    max_total_attempts: int = 4,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Initialize an isolated multi-project directory `projects/<project_id>/`."""
    pid = safe_slug(project_id, "project")
    paths = ProjectPaths.for_project(cfg, pid)
    if paths.project_yaml.is_file() and not overwrite:
        raise FileExistsError(f"Project already exists: {paths.root} (use --overwrite to reinitialize)")

    yaml_data: dict[str, Any] = read_yaml(config_yaml) if config_yaml and config_yaml.is_file() else {}

    resolved_source = source_video or (Path(yaml_data["source_video"]).expanduser() if yaml_data.get("source_video") else None)
    if resolved_source is None:
        raise ValueError("Must provide --source or specify `source_video` in --config YAML")
    resolved_source = resolved_source.resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError(f"Source video not found: {resolved_source}")

    paths.ensure_dirs()
    info = probe_video(cfg, resolved_source, count_frames=True)
    source_hash = sha256_file(resolved_source)

    # Extract original audio master once so downstream shot mux & final assembly stay bit-locked
    audio_master = extract_audio_master(cfg, resolved_source, paths.audio_master, info.duration)

    # Merge character mappings from YAML + CLI and validate every target against library/characters/
    lib = CharacterLibrary(cfg.library_dir)
    merged_mappings: list[dict[str, Any]] = []
    raw_yaml_maps = yaml_data.get("cast_mappings") or []
    for item in raw_yaml_maps:
        if isinstance(item, dict):
            entry = CastMappingEntry(
                source_name=str(item.get("source_name", "")),
                source_appearance_en=str(item.get("source_appearance_en", item.get("source_name", ""))),
                target_ref=str(item["target_ref"]),
                source_ref_images=list(item.get("source_ref_images", [])),
            )
            resolved = lib.resolve(entry.target_ref)
            entry.target_ref = resolved.ref
            merged_mappings.append(entry.to_dict())

    for entry in mappings or []:
        resolved = lib.resolve(entry.target_ref)
        entry.target_ref = resolved.ref
        merged_mappings.append(entry.to_dict())

    render_cfg = yaml_data.get("render", {})
    slice_cfg = yaml_data.get("slice", {})
    qa_cfg = yaml_data.get("qa", {})

    project_spec: dict[str, Any] = {
        "schema": 2,
        "project_id": pid,
        "title": yaml_data.get("title", pid),
        "created_at": utc_now_iso(),
        "source_video": str(resolved_source),
        "source_sha256": source_hash,
        "source_info": info.to_dict(),
        "audio_master": str(audio_master) if audio_master else None,
        "cast_mappings": merged_mappings,
        "global_credits": yaml_data.get("global_credits", []),
        "anime_style_en": yaml_data.get(
            "anime_style_en",
            "The target video keeps the 2D-animated television anime style of <Video 1>, "
            "with flat cel shading, two-tone shadows and clean dark linework.",
        ),
        "slice": {
            "scene_threshold": float(slice_cfg.get("scene_threshold", scene_threshold)),
            "min_shot_frames": int(slice_cfg.get("min_shot_frames", min_shot_frames)),
        },
        "render": {
            "width": int(render_cfg.get("width", width)),
            "height": int(render_cfg.get("height", height)),
            "steps": int(render_cfg.get("steps", steps)),
            "sampler_name": str(render_cfg.get("sampler_name", "res_multistep")),
            "scheduler": str(render_cfg.get("scheduler", "simple")),
            "seed_base": int(render_cfg.get("seed_base", 2609230000)),
        },
        "qa": {
            "fallback_threshold": int(qa_cfg.get("fallback_threshold", fallback_threshold)),
            "max_total_attempts": int(qa_cfg.get("max_total_attempts", max_total_attempts)),
            "min_pass_score": float(qa_cfg.get("min_pass_score", 7.0)),
        },
    }
    write_yaml(paths.project_yaml, project_spec)

    initial_plan = {
        "schema": 2,
        "project_id": pid,
        "updated_at": utc_now_iso(),
        "source_video": str(resolved_source),
        "source_sha256": source_hash,
        "fps": info.fps_str,
        "frames": info.frames,
        "duration": info.duration,
        "has_audio": info.has_audio,
        "audio_master": str(audio_master) if audio_master else None,
        "cast_mappings": merged_mappings,
        "cuts": [],
        "overview_sheets": [],
        "shots": [],
    }
    write_json(paths.shot_plan_json, initial_plan)

    return {
        "project_id": pid,
        "project_dir": str(paths.root),
        "project_yaml": str(paths.project_yaml),
        "shot_plan_json": str(paths.shot_plan_json),
        "source_info": info.to_dict(),
        "cast_mappings_count": len(merged_mappings),
        "audio_master": str(audio_master) if audio_master else None,
    }


def slice_project(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    threshold: float | None = None,
    min_gap_frames: int | None = None,
    custom_cuts: list[int] | None = None,
    export_clips: bool = True,
) -> dict[str, Any]:
    """Detect cuts, slice raw shot clips at exact frame boundaries, and export 3-frame contact sheets."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)

    source = Path(project_spec["source_video"])
    info = probe_video(cfg, source, count_frames=False)
    fps_float = float(info.fps_fraction)

    eff_threshold = threshold if threshold is not None else float(project_spec["slice"]["scene_threshold"])
    eff_min_gap = min_gap_frames if min_gap_frames is not None else int(project_spec["slice"]["min_shot_frames"])

    if custom_cuts is not None:
        cuts = sorted({0, *(int(c) for c in custom_cuts if 0 < int(c) < info.frames), info.frames})
        scores: dict[int, float] = {}
    else:
        cuts, scores = detect_scene_cuts(cfg, source, info, threshold=eff_threshold, min_gap_frames=eff_min_gap)

    seed_base = int(project_spec["render"]["seed_base"])
    fallback_threshold = int(project_spec["qa"]["fallback_threshold"])
    max_attempts = int(project_spec["qa"]["max_total_attempts"])
    render_w = int(project_spec["render"]["width"])
    render_h = int(project_spec["render"]["height"])

    shots: list[dict[str, Any]] = []
    contact_sheets: list[str] = []

    for idx, (start, end) in enumerate(zip(cuts, cuts[1:]), start=1):
        sid = f"{idx:03d}"
        n = end - start
        raw_clip = paths.shots_raw_dir / f"shot_{sid}.mp4"
        if export_clips and not raw_clip.is_file():
            extract_shot_clip(cfg, source, raw_clip, start, end, info.fps_str, width=render_w, height=render_h, crf=16)

        cs_path = paths.contact_sheets_dir / f"shot_{sid}_3frame.jpg"
        if raw_clip.is_file():
            build_shot_contact_sheet(
                cfg,
                raw_clip,
                cs_path,
                shot_id=sid,
                start_frame=start,
                end_frame=end,
                start_seconds=start / fps_float,
                end_seconds=end / fps_float,
            )
            contact_sheets.append(str(cs_path))

        # Clamp very long shots gracefully during initial slice; user/agent can split if >362
        model_frames = snap_h3_frames(min(n, 362)) if n <= 362 else 362
        shot_seed = seed_base + idx * 101
        unit = ShotUnit(
            id=sid,
            index=idx,
            start_frame=start,
            end_frame=end,
            frames=n,
            start_seconds=round(start / fps_float, 6),
            end_seconds=round(end / fps_float, 6),
            model_frames=model_frames,
            mode="ref2va",
            status="pending",
            seed_base=shot_seed,
            current_seed=shot_seed,
            raw_clip_path=str(raw_clip),
            contact_sheet_path=str(cs_path),
            fallback_threshold=fallback_threshold,
            max_total_attempts=max_attempts,
            notes=f"cut_score={scores.get(start, 0.0):.3f}" if start in scores else "",
        )
        shots.append(unit.to_dict())

    overview_paths = build_overview_contact_sheets(cfg, shots, paths.contact_sheets_dir)

    plan["cuts"] = cuts
    plan["shots"] = shots
    plan["overview_sheets"] = [str(p) for p in overview_paths]
    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)

    return {
        "project_id": project_id,
        "total_frames": info.frames,
        "fps": info.fps_str,
        "shot_count": len(shots),
        "cuts": cuts,
        "overview_sheets": [str(p) for p in overview_paths],
        "contact_sheets_count": len(contact_sheets),
        "shot_plan_json": str(paths.shot_plan_json),
    }
