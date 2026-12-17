"""Project initialization and frame-accurate anime OP shot slicing + 3-frame contact sheet generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .cast_library import CharacterLibrary
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    build_cut_boundary_strips,
    build_overview_contact_sheets,
    build_shot_contact_sheet,
    detect_scene_cuts,
    extract_audio_master,
    extract_shot_clip,
    probe_video,
    snap_h3_frames,
    split_long_intervals,
)
from .models import TEXT_POLICIES, CastMappingEntry, ShotUnit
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
    text_policy: str | None = None,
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

    eff_text_policy = str(text_policy or yaml_data.get("text_policy") or "ncop_skip").strip().lower()
    if eff_text_policy not in TEXT_POLICIES:
        raise ValueError(f"Invalid text_policy '{eff_text_policy}'; expected one of {TEXT_POLICIES}")

    render_cfg = yaml_data.get("render", {})
    slice_cfg = yaml_data.get("slice", {})
    qa_cfg = yaml_data.get("qa", {})
    global_credits = list(yaml_data.get("global_credits") or [])

    project_spec: dict[str, Any] = {
        "schema": 3,
        "project_id": pid,
        "title": yaml_data.get("title", pid),
        "created_at": utc_now_iso(),
        "source_video": str(resolved_source),
        "source_sha256": source_hash,
        "source_info": info.to_dict(),
        "audio_master": str(audio_master) if audio_master else None,
        "cast_mappings": merged_mappings,
        "text_policy": eff_text_policy,
        "global_credits": global_credits,
        "anime_style_en": yaml_data.get(
            "anime_style_en",
            "The target video keeps the 2D-animated television anime style of <Video 1>, "
            "with flat cel shading, two-tone shadows and clean dark linework.",
        ),
        "slice": {
            "scene_threshold": float(slice_cfg.get("scene_threshold", scene_threshold)),
            "min_shot_frames": int(slice_cfg.get("min_shot_frames", min_shot_frames)),
            "use_scenedetect": bool(slice_cfg.get("use_scenedetect", False)),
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
        "schema": 3,
        "project_id": pid,
        "updated_at": utc_now_iso(),
        "source_video": str(resolved_source),
        "source_sha256": source_hash,
        "fps": info.fps_str,
        "frames": info.frames,
        "duration": info.duration,
        "has_audio": info.has_audio,
        "audio_master": str(audio_master) if audio_master else None,
        "text_policy": eff_text_policy,
        "global_credits": global_credits,
        "cast_mappings": merged_mappings,
        "cuts": [],
        "auto_splits": [],
        "overview_sheets": [],
        "cut_boundary_sheets": [],
        "shots": [],
    }
    write_json(paths.shot_plan_json, initial_plan)

    return {
        "project_id": pid,
        "project_dir": str(paths.root),
        "project_yaml": str(paths.project_yaml),
        "shot_plan_json": str(paths.shot_plan_json),
        "source_info": info.to_dict(),
        "text_policy": eff_text_policy,
        "global_credits_count": len(global_credits),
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
    use_scenedetect: bool | None = None,
    auto_split_long: bool = True,
    export_boundaries: bool = True,
) -> dict[str, Any]:
    """Detect cuts, auto-split >362f shots, slice raw shot clips, and export contact + boundary strips."""
    paths = ProjectPaths.for_project(cfg, project_id)
    paths.ensure_dirs()
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)

    source = Path(project_spec["source_video"])
    info = probe_video(cfg, source, count_frames=False)
    fps_float = float(info.fps_fraction)

    eff_threshold = threshold if threshold is not None else float(project_spec["slice"]["scene_threshold"])
    eff_min_gap = min_gap_frames if min_gap_frames is not None else int(project_spec["slice"]["min_shot_frames"])
    eff_scenedetect = (
        use_scenedetect if use_scenedetect is not None else bool(project_spec["slice"].get("use_scenedetect", False))
    )

    if custom_cuts is not None:
        cuts = sorted({0, *(int(c) for c in custom_cuts if 0 < int(c) < info.frames), info.frames})
        scores: dict[int, float] = {}
    else:
        cuts, scores = detect_scene_cuts(
            cfg,
            source,
            info,
            threshold=eff_threshold,
            min_gap_frames=eff_min_gap,
            filter_flashes=True,
            use_scenedetect=eff_scenedetect,
        )

    auto_splits: list[dict[str, Any]] = []
    if auto_split_long:
        cuts, auto_splits = split_long_intervals(
            cuts,
            scores,
            max_frames=362,
            min_shot_frames=max(12, eff_min_gap),
        )

    seed_base = int(project_spec["render"]["seed_base"])
    fallback_threshold = int(project_spec["qa"]["fallback_threshold"])
    max_attempts = int(project_spec["qa"]["max_total_attempts"])
    render_w = int(project_spec["render"]["width"])
    render_h = int(project_spec["render"]["height"])
    auto_split_cut_set = {c for rec in auto_splits for c in rec.get("inserted_cuts", [])}

    shots: list[dict[str, Any]] = []
    contact_sheets: list[str] = []

    for idx, (start, end) in enumerate(zip(cuts, cuts[1:]), start=1):
        sid = f"{idx:03d}"
        n = end - start
        raw_clip = paths.shots_raw_dir / f"shot_{sid}.mp4"
        if export_clips:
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

        model_frames = snap_h3_frames(n) if n <= 362 else 362
        shot_seed = seed_base + idx * 101
        notes_parts: list[str] = []
        if start in scores:
            notes_parts.append(f"cut_score={scores.get(start, 0.0):.3f}")
        if start in auto_split_cut_set or end in auto_split_cut_set:
            notes_parts.append("auto_split_for_h3_362f_limit")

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
            notes="; ".join(notes_parts),
        )
        shots.append(unit.to_dict())

    overview_paths = build_overview_contact_sheets(cfg, shots, paths.contact_sheets_dir)
    boundary_paths: list[Path] = []
    if export_boundaries and len(cuts) > 2:
        boundary_paths = build_cut_boundary_strips(
            cfg,
            source,
            cuts,
            paths.cut_boundaries_dir,
            total_frames=info.frames,
            scores=scores,
        )

    plan["cuts"] = cuts
    plan["auto_splits"] = auto_splits
    plan["shots"] = shots
    plan["overview_sheets"] = [str(p) for p in overview_paths]
    plan["cut_boundary_sheets"] = [str(p) for p in boundary_paths]
    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)

    return {
        "project_id": project_id,
        "total_frames": info.frames,
        "fps": info.fps_str,
        "shot_count": len(shots),
        "cuts": cuts,
        "auto_splits": auto_splits,
        "overview_sheets": [str(p) for p in overview_paths],
        "cut_boundary_sheets": [str(p) for p in boundary_paths],
        "contact_sheets_count": len(contact_sheets),
        "shot_plan_json": str(paths.shot_plan_json),
    }


def _refresh_shot_media(
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    source: Path,
    fps_str: str,
    fps_float: float,
    render_w: int,
    render_h: int,
    shot: dict[str, Any],
) -> None:
    sid = str(shot["id"])
    start_f = int(shot["start_frame"])
    end_f = int(shot["end_frame"])
    n = end_f - start_f
    shot["frames"] = n
    shot["start_seconds"] = round(start_f / fps_float, 6)
    shot["end_seconds"] = round(end_f / fps_float, 6)
    shot["model_frames"] = snap_h3_frames(n)

    raw_clip = paths.shots_raw_dir / f"shot_{sid}.mp4"
    extract_shot_clip(cfg, source, raw_clip, start_f, end_f, fps_str, width=render_w, height=render_h, crf=16)
    cs_path = paths.contact_sheets_dir / f"shot_{sid}_3frame.jpg"
    build_shot_contact_sheet(
        cfg,
        raw_clip,
        cs_path,
        shot_id=sid,
        start_frame=start_f,
        end_frame=end_f,
        start_seconds=start_f / fps_float,
        end_seconds=end_f / fps_float,
    )
    shot["raw_clip_path"] = str(raw_clip)
    shot["contact_sheet_path"] = str(cs_path)


def edit_cuts(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    split_shot: tuple[str, int] | None = None,
    merge_shots: tuple[str, str] | None = None,
    delete_cut: int | None = None,
    adjust_cut: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Non-destructively edit shot boundaries without wiping cast/prompts/approvals on unaffected shots."""
    ops_count = sum(1 for x in (split_shot, merge_shots, delete_cut, adjust_cut) if x is not None)
    if ops_count != 1:
        raise ValueError("Specify exactly one operation: split_shot, merge_shots, delete_cut, or adjust_cut")

    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    shots: list[dict[str, Any]] = plan.get("shots", [])
    if not shots:
        raise RuntimeError(f"No shots found in {paths.shot_plan_json}. Run `op-agent slice` first.")

    source = Path(project_spec["source_video"])
    info = probe_video(cfg, source, count_frames=False)
    fps_str = str(plan["fps"])
    fps_float = float(info.fps_fraction)
    render_w = int(project_spec["render"]["width"])
    render_h = int(project_spec["render"]["height"])
    existing_ids = {s["id"] for s in shots}
    affected_ids: list[str] = []

    def _unique_id(base: str) -> str:
        cand = base
        suffix = 1
        while cand in existing_ids:
            cand = f"{base}_{suffix}"
            suffix += 1
        existing_ids.add(cand)
        return cand

    if split_shot is not None:
        sid, cut_frame = split_shot
        idx = next((i for i, s in enumerate(shots) if s["id"] == sid), None)
        if idx is None:
            raise KeyError(f"Shot ID '{sid}' not found in shot_plan.json")
        orig = shots[idx]
        s0, s1 = int(orig["start_frame"]), int(orig["end_frame"])
        if not (s0 < cut_frame < s1):
            raise ValueError(f"Split frame {cut_frame} must be strictly inside shot {sid} ({s0}..{s1})")
        if cut_frame - s0 > 362 or s1 - cut_frame > 362:
            raise ValueError(f"Resulting split halves must each be <= 362 frames ({cut_frame - s0}, {s1 - cut_frame})")

        id_a = _unique_id(f"{sid}a")
        id_b = _unique_id(f"{sid}b")
        part_a = ShotUnit.from_dict(dict(orig)).to_dict()
        part_b = ShotUnit.from_dict(dict(orig)).to_dict()
        for part, new_id, a_f, b_f, seed_delta in ((part_a, id_a, s0, cut_frame, 1), (part_b, id_b, cut_frame, s1, 2)):
            part["id"] = new_id
            part["start_frame"] = a_f
            part["end_frame"] = b_f
            part["status"] = "approved" if part.get("mode") == "passthrough" else "pending"
            part["attempts"] = []
            part["approved_attempt"] = None
            part["approved_video"] = ""
            part["approved_sha256"] = ""
            part["prompt_path"] = ""
            part["internal_cuts"] = []
            part["merged_from"] = []
            part["seed_base"] = int(orig.get("seed_base", 2609230101)) + seed_delta
            part["current_seed"] = part["seed_base"]
            _refresh_shot_media(cfg, paths, source, fps_str, fps_float, render_w, render_h, part)

        shots[idx : idx + 1] = [part_a, part_b]
        affected_ids = [id_a, id_b]

    elif merge_shots is not None or delete_cut is not None:
        if delete_cut is not None:
            cut_f = int(delete_cut)
            left_idx = next((i for i in range(len(shots) - 1) if int(shots[i]["end_frame"]) == cut_f and int(shots[i + 1]["start_frame"]) == cut_f), None)
            if left_idx is None:
                raise KeyError(f"No internal cut boundary found at frame {cut_f}")
            ia, ib = left_idx, left_idx + 1
        else:
            start_id, end_id = merge_shots  # type: ignore[misc]
            ids = [s["id"] for s in shots]
            if start_id not in ids or end_id not in ids:
                raise KeyError(f"Shot range '{start_id}-{end_id}' not found in shot_plan.json")
            ia, ib = ids.index(start_id), ids.index(end_id)
            if ib <= ia:
                raise ValueError("End shot must come after start shot")

        members = shots[ia : ib + 1]
        for prev_m, next_m in zip(members, members[1:]):
            if int(prev_m["end_frame"]) != int(next_m["start_frame"]):
                raise ValueError(f"Non-contiguous shots: {prev_m['id']} -> {next_m['id']}")

        s0 = int(members[0]["start_frame"])
        s1 = int(members[-1]["end_frame"])
        total_f = s1 - s0
        if total_f > 362:
            raise ValueError(f"Merged shot length {total_f} exceeds H3 maximum (362 frames)")

        merged_id = _unique_id(f"{members[0]['id']}-{members[-1]['id']}")
        merged_cast: list[str] = []
        merged_src_chars: list[str] = []
        for m in members:
            for c in m.get("cast", []):
                if c not in merged_cast:
                    merged_cast.append(c)
            for sc in m.get("source_characters", []):
                if sc not in merged_src_chars:
                    merged_src_chars.append(sc)
        internal_cuts = [] if delete_cut is not None else [int(m["start_frame"]) - s0 for m in members[1:]]

        merged = ShotUnit(
            id=merged_id,
            index=int(members[0]["index"]),
            start_frame=s0,
            end_frame=s1,
            frames=total_f,
            start_seconds=round(s0 / fps_float, 6),
            end_seconds=round(s1 / fps_float, 6),
            model_frames=snap_h3_frames(total_f),
            mode="passthrough" if all(m.get("mode") == "passthrough" for m in members) else "ref2va",
            status="approved" if all(m.get("mode") == "passthrough" for m in members) else "pending",
            cast=merged_cast,
            source_characters=merged_src_chars,
            description_en=" ".join(m.get("description_en", "") for m in members if m.get("description_en")).strip(),
            credits=list(members[0].get("credits", [])),
            internal_cuts=internal_cuts,
            merged_from=[m["id"] for m in members],
            seed_base=int(members[0].get("seed_base", 2609230101)),
            current_seed=int(members[0].get("current_seed", 2609230101)),
            fallback_threshold=int(members[0].get("fallback_threshold", 2)),
            max_total_attempts=int(members[0].get("max_total_attempts", 4)),
        ).to_dict()
        _refresh_shot_media(cfg, paths, source, fps_str, fps_float, render_w, render_h, merged)
        shots[ia : ib + 1] = [merged]
        affected_ids = [merged_id]

    elif adjust_cut is not None:
        old_f, new_f = int(adjust_cut[0]), int(adjust_cut[1])
        left_idx = next((i for i in range(len(shots) - 1) if int(shots[i]["end_frame"]) == old_f and int(shots[i + 1]["start_frame"]) == old_f), None)
        if left_idx is None:
            raise KeyError(f"No internal cut boundary found at frame {old_f}")
        left_s, right_s = shots[left_idx], shots[left_idx + 1]
        if not (int(left_s["start_frame"]) < new_f < int(right_s["end_frame"])):
            raise ValueError(
                f"Adjusted cut {new_f} must be strictly between {left_s['start_frame']} and {right_s['end_frame']}"
            )
        if new_f - int(left_s["start_frame"]) > 362 or int(right_s["end_frame"]) - new_f > 362:
            raise ValueError("Adjusted cut would make an adjacent shot exceed H3 maximum (362 frames)")

        left_s["end_frame"] = new_f
        right_s["start_frame"] = new_f
        for s in (left_s, right_s):
            s["status"] = "approved" if s.get("mode") == "passthrough" else "pending"
            s["attempts"] = []
            s["approved_attempt"] = None
            s["approved_video"] = ""
            s["approved_sha256"] = ""
            _refresh_shot_media(cfg, paths, source, fps_str, fps_float, render_w, render_h, s)
        affected_ids = [left_s["id"], right_s["id"]]

    # Re-index sequentially (preserving existing shot IDs so untouched prompt/render paths remain valid!)
    for i, s in enumerate(shots, start=1):
        s["index"] = i

    new_cuts = sorted({0, *(int(s["start_frame"]) for s in shots), *(int(s["end_frame"]) for s in shots)})
    overview_paths = build_overview_contact_sheets(cfg, shots, paths.contact_sheets_dir)
    boundary_paths = (
        build_cut_boundary_strips(cfg, source, new_cuts, paths.cut_boundaries_dir, total_frames=info.frames)
        if len(new_cuts) > 2
        else []
    )

    plan["cuts"] = new_cuts
    plan["shots"] = shots
    plan["overview_sheets"] = [str(p) for p in overview_paths]
    plan["cut_boundary_sheets"] = [str(p) for p in boundary_paths]
    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)

    return {
        "project_id": project_id,
        "shot_count": len(shots),
        "cuts": new_cuts,
        "affected_shots": affected_ids,
        "preserved_shots_count": max(0, len(shots) - len(affected_ids)),
        "cut_boundary_sheets": [str(p) for p in boundary_paths],
        "shot_plan_json": str(paths.shot_plan_json),
    }
