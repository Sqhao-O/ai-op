"""Automatic VLM / Host-Agent character casting (`auto-cast`) and shot override/merge (`set-shot`)."""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

import requests

from .cast_library import CharacterLibrary
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import snap_h3_frames
from .models import SHOT_MODES, ShotUnit
from .utils import read_json, utc_now_iso, write_json

logger = logging.getLogger("op_agent.auto_cast")


def _encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _parse_json_from_llm(text: str) -> Any:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    return json.loads(cleaned)


def export_cast_manifest(cfg: RuntimeConfig, project_id: str, out_path: Path | None = None) -> dict[str, Any]:
    """Export compact contact-sheet manifest so a host AI Agent can visually inspect & return cast decisions."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    manifest = {
        "project_id": project_id,
        "instruction": (
            "Inspect each shot's 3-frame contact_sheet_path (and overview_sheets). For each shot return: "
            "id, mode ('ref2va' | 'passthrough' | 'static_card'), cast (ordered left-to-right char_id@variant list), "
            "source_characters (matching visual description of each original character), description_en, camera_motion_en, credits."
        ),
        "cast_mappings": plan.get("cast_mappings", []),
        "overview_sheets": plan.get("overview_sheets", []),
        "shots": [
            {
                "id": s["id"],
                "frames": s["frames"],
                "start_seconds": s["start_seconds"],
                "end_seconds": s["end_seconds"],
                "contact_sheet_path": s.get("contact_sheet_path", ""),
                "current_mode": s.get("mode", "ref2va"),
                "current_cast": s.get("cast", []),
            }
            for s in plan.get("shots", [])
        ],
    }
    target = out_path or (paths.runtime_dir / "auto_cast_manifest.json")
    write_json(target, manifest)
    return {"manifest_path": str(target), "shot_count": len(manifest["shots"]), "overview_sheets": manifest["overview_sheets"]}


def apply_cast_decisions(
    cfg: RuntimeConfig,
    project_id: str,
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply structured cast/mode/description/credits decisions to `shot_plan.json` with character-library validation."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    by_id = {s["id"]: s for s in plan.get("shots", [])}

    updated: list[str] = []
    mode_counts: dict[str, int] = {}

    for item in decisions:
        sid = str(item["id"])
        if sid not in by_id:
            raise KeyError(f"Unknown shot id in cast decisions: {sid}")
        shot = by_id[sid]

        mode = str(item.get("mode", shot.get("mode", "ref2va")))
        if mode not in SHOT_MODES:
            raise ValueError(f"Invalid shot mode '{mode}' for shot {sid}; expected one of {SHOT_MODES}")

        raw_cast = list(item.get("cast", shot.get("cast", [])))
        normalized_cast = [lib.resolve(ref).ref for ref in raw_cast]

        # Auto-promote empty shots with no credits to passthrough when mode was left default
        credits = list(item.get("credits", shot.get("credits", [])))
        if "mode" not in item and not normalized_cast and not credits:
            mode = "passthrough"

        shot["mode"] = mode
        shot["cast"] = normalized_cast
        if "source_characters" in item:
            shot["source_characters"] = list(item["source_characters"])
        if "description_en" in item:
            shot["description_en"] = str(item["description_en"])
        if "camera_motion_en" in item:
            shot["camera_motion_en"] = str(item["camera_motion_en"])
        if "credits" in item:
            shot["credits"] = credits
        if "static_card_prompt" in item:
            shot["static_card_prompt"] = str(item["static_card_prompt"])
        if "static_card_image" in item:
            shot["static_card_image"] = str(item["static_card_image"])
        if mode == "passthrough":
            shot["status"] = "approved"
        else:
            shot["status"] = "pending"

        updated.append(sid)
        mode_counts[mode] = mode_counts.get(mode, 0) + 1

    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)
    return {
        "project_id": project_id,
        "updated_count": len(updated),
        "mode_counts": mode_counts,
        "shot_plan_json": str(paths.shot_plan_json),
    }


def auto_cast_with_vlm(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    batch_size: int = 4,
    shot_ids: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan shot 3-frame contact sheets via multimodal VLM to map original characters (left-to-right) -> char_id@variant."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    mappings = plan.get("cast_mappings", [])
    shots = plan.get("shots", [])
    if shot_ids:
        target_set = set(shot_ids)
        shots = [s for s in shots if s["id"] in target_set]

    if dry_run:
        # Deterministic dry-run: assign first mapped character to alternating shots, others passthrough
        decisions = []
        primary = mappings[0] if mappings else None
        for idx, s in enumerate(shots):
            if primary and idx % 2 == 0:
                decisions.append(
                    {
                        "id": s["id"],
                        "mode": "ref2va",
                        "cast": [primary["target_ref"]],
                        "source_characters": [primary["source_appearance_en"]],
                        "description_en": f"Anime shot {s['id']} featuring {primary['source_appearance_en']}.",
                        "camera_motion_en": "The camera follows the exact framing and movement of <Video 1>.",
                    }
                )
            else:
                decisions.append(
                    {
                        "id": s["id"],
                        "mode": "passthrough",
                        "cast": [],
                        "source_characters": [],
                        "description_en": f"Scenery or transition shot {s['id']} with no primary mapped character.",
                    }
                )
        res = apply_cast_decisions(cfg, project_id, decisions)
        res["dry_run"] = True
        return res

    if not cfg.llm.vlm_api_key:
        raise RuntimeError(
            "VLM_API_KEY is not configured. Either set VLM_API_KEY in .env or use host-agent workflow: "
            "`op-agent auto-cast --project <id> --export-manifest` then `--apply-decisions <json>`."
        )

    mapping_summary = "\n".join(
        f"- Original: {m['source_name']} ({m['source_appearance_en']}) -> Target AI girl: {m['target_ref']}"
        for m in mappings
    )

    # Pre-encode optional user-provided original character reference images
    orig_ref_blocks: list[dict[str, Any]] = []
    for m in mappings:
        for img_str in m.get("source_ref_images", []):
            img_path = Path(img_str)
            if img_path.is_file():
                orig_ref_blocks.append({"type": "text", "text": f"Reference of original character '{m['source_name']}' -> {m['target_ref']}:"})
                orig_ref_blocks.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(img_path)}"}}
                )

    system_prompt = (
        "You are an anime OP storyboard and character identification expert. "
        "Given original character descriptions/references and 3-frame shot contact sheets (START / MIDDLE / END), "
        "identify which mapped original characters appear in each shot, ordered strictly LEFT-TO-RIGHT by screen position.\n"
        "Classification rules:\n"
        "1. If one or more mapped characters appear -> mode='ref2va', cast=[target_refs in left-to-right order], "
        "source_characters=[matching brief visual description in English of each original character in this shot].\n"
        "2. If NO mapped character appears and the shot is pure scenery, props, transitions, or generic unidentifiable extras -> mode='passthrough', cast=[].\n"
        "3. If the shot is a static title card or graphic prop card with large replaceable text -> mode='static_card', cast=[].\n"
        "Return ONLY a JSON array of objects with keys: id, mode, cast, source_characters, description_en, camera_motion_en."
    )

    all_decisions: list[dict[str, Any]] = []
    for start in range(0, len(shots), batch_size):
        batch = shots[start : start + batch_size]
        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"Character mapping table:\n{mapping_summary or '(none)'}"},
            *orig_ref_blocks,
            {"type": "text", "text": "Analyze the following shots:"},
        ]
        for s in batch:
            cs = Path(s.get("contact_sheet_path", ""))
            content.append(
                {
                    "type": "text",
                    "text": f"Shot {s['id']} ({s['frames']} frames, {s['start_seconds']:.2f}s - {s['end_seconds']:.2f}s):",
                }
            )
            if cs.is_file():
                content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_image_b64(cs)}"}}
                )

        resp = requests.post(
            f"{cfg.llm.vlm_api_base}/chat/completions",
            headers={"Authorization": f"Bearer {cfg.llm.vlm_api_key}", "Content-Type": "application/json"},
            json={
                "model": cfg.llm.vlm_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
            },
            timeout=cfg.llm.timeout_sec,
        )
        resp.raise_for_status()
        parsed = _parse_json_from_llm(resp.json()["choices"][0]["message"]["content"])
        if isinstance(parsed, dict) and "shots" in parsed:
            parsed = parsed["shots"]
        if not isinstance(parsed, list):
            raise RuntimeError(f"Expected JSON list from VLM auto-cast, got {type(parsed).__name__}")
        all_decisions.extend(parsed)

    res = apply_cast_decisions(cfg, project_id, all_decisions)
    res["dry_run"] = False
    return res


def expand_shot_selector(selector: str, available_ids: list[str]) -> list[str]:
    """Expand selectors like '002,003,005-007' into ordered existing shot IDs."""
    selected: list[str] = []
    for part in [p.strip() for p in selector.split(",") if p.strip()]:
        if "-" in part and part not in available_ids:
            a, b = [x.strip() for x in part.split("-", 1)]
            if a in available_ids and b in available_ids:
                ia, ib = available_ids.index(a), available_ids.index(b)
                selected.extend(available_ids[min(ia, ib) : max(ia, ib) + 1])
                continue
        if part not in available_ids:
            raise KeyError(f"Shot ID '{part}' not found in shot_plan.json")
        selected.append(part)
    # Deduplicate preserving order
    seen: set[str] = set()
    return [x for x in selected if not (x in seen or seen.add(x))]


def set_shot_override(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    cast: list[str] | None = None,
    source_characters: list[str] | None = None,
    mode: str | None = None,
    description_en: str | None = None,
    camera_motion_en: str | None = None,
    credits: list[dict[str, Any]] | None = None,
    static_card_image: str | None = None,
    static_card_prompt: str | None = None,
    dissolve_tail: dict[str, Any] | None = None,
    merge_range: str | None = None,
) -> dict[str, Any]:
    """Batch override shot attributes or merge adjacent shots into one multi-shot unit."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    shots = plan["shots"]
    ids = [s["id"] for s in shots]

    # Optional merge of adjacent shots (e.g., --merge 024-026)
    if merge_range:
        if "-" not in merge_range:
            raise ValueError("--merge must specify 'START_ID-END_ID', e.g. '024-026'")
        a, b = [x.strip() for x in merge_range.split("-", 1)]
        if a not in ids or b not in ids:
            raise KeyError(f"Cannot merge '{merge_range}': IDs not found")
        ia, ib = ids.index(a), ids.index(b)
        if ib <= ia:
            raise ValueError("--merge end ID must come after start ID")
        members = shots[ia : ib + 1]
        for prev_m, next_m in zip(members, members[1:]):
            if prev_m["end_frame"] != next_m["start_frame"]:
                raise ValueError(f"Non-contiguous shots in merge range: {prev_m['id']} -> {next_m['id']}")
        start_f = members[0]["start_frame"]
        end_f = members[-1]["end_frame"]
        total_f = end_f - start_f
        internal_cuts = [m["start_frame"] - start_f for m in members[1:]]
        merged_id = f"{members[0]['id']}-{members[-1]['id']}"
        merged_cast: list[str] = []
        for m in members:
            for c in m.get("cast", []):
                if c not in merged_cast:
                    merged_cast.append(c)
        merged_unit = ShotUnit(
            id=merged_id,
            index=members[0]["index"],
            start_frame=start_f,
            end_frame=end_f,
            frames=total_f,
            start_seconds=members[0]["start_seconds"],
            end_seconds=members[-1]["end_seconds"],
            model_frames=snap_h3_frames(total_f),
            mode="ref2va",
            status="pending",
            cast=merged_cast,
            description_en=" ".join(m.get("description_en", "") for m in members if m.get("description_en")).strip(),
            credits=members[0].get("credits", []),
            internal_cuts=internal_cuts,
            merged_from=[m["id"] for m in members],
            seed_base=members[0]["seed_base"],
            current_seed=members[0]["current_seed"],
            raw_clip_path=str(paths.shots_raw_dir / f"shot_{merged_id}.mp4"),
            contact_sheet_path=members[0].get("contact_sheet_path", ""),
            fallback_threshold=members[0].get("fallback_threshold", 2),
            max_total_attempts=members[0].get("max_total_attempts", 4),
        ).to_dict()
        shots[ia : ib + 1] = [merged_unit]
        plan["shots"] = shots
        ids = [s["id"] for s in shots]
        if not shots_selector:
            shots_selector = merged_id

    if not shots_selector:
        raise ValueError("Provide --shots or --merge")

    target_ids = expand_shot_selector(shots_selector, ids)
    by_id = {s["id"]: s for s in plan["shots"]}

    normalized_cast: list[str] | None = None
    if cast is not None:
        normalized_cast = [lib.resolve(ref).ref for ref in cast if ref.strip()]

    if mode is not None and mode not in SHOT_MODES:
        raise ValueError(f"Invalid mode '{mode}'; must be one of {SHOT_MODES}")

    for sid in target_ids:
        s = by_id[sid]
        if normalized_cast is not None:
            s["cast"] = normalized_cast
        if source_characters is not None:
            s["source_characters"] = source_characters
        if mode is not None:
            s["mode"] = mode
            s["status"] = "approved" if mode == "passthrough" else "pending"
        if description_en is not None:
            s["description_en"] = description_en
        if camera_motion_en is not None:
            s["camera_motion_en"] = camera_motion_en
        if credits is not None:
            s["credits"] = credits
        if static_card_image is not None:
            s["static_card_image"] = static_card_image
        if static_card_prompt is not None:
            s["static_card_prompt"] = static_card_prompt
        if dissolve_tail is not None:
            s["dissolve_tail"] = dissolve_tail

    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)
    return {
        "project_id": project_id,
        "modified_shots": target_ids,
        "shot_count": len(plan["shots"]),
        "shot_plan_json": str(paths.shot_plan_json),
    }
