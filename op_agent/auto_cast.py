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
from .models import SHOT_MODES, TEXT_POLICIES, ShotUnit
from .utils import read_json, read_yaml, utc_now_iso, write_json

logger = logging.getLogger("op_agent.auto_cast")


def _encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _parse_json_from_llm(text: str) -> Any:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    return json.loads(cleaned)


def compute_merge_suggestions(shots: list[dict[str, Any]], *, max_frames: int = 362) -> list[dict[str, Any]]:
    """Suggest contiguous multi-shot merge candidates (<= 362f) with shared cast or rapid short cuts."""
    suggestions: list[dict[str, Any]] = []
    i = 0
    while i < len(shots):
        s = shots[i]
        if s.get("mode") != "ref2va" or not s.get("cast"):
            i += 1
            continue
        run = [s]
        run_frames = int(s.get("frames", 0))
        run_cast = set(s.get("cast", []))
        j = i + 1
        while j < len(shots):
            nxt = shots[j]
            if nxt.get("mode") != "ref2va" or not nxt.get("cast"):
                break
            if int(run[-1]["end_frame"]) != int(nxt["start_frame"]):
                break
            nxt_frames = int(nxt.get("frames", 0))
            if run_frames + nxt_frames > max_frames:
                break
            nxt_cast = set(nxt.get("cast", []))
            union_cast = run_cast | nxt_cast
            if not (run_cast & nxt_cast) or len(union_cast) > 3:
                break
            run.append(nxt)
            run_frames += nxt_frames
            run_cast = union_cast
            j += 1
        if len(run) >= 2 and any(int(x.get("frames", 0)) <= 48 for x in run):
            suggestions.append(
                {
                    "merge_range": f"{run[0]['id']}-{run[-1]['id']}",
                    "shot_ids": [x["id"] for x in run],
                    "total_frames": run_frames,
                    "shared_cast": sorted(run_cast),
                    "reason": "contiguous_same_cast_with_short_cut",
                    "command": f"op-agent edit-cuts --project <id> --merge-shots {run[0]['id']}-{run[-1]['id']}",
                }
            )
            i = j
        else:
            i += 1
    return suggestions


def _apply_global_credits_policy(
    credits: list[dict[str, Any]],
    *,
    text_policy: str,
    global_credits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich detected shot credits with project `global_credits` and enforce anti-garble overlay policy."""
    by_role = {str(c.get("role", "")).strip().lower(): c for c in global_credits if isinstance(c, dict) and c.get("role")}
    by_orig = {
        str(c.get("original_text", "")).strip().lower(): c
        for c in global_credits
        if isinstance(c, dict) and c.get("original_text")
    }
    default_mode = {
        "ncop_skip": "keep",
        "keep": "keep",
        "erase": "erase",
        "replace_overlay": "overlay",
    }.get(text_policy, "overlay")

    normalized: list[dict[str, Any]] = []
    for item in credits:
        if not isinstance(item, dict):
            continue
        c = dict(item)
        role_k = str(c.get("role", "")).strip().lower()
        orig_k = str(c.get("original_text", "")).strip().lower()
        matched = by_orig.get(orig_k) or by_role.get(role_k)
        if matched:
            if not c.get("replacement_text") and matched.get("replacement_text"):
                c["replacement_text"] = matched["replacement_text"]
            for k in ("orientation", "position_hint", "x_ratio", "y_ratio", "font_size", "color", "stroke_color"):
                if c.get(k) in (None, "", "auto") and matched.get(k) not in (None, ""):
                    c[k] = matched[k]
        if not c.get("mode"):
            c["mode"] = default_mode
        normalized.append(c)
    return normalized


def export_cast_manifest(cfg: RuntimeConfig, project_id: str, out_path: Path | None = None) -> dict[str, Any]:
    """Export compact contact-sheet manifest so a host AI Agent can visually inspect & return cast/text decisions."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml) if paths.project_yaml.is_file() else {}
    plan = read_json(paths.shot_plan_json)
    text_policy = str(plan.get("text_policy") or project_spec.get("text_policy") or "ncop_skip")
    global_credits = list(plan.get("global_credits") or project_spec.get("global_credits") or [])

    manifest = {
        "project_id": project_id,
        "text_policy": text_policy,
        "global_credits": global_credits,
        "instruction": (
            "Inspect each shot's 3-frame contact_sheet_path, overview_sheets, and cut_boundary_sheets. "
            "For each shot return: id, mode ('ref2va' | 'fl2va' | 'passthrough' | 'static_card'), "
            "cast (ordered left-to-right char_id@variant list), extra_refs (optional e.g. 'deepseek@school:side'), "
            "source_characters (matching visual description of each original character), description_en, camera_motion_en, "
            "text_action (optional override of text_policy), and credits (list of detected on-screen staff credits / title / prop text). "
            "ANTI-GARBLE RULE: Never ask H3 video diffusion to synthesize small staff credit overlays; set credit.mode='overlay' "
            "or 'erase' so H3 cleanly removes old credits and `op-agent overlay-credits` composites crisp vector credits at 1080p/4K. "
            "Route static full-screen title cards or prop cards to mode='static_card'."
        ),
        "cast_mappings": plan.get("cast_mappings", []),
        "overview_sheets": plan.get("overview_sheets", []),
        "cut_boundary_sheets": plan.get("cut_boundary_sheets", []),
        "merge_suggestions": compute_merge_suggestions(plan.get("shots", [])),
        "shots": [
            {
                "id": s["id"],
                "frames": s["frames"],
                "start_frame": s["start_frame"],
                "end_frame": s["end_frame"],
                "start_seconds": s["start_seconds"],
                "end_seconds": s["end_seconds"],
                "contact_sheet_path": s.get("contact_sheet_path", ""),
                "current_mode": s.get("mode", "ref2va"),
                "current_cast": s.get("cast", []),
                "current_credits": s.get("credits", []),
            }
            for s in plan.get("shots", [])
        ],
    }
    target = out_path or (paths.runtime_dir / "auto_cast_manifest.json")
    write_json(target, manifest)
    return {
        "manifest_path": str(target),
        "shot_count": len(manifest["shots"]),
        "text_policy": text_policy,
        "overview_sheets": manifest["overview_sheets"],
        "cut_boundary_sheets": manifest["cut_boundary_sheets"],
        "merge_suggestions": manifest["merge_suggestions"],
    }


def apply_cast_decisions(
    cfg: RuntimeConfig,
    project_id: str,
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply structured cast/mode/description/credits decisions to `shot_plan.json` with character-library validation."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml) if paths.project_yaml.is_file() else {}
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    by_id = {s["id"]: s for s in plan.get("shots", [])}
    text_policy = str(plan.get("text_policy") or project_spec.get("text_policy") or "ncop_skip")
    global_credits = list(plan.get("global_credits") or project_spec.get("global_credits") or [])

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

        raw_credits = list(item.get("credits", shot.get("credits", [])))
        credits = _apply_global_credits_policy(raw_credits, text_policy=text_policy, global_credits=global_credits)

        # Auto-promote empty shots with no credits to passthrough when mode was left default
        if "mode" not in item and not normalized_cast and not credits:
            mode = "passthrough"

        shot["mode"] = mode
        shot["cast"] = normalized_cast
        if "extra_refs" in item:
            shot["extra_refs"] = list(item["extra_refs"])
        if "source_characters" in item:
            shot["source_characters"] = list(item["source_characters"])
        if "description_en" in item:
            shot["description_en"] = str(item["description_en"])
        if "camera_motion_en" in item:
            shot["camera_motion_en"] = str(item["camera_motion_en"])
        if "credits" in item or credits != shot.get("credits"):
            shot["credits"] = credits
        if "text_action" in item:
            ta = str(item["text_action"]).strip().lower()
            if ta and ta not in (*TEXT_POLICIES, "static_card"):
                raise ValueError(f"Invalid text_action '{ta}' for shot {sid}")
            shot["text_action"] = ta
        if "static_card_prompt" in item:
            shot["static_card_prompt"] = str(item["static_card_prompt"])
        if "static_card_image" in item:
            shot["static_card_image"] = str(item["static_card_image"])
        if "fl2va_first_frame" in item:
            shot["fl2va_first_frame"] = str(item["fl2va_first_frame"])
        if "fl2va_last_frame" in item:
            shot["fl2va_last_frame"] = str(item["fl2va_last_frame"])
        if "i2v_segments" in item:
            shot["i2v_segments"] = list(item["i2v_segments"])
        if mode == "passthrough":
            shot["status"] = "approved"
        else:
            shot["status"] = "pending"

        updated.append(sid)
        mode_counts[mode] = mode_counts.get(mode, 0) + 1

    merge_suggestions = compute_merge_suggestions(plan.get("shots", []))
    plan["merge_suggestions"] = merge_suggestions
    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)
    return {
        "project_id": project_id,
        "updated_count": len(updated),
        "mode_counts": mode_counts,
        "merge_suggestions": merge_suggestions,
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

    text_policy = str(plan.get("text_policy") or "ncop_skip")
    global_credits = plan.get("global_credits") or []

    system_prompt = (
        "You are an anime OP storyboard, character identification, and text/credits detection expert. "
        "Given original character descriptions/references and 3-frame shot contact sheets (START / MIDDLE / END), "
        "identify which mapped original characters appear in each shot, ordered strictly LEFT-TO-RIGHT by screen position, "
        "and detect any visible staff credit overlays, title cards, or in-world prop text.\n"
        f"Project text_policy = '{text_policy}'. Global credits config: {json.dumps(global_credits, ensure_ascii=False)}.\n"
        "Classification rules:\n"
        "1. If one or more mapped characters appear -> mode='ref2va', cast=[target_refs in left-to-right order], "
        "source_characters=[matching brief visual description in English of each original character in this shot].\n"
        "2. If NO mapped character appears and the shot is pure scenery, props, transitions, or generic unidentifiable extras -> mode='passthrough', cast=[].\n"
        "3. If the shot is a static title card or graphic prop card with large replaceable text -> mode='static_card', cast=[].\n"
        "4. If on-screen staff credits appear in a shot (when text_policy is 'erase' or 'replace_overlay'), list them in `credits` as "
        "[{\"role\": ..., \"original_text\": ..., \"position_hint\": ..., \"orientation\": \"horizontal|vertical_upright|vertical_cw90\", "
        "\"mode\": \"overlay|erase|keep|in_video\"}]. Never ask video diffusion to synthesize small staff credits: use mode='overlay' or 'erase'.\n"
        "Return ONLY a JSON array of objects with keys: id, mode, cast, source_characters, description_en, camera_motion_en, credits."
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
    extra_refs: list[str] | None = None,
    source_characters: list[str] | None = None,
    mode: str | None = None,
    description_en: str | None = None,
    camera_motion_en: str | None = None,
    credits: list[dict[str, Any]] | None = None,
    text_action: str | None = None,
    static_card_image: str | None = None,
    static_card_prompt: str | None = None,
    fl2va_first_frame: str | None = None,
    fl2va_last_frame: str | None = None,
    i2v_segments: list[dict[str, Any]] | None = None,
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
        if extra_refs is not None:
            s["extra_refs"] = list(extra_refs)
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
        if text_action is not None:
            ta = text_action.strip().lower()
            if ta and ta not in (*TEXT_POLICIES, "static_card"):
                raise ValueError(f"Invalid text_action '{ta}'; expected one of {(*TEXT_POLICIES, 'static_card')}")
            s["text_action"] = ta
        if static_card_image is not None:
            s["static_card_image"] = static_card_image
        if static_card_prompt is not None:
            s["static_card_prompt"] = static_card_prompt
        if fl2va_first_frame is not None:
            s["fl2va_first_frame"] = fl2va_first_frame
        if fl2va_last_frame is not None:
            s["fl2va_last_frame"] = fl2va_last_frame
        if i2v_segments is not None:
            s["i2v_segments"] = i2v_segments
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
