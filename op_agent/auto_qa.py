"""Automated VLM / Host-Agent QA review and Ref2VA -> retry -> I2V fallback self-healing state machine."""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

import requests

from .auto_cast import expand_shot_selector
from .cast_library import CharacterLibrary
from .config import ProjectPaths, RuntimeConfig
from .models import IDENTITY_FAILURE_TYPES, QAResult, ShotUnit
from .prompt_compiler import FewShotLibrary, apply_surgical_qa_revision, compile_shot_prompt
from .renderer import _cast_mapping_index, render_project
from .utils import read_json, read_yaml, utc_now_iso, write_json

logger = logging.getLogger("op_agent.auto_qa")


def _parse_json_reply(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object from QA VLM, got {type(data).__name__}")
    return data


def evaluate_qa_grid_vlm(
    cfg: RuntimeConfig,
    shot: ShotUnit,
    qa_grid_path: Path,
    lib: CharacterLibrary,
    min_pass_score: float = 7.0,
) -> QAResult:
    """Call multimodal VLM to grade a shot's 3-row QA comparison grid (Source / Portraits / Rendered)."""
    if not cfg.llm.vlm_api_key:
        raise RuntimeError(
            "VLM_API_KEY is not configured. Set VLM_API_KEY in .env or use host-Agent QA mode: "
            "`op-agent auto-qa --project <id> --export-pending` then `--apply-review <json>`."
        )
    if not qa_grid_path.is_file():
        raise FileNotFoundError(f"QA grid image missing for shot {shot.id}: {qa_grid_path}")

    cast_spec = "\n".join(
        f"- <Picture {i}> {lib.resolve(ref).ref}: {lib.resolve(ref).combined_appearance_en} "
        f"(anatomy: {lib.resolve(ref).profile.anatomy_constraints_en})"
        for i, ref in enumerate(shot.cast, 1)
    )
    credit_spec = "\n".join(
        f'- {c.get("role","")}: must read "{c.get("replacement_text","")}"' for c in shot.credits
    )

    system_msg = (
        "You are a strict anime OP video QA reviewer. You inspect a 3-row comparison image:\n"
        "- ROW 1: Original source anime keyframes (Start / Middle / End)\n"
        "- ROW 2: Bound target AI girl reference portrait(s)\n"
        "- ROW 3: Rendered output keyframes (Start / Middle / End)\n\n"
        "Check FOUR mandatory criteria:\n"
        "1. identity_replaced: Was the original anime character ACTUALLY replaced by the bound AI girl(s) (NOT copied from ROW 1)?\n"
        "2. hair_accessory_consistent: Do hair color/style, eyes, signature ears/tail/clips, and outfit match ROW 2?\n"
        "3. anatomy_clean: Are faces, limbs, and cel-anime linework free of severe distortion or character-bleed?\n"
        "4. text_accurate: Are requested replacement credits/titles rendered cleanly with no leftover original text?\n\n"
        "Return ONLY a JSON object with keys:\n"
        '  "passed": boolean,\n'
        '  "overall_score": number (0-10),\n'
        '  "identity_replaced": boolean,\n'
        '  "hair_accessory_consistent": boolean,\n'
        '  "anatomy_clean": boolean,\n'
        '  "text_accurate": boolean,\n'
        '  "failure_type": one of ["none","identity_not_replaced","identity_drift","character_bleed","severe_occlusion","text_error","anatomy_artifact","other"],\n'
        '  "feedback_en": concise English diagnosis,\n'
        '  "suggested_fix_sentence_en": ONE concrete surgical English sentence to add to the H3 prompt if failed (empty if passed).'
    )

    b64 = base64.b64encode(qa_grid_path.read_bytes()).decode("ascii")
    user_text = (
        f"Shot {shot.id} | Current mode: {shot.mode} | Attempt #{len(shot.attempts)}\n"
        f"Expected cast:\n{cast_spec or '(none - text/prop shot)'}\n"
        f"Expected text replacements:\n{credit_spec or '(none)'}\n"
        f"Minimum passing score: {min_pass_score}/10. Evaluate ROW 3 against ROW 1 and ROW 2."
    )

    resp = requests.post(
        f"{cfg.llm.vlm_api_base}/chat/completions",
        headers={"Authorization": f"Bearer {cfg.llm.vlm_api_key}", "Content-Type": "application/json"},
        json={
            "model": cfg.llm.vlm_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        },
        timeout=cfg.llm.timeout_sec,
    )
    resp.raise_for_status()
    raw = _parse_json_reply(resp.json()["choices"][0]["message"]["content"])
    score = float(raw.get("overall_score", 0.0))
    identity_ok = bool(raw.get("identity_replaced", False))
    passed = bool(raw.get("passed", False)) and identity_ok and score >= min_pass_score
    failure_type = "none" if passed else str(raw.get("failure_type", "other"))
    if not passed and not identity_ok and failure_type == "none":
        failure_type = "identity_not_replaced"

    return QAResult(
        passed=passed,
        overall_score=score,
        identity_replaced=identity_ok,
        hair_accessory_consistent=bool(raw.get("hair_accessory_consistent", passed)),
        anatomy_clean=bool(raw.get("anatomy_clean", passed)),
        text_accurate=bool(raw.get("text_accurate", True)),
        failure_type=failure_type,
        feedback_en=str(raw.get("feedback_en", "")),
        suggested_fix_sentence_en=str(raw.get("suggested_fix_sentence_en", "")),
        reviewer=f"vlm:{cfg.llm.vlm_model}",
        reviewed_at=utc_now_iso(),
    )


def apply_qa_state_transition(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    shot: ShotUnit,
    qa: QAResult,
    lib: CharacterLibrary,
    cmap: dict[str, dict[str, Any]],
    few_shot: FewShotLibrary,
) -> dict[str, Any]:
    """Core self-healing state machine:
    - Pass -> `approved`
    - Ref2VA identity fail #1 (< fallback_threshold) -> surgical 1-sentence prompt patch + new seed -> `retry_ref2va`
    - Ref2VA consecutive fail >= fallback_threshold (default 2) -> switch to `i2v_fallback` + compile I2VA prompt -> `fallback_i2v`
    - Exceeded max_total_attempts -> `needs_human`
    """
    if shot.attempts:
        shot.attempts[-1]["qa_result"] = qa.to_dict()

    # Case 1: Passed QA
    if qa.passed:
        shot.status = "approved"
        if shot.attempts:
            last = shot.attempts[-1]
            shot.approved_attempt = int(last["attempt_no"])
            shot.approved_video = str(last.get("aligned_video_path", ""))
            shot.approved_sha256 = str(last.get("aligned_video_sha256", ""))
        return {
            "shot_id": shot.id,
            "action": "approved",
            "mode": shot.mode,
            "status": shot.status,
            "score": qa.overall_score,
        }

    # Case 2: Reached max attempts -> escalate to needs_human list
    attempts_done = len(shot.attempts)
    if attempts_done >= shot.max_total_attempts:
        shot.status = "needs_human"
        shot.notes = f"Max attempts ({shot.max_total_attempts}) reached. Last QA: {qa.failure_type} - {qa.feedback_en}"
        return {
            "shot_id": shot.id,
            "action": "needs_human",
            "mode": shot.mode,
            "status": shot.status,
            "failure_type": qa.failure_type,
            "feedback": qa.feedback_en,
        }

    resolved_cast = [lib.resolve(ref) for ref in shot.cast]
    src_descs = [
        shot.source_characters[i]
        if i < len(shot.source_characters) and shot.source_characters[i].strip()
        else cmap.get(rc.ref, {}).get("source_appearance_en", f"character #{i + 1}")
        for i, rc in enumerate(resolved_cast)
    ]

    # Always mutate seed deterministically so retries explore a clean trajectory
    shot.current_seed = int(shot.current_seed) + 1009

    # Case 3: Ref2VA failure -> check fallback threshold
    if shot.mode == "ref2va":
        is_identity_issue = (not qa.identity_replaced) or (qa.failure_type in IDENTITY_FAILURE_TYPES)
        if is_identity_issue:
            shot.ref2va_failures += 1

        if shot.ref2va_failures >= shot.fallback_threshold and shot.cast:
            # Automatic self-healing downgrade: Ref2VA -> I2V First-Frame Redraw
            shot.mode = "i2v_fallback"
            shot.status = "fallback_i2v"
            prompt, report, _ = compile_shot_prompt(cfg, lib, shot, cmap, few_shot, use_llm=False)
            pfile = paths.prompts_dir / f"shot_{shot.id}_i2v_fallback.txt"
            pfile.parent.mkdir(parents=True, exist_ok=True)
            pfile.write_text(prompt, encoding="utf-8")
            shot.prompt_path = str(pfile)
            return {
                "shot_id": shot.id,
                "action": "downgraded_to_i2v_fallback",
                "mode": shot.mode,
                "status": shot.status,
                "ref2va_failures": shot.ref2va_failures,
                "new_seed": shot.current_seed,
                "prompt_path": str(pfile),
                "prompt_valid": report.valid,
                "reason": qa.feedback_en or qa.failure_type,
            }

        # Still under fallback threshold: surgical 1-sentence prompt revision + new seed
        added_sentence = apply_surgical_qa_revision(shot, qa, resolved_cast, src_descs)
        shot.status = "retry_ref2va"
        prompt, report, _ = compile_shot_prompt(cfg, lib, shot, cmap, few_shot, use_llm=False)
        pfile = paths.prompts_dir / f"shot_{shot.id}_ref2va.txt"
        pfile.parent.mkdir(parents=True, exist_ok=True)
        pfile.write_text(prompt, encoding="utf-8")
        shot.prompt_path = str(pfile)
        return {
            "shot_id": shot.id,
            "action": "retry_ref2va",
            "mode": shot.mode,
            "status": shot.status,
            "ref2va_failures": shot.ref2va_failures,
            "new_seed": shot.current_seed,
            "added_prompt_sentence": added_sentence,
            "prompt_path": str(pfile),
            "prompt_valid": report.valid,
        }

    # Case 4: Already in i2v_fallback (or static_card) and failed, still below max_total_attempts
    added_sentence = apply_surgical_qa_revision(shot, qa, resolved_cast, src_descs)
    shot.status = "fallback_i2v" if shot.mode == "i2v_fallback" else "pending"
    if shot.mode == "i2v_fallback":
        prompt, _, _ = compile_shot_prompt(cfg, lib, shot, cmap, few_shot, use_llm=False)
        pfile = paths.prompts_dir / f"shot_{shot.id}_i2v_fallback.txt"
        pfile.parent.mkdir(parents=True, exist_ok=True)
        pfile.write_text(prompt, encoding="utf-8")
        shot.prompt_path = str(pfile)
    return {
        "shot_id": shot.id,
        "action": f"retry_{shot.mode}",
        "mode": shot.mode,
        "status": shot.status,
        "new_seed": shot.current_seed,
        "added_prompt_sentence": added_sentence,
    }


def export_pending_qa(cfg: RuntimeConfig, project_id: str, out_path: Path | None = None) -> dict[str, Any]:
    """Export rendered shots awaiting QA along with their 3-row QA grid image paths for host-Agent inspection."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    pending = []
    for s in plan.get("shots", []):
        if s.get("status") == "rendered" and s.get("attempts"):
            last = s["attempts"][-1]
            pending.append(
                {
                    "shot_id": s["id"],
                    "mode": s["mode"],
                    "attempt_no": last["attempt_no"],
                    "cast": s.get("cast", []),
                    "credits": s.get("credits", []),
                    "qa_grid_path": last.get("qa_grid_path", ""),
                    "aligned_video_path": last.get("aligned_video_path", ""),
                    "ref2va_failures": s.get("ref2va_failures", 0),
                    "fallback_threshold": s.get("fallback_threshold", 2),
                }
            )
    target = out_path or (paths.runtime_dir / "pending_qa_manifest.json")
    write_json(target, {"project_id": project_id, "pending_count": len(pending), "shots": pending})
    return {"manifest_path": str(target), "pending_count": len(pending), "shots": pending}


def apply_qa_reviews(
    cfg: RuntimeConfig,
    project_id: str,
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ingest structured QA review objects (from a host AI Agent or external tool) through the state machine."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = _cast_mapping_index(plan)
    by_id_idx = {s["id"]: i for i, s in enumerate(plan["shots"])}

    transitions = []
    for item in reviews:
        sid = str(item["shot_id"])
        if sid not in by_id_idx:
            raise KeyError(f"Unknown shot_id in QA reviews: {sid}")
        idx = by_id_idx[sid]
        shot = ShotUnit.from_dict(plan["shots"][idx])
        qa = QAResult(
            passed=bool(item["passed"]),
            overall_score=float(item.get("overall_score", 9.0 if item["passed"] else 4.0)),
            identity_replaced=bool(item.get("identity_replaced", item["passed"])),
            hair_accessory_consistent=bool(item.get("hair_accessory_consistent", item["passed"])),
            anatomy_clean=bool(item.get("anatomy_clean", item["passed"])),
            text_accurate=bool(item.get("text_accurate", True)),
            failure_type=str(item.get("failure_type", "none" if item["passed"] else "identity_not_replaced")),
            feedback_en=str(item.get("feedback_en", "")),
            suggested_fix_sentence_en=str(item.get("suggested_fix_sentence_en", "")),
            reviewer=str(item.get("reviewer", "host_agent")),
            reviewed_at=utc_now_iso(),
        )
        t = apply_qa_state_transition(cfg=cfg, paths=paths, shot=shot, qa=qa, lib=lib, cmap=cmap, few_shot=few_shot)
        plan["shots"][idx] = shot.to_dict()
        transitions.append(t)

    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)

    needs_human = [s["id"] for s in plan["shots"] if s["status"] == "needs_human"]
    needs_rerun = [s["id"] for s in plan["shots"] if s["status"] in ("retry_ref2va", "fallback_i2v")]
    approved_count = sum(1 for s in plan["shots"] if s["status"] == "approved")
    return {
        "project_id": project_id,
        "reviewed_count": len(transitions),
        "approved_total": approved_count,
        "total_shots": len(plan["shots"]),
        "needs_rerun": needs_rerun,
        "needs_human": needs_human,
        "transitions": transitions,
    }


def run_auto_qa(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    auto_heal: bool = False,
    max_heal_rounds: int = 4,
    redraw_backend: str = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run VLM QA on rendered shots; with `--auto-heal`, loop render -> QA -> retry/i2v_fallback until converged."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    min_score = float(project_spec.get("qa", {}).get("min_pass_score", 7.0))
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)

    all_transitions: list[dict[str, Any]] = []
    rounds = 0

    while True:
        rounds += 1
        plan = read_json(paths.shot_plan_json)
        cmap = _cast_mapping_index(plan)
        all_ids = [s["id"] for s in plan["shots"]]
        target_ids = set(expand_shot_selector(shots_selector, all_ids)) if shots_selector else set(all_ids)

        round_transitions = []
        for idx, raw_shot in enumerate(plan["shots"]):
            if raw_shot["id"] not in target_ids:
                continue
            shot = ShotUnit.from_dict(raw_shot)
            if shot.status != "rendered":
                continue
            if not shot.attempts:
                continue

            qa_grid = Path(shot.attempts[-1].get("qa_grid_path", ""))
            if dry_run:
                qa = QAResult(
                    passed=True,
                    overall_score=9.0,
                    identity_replaced=True,
                    hair_accessory_consistent=True,
                    anatomy_clean=True,
                    text_accurate=True,
                    failure_type="none",
                    feedback_en="Dry-run simulated QA pass.",
                    reviewer="dry_run",
                    reviewed_at=utc_now_iso(),
                )
            else:
                qa = evaluate_qa_grid_vlm(cfg, shot, qa_grid, lib, min_pass_score=min_score)

            t = apply_qa_state_transition(cfg=cfg, paths=paths, shot=shot, qa=qa, lib=lib, cmap=cmap, few_shot=few_shot)
            plan["shots"][idx] = shot.to_dict()
            round_transitions.append(t)

        plan["updated_at"] = utc_now_iso()
        write_json(paths.shot_plan_json, plan)
        all_transitions.extend(round_transitions)

        rerun_ids = [
            s["id"]
            for s in plan["shots"]
            if s["id"] in target_ids and s["status"] in ("retry_ref2va", "fallback_i2v")
        ]
        if not auto_heal or not rerun_ids or rounds >= max_heal_rounds or dry_run:
            break

        logger.info("Auto-heal round %d: re-rendering %d shot(s): %s", rounds, len(rerun_ids), ",".join(rerun_ids))
        render_project(
            cfg,
            project_id,
            shots_selector=",".join(rerun_ids),
            dry_run=False,
            force=True,
            redraw_backend=redraw_backend,
        )

    final_plan = read_json(paths.shot_plan_json)
    needs_human = [
        {"shot_id": s["id"], "mode": s["mode"], "attempts": len(s.get("attempts", [])), "notes": s.get("notes", "")}
        for s in final_plan["shots"]
        if s["status"] == "needs_human"
    ]
    needs_rerun = [s["id"] for s in final_plan["shots"] if s["status"] in ("retry_ref2va", "fallback_i2v")]
    approved_count = sum(1 for s in final_plan["shots"] if s["status"] == "approved")

    return {
        "project_id": project_id,
        "dry_run": dry_run,
        "rounds": rounds,
        "approved_total": approved_count,
        "total_shots": len(final_plan["shots"]),
        "needs_rerun": needs_rerun,
        "needs_human": needs_human,
        "transitions": all_transitions,
    }
