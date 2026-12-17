"""Automated VLM / Host-Agent QA review and Ref2VA -> retry -> FL2VA / I2V fallback self-healing state machine."""

from __future__ import annotations

import base64
import json
import logging
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import requests

from .auto_cast import expand_shot_selector
from .cast_library import CharacterLibrary
from .config import ProjectPaths, RuntimeConfig
from .models import IDENTITY_FAILURE_TYPES, QAResult, ShotUnit
from .prompt_compiler import (
    FewShotLibrary,
    apply_surgical_qa_revision,
    compile_shot_prompt,
    patch_prompt_file_in_place,
)
from .prompt_validator import validate_h3_prompt
from .renderer import _cast_mapping_index, render_project
from .utils import read_json, read_yaml, sha256_file, utc_now_iso, write_json

logger = logging.getLogger("op_agent.auto_qa")

VALID_FALLBACK_POLICIES = ("recommend", "auto_i2v", "auto_fl2va")


def _parse_json_reply(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object from QA VLM, got {type(data).__name__}")
    return data


def _parse_fps_float(fps_str: str) -> float:
    try:
        return float(Fraction(str(fps_str)))
    except Exception:
        return 24000 / 1001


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
        f'- {c.get("role", "")}: mode={c.get("mode", "overlay")} text="{c.get("replacement_text", "")}"'
        for c in shot.credits
    )
    metrics = (shot.attempts[-1].get("metrics") or {}) if shot.attempts else {}
    metrics_lines: list[str] = []
    if metrics.get("ssim_mean") is not None:
        metrics_lines.append(
            f"Programmatic SSIM(source vs render): mean={metrics['ssim_mean']:.4f}, min={metrics.get('ssim_min')}"
        )
    if metrics.get("copy_risk"):
        metrics_lines.append(
            "WARNING: High SSIM copy_risk detected (>= 0.90) — verify strictly whether the original anime character was copied instead of replaced!"
        )
    if metrics.get("black_frame_ratio") is not None and float(metrics["black_frame_ratio"]) > 0.05:
        metrics_lines.append(
            f"WARNING: black_frame_ratio={metrics['black_frame_ratio']:.3f} — check for corrupted/blank frames."
        )
    metrics_block = "\n".join(metrics_lines) if metrics_lines else "(no anomaly flags)"

    system_msg = (
        "You are a strict anime OP video QA reviewer. You inspect a 3-row comparison image:\n"
        "- ROW 1: Original source anime keyframes (adaptive 3-6 samples across the shot or subshots)\n"
        "- ROW 2: Bound target AI girl reference portrait(s)\n"
        "- ROW 3: Rendered output keyframes at the exact same frame indices as ROW 1\n\n"
        "Check FOUR mandatory criteria:\n"
        "1. identity_replaced: Was the original anime character ACTUALLY replaced by the bound AI girl(s) (NOT copied from ROW 1)?\n"
        "2. hair_accessory_consistent: Do hair color/style, eyes, signature ears/tail/clips, and outfit match ROW 2?\n"
        "3. anatomy_clean: Are faces, limbs, and cel-anime linework free of severe distortion or character-bleed?\n"
        "4. text_accurate: If credits are mode='overlay' or 'erase', old overlaid credits should be cleanly erased (no garbled diffusion text); "
        "if mode='in_video', requested replacement text must appear cleanly.\n\n"
        "Return ONLY a JSON object with keys:\n"
        '  "passed": boolean,\n'
        '  "overall_score": number (0-10),\n'
        '  "identity_replaced": boolean,\n'
        '  "hair_accessory_consistent": boolean,\n'
        '  "anatomy_clean": boolean,\n'
        '  "text_accurate": boolean,\n'
        '  "failure_type": one of ["none","identity_not_replaced","identity_drift","character_bleed","severe_occlusion","text_error","anatomy_artifact","other"],\n'
        '  "feedback_en": concise English diagnosis,\n'
        '  "suggested_fix_sentence_en": ONE concrete surgical English sentence to add to the H3 prompt if failed (empty if passed),\n'
        '  "recommended_fallback_mode": one of ["","fl2va","i2v_fallback","i2v_segments"] (leave "" if passed or simple Ref2VA retry; '
        'use "fl2va" if start+end keyframes can lock the transition, "i2v_fallback" for single-keyframe redraw, "i2v_segments" for multi-beat fast motion).'
    )

    b64 = base64.b64encode(qa_grid_path.read_bytes()).decode("ascii")
    user_text = (
        f"Shot {shot.id} | Current mode: {shot.mode} | Attempt #{len(shot.attempts)} | "
        f"Ref2VA failures so far: {shot.ref2va_failures}/{shot.fallback_threshold}\n"
        f"Programmatic pre-check metrics:\n{metrics_block}\n"
        f"Expected cast:\n{cast_spec or '(none - text/prop shot)'}\n"
        f"Expected text/credit policy:\n{credit_spec or '(none)'}\n"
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

    rec_fallback = str(raw.get("recommended_fallback_mode", "") or "").strip().lower()
    if rec_fallback not in ("", "fl2va", "i2v_fallback", "i2v_segments"):
        rec_fallback = ""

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
        recommended_fallback_mode=rec_fallback,
        reviewer=f"vlm:{cfg.llm.vlm_model}",
        reviewed_at=utc_now_iso(),
    )


def _patch_or_compile_prompt(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    shot: ShotUnit,
    lib: CharacterLibrary,
    cmap: dict[str, dict[str, Any]],
    few_shot: FewShotLibrary,
    resolved_cast: list[Any],
    added_sentence: str,
    target_mode: str,
    text_policy: str = "",
    fps_float: float = 24000 / 1001,
) -> tuple[Path, bool, bool]:
    """Patch existing on-disk prompt file in-place (preserving Host-Agent SSoT); compile only if missing."""
    canonical = paths.prompts_dir / f"shot_{shot.id}_{target_mode}.txt"
    existing: Path | None = None
    if shot.prompt_path:
        cand = Path(shot.prompt_path)
        if cand.is_file() and target_mode in cand.name:
            existing = cand
    if existing is None and canonical.is_file():
        existing = canonical

    if existing is not None:
        patched = patch_prompt_file_in_place(
            existing,
            target_mode,
            added_sentence,
            resolved_cast=resolved_cast,
        )
        val_mode = "fl2va" if target_mode == "fl2va" else ("i2va" if target_mode == "i2v_fallback" else "ref2va")
        report = validate_h3_prompt(patched, val_mode)
        if report.valid:
            shot.prompt_path = str(existing)
            return existing, True, True
        logger.warning(
            "In-place patched prompt for shot %s (%s) failed validation (%s); falling back to clean recompile.",
            shot.id,
            existing,
            "; ".join(report.errors),
        )

    prompt, report, _ = compile_shot_prompt(
        cfg,
        lib,
        shot,
        cmap,
        few_shot,
        use_llm=False,
        mode_override=target_mode,
        text_policy=text_policy,
        fps_float=fps_float,
        extra_ref_count=len(shot.extra_refs),
    )
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text(prompt, encoding="utf-8")
    shot.prompt_path = str(canonical)
    shot.prompt_source = "template"
    return canonical, report.valid, False


def apply_qa_state_transition(
    *,
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    shot: ShotUnit,
    qa: QAResult,
    lib: CharacterLibrary,
    cmap: dict[str, dict[str, Any]],
    few_shot: FewShotLibrary,
    fallback_policy: str = "recommend",
    text_policy: str = "",
    fps_float: float = 24000 / 1001,
) -> dict[str, Any]:
    """Core self-healing state machine:
    - Pass -> `approved`
    - Ref2VA identity fail #1 (< fallback_threshold) -> patch prompt SSoT in-place with 1 surgical sentence + new seed -> `retry_ref2va`
    - Ref2VA consecutive fail >= fallback_threshold (default 2):
        * If `qa.recommended_fallback_mode` explicitly picks `fl2va` / `i2v_fallback` / `i2v_segments`, switch immediately.
        * Else if `fallback_policy == "auto_fl2va"` -> switch to `fl2va` (`fallback_fl2va`).
        * Else if `fallback_policy == "auto_i2v"` -> switch to `i2v_fallback` (`fallback_i2v`).
        * Else (`fallback_policy == "recommend"`, default) -> set `fallback_recommended` with diagnosis so Host Agent picks FL2VA vs I2V vs multi-segment I2V.
    - Exceeded max_total_attempts -> `needs_human`
    """
    policy = (fallback_policy or "recommend").strip().lower()
    if policy not in VALID_FALLBACK_POLICIES:
        raise ValueError(f"Invalid fallback_policy '{policy}'; expected one of {VALID_FALLBACK_POLICIES}")

    if shot.attempts:
        shot.attempts[-1]["qa_result"] = qa.to_dict()

    # Case 1: Passed QA
    if qa.passed:
        shot.status = "approved"
        shot.fallback_recommendation = None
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
            rec_mode = (qa.recommended_fallback_mode or "").strip().lower()
            if rec_mode in ("fl2va", "i2v_fallback", "i2v_segments"):
                chosen_fallback = rec_mode
            elif policy == "auto_fl2va":
                chosen_fallback = "fl2va"
            elif policy == "auto_i2v":
                chosen_fallback = "i2v_fallback"
            else:
                chosen_fallback = "recommend"

            if chosen_fallback == "recommend":
                last_metrics = (shot.attempts[-1].get("metrics") or {}) if shot.attempts else {}
                rec = {
                    "ref2va_failures": shot.ref2va_failures,
                    "failure_type": qa.failure_type,
                    "feedback_en": qa.feedback_en,
                    "last_metrics": last_metrics,
                    "options": [
                        {
                            "mode": "fl2va",
                            "when": "First + last keyframes cleanly anchor the start/end pose and camera transition",
                        },
                        {
                            "mode": "i2v_fallback",
                            "when": "Single redrawn keyframe + concrete H3 motion beats Ref2VA identity bleed",
                        },
                        {
                            "mode": "i2v_segments",
                            "when": "Multi-beat or rapid-action shot requires splitting into multiple I2V segments (--i2v-segments-json)",
                        },
                    ],
                    "next_step": (
                        f"Choose fallback via `op-agent set-shot --project {paths.root.name} --shots {shot.id} "
                        f"--mode fl2va|i2v_fallback` (or re-run auto-qa with --fallback-policy auto_fl2va|auto_i2v)."
                    ),
                }
                shot.status = "fallback_recommended"
                shot.fallback_recommendation = rec
                return {
                    "shot_id": shot.id,
                    "action": "fallback_recommended",
                    "mode": shot.mode,
                    "status": shot.status,
                    "ref2va_failures": shot.ref2va_failures,
                    "new_seed": shot.current_seed,
                    "reason": qa.feedback_en or qa.failure_type,
                    "recommendation": rec,
                }

            if chosen_fallback == "fl2va":
                shot.mode = "fl2va"
                shot.status = "fallback_fl2va"
                shot.fallback_recommendation = None
                prompt, report, _ = compile_shot_prompt(
                    cfg,
                    lib,
                    shot,
                    cmap,
                    few_shot,
                    use_llm=False,
                    mode_override="fl2va",
                    text_policy=text_policy,
                    fps_float=fps_float,
                )
                pfile = paths.prompts_dir / f"shot_{shot.id}_fl2va.txt"
                pfile.parent.mkdir(parents=True, exist_ok=True)
                pfile.write_text(prompt, encoding="utf-8")
                shot.prompt_path = str(pfile)
                shot.prompt_source = "template"
                return {
                    "shot_id": shot.id,
                    "action": "downgraded_to_fl2va",
                    "mode": shot.mode,
                    "status": shot.status,
                    "ref2va_failures": shot.ref2va_failures,
                    "new_seed": shot.current_seed,
                    "prompt_path": str(pfile),
                    "prompt_valid": report.valid,
                    "reason": qa.feedback_en or qa.failure_type,
                }

            # i2v_fallback (or i2v_segments)
            shot.mode = "i2v_fallback"
            shot.status = "fallback_i2v"
            shot.fallback_recommendation = None
            prompt, report, _ = compile_shot_prompt(
                cfg,
                lib,
                shot,
                cmap,
                few_shot,
                use_llm=False,
                mode_override="i2v_fallback",
                text_policy=text_policy,
                fps_float=fps_float,
            )
            pfile = paths.prompts_dir / f"shot_{shot.id}_i2v_fallback.txt"
            pfile.parent.mkdir(parents=True, exist_ok=True)
            pfile.write_text(prompt, encoding="utf-8")
            shot.prompt_path = str(pfile)
            shot.prompt_source = "template"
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

        # Still under fallback threshold: surgical 1-sentence in-place prompt patch + new seed
        added_sentence = apply_surgical_qa_revision(shot, qa, resolved_cast, src_descs)
        shot.status = "retry_ref2va"
        pfile, pvalid, patched_in_place = _patch_or_compile_prompt(
            cfg=cfg,
            paths=paths,
            shot=shot,
            lib=lib,
            cmap=cmap,
            few_shot=few_shot,
            resolved_cast=resolved_cast,
            added_sentence=added_sentence,
            target_mode="ref2va",
            text_policy=text_policy,
            fps_float=fps_float,
        )
        return {
            "shot_id": shot.id,
            "action": "retry_ref2va",
            "mode": shot.mode,
            "status": shot.status,
            "ref2va_failures": shot.ref2va_failures,
            "new_seed": shot.current_seed,
            "added_prompt_sentence": added_sentence,
            "patched_in_place": patched_in_place,
            "prompt_path": str(pfile),
            "prompt_valid": pvalid,
        }

    # Case 4: Already in fl2va / i2v_fallback / static_card and failed, still below max_total_attempts
    added_sentence = apply_surgical_qa_revision(shot, qa, resolved_cast, src_descs)
    if shot.mode == "fl2va":
        shot.status = "fallback_fl2va"
    elif shot.mode == "i2v_fallback":
        shot.status = "fallback_i2v"
    else:
        shot.status = "pending"

    patched_in_place = False
    pvalid = True
    pfile_str = shot.prompt_path
    if shot.mode in ("fl2va", "i2v_fallback"):
        pfile, pvalid, patched_in_place = _patch_or_compile_prompt(
            cfg=cfg,
            paths=paths,
            shot=shot,
            lib=lib,
            cmap=cmap,
            few_shot=few_shot,
            resolved_cast=resolved_cast,
            added_sentence=added_sentence,
            target_mode=shot.mode,
            text_policy=text_policy,
            fps_float=fps_float,
        )
        pfile_str = str(pfile)

    return {
        "shot_id": shot.id,
        "action": f"retry_{shot.mode}",
        "mode": shot.mode,
        "status": shot.status,
        "new_seed": shot.current_seed,
        "added_prompt_sentence": added_sentence,
        "patched_in_place": patched_in_place,
        "prompt_path": pfile_str,
        "prompt_valid": pvalid,
    }


def approve_shot_attempt(
    cfg: RuntimeConfig,
    project_id: str,
    shot_id: str,
    *,
    attempt_no: int | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Manually approve & lock any historical attempt (or latest attempt) for a shot."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    by_id_idx = {s["id"]: i for i, s in enumerate(plan.get("shots", []))}
    if shot_id not in by_id_idx:
        raise KeyError(f"Shot ID '{shot_id}' not found in {paths.shot_plan_json}")

    idx = by_id_idx[shot_id]
    shot = ShotUnit.from_dict(plan["shots"][idx])

    if shot.mode == "passthrough" and not shot.attempts:
        raw_clip = Path(shot.raw_clip_path) if shot.raw_clip_path else (paths.shots_raw_dir / f"shot_{shot.id}.mp4")
        if not raw_clip.is_file():
            raise FileNotFoundError(f"Passthrough raw clip not found for shot {shot.id}: {raw_clip}")
        shot.status = "approved"
        shot.approved_attempt = 0
        shot.approved_video = str(raw_clip)
        shot.approved_sha256 = sha256_file(raw_clip)
        shot.fallback_recommendation = None
        if note:
            shot.notes = note
        plan["shots"][idx] = shot.to_dict()
        plan["updated_at"] = utc_now_iso()
        write_json(paths.shot_plan_json, plan)
        return {
            "project_id": project_id,
            "shot_id": shot.id,
            "mode": shot.mode,
            "status": shot.status,
            "approved_attempt": 0,
            "approved_video": shot.approved_video,
            "approved_sha256": shot.approved_sha256,
        }

    if not shot.attempts:
        raise ValueError(f"Shot {shot.id} has no rendered attempts yet. Run `op-agent render` first.")

    selected_att: dict[str, Any] | None = None
    if attempt_no is None:
        selected_att = shot.attempts[-1]
    else:
        for att in shot.attempts:
            if int(att.get("attempt_no", -1)) == int(attempt_no):
                selected_att = att
                break
        if selected_att is None:
            avail = [int(a.get("attempt_no", 0)) for a in shot.attempts]
            raise ValueError(f"Attempt #{attempt_no} not found for shot {shot.id}. Available attempts: {avail}")

    vid_str = str(selected_att.get("aligned_video_path") or "")
    if not vid_str or not Path(vid_str).is_file():
        raise FileNotFoundError(
            f"Aligned video missing for shot {shot.id} attempt #{selected_att.get('attempt_no')}: {vid_str}"
        )
    vid_path = Path(vid_str)
    actual_sha = sha256_file(vid_path)
    selected_att["aligned_video_sha256"] = actual_sha
    selected_att["manually_approved_at"] = utc_now_iso()

    shot.status = "approved"
    shot.approved_attempt = int(selected_att["attempt_no"])
    shot.approved_video = str(vid_path)
    shot.approved_sha256 = actual_sha
    shot.fallback_recommendation = None
    if note:
        shot.notes = f"{shot.notes}; {note}".strip("; ")

    plan["shots"][idx] = shot.to_dict()
    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)
    return {
        "project_id": project_id,
        "shot_id": shot.id,
        "mode": str(selected_att.get("mode", shot.mode)),
        "status": shot.status,
        "approved_attempt": shot.approved_attempt,
        "approved_video": shot.approved_video,
        "approved_sha256": shot.approved_sha256,
        "metrics": selected_att.get("metrics", {}),
    }


def export_pending_qa(cfg: RuntimeConfig, project_id: str, out_path: Path | None = None) -> dict[str, Any]:
    """Export rendered shots awaiting QA (plus metrics & fallback recommendations) for Host-Agent inspection."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    pending = []
    fallback_recommended = []
    for s in plan.get("shots", []):
        if s.get("status") == "rendered" and s.get("attempts"):
            last = s["attempts"][-1]
            metrics = last.get("metrics") or {}
            pending.append(
                {
                    "shot_id": s["id"],
                    "mode": s["mode"],
                    "attempt_no": last["attempt_no"],
                    "cast": s.get("cast", []),
                    "extra_refs": s.get("extra_refs", []),
                    "credits": s.get("credits", []),
                    "qa_grid_path": last.get("qa_grid_path", ""),
                    "aligned_video_path": last.get("aligned_video_path", ""),
                    "prompt_path": last.get("prompt_path") or s.get("prompt_path", ""),
                    "prompt_source": s.get("prompt_source", ""),
                    "metrics": metrics,
                    "copy_risk": bool(metrics.get("copy_risk", False)),
                    "ref2va_failures": s.get("ref2va_failures", 0),
                    "fallback_threshold": s.get("fallback_threshold", 2),
                }
            )
        elif s.get("status") == "fallback_recommended":
            fallback_recommended.append(
                {
                    "shot_id": s["id"],
                    "mode": s["mode"],
                    "ref2va_failures": s.get("ref2va_failures", 0),
                    "recommendation": s.get("fallback_recommendation"),
                }
            )
    target = out_path or (paths.runtime_dir / "pending_qa_manifest.json")
    write_json(
        target,
        {
            "project_id": project_id,
            "pending_count": len(pending),
            "fallback_recommended_count": len(fallback_recommended),
            "shots": pending,
            "fallback_recommended": fallback_recommended,
        },
    )
    return {
        "manifest_path": str(target),
        "pending_count": len(pending),
        "fallback_recommended_count": len(fallback_recommended),
        "shots": pending,
        "fallback_recommended": fallback_recommended,
    }


def apply_qa_reviews(
    cfg: RuntimeConfig,
    project_id: str,
    reviews: list[dict[str, Any]],
    *,
    fallback_policy: str = "recommend",
) -> dict[str, Any]:
    """Ingest structured QA review objects (from a Host AI Agent or external tool) through the state machine."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = _cast_mapping_index(plan)
    text_policy = str(plan.get("text_policy") or project_spec.get("text_policy") or "ncop_skip")
    fps_float = _parse_fps_float(str(plan.get("fps", "24000/1001")))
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
            recommended_fallback_mode=str(item.get("recommended_fallback_mode", "") or "").strip().lower(),
            reviewer=str(item.get("reviewer", "host_agent")),
            reviewed_at=utc_now_iso(),
        )
        t = apply_qa_state_transition(
            cfg=cfg,
            paths=paths,
            shot=shot,
            qa=qa,
            lib=lib,
            cmap=cmap,
            few_shot=few_shot,
            fallback_policy=fallback_policy,
            text_policy=text_policy,
            fps_float=fps_float,
        )
        plan["shots"][idx] = shot.to_dict()
        transitions.append(t)

    plan["updated_at"] = utc_now_iso()
    write_json(paths.shot_plan_json, plan)

    needs_human = [s["id"] for s in plan["shots"] if s["status"] == "needs_human"]
    needs_rerun = [
        s["id"] for s in plan["shots"] if s["status"] in ("retry_ref2va", "fallback_i2v", "fallback_fl2va")
    ]
    fallback_rec = [s["id"] for s in plan["shots"] if s["status"] == "fallback_recommended"]
    approved_count = sum(1 for s in plan["shots"] if s["status"] == "approved")
    return {
        "project_id": project_id,
        "reviewed_count": len(transitions),
        "approved_total": approved_count,
        "total_shots": len(plan["shots"]),
        "needs_rerun": needs_rerun,
        "fallback_recommended": fallback_rec,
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
    fallback_policy: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run VLM QA on rendered shots; with `--auto-heal`, loop render -> QA -> retry/FL2VA/I2V until converged."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    qa_cfg = project_spec.get("qa", {})
    min_score = float(qa_cfg.get("min_pass_score", 7.0))
    eff_fallback_policy = fallback_policy or (
        str(qa_cfg.get("auto_heal_fallback_policy", "auto_i2v"))
        if auto_heal
        else str(qa_cfg.get("fallback_policy", "recommend"))
    )
    text_policy = str(project_spec.get("text_policy") or "ncop_skip")
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)

    all_transitions: list[dict[str, Any]] = []
    rounds = 0

    while True:
        rounds += 1
        plan = read_json(paths.shot_plan_json)
        cmap = _cast_mapping_index(plan)
        fps_float = _parse_fps_float(str(plan.get("fps", "24000/1001")))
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

            t = apply_qa_state_transition(
                cfg=cfg,
                paths=paths,
                shot=shot,
                qa=qa,
                lib=lib,
                cmap=cmap,
                few_shot=few_shot,
                fallback_policy=eff_fallback_policy,
                text_policy=text_policy,
                fps_float=fps_float,
            )
            plan["shots"][idx] = shot.to_dict()
            round_transitions.append(t)

        plan["updated_at"] = utc_now_iso()
        write_json(paths.shot_plan_json, plan)
        all_transitions.extend(round_transitions)

        rerun_ids = [
            s["id"]
            for s in plan["shots"]
            if s["id"] in target_ids and s["status"] in ("retry_ref2va", "fallback_i2v", "fallback_fl2va")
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
    needs_rerun = [
        s["id"]
        for s in final_plan["shots"]
        if s["status"] in ("retry_ref2va", "fallback_i2v", "fallback_fl2va")
    ]
    fallback_rec = [s["id"] for s in final_plan["shots"] if s["status"] == "fallback_recommended"]
    approved_count = sum(1 for s in final_plan["shots"] if s["status"] == "approved")

    return {
        "project_id": project_id,
        "dry_run": dry_run,
        "fallback_policy": eff_fallback_policy,
        "rounds": rounds,
        "approved_total": approved_count,
        "total_shots": len(final_plan["shots"]),
        "needs_rerun": needs_rerun,
        "fallback_recommended": fallback_rec,
        "needs_human": needs_human,
        "transitions": all_transitions,
    }
