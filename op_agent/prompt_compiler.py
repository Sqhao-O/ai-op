"""MiniMax H3 prompt compiler backed by skills/h3-prompt-writing + 59 golden Few-Shot prompts."""

from __future__ import annotations

import base64
import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .cast_library import CharacterLibrary, ResolvedCharacter
from .config import RuntimeConfig
from .models import QAResult, ShotUnit
from .prompt_validator import I2VA_ALIGNMENT_LINE, ValidationReport, validate_h3_prompt

logger = logging.getLogger("op_agent.prompt_compiler")

DEFAULT_ANIME_STYLE_EN = (
    "The target video keeps the 2D-animated television anime style of <Video 1>, "
    "with flat cel shading, two-tone shadows and clean dark linework."
)


@dataclass
class FewShotExample:
    unit: str
    mode: str  # ref2va | i2va
    num_refs: int
    has_credits: bool
    is_multi_shot: bool
    path: Path
    text: str


class FewShotLibrary:
    """Indexes the 59 validated H3 prompts in `prompts/` + `prompts/index.csv` for Few-Shot retrieval."""

    def __init__(self, prompts_dir: Path):
        self.prompts_dir = Path(prompts_dir)
        self.examples: list[FewShotExample] = []
        self._load()

    def _load(self) -> None:
        index_csv = self.prompts_dir / "index.csv"
        if not index_csv.is_file():
            return
        with index_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("kind") != "executed":
                    continue
                pfile = (row.get("prompt") or "").strip()
                if not pfile:
                    continue
                full = self.prompts_dir / pfile
                if not full.is_file():
                    continue
                text = full.read_text(encoding="utf-8-sig").strip()
                is_i2va = "integrated_multimodal_description:" in text
                mode = "i2va" if is_i2va else "ref2va"
                refs_col = (row.get("reference_images") or "").strip()
                num_refs = len([r for r in refs_col.split("|") if r.strip()]) if refs_col else 0
                has_credits = bool(re.search(r'"[^"]+"', text)) and ("credit" in text.lower() or "title" in text.lower() or "name" in text.lower())
                is_multi_shot = "[Shot 2]" in text
                self.examples.append(
                    FewShotExample(
                        unit=row["unit"],
                        mode=mode,
                        num_refs=num_refs,
                        has_credits=has_credits,
                        is_multi_shot=is_multi_shot,
                        path=full,
                        text=text,
                    )
                )

    def retrieve(
        self,
        *,
        mode: str = "ref2va",
        num_refs: int = 1,
        has_credits: bool = False,
        is_multi_shot: bool = False,
        k: int = 2,
    ) -> list[FewShotExample]:
        pool = [ex for ex in self.examples if ex.mode == mode]
        if not pool:
            return []

        def score(ex: FewShotExample) -> tuple[int, int, int, int]:
            # Prefer official 6-section format (no legacy text_replacements)
            official_bonus = 0 if "text_replacements:" not in ex.text else 10
            credit_diff = 0 if ex.has_credits == has_credits else 2
            multi_diff = 0 if ex.is_multi_shot == is_multi_shot else 2
            ref_diff = abs(ex.num_refs - num_refs)
            return (official_bonus, credit_diff + multi_diff, ref_diff, len(ex.text))

        return sorted(pool, key=score)[:k]


def load_h3_skill_guides(skill_dir: Path) -> dict[str, str]:
    files = {
        "skill": skill_dir / "SKILL.md",
        "base_en": skill_dir / "references" / "base-en.txt",
        "ref_en": skill_dir / "references" / "ref-en.txt",
    }
    return {k: p.read_text(encoding="utf-8-sig") for k, p in files.items() if p.is_file()}


def _is_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text))


def _format_mm_ss_mmm(seconds: float) -> str:
    total_ms = max(1, round(seconds * 1000))
    mins, rem_ms = divmod(total_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{mins:02d}:{secs:02d}.{ms:03d}"


def _extract_expected_quoted_texts(credits: list[dict[str, Any]]) -> list[str]:
    expected: list[str] = []
    for c in credits:
        rep = str(c.get("replacement_text") or "").strip()
        if rep:
            for part in [p.strip() for p in rep.split("/") if p.strip()]:
                expected.append(part)
    return expected


def compile_ref2va_prompt(
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    source_char_descriptions: list[str],
    *,
    anime_style_en: str = DEFAULT_ANIME_STYLE_EN,
    bind_audio_ref: bool = False,
    fps_float: float = 24000 / 1001,
) -> tuple[str, ValidationReport]:
    """Deterministically compile a strict 6-section MiniMax H3 Ref2VA prompt and validate it."""
    scene_desc = (shot.description_en or "").strip() or (
        f"a single television anime shot from <Video 1> ({shot.frames} frames)"
    )
    is_multi = bool(shot.internal_cuts)

    # 1. subject_definitions
    subj_lines: list[str] = []
    if is_multi:
        shot_count = len(shot.internal_cuts) + 1
        subj_lines.append(
            f"<Video 1> is the source video for the target video edit: {shot_count} connected anime shots "
            f"showing {scene_desc.rstrip('.')}."
        )
    else:
        subj_lines.append(
            f"<Video 1> is the source video for the target video edit, a single anime shot showing "
            f"{scene_desc.rstrip('.')}."
        )

    char_subjects: list[tuple[int, ResolvedCharacter, str]] = []
    for idx, rc in enumerate(resolved_cast, start=1):
        src_desc = (
            source_char_descriptions[idx - 1].strip()
            if idx - 1 < len(source_char_descriptions) and source_char_descriptions[idx - 1].strip()
            else f"character #{idx} (from left to right) in <Video 1>"
        )
        subj_lines.append(
            f"<Subject {idx}> is the girl whose appearance comes from <Picture {idx}>, with "
            f"{rc.combined_appearance_en} ({rc.profile.anatomy_constraints_en}), and whose exact screen size, "
            f"position, pose, expression and motion come from {src_desc} in <Video 1>."
        )
        char_subjects.append((idx, rc, src_desc))

    credit_subject_indices: list[tuple[int, dict[str, Any]]] = []
    next_subj_idx = len(char_subjects) + 1
    for cred in shot.credits:
        role = str(cred.get("role") or "on-screen text").strip()
        orig = str(cred.get("original_text") or "").strip()
        pos = str(cred.get("position_hint") or "its original screen region").strip()
        role_clause = f'with label "{role}"' if role else "credit text block"
        orig_clause = f' originally reading "{orig}"' if orig else ""
        subj_lines.append(
            f"<Subject {next_subj_idx}> is the on-screen graphic text block {role_clause}{orig_clause} "
            f"at {pos} in <Video 1>, retaining the original typography, color palette, outline and animation timing."
        )
        credit_subject_indices.append((next_subj_idx, cred))
        next_subj_idx += 1

    if bind_audio_ref:
        subj_lines.append("<Audio 1> is the synchronized original audio track of <Video 1> and is reused in the target video.")

    # 2. summary
    task_types = ["video editing"]
    if resolved_cast:
        task_types.append("reference generation")
    if bind_audio_ref:
        task_types.append("audio reuse")
    prefix = "[" + " + ".join(task_types) + "]"

    summary_parts = [f"{prefix} The target video is an edited version of <Video 1>."]
    if char_subjects:
        replacements = ", ".join(
            f"<Subject {idx}> takes the place of {src_desc}" for idx, _, src_desc in char_subjects
        )
        summary_parts.append(f"From the very first frame, {replacements}.")
    for c_idx, cred in credit_subject_indices:
        role = str(cred.get("role") or "").strip()
        rep = str(cred.get("replacement_text") or "").strip()
        parts = [f'"{p.strip()}"' for p in rep.split("/") if p.strip()]
        quoted = ", ".join(parts)
        if role:
            summary_parts.append(f'In <Subject {c_idx}>, the label "{role}" stays and the text now reads {quoted}.')
        else:
            summary_parts.append(f"<Subject {c_idx}> now reads {quoted}.")
    summary_parts.append("Everything else follows <Video 1>.")

    # 3. retention_analysis
    shot_tags = ", ".join(f"[Shot {i}]" for i in range(1, len(shot.internal_cuts) + 2))
    scope_label = "whole shot" if not is_multi else "all shots"
    changed_items = []
    if char_subjects:
        changed_items.append(f"the {len(char_subjects)} replaced character(s)")
    if credit_subject_indices:
        changed_items.append("the specified credit/title wording")
    changed_str = " and ".join(changed_items) or "the specified edited elements"

    ret_lines = [
        f"<Video 1> ({scope_label}): partially_preserved - the background environment, lighting, props, "
        f"generic passers-by, framing, camera movement, transitions and exact timing are kept; only {changed_str} change."
    ]
    for idx, rc, src_desc in char_subjects:
        ret_lines.append(
            f"<Subject {idx}> (appears in {shot_tags}): fully_preserved - {rc.profile.core_appearance_en} and "
            f"{rc.variant.outfit_en} from <Picture {idx}> are fully retained in place of {src_desc}, "
            f"matching the original screen scale, pose, occlusion and animation timing."
        )
    for c_idx, cred in credit_subject_indices:
        orig = str(cred.get("original_text") or "").strip()
        rep = str(cred.get("replacement_text") or "").strip()
        parts = [f'"{p.strip()}"' for p in rep.split("/") if p.strip()]
        quoted = ", ".join(parts)
        change_clause = f'changes from "{orig}" to {quoted}' if orig else f"is replaced with {quoted}"
        ret_lines.append(
            f"<Subject {c_idx}> (appears in {shot_tags}): partially_preserved - the layout, font style, colors, "
            f"outlines, placement and animation timing are kept; the text {change_clause} with every stroke of the old text removed."
        )
    if bind_audio_ref:
        ret_lines.append("<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's audio track.")

    # 4. detailed_description
    detail_lines = [anime_style_en.strip()]

    # Contrast sentence (battle-tested lesson from docs/02: prevents H3 from copying source when colors/scale are close)
    if char_subjects:
        contrasts = [
            f"{src_desc} becomes <Subject {idx}> ({rc.profile.core_appearance_en}, wearing {rc.variant.outfit_en})"
            for idx, rc, src_desc in char_subjects
        ]
        detail_lines.append(
            "From the very first frame, perform a complete identity and costume swap: "
            + "; ".join(contrasts)
            + ". Preserve the exact source head angles, profiles, occlusions, distance scale and motion without freezing into a frontal portrait."
        )

    cam_sentence = (
        shot.camera_motion_en.strip().rstrip(".") + "."
        if shot.camera_motion_en.strip()
        else "The camera follows the exact framing, angle, movement and timing of <Video 1>."
    )

    # Credit rendering rules (vertical CW90 for English vs upright for CJK)
    credit_clauses: list[str] = []
    for c_idx, cred in credit_subject_indices:
        role = str(cred.get("role") or "").strip()
        rep = str(cred.get("replacement_text") or "").strip()
        orient = str(cred.get("orientation") or "auto").strip()
        parts = [p.strip() for p in rep.split("/") if p.strip()]
        quoted = ", ".join(f'"{p}"' for p in parts)
        if orient == "vertical_cw90" or (orient == "auto" and parts and not any(_is_cjk(p) for p in parts)):
            orient_note = "If set in a vertical column, rotate the English text 90 degrees clockwise so it reads top to bottom cleanly."
        elif orient == "vertical_upright" or (orient == "auto" and any(_is_cjk(p) for p in parts)):
            orient_note = "Keep CJK characters upright in their original reading direction."
        else:
            orient_note = "Preserve the exact original horizontal/graphic alignment."
        role_str = f' beside its label "{role}"' if role else ""
        credit_clauses.append(
            f"<Subject {c_idx}> reads {quoted}{role_str} in the exact graphic style and position of <Video 1>. {orient_note}"
        )

    cast_mention = (
        " ".join(
            f"<Subject {idx}> performs the exact pose, expression and movement of {src_desc} in <Video 1>."
            for idx, _, src_desc in char_subjects
        )
        if char_subjects
        else "No main characters are introduced or altered beyond <Video 1>."
    )

    revisions_clause = ""
    if shot.prompt_revisions:
        # Surgical single-sentence additions accumulated during QA retries ("一次只加一句")
        revisions_clause = " " + " ".join(r.strip().rstrip(".") + "." for r in shot.prompt_revisions if r.strip())

    credit_block = (" " + " ".join(credit_clauses)) if credit_clauses else ""

    if not is_multi:
        detail_lines.append(
            f"[Shot 1] 2D-animated, {scene_desc.rstrip('.')}. {cam_sentence} "
            f"{cast_mention}{credit_block} "
            f"Generic background extras, scenery, lighting and incidental props remain unchanged from <Video 1>.{revisions_clause}"
        )
    else:
        detail_lines.append(
            f"[Shot 1] 2D-animated, {scene_desc.rstrip('.')}. {cam_sentence} "
            f"{cast_mention}{credit_block} "
            f"Background layout, lighting and incidental props stay faithful to <Video 1>.{revisions_clause}"
        )
        for cut_i, cut_frame in enumerate(sorted(shot.internal_cuts), start=2):
            ts = _format_mm_ss_mmm(cut_frame / fps_float)
            detail_lines.append(
                f"[Shot {cut_i}] At {ts}, the shot cuts following <Video 1>. "
                f"{cast_mention}{credit_block} "
                f"Maintain strict identity consistency across the cut while matching the exact camera, framing and pacing of <Video 1>."
            )

    # 5 & 6. Audio sections (explicitly N/A when restoring original OP audio later)
    soundscape = "The copied ambience layer from <Audio 1> continues throughout the target video." if bind_audio_ref else "N/A"
    music = "<Audio 1> is directly reused as the complete audience-only score." if bind_audio_ref else "N/A"

    prompt = (
        "subject_definitions:\n"
        + "\n".join(subj_lines)
        + "\n\nsummary:\n"
        + " ".join(summary_parts)
        + "\n\nretention_analysis:\n"
        + "\n".join(ret_lines)
        + "\n\ndetailed_description:\n"
        + "\n".join(detail_lines)
        + "\n\noverall_soundscape:\n"
        + soundscape
        + "\n\nnon_diegetic_music:\n"
        + music
        + "\n"
    )

    report = validate_h3_prompt(
        prompt,
        "ref2va",
        expected_picture_count=len(resolved_cast),
        expected_quoted_texts=_extract_expected_quoted_texts(shot.credits),
        expect_audio_ref=bind_audio_ref,
    )
    return prompt, report


def _sanitize_for_i2va(text: str, resolved_cast: list[ResolvedCharacter]) -> str:
    """Strip Ref2VA-only reference tags (<Video 1>, <Subject N>) when downgrading a shot to I2VA."""
    cleaned = re.sub(r"<Video\s+\d+>", "<Picture 1>", text)

    def _replace_subj(match: re.Match[str]) -> str:
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(resolved_cast):
            return resolved_cast[idx].profile.display_name
        return "the character"

    cleaned = re.sub(r"<Subject\s+(\d+)>", _replace_subj, cleaned)
    return cleaned


def compile_i2va_prompt(
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    *,
    anime_style_short: str = (
        "2D-animated television anime with flat cel shading, two-tone shadows and clean dark linework, "
        "matching the drawing style and colors of <Picture 1>"
    ),
) -> tuple[str, ValidationReport]:
    """Deterministically compile a strict MiniMax H3 I2VA (first-frame alignment + 3-section) prompt."""
    scene_desc = _sanitize_for_i2va((shot.description_en or "").strip().rstrip("."), resolved_cast) or "the anime scene shown in <Picture 1>"
    cam_motion = _sanitize_for_i2va((shot.camera_motion_en or "").strip().rstrip("."), resolved_cast) or "The camera holds a static shot"

    char_motion_parts = []
    for rc in resolved_cast:
        char_motion_parts.append(
            f"the girl with {rc.profile.core_appearance_en} wearing {rc.variant.outfit_en} moves naturally "
            f"from her opening pose in <Picture 1>, with her hair, ribbons and clothing responding smoothly to the motion"
        )
    subject_motion = (
        "; ".join(char_motion_parts)
        if char_motion_parts
        else "the scene elements shown in <Picture 1> develop forward smoothly with subtle natural motion"
    )

    credit_notes = []
    for cred in shot.credits:
        rep = str(cred.get("replacement_text") or "").strip()
        for part in [p.strip() for p in rep.split("/") if p.strip()]:
            credit_notes.append(f'The on-screen text "{part}" remains crisp and legible.')
    credit_clause = (" " + " ".join(credit_notes)) if credit_notes else ""

    revisions_clause = ""
    if shot.prompt_revisions:
        sanitized_revs = [_sanitize_for_i2va(r.strip().rstrip("."), resolved_cast) + "." for r in shot.prompt_revisions if r.strip()]
        revisions_clause = " " + " ".join(sanitized_revs)

    body = (
        f"[Shot 1] {anime_style_short}, the shot begins from <Picture 1>: {scene_desc}. "
        f"Developing forward from <Picture 1>, {subject_motion}. "
        f"{cam_motion}; the composition, lighting, background architecture and character appearance stay consistent with <Picture 1>."
        f"{credit_clause}{revisions_clause}"
    )

    prompt = (
        f"{I2VA_ALIGNMENT_LINE}\n\n"
        f"integrated_multimodal_description: {body}\n\n"
        "overall_soundscape: N/A\n\n"
        "non_diegetic_music: N/A\n"
    )
    report = validate_h3_prompt(
        prompt,
        "i2va",
        expected_quoted_texts=_extract_expected_quoted_texts(shot.credits),
    )
    return prompt, report


def compile_first_frame_redraw_prompt(
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    source_char_descriptions: list[str],
) -> str:
    """Build the image-edit prompt used in `i2v_fallback` to redraw the source keyframe with target AI girl(s)."""
    replacements = []
    for idx, rc in enumerate(resolved_cast, start=1):
        src_desc = (
            source_char_descriptions[idx - 1].strip()
            if idx - 1 < len(source_char_descriptions) and source_char_descriptions[idx - 1].strip()
            else f"character #{idx}"
        )
        replacements.append(
            f"- Replace {src_desc} with '{rc.profile.display_name}' (Reference image #{idx + 1}): "
            f"{rc.combined_appearance_en}. Anatomy: {rc.profile.anatomy_constraints_en}."
        )

    credits_note = ""
    if shot.credits:
        quoted = ", ".join(f'"{t}"' for t in _extract_expected_quoted_texts(shot.credits))
        credits_note = f"\nReplace visible credit/title wording with {quoted} in matching graphic style."

    return (
        "Edit Image 1 (the original television anime keyframe) by replacing ONLY the specified anime character(s) "
        "with the target AI girl character reference(s) provided.\n"
        "REPLACEMENTS:\n"
        + ("\n".join(replacements) if replacements else "- Keep characters unchanged; apply only requested edits.")
        + credits_note
        + "\nSTRICT CONSTRAINTS:\n"
        "- Preserve Image 1's exact camera angle, framing, perspective, character screen size, pose, gesture, lighting, "
        "background, props, graphic overlays, and flat two-tone television anime cel-shading linework.\n"
        "- Do NOT zoom in, do NOT replace the background with white, and do NOT turn the character into a frontal portrait "
        "if the source pose is profile, back-view, or distant."
    )


def apply_surgical_qa_revision(
    shot: ShotUnit,
    qa: QAResult,
    resolved_cast: list[ResolvedCharacter],
    source_char_descriptions: list[str],
) -> str:
    """Append ONE surgical corrective sentence (following docs/02 '一次只加一句 + 对比句' rule)."""
    if qa.suggested_fix_sentence_en.strip():
        sentence = qa.suggested_fix_sentence_en.strip()
    elif qa.failure_type in ("identity_not_replaced", "identity_drift", "character_bleed"):
        contrasts = []
        for idx, rc in enumerate(resolved_cast, start=1):
            src_desc = (
                source_char_descriptions[idx - 1]
                if idx - 1 < len(source_char_descriptions) and source_char_descriptions[idx - 1]
                else f"original character #{idx}"
            )
            contrasts.append(
                f"completely replace {src_desc} with <Subject {idx}>'s distinct {rc.profile.core_appearance_en} "
                f"and {rc.variant.outfit_en} from frame 0 with zero remaining original hair or uniform"
            )
        sentence = "Enforce unambiguous character swap from the very first frame: " + "; ".join(contrasts) + "."
    elif qa.failure_type == "text_error":
        quoted = ", ".join(f'"{t}"' for t in _extract_expected_quoted_texts(shot.credits))
        sentence = f"Render the replacement text {quoted} cleanly and legibly while erasing every stroke of the old text."
    else:
        sentence = (
            f"Fix the following issue cleanly without altering correct regions: {qa.feedback_en.strip()}"
            if qa.feedback_en.strip()
            else "Maintain clean cel-anime anatomy, accurate hair accessories, and faithful source motion throughout the shot."
        )

    if sentence not in shot.prompt_revisions:
        shot.prompt_revisions.append(sentence)
    return sentence


def compile_prompt_with_llm(
    cfg: RuntimeConfig,
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    source_char_descriptions: list[str],
    few_shot_lib: FewShotLibrary,
    mode: str,
    contact_sheet_path: Path | None = None,
) -> tuple[str, ValidationReport]:
    """Optional VLM/LLM-enriched H3 prompt compilation, gated by strict validation + deterministic fallback."""
    if not cfg.llm.vlm_api_key:
        logger.info("VLM_API_KEY unset; using deterministic spec-compliant H3 compiler for shot %s", shot.id)
        if mode == "i2v_fallback":
            return compile_i2va_prompt(shot, resolved_cast)
        return compile_ref2va_prompt(shot, resolved_cast, source_char_descriptions)

    guides = load_h3_skill_guides(cfg.h3_skill_dir)
    spec_doc = guides.get("base_en" if mode == "i2v_fallback" else "ref_en", "")
    examples = few_shot_lib.retrieve(
        mode="i2va" if mode == "i2v_fallback" else "ref2va",
        num_refs=len(resolved_cast),
        has_credits=bool(shot.credits),
        is_multi_shot=bool(shot.internal_cuts),
        k=2,
    )
    fewshot_block = "\n\n---\n\n".join(f"# Golden Example ({ex.unit}):\n{ex.text}" for ex in examples)
    cast_lines = "\n".join(
        f"<Picture {i}> -> <Subject {i}> ({rc.ref}): core={rc.profile.core_appearance_en}; outfit={rc.variant.outfit_en}; "
        f"anatomy={rc.profile.anatomy_constraints_en}; replaces={source_char_descriptions[i - 1] if i - 1 < len(source_char_descriptions) else 'source character'}"
        for i, rc in enumerate(resolved_cast, 1)
    )
    credits_lines = "\n".join(
        f"- role={c.get('role','')}, original={c.get('original_text','')}, replacement={c.get('replacement_text','')}"
        for c in shot.credits
    )
    system_msg = (
        "You are an expert MiniMax H3 prompt compiler. Output ONLY the raw H3 prompt text with zero markdown fences.\n"
        "Strictly follow the official MiniMax H3 specification below:\n\n"
        + spec_doc[:12000]
    )
    user_text = (
        f"Mode: {'I2VA (3-section + alignment header)' if mode == 'i2v_fallback' else 'Ref2VA (6-section)'}\n"
        f"Shot ID: {shot.id}, frames: {shot.frames}, description: {shot.description_en}\n"
        f"Camera motion: {shot.camera_motion_en}\n"
        f"Cast bindings:\n{cast_lines or '(none)'}\n"
        f"Credit replacements:\n{credits_lines or '(none)'}\n"
        f"Surgical QA revisions to honor:\n" + ("\n".join(shot.prompt_revisions) or "(none)") + "\n\n"
        f"Golden Few-Shot Reference Examples:\n{fewshot_block}\n\n"
        "Write the complete English H3 prompt now. Wrap all visible replacement texts verbatim in English double quotes."
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if contact_sheet_path and contact_sheet_path.is_file():
        b64 = base64.b64encode(contact_sheet_path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        resp = requests.post(
            f"{cfg.llm.vlm_api_base}/chat/completions",
            headers={"Authorization": f"Bearer {cfg.llm.vlm_api_key}", "Content-Type": "application/json"},
            json={
                "model": cfg.llm.vlm_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": content},
                ],
            },
            timeout=cfg.llm.timeout_sec,
        )
        resp.raise_for_status()
        raw_prompt = resp.json()["choices"][0]["message"]["content"].strip()
        # Strip accidental markdown code fences
        raw_prompt = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", raw_prompt).strip() + "\n"
        report = validate_h3_prompt(
            raw_prompt,
            "i2va" if mode == "i2v_fallback" else "ref2va",
            expected_picture_count=len(resolved_cast),
            expected_quoted_texts=_extract_expected_quoted_texts(shot.credits),
        )
        if report.valid:
            return raw_prompt, report
        logger.warning(
            "LLM-compiled H3 prompt for shot %s failed validation (%s); falling back to deterministic compiler.",
            shot.id,
            "; ".join(report.errors),
        )
    except Exception as exc:
        logger.warning("LLM prompt compilation failed for shot %s (%s); falling back to deterministic compiler.", shot.id, exc)

    if mode == "i2v_fallback":
        return compile_i2va_prompt(shot, resolved_cast)
    return compile_ref2va_prompt(shot, resolved_cast, source_char_descriptions)


def compile_shot_prompt(
    cfg: RuntimeConfig,
    lib: CharacterLibrary,
    shot: ShotUnit,
    cast_mapping_index: dict[str, dict[str, Any]],
    few_shot_lib: FewShotLibrary,
    *,
    use_llm: bool = False,
) -> tuple[str, ValidationReport, list[ResolvedCharacter]]:
    """Compile and strictly validate the prompt for a shot according to its current mode."""
    resolved_cast = [lib.resolve(ref) for ref in shot.cast]
    src_descs: list[str] = []
    for idx, rc in enumerate(resolved_cast):
        if idx < len(shot.source_characters) and shot.source_characters[idx].strip():
            src_descs.append(shot.source_characters[idx].strip())
        elif rc.ref in cast_mapping_index:
            entry = cast_mapping_index[rc.ref]
            src_descs.append(entry.get("source_appearance_en") or entry.get("source_name") or f"character #{idx + 1}")
        else:
            src_descs.append(f"character #{idx + 1} (left-to-right)")

    cs_path = Path(shot.contact_sheet_path) if shot.contact_sheet_path else None
    if use_llm:
        prompt, report = compile_prompt_with_llm(
            cfg, shot, resolved_cast, src_descs, few_shot_lib, shot.mode, contact_sheet_path=cs_path
        )
    elif shot.mode == "i2v_fallback":
        prompt, report = compile_i2va_prompt(shot, resolved_cast)
    else:
        prompt, report = compile_ref2va_prompt(shot, resolved_cast, src_descs)

    if not report.valid:
        raise ValueError(f"Compiled H3 prompt for shot {shot.id} failed strict validation: {report.errors}")
    return prompt, report, resolved_cast
