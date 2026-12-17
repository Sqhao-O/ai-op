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
from .config import ProjectPaths, RuntimeConfig
from .models import QAResult, ShotUnit
from .prompt_validator import (
    I2VA_ALIGNMENT_LINE,
    ValidationReport,
    format_fl2va_alignment_line,
    validate_h3_prompt,
)
from .utils import read_json, read_yaml, utc_now_iso, write_json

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


def _effective_credit_mode(cred: dict[str, Any], text_policy: str = "") -> str:
    explicit = str(cred.get("mode") or "").strip().lower()
    if explicit in ("overlay", "erase", "keep", "in_video"):
        return explicit
    tp = (text_policy or "").strip().lower()
    if tp == "replace_overlay":
        return "overlay"
    if tp == "erase":
        return "erase"
    if tp == "keep":
        return "keep"
    # Default when credit has replacement_text without explicit overlay policy (e.g., in-world graphic text)
    return "in_video" if str(cred.get("replacement_text") or "").strip() else "erase"


def _extract_expected_quoted_texts(credits: list[dict[str, Any]], *, text_policy: str = "") -> list[str]:
    expected: list[str] = []
    for c in credits:
        cmode = _effective_credit_mode(c, text_policy=text_policy)
        if cmode != "in_video":
            continue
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
    text_policy: str = "",
    extra_ref_count: int = 0,
) -> tuple[str, ValidationReport]:
    """Deterministically compile a strict 6-section MiniMax H3 Ref2VA prompt and validate it.

    Honors the anti-garble credits rule: credits with mode `overlay` or `erase` instruct H3 to cleanly remove
    original overlay text without synthesizing garbled diffusion text, leaving crisp rendering to post-upscale overlay.
    """
    scene_desc = (shot.description_en or "").strip() or (
        f"a single television anime shot from <Video 1> ({shot.frames} frames)"
    )
    is_multi = bool(shot.internal_cuts)
    eff_policy = (shot.text_action or text_policy or "").strip().lower()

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

    # Auxiliary angle/expression reference pictures appended after primary cast portraits
    if extra_ref_count > 0:
        for extra_i in range(extra_ref_count):
            pic_num = len(resolved_cast) + extra_i + 1
            extra_spec = shot.extra_refs[extra_i] if extra_i < len(shot.extra_refs) else f"auxiliary angle #{extra_i + 1}"
            subj_lines.append(
                f"<Picture {pic_num}> provides an additional angle/detail reference ({extra_spec}) to keep "
                f"side/back hairstyle, accessories, and costume seams consistent."
            )

    in_video_credits: list[tuple[int, dict[str, Any]]] = []
    erase_credits: list[dict[str, Any]] = []
    next_subj_idx = len(char_subjects) + 1
    for cred in shot.credits:
        cmode = _effective_credit_mode(cred, text_policy=eff_policy)
        if cmode in ("overlay", "erase"):
            erase_credits.append(cred)
            continue
        if cmode == "keep":
            continue
        role = str(cred.get("role") or "on-screen text").strip()
        orig = str(cred.get("original_text") or "").strip()
        pos = str(cred.get("position_hint") or "its original screen region").strip()
        role_clause = f'with label "{role}"' if role else "credit text block"
        orig_clause = f' originally reading "{orig}"' if orig else ""
        subj_lines.append(
            f"<Subject {next_subj_idx}> is the on-screen graphic text block {role_clause}{orig_clause} "
            f"at {pos} in <Video 1>, retaining the original typography, color palette, outline and animation timing."
        )
        in_video_credits.append((next_subj_idx, cred))
        next_subj_idx += 1

    if bind_audio_ref:
        subj_lines.append("<Audio 1> is the synchronized original audio track of <Video 1> and is reused in the target video.")

    # 2. summary
    task_types = ["video editing"]
    if resolved_cast or extra_ref_count:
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
    if erase_credits or eff_policy in ("erase", "replace_overlay"):
        summary_parts.append(
            "All overlaid staff credit text from <Video 1> is completely removed to leave clean uninterrupted anime artwork."
        )
    for c_idx, cred in in_video_credits:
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
    if erase_credits or eff_policy in ("erase", "replace_overlay"):
        changed_items.append("removal of overlaid staff credit text")
    if in_video_credits:
        changed_items.append("the specified in-world graphic text")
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
    for c_idx, cred in in_video_credits:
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

    credit_clauses: list[str] = []
    if erase_credits or eff_policy in ("erase", "replace_overlay"):
        regions = [str(c.get("position_hint") or "").strip() for c in erase_credits if c.get("position_hint")]
        region_str = f" ({', '.join(regions)})" if regions else ""
        credit_clauses.append(
            f"All overlaid opening staff credits from <Video 1>{region_str} are cleanly erased and inpainted with seamless "
            f"background artwork; render zero overlaid letters or floating credit text."
        )

    for c_idx, cred in in_video_credits:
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
        expected_picture_count=len(resolved_cast) + extra_ref_count,
        expected_quoted_texts=_extract_expected_quoted_texts(shot.credits, text_policy=eff_policy),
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
    text_policy: str = "",
) -> tuple[str, ValidationReport]:
    """Deterministically compile a strict MiniMax H3 I2VA (first-frame alignment + 3-section) prompt."""
    eff_policy = (shot.text_action or text_policy or "").strip().lower()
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
        if _effective_credit_mode(cred, text_policy=eff_policy) != "in_video":
            continue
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
        expected_quoted_texts=_extract_expected_quoted_texts(shot.credits, text_policy=eff_policy),
    )
    return prompt, report


def compile_fl2va_prompt(
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    *,
    fps_float: float = 24000 / 1001,
    anime_style_short: str = (
        "2D-animated television anime with flat cel shading, two-tone shadows and clean dark linework, "
        "matching the exact artwork and palette of Picture 1 and Picture 2"
    ),
    text_policy: str = "",
) -> tuple[str, ValidationReport]:
    """Deterministically compile a strict MiniMax H3 FL2VA (first+last-frame alignment + 3-section) prompt."""
    eff_policy = (shot.text_action or text_policy or "").strip().lower()
    dur_sec = max(0.2, shot.model_frames / 24.0) if shot.model_frames else max(0.2, shot.frames / fps_float)
    header = format_fl2va_alignment_line(dur_sec, final_shot=1)

    scene_desc = _sanitize_for_i2va((shot.description_en or "").strip().rstrip("."), resolved_cast) or "the anime scene moving continuously from Picture 1 to Picture 2"
    cam_motion = _sanitize_for_i2va((shot.camera_motion_en or "").strip().rstrip("."), resolved_cast) or "The camera smoothly glides and tracks from the framing of Picture 1 to Picture 2"

    char_motion_parts = []
    for rc in resolved_cast:
        char_motion_parts.append(
            f"the girl with {rc.profile.core_appearance_en} wearing {rc.variant.outfit_en} moves and shifts smoothly "
            f"from her starting pose and expression in Picture 1 through natural intermediate motion to arrive cleanly at "
            f"her ending pose in Picture 2, with hair, ribbons and fabric swaying continuously"
        )
    subject_motion = (
        "; ".join(char_motion_parts)
        if char_motion_parts
        else "the scene elements transition smoothly and continuously from Picture 1 to Picture 2"
    )

    credit_notes = []
    for cred in shot.credits:
        if _effective_credit_mode(cred, text_policy=eff_policy) != "in_video":
            continue
        rep = str(cred.get("replacement_text") or "").strip()
        for part in [p.strip() for p in rep.split("/") if p.strip()]:
            credit_notes.append(f'The on-screen text "{part}" remains crisp and legible.')
    credit_clause = (" " + " ".join(credit_notes)) if credit_notes else ""

    revisions_clause = ""
    if shot.prompt_revisions:
        sanitized_revs = [_sanitize_for_i2va(r.strip().rstrip("."), resolved_cast) + "." for r in shot.prompt_revisions if r.strip()]
        revisions_clause = " " + " ".join(sanitized_revs)

    body = (
        f"[Shot 1] {anime_style_short}, opening on Picture 1: {scene_desc}. "
        f"Across the continuous transition from Picture 1 toward Picture 2, {subject_motion}. "
        f"{cam_motion}, progressively converging so the composition, lighting, background geometry and character identity "
        f"land cleanly on Picture 2 at the end of the shot.{credit_clause}{revisions_clause}"
    )

    prompt = (
        f"{header}\n\n"
        f"integrated_multimodal_description: {body}\n\n"
        "overall_soundscape: N/A\n\n"
        "non_diegetic_music: N/A\n"
    )
    report = validate_h3_prompt(
        prompt,
        "fl2va",
        expected_duration_sec=dur_sec,
        expected_quoted_texts=_extract_expected_quoted_texts(shot.credits, text_policy=eff_policy),
    )
    return prompt, report


def compile_first_frame_redraw_prompt(
    shot: ShotUnit,
    resolved_cast: list[ResolvedCharacter],
    source_char_descriptions: list[str],
    *,
    frame_role: str = "first",  # first | last | segment
    text_policy: str = "",
) -> str:
    """Build the image-edit prompt used in `i2v_fallback` / `fl2va` to redraw a source keyframe with target AI girl(s)."""
    eff_policy = (shot.text_action or text_policy or "").strip().lower()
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

    credits_notes: list[str] = []
    in_video_texts = _extract_expected_quoted_texts(shot.credits, text_policy=eff_policy)
    if in_video_texts:
        quoted = ", ".join(f'"{t}"' for t in in_video_texts)
        credits_notes.append(f"Replace visible in-world text with {quoted} in matching graphic style.")
    if eff_policy in ("erase", "replace_overlay") or any(
        _effective_credit_mode(c, text_policy=eff_policy) in ("erase", "overlay") for c in shot.credits
    ):
        credits_notes.append("Cleanly erase all overlaid staff credit text from Image 1, restoring clean anime background artwork.")
    credits_block = ("\n" + "\n".join(credits_notes)) if credits_notes else ""

    role_label = {"first": "opening keyframe", "last": "ending keyframe", "segment": "segment keyframe"}.get(frame_role, "keyframe")
    return (
        f"Edit Image 1 (the original television anime {role_label}) by replacing ONLY the specified anime character(s) "
        f"with the target AI girl character reference(s) provided.\n"
        f"REPLACEMENTS:\n"
        + ("\n".join(replacements) if replacements else "- Keep characters unchanged; apply only requested edits.")
        + credits_block
        + "\nSTRICT CONSTRAINTS:\n"
        "- Preserve Image 1's exact camera angle, framing, perspective, character screen size, pose, gesture, lighting, "
        "background, props, and flat two-tone television anime cel-shading linework.\n"
        "- Do NOT zoom in, do NOT replace the background with white, and do NOT turn the character into a frontal portrait "
        "if the source pose is profile, back-view, or distant."
    )


def patch_prompt_file_in_place(
    prompt_path: Path,
    mode: str,
    sentence: str,
    *,
    resolved_cast: list[ResolvedCharacter] | None = None,
) -> str:
    """Surgically append ONE English corrective sentence inside an existing crafted prompt file without overwriting it."""
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found for in-place patch: {prompt_path}")
    raw = prompt_path.read_text(encoding="utf-8")
    clean_sent = sentence.strip().rstrip(".") + "."
    if mode in ("i2va", "i2v_fallback", "fl2va", "fallback_fl2va", "fallback_i2v"):
        clean_sent = _sanitize_for_i2va(clean_sent, resolved_cast or [])

    if clean_sent in raw:
        return raw

    # Insert right before `[Shot 2]` or `overall_soundscape:` so [Shot 1] stays structurally valid
    m_insert = re.search(r"(\n\s*\[Shot 2\]|\n\s*overall_soundscape:)", raw)
    if m_insert:
        pos = m_insert.start()
        prefix = raw[:pos].rstrip()
        suffix = raw[pos:]
        patched = f"{prefix} {clean_sent}{suffix}"
    else:
        patched = raw.rstrip() + f" {clean_sent}\n"

    prompt_path.write_text(patched, encoding="utf-8")
    return patched


def load_or_compile_prompt_ssot(
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    lib: CharacterLibrary,
    shot: ShotUnit,
    cast_mapping_index: dict[str, dict[str, Any]],
    few_shot_lib: FewShotLibrary,
    *,
    mode_override: str | None = None,
    text_policy: str = "",
    fps_float: float = 24000 / 1001,
    extra_ref_count: int = 0,
) -> tuple[str, ValidationReport, list[ResolvedCharacter], Path, str]:
    """Single Source of Truth loader for H3 prompts.

    1. If an on-disk prompt file already exists (`shot.prompt_path` or `prompts/shot_<id>_<mode>.txt`),
       READ AND STRICTLY VALIDATE IT — NEVER silently overwrite a crafted prompt with template boilerplate.
    2. Only if no prompt file exists on disk yet, scaffold one via the deterministic compiler and save it.
    """
    eff_mode = mode_override or shot.mode
    resolved_cast = [lib.resolve(ref) for ref in shot.cast]
    expected_pics = len(resolved_cast) + extra_ref_count
    eff_policy = (shot.text_action or text_policy or "").strip().lower()
    expected_quoted = _extract_expected_quoted_texts(shot.credits, text_policy=eff_policy)
    expected_dur = max(0.2, shot.model_frames / 24.0) if shot.model_frames else max(0.2, shot.frames / fps_float)

    canonical_path = paths.prompts_dir / f"shot_{shot.id}_{eff_mode}.txt"
    candidate_paths: list[Path] = []
    if shot.prompt_path:
        p = Path(shot.prompt_path)
        # Only reuse shot.prompt_path if it matches the target mode (avoid loading a Ref2VA file for FL2VA/I2VA)
        if p.is_file() and (eff_mode in p.name or mode_override is None):
            candidate_paths.append(p)
    if canonical_path.is_file() and canonical_path not in candidate_paths:
        candidate_paths.append(canonical_path)

    for existing_path in candidate_paths:
        text = existing_path.read_text(encoding="utf-8-sig").strip() + "\n"
        report = validate_h3_prompt(
            text,
            eff_mode,
            expected_picture_count=expected_pics if eff_mode == "ref2va" else None,
            expected_quoted_texts=expected_quoted,
            expected_duration_sec=expected_dur if eff_mode == "fl2va" else None,
        )
        if not report.valid:
            raise ValueError(
                f"Existing on-disk prompt for shot {shot.id} ({existing_path}) failed strict {eff_mode} validation: "
                f"{report.errors}. Fix the prompt file or re-compile explicitly with `--overwrite`."
            )
        source_tag = shot.prompt_source or "on_disk"
        return text, report, resolved_cast, existing_path, source_tag

    # No prompt file exists yet: compile deterministic scaffold and persist it as the SSoT
    prompt, report, resolved_cast = compile_shot_prompt(
        cfg,
        lib,
        shot,
        cast_mapping_index,
        few_shot_lib,
        use_llm=False,
        mode_override=eff_mode,
        text_policy=eff_policy,
        fps_float=fps_float,
        extra_ref_count=extra_ref_count,
    )
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_path.write_text(prompt, encoding="utf-8")
    shot.prompt_path = str(canonical_path)
    shot.prompt_source = "template"
    return prompt, report, resolved_cast, canonical_path, "template"


def export_prompt_context(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    shots_selector: str | None = None,
    top_k: int = 2,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Export rich Host-Agent prompt-authoring context (contact sheets, cast specs, H3 spec paths, Top-K Few-Shots)."""
    from .auto_cast import expand_shot_selector

    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    lib = CharacterLibrary(cfg.library_dir)
    few_shot = FewShotLibrary(cfg.prompts_fewshot_dir)
    cmap = {m["target_ref"]: m for m in plan.get("cast_mappings", []) if m.get("target_ref")}

    all_ids = [s["id"] for s in plan.get("shots", [])]
    target_ids = set(expand_shot_selector(shots_selector, all_ids)) if shots_selector else set(all_ids)
    text_policy = str(plan.get("text_policy") or project_spec.get("text_policy") or "ncop_skip")
    anime_style_en = str(project_spec.get("anime_style_en") or DEFAULT_ANIME_STYLE_EN)

    shot_bundles: list[dict[str, Any]] = []
    for raw in plan.get("shots", []):
        if raw["id"] not in target_ids:
            continue
        shot = ShotUnit.from_dict(raw)
        if shot.mode in ("passthrough", "static_card"):
            continue
        resolved_cast = [lib.resolve(ref) for ref in shot.cast]
        cast_details = []
        for i, rc in enumerate(resolved_cast, start=1):
            src_desc = (
                shot.source_characters[i - 1]
                if i - 1 < len(shot.source_characters) and shot.source_characters[i - 1].strip()
                else cmap.get(rc.ref, {}).get("source_appearance_en", f"character #{i} (left-to-right)")
            )
            cast_details.append(
                {
                    "picture_slot": f"<Picture {i}>",
                    "subject_slot": f"<Subject {i}>",
                    "replaces_source_character": src_desc,
                    **rc.to_summary_dict(),
                }
            )

        fs_mode = "i2va" if shot.mode in ("i2v_fallback", "fl2va") else "ref2va"
        examples = few_shot.retrieve(
            mode=fs_mode,
            num_refs=len(resolved_cast),
            has_credits=bool(shot.credits),
            is_multi_shot=bool(shot.internal_cuts),
            k=top_k,
        )
        target_prompt_path = paths.prompts_dir / f"shot_{shot.id}_{shot.mode}.txt"
        shot_bundles.append(
            {
                "shot_id": shot.id,
                "mode": shot.mode,
                "frames": shot.frames,
                "model_frames": shot.model_frames,
                "duration_sec": round(shot.end_seconds - shot.start_seconds, 3),
                "internal_cuts": shot.internal_cuts,
                "contact_sheet_path": shot.contact_sheet_path,
                "description_en": shot.description_en,
                "camera_motion_en": shot.camera_motion_en,
                "text_action": shot.text_action or text_policy,
                "credits": shot.credits,
                "extra_refs": shot.extra_refs,
                "cast": cast_details,
                "prompt_revisions": shot.prompt_revisions,
                "target_prompt_path": str(target_prompt_path.resolve()),
                "existing_prompt_exists": target_prompt_path.is_file(),
                "few_shot_examples": [
                    {"unit": ex.unit, "path": str(ex.path), "text": ex.text} for ex in examples
                ],
            }
        )

    bundle = {
        "schema": 1,
        "project_id": project_id,
        "generated_at": utc_now_iso(),
        "text_policy": text_policy,
        "anime_style_en": anime_style_en,
        "h3_spec_files": {
            "skill_md": str((cfg.h3_skill_dir / "SKILL.md").resolve()),
            "ref_en": str((cfg.h3_skill_dir / "references" / "ref-en.txt").resolve()),
            "base_en": str((cfg.h3_skill_dir / "references" / "base-en.txt").resolve()),
        },
        "instructions_for_host_agent": (
            "Inspect each shot's `contact_sheet_path`, character portrait(s), and matched `few_shot_examples`. "
            "Write a tailored, visually grounded MiniMax H3 prompt directly to `target_prompt_path` following the exact "
            "official format (Ref2VA 6-section / I2VA or FL2VA exact alignment line + 3-section), then validate with "
            "`op-agent validate-prompt --file <path> --mode <mode>`. `op-agent render` treats on-disk prompts as Single Source of Truth."
        ),
        "shot_count": len(shot_bundles),
        "shots": shot_bundles,
    }
    target = out_path or (paths.runtime_dir / "prompt_context_bundle.json")
    write_json(target, bundle)
    return {
        "project_id": project_id,
        "context_path": str(target.resolve()),
        "shot_count": len(shot_bundles),
    }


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
    mode_override: str | None = None,
    text_policy: str = "",
    fps_float: float = 24000 / 1001,
    extra_ref_count: int = 0,
) -> tuple[str, ValidationReport, list[ResolvedCharacter]]:
    """Compile and strictly validate the prompt for a shot according to its current mode."""
    eff_mode = mode_override or shot.mode
    eff_policy = (shot.text_action or text_policy or "").strip().lower()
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
    if use_llm and eff_mode != "fl2va":
        prompt, report = compile_prompt_with_llm(
            cfg, shot, resolved_cast, src_descs, few_shot_lib, eff_mode, contact_sheet_path=cs_path
        )
    elif eff_mode == "fl2va":
        prompt, report = compile_fl2va_prompt(shot, resolved_cast, fps_float=fps_float, text_policy=eff_policy)
    elif eff_mode == "i2v_fallback":
        prompt, report = compile_i2va_prompt(shot, resolved_cast, text_policy=eff_policy)
    else:
        prompt, report = compile_ref2va_prompt(
            shot,
            resolved_cast,
            src_descs,
            fps_float=fps_float,
            text_policy=eff_policy,
            extra_ref_count=extra_ref_count,
        )

    if not report.valid:
        raise ValueError(f"Compiled H3 prompt for shot {shot.id} failed strict validation: {report.errors}")
    return prompt, report, resolved_cast
