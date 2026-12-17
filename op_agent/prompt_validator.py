"""Strict structural validator for official MiniMax H3 Ref2VA (6-section), I2VA, and FL2VA (3-section) prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

REF2VA_SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)

I2VA_ALIGNMENT_LINE = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced."
)

FL2VA_ALIGNMENT_RE = re.compile(
    r"^How the reference pictures align with the target video — "
    r"Picture 1 \(from Shot 1\) aligns with the 0\.00-second mark of the target video; "
    r"Picture 2 \(from Shot (\d+)\) aligns with the (\d+\.\d{2})-second mark of the target video\.$"
)


def format_fl2va_alignment_line(duration_sec: float, final_shot: int = 1) -> str:
    """Format the exact official MiniMax H3 FL2VA line-1 alignment instruction per references/base-en.txt."""
    dur = max(0.01, float(duration_sec))
    return (
        "How the reference pictures align with the target video — "
        f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
        f"Picture 2 (from Shot {int(final_shot)}) aligns with the {dur:.2f}-second mark of the target video."
    )

I2VA_SECTIONS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)

VALID_VISIBLE_MARKERS = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
VALID_AUDIO_MARKERS = ("fully_copy", "partially_copy", "reference", "weak_reference")

FORBIDDEN_LEGACY_HEADERS = ("text_replacements:",)

MOTION_VERBS_RE = re.compile(
    r"\b(moves?|moving|blows?|blowing|drifts?|drifting|turns?|turning|walks?|walking|runs?|running|"
    r"smiles?|blinks?|tilts?|pans?|pushes?|pulls?|tracks?|trucks?|zooms?|sways?|swaying|flutters?|"
    r"waves?|raises?|lifts?|steps?|reaches?|leans?|shifts?|camera\s+holds\s+a\s+static\s+shot|"
    r"holds\s+a\s+static\s+shot|static\s+shot|slowly|gently)\b",
    re.IGNORECASE,
)


@dataclass
class ValidationReport:
    valid: bool
    mode: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sections_found: list[str] = field(default_factory=list)
    referenced_pictures: list[int] = field(default_factory=list)
    defined_subjects: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "mode": self.mode,
            "errors": self.errors,
            "warnings": self.warnings,
            "sections_found": self.sections_found,
            "referenced_pictures": self.referenced_pictures,
            "defined_subjects": self.defined_subjects,
        }


def _extract_sections(prompt: str, expected_headers: tuple[str, ...]) -> tuple[list[str], dict[str, str]]:
    header_pattern = re.compile(r"^([a-z_]+):[ \t]*(.*)$")
    known = set(expected_headers) | {"text_replacements"}
    order: list[str] = []
    bodies: dict[str, list[str]] = {}
    current: str | None = None

    for raw_line in prompt.splitlines():
        m = header_pattern.match(raw_line.strip())
        if m and m.group(1) in known:
            current = m.group(1)
            order.append(current)
            bodies[current] = [m.group(2)] if m.group(2) else []
        elif current is not None:
            bodies[current].append(raw_line)

    return order, {k: "\n".join(v).strip() for k, v in bodies.items()}


def _parse_timestamp_ms(mm_ss_mmm: str) -> int:
    m = re.fullmatch(r"(\d{2}):(\d{2})\.(\d{3})", mm_ss_mmm)
    if not m:
        raise ValueError(f"Invalid timestamp: {mm_ss_mmm}")
    return (int(m.group(1)) * 60 + int(m.group(2))) * 1000 + int(m.group(3))


def validate_ref2va_prompt(
    prompt: str,
    *,
    expected_picture_count: int | None = None,
    expected_quoted_texts: list[str] | None = None,
    expect_audio_ref: bool = False,
) -> ValidationReport:
    """Validate strict MiniMax H3 Ref2VA 6-section compliance per skills/h3-prompt-writing/references/ref-en.txt."""
    errors: list[str] = []
    warnings: list[str] = []

    text = prompt.strip()
    if not text:
        return ValidationReport(valid=False, mode="ref2va", errors=["Prompt is empty"])

    for forbidden in FORBIDDEN_LEGACY_HEADERS:
        if re.search(rf"^{re.escape(forbidden)}", text, re.MULTILINE):
            errors.append(
                f"Forbidden non-official section header '{forbidden}' found; move all text edits into "
                "subject_definitions, summary, retention_analysis, and detailed_description."
            )

    order, bodies = _extract_sections(text, REF2VA_SECTIONS)
    if tuple(h for h in order if h in REF2VA_SECTIONS) != REF2VA_SECTIONS:
        errors.append(
            f"Ref2VA must contain exact 6 sections in order {list(REF2VA_SECTIONS)}, found {order}"
        )

    for sec in REF2VA_SECTIONS:
        if not bodies.get(sec):
            errors.append(f"Section '{sec}' is missing or empty")

    subj_body = bodies.get("subject_definitions", "")
    summary_body = bodies.get("summary", "")
    ret_body = bodies.get("retention_analysis", "")
    detail_body = bodies.get("detailed_description", "")

    # 1. subject_definitions checks
    if "<Video 1>" not in subj_body:
        errors.append("subject_definitions must explicitly define <Video 1>")

    pic_nums_in_def = sorted({int(x) for x in re.findall(r"<Picture (\d+)>", subj_body)})
    all_pic_nums = sorted({int(x) for x in re.findall(r"<Picture (\d+)>", text)})
    if expected_picture_count is not None:
        expected_seq = list(range(1, expected_picture_count + 1))
        if pic_nums_in_def != expected_seq:
            errors.append(
                f"subject_definitions <Picture N> bindings {pic_nums_in_def} do not match expected {expected_seq}"
            )
        if all_pic_nums and max(all_pic_nums) > expected_picture_count:
            errors.append(
                f"Prompt references <Picture {max(all_pic_nums)}> beyond expected {expected_picture_count} reference image(s)"
            )
    elif all_pic_nums and all_pic_nums != list(range(1, len(all_pic_nums) + 1)):
        errors.append(f"<Picture N> indices must be contiguous starting from 1, found {all_pic_nums}")

    if expect_audio_ref and "<Audio 1>" not in subj_body:
        errors.append("expect_audio_ref=True requires <Audio 1> to be defined in subject_definitions")

    defined_subjects = sorted({int(x) for x in re.findall(r"^<Subject (\d+)>", subj_body, re.MULTILINE)})
    if not defined_subjects:
        warnings.append("No <Subject N> entries defined in subject_definitions")

    # 2. summary checks
    if not re.match(r"^\[(?:video editing|reference generation|keyframe completion|video continuation|audio reuse|audio reference)(?:\s*\+\s*(?:video editing|reference generation|keyframe completion|video continuation|audio reuse|audio reference))*\]", summary_body):
        errors.append("summary must begin with an official square-bracketed task-type prefix such as '[video editing + reference generation]'")
    if "The target video is an edited version of <Video 1>." not in summary_body:
        errors.append("summary must include 'The target video is an edited version of <Video 1>.' for video-editing tasks")

    # 3. retention_analysis checks
    if "<Video 1>" not in ret_body:
        errors.append("retention_analysis must include an entry for <Video 1>")
    for s_idx in defined_subjects:
        tag = f"<Subject {s_idx}>"
        if tag not in ret_body:
            errors.append(f"retention_analysis missing entry for defined {tag}")
        if tag not in detail_body:
            errors.append(f"detailed_description never references defined {tag}")

    marker_re = re.compile(r"\b(" + "|".join(set(VALID_VISIBLE_MARKERS) | set(VALID_AUDIO_MARKERS)) + r")\b")
    for line in [ln.strip() for ln in ret_body.splitlines() if ln.strip()]:
        if re.match(r"^<(?:Video|Subject|Picture|Audio) \d+>", line) and not marker_re.search(line):
            errors.append(
                f"retention_analysis line missing official relationship marker ({', '.join(VALID_VISIBLE_MARKERS)}): {line[:80]}"
            )

    # 4. detailed_description checks
    shot1_pos = detail_body.find("[Shot 1]")
    if shot1_pos < 0:
        errors.append("detailed_description must contain '[Shot 1]'")
    else:
        preface = detail_body[:shot1_pos].strip()
        if not preface:
            errors.append(
                "Ref2VA detailed_description must include 1-2 English style-opening sentences BEFORE '[Shot 1]'"
            )
        if re.search(r"\[Shot 1\]\s+At\s+\d{2}:\d{2}\.\d{3}", detail_body):
            errors.append("[Shot 1] must NOT have a timestamp")

    shot_headers = list(re.finditer(r"\[Shot (\d+)\](?:\s+At\s+(\d{2}:\d{2}\.\d{3}))?", detail_body))
    prev_num = 0
    prev_ms = -1
    for m in shot_headers:
        num = int(m.group(1))
        ts = m.group(2)
        if num != prev_num + 1:
            errors.append(f"Shot numbers in detailed_description must be sequential; got [Shot {num}] after [Shot {prev_num}]")
        if num > 1:
            if not ts:
                errors.append(f"[Shot {num}] must begin with a cut timestamp 'At MM:SS.mmm'")
            else:
                ms = _parse_timestamp_ms(ts)
                if ms <= prev_ms:
                    errors.append(f"[Shot {num}] timestamp {ts} must be strictly increasing")
                prev_ms = ms
        prev_num = num

    # 5. Quoted text verification (visible replacement text / credits)
    if expected_quoted_texts:
        for literal in expected_quoted_texts:
            cleaned = literal.strip()
            if not cleaned:
                continue
            if f'"{cleaned}"' not in text:
                errors.append(f'Expected replacement text must appear wrapped verbatim in English double quotes: "{cleaned}"')

    return ValidationReport(
        valid=not errors,
        mode="ref2va",
        errors=errors,
        warnings=warnings,
        sections_found=order,
        referenced_pictures=all_pic_nums,
        defined_subjects=defined_subjects,
    )


def validate_i2va_prompt(
    prompt: str,
    *,
    expected_quoted_texts: list[str] | None = None,
) -> ValidationReport:
    """Validate strict MiniMax H3 I2VA first-frame alignment + 3-section compliance per references/base-en.txt."""
    errors: list[str] = []
    warnings: list[str] = []

    text = prompt.strip()
    if not text:
        return ValidationReport(valid=False, mode="i2va", errors=["Prompt is empty"])

    lines = text.splitlines()
    first_line = lines[0].strip()
    if first_line != I2VA_ALIGNMENT_LINE:
        errors.append(f"I2VA line 1 must be exact alignment instruction: {I2VA_ALIGNMENT_LINE!r}")
    if len(lines) < 3 or lines[1].strip() != "":
        errors.append("I2VA alignment instruction must be followed by one blank line before core sections")

    if "<Video 1>" in text:
        errors.append("I2VA prompt must not reference <Video 1> (no source video input in Image-to-Video mode)")

    order, bodies = _extract_sections(text, I2VA_SECTIONS)
    if tuple(order) != I2VA_SECTIONS:
        errors.append(f"I2VA must contain exact 3 core sections in order {list(I2VA_SECTIONS)}, found {order}")

    for sec in I2VA_SECTIONS:
        if not bodies.get(sec):
            errors.append(f"I2VA section '{sec}' is missing or empty (use 'N/A' when silent)")

    body = bodies.get("integrated_multimodal_description", "")
    if not body.startswith("[Shot 1]"):
        errors.append("integrated_multimodal_description must begin with '[Shot 1]'")
    if "<Picture 1>" not in body:
        errors.append("integrated_multimodal_description must reference '<Picture 1>' as the starting frame anchor")
    if not MOTION_VERBS_RE.search(body):
        errors.append(
            "integrated_multimodal_description must describe concrete motion and camera behavior developing from <Picture 1> to avoid static poster output"
        )

    if expected_quoted_texts:
        for literal in expected_quoted_texts:
            cleaned = literal.strip()
            if cleaned and f'"{cleaned}"' not in text:
                errors.append(f'Expected visible text must be wrapped verbatim in English double quotes: "{cleaned}"')

    return ValidationReport(
        valid=not errors,
        mode="i2va",
        errors=errors,
        warnings=warnings,
        sections_found=order,
        referenced_pictures=[1] if "<Picture 1>" in text else [],
    )


def validate_fl2va_prompt(
    prompt: str,
    *,
    expected_duration_sec: float | None = None,
    expected_quoted_texts: list[str] | None = None,
) -> ValidationReport:
    """Validate strict MiniMax H3 FL2VA first+last-frame alignment + 3-section compliance per references/base-en.txt."""
    errors: list[str] = []
    warnings: list[str] = []

    text = prompt.strip()
    if not text:
        return ValidationReport(valid=False, mode="fl2va", errors=["Prompt is empty"])

    lines = text.splitlines()
    first_line = lines[0].strip()
    m = FL2VA_ALIGNMENT_RE.match(first_line)
    if not m:
        errors.append(
            "FL2VA line 1 must match exact alignment format: "
            "'How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
            "mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.'"
        )
    else:
        parsed_dur = float(m.group(2))
        if expected_duration_sec is not None and abs(parsed_dur - float(expected_duration_sec)) > 0.15:
            warnings.append(
                f"FL2VA header duration {parsed_dur:.2f}s differs from expected {expected_duration_sec:.2f}s"
            )

    if len(lines) < 3 or lines[1].strip() != "":
        errors.append("FL2VA alignment instruction must be followed by one blank line before core sections")

    if "<Video 1>" in text:
        errors.append("FL2VA prompt must not reference <Video 1> (no source video input in First+Last-Frame mode)")

    order, bodies = _extract_sections(text, I2VA_SECTIONS)
    if tuple(order) != I2VA_SECTIONS:
        errors.append(f"FL2VA must contain exact 3 core sections in order {list(I2VA_SECTIONS)}, found {order}")

    for sec in I2VA_SECTIONS:
        if not bodies.get(sec):
            errors.append(f"FL2VA section '{sec}' is missing or empty (use 'N/A' when silent)")

    body = bodies.get("integrated_multimodal_description", "")
    if not body.startswith("[Shot 1]"):
        errors.append("integrated_multimodal_description must begin with '[Shot 1]'")
    if "Picture 1" not in body:
        errors.append("integrated_multimodal_description must reference 'Picture 1' (or '<Picture 1>') as the opening state")
    if "Picture 2" not in body:
        errors.append("integrated_multimodal_description must reference 'Picture 2' (or '<Picture 2>') as the ending state")
    if not MOTION_VERBS_RE.search(body):
        errors.append(
            "integrated_multimodal_description must describe concrete intermediate motion and transition path between Picture 1 and Picture 2"
        )

    if expected_quoted_texts:
        for literal in expected_quoted_texts:
            cleaned = literal.strip()
            if cleaned and f'"{cleaned}"' not in text:
                errors.append(f'Expected visible text must be wrapped verbatim in English double quotes: "{cleaned}"')

    return ValidationReport(
        valid=not errors,
        mode="fl2va",
        errors=errors,
        warnings=warnings,
        sections_found=order,
        referenced_pictures=[1, 2],
    )


def validate_h3_prompt(
    prompt: str,
    mode: str,
    *,
    expected_picture_count: int | None = None,
    expected_quoted_texts: list[str] | None = None,
    expect_audio_ref: bool = False,
    expected_duration_sec: float | None = None,
) -> ValidationReport:
    if mode in ("ref2va", "video_edit"):
        return validate_ref2va_prompt(
            prompt,
            expected_picture_count=expected_picture_count,
            expected_quoted_texts=expected_quoted_texts,
            expect_audio_ref=expect_audio_ref,
        )
    if mode in ("fl2va", "fallback_fl2va", "first_last"):
        return validate_fl2va_prompt(
            prompt,
            expected_duration_sec=expected_duration_sec,
            expected_quoted_texts=expected_quoted_texts,
        )
    if mode in ("i2va", "i2v_fallback", "fallback_i2v", "i2v"):
        return validate_i2va_prompt(prompt, expected_quoted_texts=expected_quoted_texts)
    raise ValueError(f"Unsupported H3 prompt validation mode: {mode}")
