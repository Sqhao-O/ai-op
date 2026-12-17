"""Core data schemas for projects, shots, character assets, QA reviews, and state transitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

SHOT_MODES = ("ref2va", "fl2va", "i2v_fallback", "passthrough", "static_card")
SHOT_STATUSES = (
    "pending",
    "prompt_ready",
    "rendered",
    "qa_checking",
    "approved",
    "retry_ref2va",
    "fallback_recommended",
    "fallback_i2v",
    "fallback_fl2va",
    "needs_human",
)
TEXT_POLICIES = ("ncop_skip", "keep", "erase", "replace_overlay")
IDENTITY_FAILURE_TYPES = {
    "identity_not_replaced",
    "identity_drift",
    "character_bleed",
    "severe_occlusion",
}


def _filter_dataclass_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in allowed}


@dataclass
class CharacterVariant:
    variant: str
    image: str  # relative path inside library/characters/<char_id>/
    image_sha256: str
    outfit_en: str
    outfit_zh: str = ""
    generation_prompt: str = ""
    tags: list[str] = field(default_factory=list)
    extra_ref_images: dict[str, str] = field(default_factory=dict)  # e.g. {"side": "variants/school_side.png"}
    style_ref_note: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterVariant":
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class CharacterProfile:
    char_id: str
    display_name: str
    core_appearance_en: str
    core_appearance_zh: str = ""
    anatomy_constraints_en: str = "normal human ears; no animal ears, wings or tail"
    emblem_en: str = ""
    aliases: list[str] = field(default_factory=list)
    default_variant: str = "school"
    variants: dict[str, CharacterVariant] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "char_id": self.char_id,
            "display_name": self.display_name,
            "core_appearance_en": self.core_appearance_en,
            "core_appearance_zh": self.core_appearance_zh,
            "anatomy_constraints_en": self.anatomy_constraints_en,
            "emblem_en": self.emblem_en,
            "aliases": list(self.aliases),
            "default_variant": self.default_variant,
            "variants": {k: v.to_dict() for k, v in self.variants.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterProfile":
        variants = {k: CharacterVariant.from_dict(v) for k, v in data.get("variants", {}).items()}
        return cls(
            char_id=data["char_id"],
            display_name=data["display_name"],
            core_appearance_en=data["core_appearance_en"],
            core_appearance_zh=data.get("core_appearance_zh", ""),
            anatomy_constraints_en=data.get(
                "anatomy_constraints_en", "normal human ears; no animal ears, wings or tail"
            ),
            emblem_en=data.get("emblem_en", ""),
            aliases=list(data.get("aliases", [])),
            default_variant=data.get("default_variant", "school"),
            variants=variants,
        )


@dataclass
class CastMappingEntry:
    source_name: str
    source_appearance_en: str
    target_ref: str  # char_id@variant
    source_ref_images: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CastMappingEntry":
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class CreditReplacement:
    role: str
    original_text: str = ""
    replacement_text: str = ""
    orientation: str = "auto"  # vertical_cw90 | vertical_upright | horizontal | auto
    position_hint: str = ""
    mode: str = "overlay"  # overlay | erase | keep | in_video
    start_frame: int | None = None
    end_frame: int | None = None
    x_ratio: float | None = None
    y_ratio: float | None = None
    font_size: int | None = None
    color: str = "#FFFFFF"
    stroke_color: str = "#111111"
    stroke_width: int = 3
    fade_frames: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CreditReplacement":
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class QAResult:
    passed: bool
    overall_score: float
    identity_replaced: bool
    hair_accessory_consistent: bool
    anatomy_clean: bool
    text_accurate: bool
    failure_type: str = "none"  # none | identity_not_replaced | identity_drift | character_bleed | severe_occlusion | text_error | anatomy_artifact | other
    feedback_en: str = ""
    suggested_fix_sentence_en: str = ""
    recommended_fallback_mode: str = ""  # "" | fl2va | i2v_fallback | i2v_segments
    reviewer: str = "vlm"
    reviewed_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QAResult":
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class AttemptRecord:
    attempt_no: int
    mode: str  # ref2va | fl2va | i2v_fallback | passthrough | static_card
    seed: int | None
    prompt_path: str = ""
    workflow_path: str = ""
    raw_video_path: str = ""
    aligned_video_path: str = ""
    aligned_video_sha256: str = ""
    qa_grid_path: str = ""
    qa_result: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)  # ssim_mean, ssim_min, black_frame_ratio, gpu_util_avg_pct...
    extra: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttemptRecord":
        return cls(**_filter_dataclass_kwargs(cls, data))


@dataclass
class ShotUnit:
    id: str
    index: int
    start_frame: int
    end_frame: int
    frames: int
    start_seconds: float
    end_seconds: float
    model_frames: int
    mode: str = "ref2va"
    status: str = "pending"
    cast: list[str] = field(default_factory=list)  # ordered list of char_id@variant (left-to-right / appearance order)
    extra_refs: list[str] = field(default_factory=list)  # optional extra angle refs e.g. "deepseek@school:side" or image path
    source_characters: list[str] = field(default_factory=list)  # parallel original character names/descriptions
    description_en: str = ""
    camera_motion_en: str = ""
    credits: list[dict[str, Any]] = field(default_factory=list)
    text_action: str = ""  # "" inherits project text_policy, or ncop_skip | keep | erase | replace_overlay | static_card
    internal_cuts: list[int] = field(default_factory=list)  # relative source frame offsets for merged units
    merged_from: list[str] = field(default_factory=list)
    i2v_segments: list[dict[str, Any]] = field(default_factory=list)  # optional multi-segment I2V splits (generalizes 041_043)
    fl2va_first_frame: str = ""
    fl2va_last_frame: str = ""
    dissolve_tail: dict[str, Any] | None = None  # optional {"start_frame": int, "end_frame": int, "source_from": int}
    static_card_prompt: str = ""
    static_card_image: str = ""
    seed_base: int = 2609230101
    current_seed: int = 2609230101
    prompt_path: str = ""
    prompt_source: str = ""  # host_agent | vlm | template | manual
    prompt_revisions: list[str] = field(default_factory=list)  # surgical single-sentence patches appended on retry
    raw_clip_path: str = ""
    contact_sheet_path: str = ""
    ref2va_failures: int = 0
    fallback_threshold: int = 2
    max_total_attempts: int = 4
    fallback_recommendation: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    approved_attempt: int | None = None
    approved_video: str = ""
    approved_sha256: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShotUnit":
        return cls(**_filter_dataclass_kwargs(cls, data))
