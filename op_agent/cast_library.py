"""Dual-layer character asset library (`char_id@variant`) with migration and variant generation."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .config import RuntimeConfig
from .image_backends import execute_image_task, normalize_image_aspect_ratio, resolve_image_backend
from .models import CharacterProfile, CharacterVariant
from .utils import read_json, safe_slug, sha256_file, utc_now_iso, write_json

logger = logging.getLogger("op_agent.cast_library")

# Shared Makeine-style summer uniform baseline used for the initial @school variant pack.
SCHOOL_UNIFORM_BASE_EN = (
    "white short-sleeved collared button-front school shirt with grey-blue sleeve turnbacks, "
    "grey-blue pleated school skirt with one thin white hem stripe, dark knee socks and brown school loafers"
)

# Curated identity/outfit split metadata for the 18 built-in AI girls from cast/ and data/full_plan.json.
LEGACY_CHARACTER_CURATION: dict[str, dict[str, Any]] = {
    "gpt": {
        "display_name": "GPT",
        "aliases": ["gpt", "chatgpt", "openai"],
        "core_appearance_en": (
            "luminous silver-white medium-length wavy hair reaching just below the shoulders with an "
            "asymmetric side-parted fringe, a small dark-emerald side hair clip, grey-green eyes, "
            "and a calm reliable demeanor"
        ),
        "core_appearance_zh": "银白中长发、绿色侧发夹、灰绿眼、沉稳可靠气质",
        "anatomy_constraints_en": "normal human ears; no dragon horns, wings, tail, scales, or animal ears",
        "emblem_en": "small green OpenAI six-loop knot badge",
        "school_outfit_accent_en": (
            "three small vertically stacked forest-green, jade-green and pale-mint ribbon bows and a "
            "small green six-loop knot chest pocket badge"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、绿色叠层蝴蝶结、绿色六环胸章",
    },
    "deepseek": {
        "display_name": "DeepSeek",
        "aliases": ["deepseek", "深度求索", "鲸鱼娘"],
        "core_appearance_en": (
            "long wavy dark indigo-blue hair, a loop-shaped ahoge, a slim blue hairband with small "
            "fin-shaped blue clips, bright blue eyes, small whale-fin ears, and a dark-blue whale tail"
        ),
        "core_appearance_zh": "深蓝长卷发、圈状呆毛、蓝色发箍、小鲸鳍耳、蓝眼、深蓝鲸尾",
        "anatomy_constraints_en": "small whale-fin ears and unmistakable dark-blue whale tail behind the skirt",
        "emblem_en": "small blue whale silhouette badge",
        "school_outfit_accent_en": (
            "three small blue-to-cyan stacked ribbon bows and a prominent blue whale silhouette badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、蓝色叠层蝴蝶结、蓝色鲸鱼胸章",
    },
    "gemini": {
        "display_name": "Gemini",
        "aliases": ["gemini", "google", "双子座"],
        "core_appearance_en": (
            "long blue-violet hair fading to pink-lavender at the tips, curved ahoge, small side hair buns "
            "with a four-point star sparkle clip, purple cat ears with pink inner fur, distinct heterochromia "
            "with one pink-magenta eye and one amber-gold eye, and a fluffy purple cat tail"
        ),
        "core_appearance_zh": "蓝紫渐变粉长发、小丸子头与星芒发夹、紫色猫耳、粉金异色瞳、紫色蓬松猫尾",
        "anatomy_constraints_en": "purple cat ears and long fluffy blue-purple cat tail",
        "emblem_en": "small multicolor G badge and four-point star fastener",
        "school_outfit_accent_en": (
            "four small stacked red, yellow, green and blue ribbon bows with a four-point sparkle fastener "
            "and a small multicolor G chest pocket badge"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、红黄绿蓝四色蝴蝶结、彩色 G 胸章",
    },
    "claude": {
        "display_name": "Claude",
        "aliases": ["claude", "anthropic"],
        "core_appearance_en": (
            "very long warm copper-orange hair with a loose forelock, a side orange flower ornament with "
            "a dark ribbon clip, warm amber eyes, and a gentle scholarly expression"
        ),
        "core_appearance_zh": "铜橙色长发、橙色花朵配深色缎带发饰、琥珀色眼睛",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "flat orange radiating asterisk emblem",
        "school_outfit_accent_en": (
            "three small orange-rust stacked ribbon bows and a flat orange radiating asterisk pin badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、橙红叠层蝴蝶结、橙色星芒胸章",
    },
    "minimax": {
        "display_name": "MiniMax",
        "aliases": ["minimax", "海螺"],
        "core_appearance_en": (
            "short lively peach-orange wavy hair, a compact coral waveform hairclip, warm reddish-brown eyes, "
            "and an upbeat playful smile"
        ),
        "core_appearance_zh": "桃橙色短卷发、珊瑚色波浪发夹、暖红棕眼",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "coral continuous waveform emblem",
        "school_outfit_accent_en": (
            "three small coral-pink stacked ribbon bows and a small coral waveform emblem badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、珊瑚粉叠层蝴蝶结、珊瑚色波形胸章",
    },
    "kimi": {
        "display_name": "Kimi",
        "aliases": ["kimi", "moonshot", "月之暗面"],
        "core_appearance_en": (
            "very long wavy silvery-white hair with subtle pale-blue and lavender tips, blue eyes, "
            "a compact navy hairbow, a slim crescent hairclip, and a small triangular prism accent"
        ),
        "core_appearance_zh": "极长银薰衣草色长发、蓝眼、月牙与棱镜发饰",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "small K emblem pin",
        "school_outfit_accent_en": (
            "three small navy and pale-blue stacked ribbon bows and a clean K emblem badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、藏青浅蓝叠层蝴蝶结、K 字胸章",
    },
    "grok": {
        "display_name": "Grok",
        "aliases": ["grok", "xai"],
        "core_appearance_en": (
            "long straight jet-black hair with one broad white front streak, a small white X hairpin, "
            "cool grey-silver eyes, and a mischievously confident expression"
        ),
        "core_appearance_zh": "黑色长直发带一道宽白挑染、白色 X 发夹、灰银眼",
        "anatomy_constraints_en": "normal human ears; no horns, wings or tail",
        "emblem_en": "black circular badge with white diagonal slash",
        "school_outfit_accent_en": (
            "three small black, charcoal and white stacked ribbon bows and a black circular chest pocket badge with a white diagonal slash"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、黑白叠层蝴蝶结、斜杠圆形胸章",
    },
    "qwen": {
        "display_name": "Qwen",
        "aliases": ["qwen", "通义千问", "千问"],
        "core_appearance_en": (
            "long blue-violet hair with a thick side braid, a compact violet interlocking knot hairpin and "
            "small knot hair tie, violet eyes, and a gentle expression"
        ),
        "core_appearance_zh": "蓝紫长发加粗侧编辫、紫色结形发夹、紫眼",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "small violet interlocking three-part emblem",
        "school_outfit_accent_en": (
            "three small violet, purple and lavender stacked ribbon bows and a small violet interlocking emblem on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、紫色叠层蝴蝶结、紫色千问胸章",
    },
    "mistral": {
        "display_name": "Mistral",
        "aliases": ["mistral"],
        "core_appearance_en": (
            "short angular amber-orange bob with a dark brown underlayer and one red-orange forelock, "
            "amber eyes, a stepped pixel-style orange M hairpin, and a confident sporty demeanor"
        ),
        "core_appearance_zh": "橙色棱角短波波头配深棕内层与红挑染、琥珀眼、像素 M 发夹",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "stepped pixel orange M chest badge",
        "school_outfit_accent_en": (
            "three small warm orange, red and ochre stacked ribbon bows and a stepped pixel orange M badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、暖橙红叠层蝴蝶结、像素 M 胸章",
    },
    "perplexity": {
        "display_name": "Perplexity",
        "aliases": ["perplexity", "pplx"],
        "core_appearance_en": (
            "long deep teal hair tied in a low loose ponytail, turquoise-teal eyes, thin dark rectangular "
            "glasses, a geometric star-compass hairclip, and a calm analytical expression"
        ),
        "core_appearance_zh": "深青色低马尾、青色眼、细框方形眼镜、指南针星形发夹",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "turquoise crossed-line star compass badge",
        "school_outfit_accent_en": (
            "three small teal, grey and white stacked ribbon bows and a turquoise geometric compass chest pocket badge"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、青灰白叠层蝴蝶结、指南针胸章",
    },
    "glm": {
        "display_name": "GLM",
        "aliases": ["glm", "智谱", "chatglm"],
        "core_appearance_en": (
            "tidy shoulder-length deep emerald-green bob with two slim face-framing braids, green eyes, "
            "thin rectangular glasses, and an emerald triangular hairclip"
        ),
        "core_appearance_zh": "深绿波波头加两条细辫、绿眼、方形眼镜、翠绿三角发夹",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "small black GLM letter chest badge",
        "school_outfit_accent_en": (
            "three small emerald-green, black and white stacked ribbon bows and a small clean GLM letter badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、绿黑白叠层蝴蝶结、GLM 胸章",
    },
    "doubao": {
        "display_name": "豆包",
        "aliases": ["doubao", "豆包", "bytedance"],
        "core_appearance_en": (
            "warm chestnut-brown short bob with two small round side buns tied with light-blue ribbons, "
            "brown eyes, and a cheerful friendly smile"
        ),
        "core_appearance_zh": "暖栗棕色短波波头加两个小丸子、棕眼、亲切微笑",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "blue circular badge with small white bean speech-bubble emblem",
        "school_outfit_accent_en": (
            "three small sky-blue and cream stacked ribbon bows and a small blue circular bean speech-bubble badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、蓝米色叠层蝴蝶结、小豆子胸章",
    },
    "copilot": {
        "display_name": "Copilot",
        "aliases": ["copilot", "microsoft"],
        "core_appearance_en": (
            "medium-long turquoise-cyan hair tied in a high ponytail, blue-green eyes, a matching blue-green "
            "ribbon-loop hair clip, and a composed helpful expression"
        ),
        "core_appearance_zh": "松石绿高马尾、蓝绿眼、蓝绿缎带发夹",
        "anatomy_constraints_en": "normal human ears; no tail or futuristic headset",
        "emblem_en": "small multicolor intertwined ribbon-loop badge",
        "school_outfit_accent_en": (
            "three small blue, green and soft-coral stacked ribbon bows and a small multicolor ribbon-loop chest pocket badge"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、蓝绿珊瑚色叠层蝴蝶结、缎带环胸章",
    },
    "llama": {
        "display_name": "Llama",
        "aliases": ["llama", "meta"],
        "core_appearance_en": (
            "fluffy honey-blonde shoulder-length curls, two soft cream llama ears emerging from the hair, "
            "hazel eyes, a small blue infinity hairclip, a calm dreamy smile, and a small fluffy cream tail"
        ),
        "core_appearance_zh": "蓬松蜂蜜金及肩卷发、奶油色羊驼耳、榛色眼、蓝色无限发夹、奶油色小尾巴",
        "anatomy_constraints_en": "soft cream llama ears and small fluffy cream tail; no horns or wings",
        "emblem_en": "clean blue infinity chest badge",
        "school_outfit_accent_en": (
            "three small pale-blue, cobalt and white stacked ribbon bows and a clean blue infinity emblem badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、蓝白叠层蝴蝶结、蓝色无限符号胸章",
    },
    "ernie": {
        "display_name": "文心（ERNIE）",
        "aliases": ["ernie", "wenxin", "文心", "百度"],
        "core_appearance_en": (
            "deep midnight-blue asymmetrical chin-length bob with one tiny braid, paired red and blue "
            "hair clips, bright cobalt-blue eyes, and an earnest studious expression"
        ),
        "core_appearance_zh": "午夜蓝不对称短波波头加细辫、红蓝成对发夹、钴蓝眼",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "small blue five-dot paw-like embroidered badge",
        "school_outfit_accent_en": (
            "three small blue, red and white stacked ribbon bows and a small blue five-dot badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、蓝红白叠层蝴蝶结、蓝色五点徽章",
    },
    "hunyuan": {
        "display_name": "混元",
        "aliases": ["hunyuan", "混元", "腾讯"],
        "core_appearance_en": (
            "long silver-white hair in a thick loose side braid with soft teal ends, calm turquoise eyes, "
            "a small intersecting-ring teal-and-blue orbital hairclip, and a tall composed demeanor"
        ),
        "core_appearance_zh": "银白长侧辫发尾渐青、松石绿眼、青蓝轨道环发夹",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "blue-teal orbital sphere embroidered badge",
        "school_outfit_accent_en": (
            "three small teal, blue and white stacked ribbon bows and a blue-teal orbital sphere badge on the chest pocket"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、青蓝白叠层蝴蝶结、青蓝轨道球胸章",
    },
    "cohere": {
        "display_name": "Cohere",
        "aliases": ["cohere"],
        "core_appearance_en": (
            "shoulder-length wavy forest-green hair with one cream streak at the temple, warm hazel eyes, "
            "a rounded peach-and-cream organic pebble hairclip, and a friendly dependable demeanor"
        ),
        "core_appearance_zh": "及肩森林绿波浪发带奶油色挑染、榛色眼、桃米色鹅卵石发夹",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "small three-pebble embroidered chest badge",
        "school_outfit_accent_en": (
            "three small peach, forest-green and cream stacked ribbon bows and a small three-pebble embroidered chest pocket badge"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、桃绿米色叠层蝴蝶结、三色鹅卵石胸章",
    },
    "spark": {
        "display_name": "星火（Spark）",
        "aliases": ["spark", "星火", "讯飞", "xfyun"],
        "core_appearance_en": (
            "deep burgundy hair in a neat low side ponytail with short bangs, slim rimless glasses, "
            "blue eyes, a small blue flame hairclip, and a quiet analytical expression"
        ),
        "core_appearance_zh": "酒红低侧马尾、无框眼镜、蓝眼、蓝色火焰发夹",
        "anatomy_constraints_en": "normal human ears; no animal ears, wings or tail",
        "emblem_en": "tiny bright blue flame embroidered badge",
        "school_outfit_accent_en": (
            "three small blue, red and white stacked ribbon bows and a tiny bright blue flame embroidered chest pocket badge"
        ),
        "school_outfit_zh": "白衬衫蓝灰百褶裙校服、蓝红白叠层蝴蝶结、蓝色火焰胸章",
    },
}


@dataclass
class ResolvedCharacter:
    ref: str  # normalized char_id@variant
    char_id: str
    variant_name: str
    profile: CharacterProfile
    variant: CharacterVariant
    image_path: Path
    extra_ref_paths: dict[str, Path] = field(default_factory=dict)

    @property
    def combined_appearance_en(self) -> str:
        return f"{self.profile.core_appearance_en}, wearing {self.variant.outfit_en}"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "char_id": self.char_id,
            "variant": self.variant_name,
            "display_name": self.profile.display_name,
            "core_appearance_en": self.profile.core_appearance_en,
            "outfit_en": self.variant.outfit_en,
            "anatomy_constraints_en": self.profile.anatomy_constraints_en,
            "image_path": str(self.image_path),
            "image_sha256": self.variant.image_sha256,
            "extra_refs": {k: str(v) for k, v in self.extra_ref_paths.items()},
            "style_ref_note": self.variant.style_ref_note,
        }


def parse_char_ref(ref: str, default_variant: str = "school") -> tuple[str, str]:
    """Parse `char_id@variant` (or bare `char_id`) into `(char_id, variant)`."""
    cleaned = ref.strip()
    if not cleaned:
        raise ValueError("Empty character reference")
    if "@" in cleaned:
        char_id, variant = cleaned.split("@", 1)
    else:
        char_id, variant = cleaned, default_variant
    char_id = char_id.strip().lower()
    variant = variant.strip().lower()
    if not char_id or not variant:
        raise ValueError(f"Invalid char_id@variant reference: {ref!r}")
    return char_id, variant


def parse_char_angle_ref(ref: str, default_variant: str = "school") -> tuple[str, str, str | None]:
    """Parse `char_id@variant:angle` (or `char_id@variant` / `char_id`) into `(char_id, variant, angle)`."""
    cleaned = ref.strip()
    if not cleaned:
        raise ValueError("Empty character reference")
    angle: str | None = None
    if ":" in cleaned:
        base_part, angle_part = cleaned.rsplit(":", 1)
        angle = safe_slug(angle_part.strip().lower(), "")
        if not angle:
            raise ValueError(f"Invalid angle qualifier in reference: {ref!r}")
        cleaned = base_part.strip()
    char_id, variant = parse_char_ref(cleaned, default_variant=default_variant)
    return char_id, variant, angle


class CharacterLibrary:
    """Manages the reusable `library/characters/<char_id>/` dual-layer asset store + staging QA gate."""

    def __init__(self, library_dir: Path):
        self.library_dir = Path(library_dir)

    def char_dir(self, char_id: str) -> Path:
        return self.library_dir / char_id.lower()

    def profile_path(self, char_id: str) -> Path:
        return self.char_dir(char_id) / "character.json"

    def staging_dir(self, variant_name: str) -> Path:
        return self.library_dir / "_staging" / safe_slug(variant_name.lower(), "variant")

    def list_characters(self) -> list[CharacterProfile]:
        if not self.library_dir.is_dir():
            return []
        profiles: list[CharacterProfile] = []
        for entry in sorted(self.library_dir.iterdir()):
            if entry.name.startswith("_"):
                continue
            pfile = entry / "character.json"
            if entry.is_dir() and pfile.is_file():
                profiles.append(CharacterProfile.from_dict(read_json(pfile)))
        return profiles

    def get_profile(self, char_id_or_alias: str) -> CharacterProfile:
        key = char_id_or_alias.strip().lower()
        direct = self.profile_path(key)
        if direct.is_file():
            return CharacterProfile.from_dict(read_json(direct))
        for profile in self.list_characters():
            aliases = {a.lower() for a in profile.aliases} | {profile.char_id.lower(), profile.display_name.lower()}
            if key in aliases:
                return profile
        raise KeyError(f"Character not found in library: {char_id_or_alias!r}")

    def resolve(self, ref: str, *, require_image: bool = True) -> ResolvedCharacter:
        cleaned = ref.strip()
        if ":" in cleaned:
            cleaned = cleaned.rsplit(":", 1)[0].strip()
        raw_char, raw_var = parse_char_ref(cleaned, default_variant="") if "@" in cleaned else (cleaned.lower(), "")
        profile = self.get_profile(raw_char)
        variant_name = raw_var or profile.default_variant
        if variant_name not in profile.variants:
            available = ", ".join(sorted(profile.variants.keys())) or "(none)"
            raise KeyError(
                f"Variant '{variant_name}' not found for character '{profile.char_id}'. "
                f"Available variants: {available}. "
                f"Generate it with: op-agent char generate-variant {profile.char_id}@{variant_name} --outfit-desc '...'"
            )
        variant = profile.variants[variant_name]
        cdir = self.char_dir(profile.char_id)
        image_path = (cdir / variant.image).resolve()
        if require_image and not image_path.is_file():
            raise FileNotFoundError(f"Character variant image missing: {image_path}")
        extra_paths: dict[str, Path] = {}
        for angle, rel in variant.extra_ref_images.items():
            ep = (cdir / rel).resolve()
            if ep.is_file():
                extra_paths[angle] = ep
        return ResolvedCharacter(
            ref=f"{profile.char_id}@{variant_name}",
            char_id=profile.char_id,
            variant_name=variant_name,
            profile=profile,
            variant=variant,
            image_path=image_path,
            extra_ref_paths=extra_paths,
        )

    def resolve_image_ref(self, ref: str, *, require_image: bool = True) -> tuple[ResolvedCharacter, Path, str | None]:
        """Resolve `char_id@variant` or `char_id@variant:angle` to `(ResolvedCharacter, image_path, angle)`."""
        char_id, variant_name, angle = parse_char_angle_ref(ref, default_variant="") if "@" in ref else (
            ref.split(":", 1)[0].strip().lower(),
            "",
            safe_slug(ref.split(":", 1)[1].strip().lower(), "") if ":" in ref else None,
        )
        base_ref = f"{char_id}@{variant_name}" if variant_name else char_id
        resolved = self.resolve(base_ref, require_image=require_image)
        if not angle:
            return resolved, resolved.image_path, None
        if angle not in resolved.extra_ref_paths:
            avail = ", ".join(sorted(resolved.extra_ref_paths.keys())) or "(none)"
            raise KeyError(
                f"Extra reference angle '{angle}' not found for {resolved.ref}. Available angles: {avail}. "
                f"Add one via: op-agent char add-ref {resolved.ref} --angle {angle} --image <path>"
            )
        return resolved, resolved.extra_ref_paths[angle], angle

    def save_profile(self, profile: CharacterProfile) -> Path:
        cdir = self.char_dir(profile.char_id)
        (cdir / "variants").mkdir(parents=True, exist_ok=True)
        path = write_json(cdir / "character.json", profile.to_dict())
        self.rebuild_index()
        return path

    def rebuild_index(self) -> Path:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for p in self.list_characters():
            entries.append(
                {
                    "char_id": p.char_id,
                    "display_name": p.display_name,
                    "aliases": p.aliases,
                    "default_variant": p.default_variant,
                    "variants": sorted(p.variants.keys()),
                    "extra_refs": {k: sorted(v.extra_ref_images.keys()) for k, v in p.variants.items() if v.extra_ref_images},
                    "core_appearance_en": p.core_appearance_en,
                    "core_appearance_zh": p.core_appearance_zh,
                }
            )
        return write_json(
            self.library_dir / "index.json",
            {"schema": 3, "updated_at": utc_now_iso(), "count": len(entries), "characters": entries},
        )

    def register_variant(
        self,
        char_id: str,
        variant_name: str,
        image_source: Path,
        outfit_en: str,
        *,
        outfit_zh: str = "",
        generation_prompt: str = "",
        tags: list[str] | None = None,
        style_ref_note: str = "",
        extra_ref_images: dict[str, str] | None = None,
    ) -> ResolvedCharacter:
        profile = self.get_profile(char_id)
        vname = safe_slug(variant_name.lower(), "variant")
        vdir = self.char_dir(profile.char_id) / "variants"
        vdir.mkdir(parents=True, exist_ok=True)
        ext = image_source.suffix.lower() or ".png"
        dst = vdir / f"{vname}{ext}"
        if image_source.resolve() != dst.resolve():
            shutil.copy2(image_source, dst)
        existing_extras = dict(profile.variants[vname].extra_ref_images) if vname in profile.variants else {}
        if extra_ref_images:
            existing_extras.update(extra_ref_images)
        variant = CharacterVariant(
            variant=vname,
            image=f"variants/{dst.name}",
            image_sha256=sha256_file(dst),
            outfit_en=outfit_en.strip(),
            outfit_zh=outfit_zh.strip(),
            generation_prompt=generation_prompt.strip(),
            tags=list(tags or [vname]),
            extra_ref_images=existing_extras,
            style_ref_note=style_ref_note.strip(),
            created_at=utc_now_iso(),
        )
        profile.variants[vname] = variant
        self.save_profile(profile)
        return self.resolve(f"{profile.char_id}@{vname}")

    def add_extra_ref(
        self,
        target_ref: str,
        angle: str,
        image_source: Path,
    ) -> ResolvedCharacter:
        """Attach an auxiliary angle/expression reference image (e.g. `side`, `back`, `closeup`) to a variant."""
        resolved = self.resolve(target_ref)
        angle_slug = safe_slug(angle.lower(), "angle")
        src = Path(image_source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Extra reference image not found: {src}")
        vdir = self.char_dir(resolved.char_id) / "variants"
        vdir.mkdir(parents=True, exist_ok=True)
        ext = src.suffix.lower() or ".png"
        dst = vdir / f"{resolved.variant_name}_{angle_slug}{ext}"
        if src != dst.resolve():
            shutil.copy2(src, dst)
        profile = self.get_profile(resolved.char_id)
        profile.variants[resolved.variant_name].extra_ref_images[angle_slug] = f"variants/{dst.name}"
        self.save_profile(profile)
        return self.resolve(resolved.ref)

    def build_variant_generation_prompt(
        self,
        profile: CharacterProfile,
        variant_name: str,
        outfit_desc_en: str,
        style_notes_en: str = "",
        *,
        has_style_ref: bool = False,
    ) -> str:
        """Build an identity-locked anime character-sheet outfit redesign prompt."""
        style = style_notes_en.strip() or (
            "clean broadcast television anime linework, controlled two-step flat cel shadows, "
            "natural 6.5-head anime proportions, plain warm-white background, full-body front view "
            "with entire head, hair, accessories, tail (if any), and shoes inside frame, relaxed standing pose, both hands empty"
        )
        style_ref_clause = (
            "\nTARGET ANIME STYLE REFERENCE (Picture 2): Match the exact anime lineweight, cel-shading palette, "
            "eye rendering, and lighting aesthetic of the target anime frame (Picture 2), while keeping a plain clean "
            "studio background and strictly preserving the character's identity from Picture 1."
            if has_style_ref
            else ""
        )
        return (
            f"Create ONE full-body front-view anime character reference sheet for '{profile.display_name}' "
            f"(variant: {variant_name}).\n"
            f"IDENTITY ANCHOR (preserve strictly from Picture 1): {profile.core_appearance_en}. "
            f"Anatomy rule: {profile.anatomy_constraints_en}. "
            f"Keep her recognizable brand motif ({profile.emblem_en or 'signature hair accessory and color palette'}) "
            f"integrated naturally as a compact badge or accessory.\n"
            f"NEW OUTFIT (replace previous clothes completely): {outfit_desc_en.strip()}."
            f"{style_ref_clause}\n"
            f"STYLE & FRAMING: {style}. One character only, no extra people, no text overlays, no watermarks, "
            f"no split panels or floating UI."
        )

    def generate_variant(
        self,
        cfg: RuntimeConfig,
        target_ref: str,
        outfit_desc_en: str,
        *,
        outfit_zh: str = "",
        base_variant: str | None = None,
        backend: str = "auto",  # auto | host_agent | gemini | openai | comfyui | dry_run
        style_notes_en: str = "",
        style_ref_frame: Path | None = None,
        seed: int = 2609250001,
        staged: bool = True,
        auto_approve: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Generate a new costume variant portrait anchored on core_appearance_en + base portrait.

        Writes to `library/characters/_staging/<variant>/` by default so the Agent/user can visually QA before
        committing via `approve_variant` (unless `auto_approve=True` or `staged=False`).
        """
        char_id, variant_name = parse_char_ref(target_ref)
        profile = self.get_profile(char_id)
        base_name = base_variant or profile.default_variant
        base = self.resolve(f"{profile.char_id}@{base_name}")

        style_frame_path: Path | None = None
        if style_ref_frame:
            cand = Path(style_ref_frame).expanduser().resolve()
            if not cand.is_file():
                raise FileNotFoundError(f"Style reference anime frame not found: {cand}")
            style_frame_path = cand

        prompt = self.build_variant_generation_prompt(
            profile,
            variant_name,
            outfit_desc_en,
            style_notes_en,
            has_style_ref=style_frame_path is not None,
        )

        vslug = safe_slug(variant_name)
        sdir = self.staging_dir(vslug)
        vdir = self.char_dir(profile.char_id) / "variants"
        target_dir = sdir if (staged and not auto_approve) else vdir
        out_path = target_dir / (f"{profile.char_id}.png" if (staged and not auto_approve) else f"{vslug}.png")
        prompt_path = target_dir / (f"{profile.char_id}.prompt.txt" if (staged and not auto_approve) else f"{vslug}.prompt.txt")
        meta_path = sdir / f"{profile.char_id}.meta.json"
        task_path = sdir / f"{profile.char_id}.image_task.json"

        chosen_backend = resolve_image_backend(cfg, requested=backend, allow_host_agent=True)
        ref_images: list[Path] = [base.image_path]
        if style_frame_path:
            ref_images.append(style_frame_path)

        if dry_run or chosen_backend == "dry_run":
            from .workflows import build_redraw_workflow

            wf = build_redraw_workflow(
                cfg=cfg,
                source_image_name=base.image_path.name,
                ref_image_names=[p.name for p in ref_images[1:]],
                prompt=prompt,
                filename_prefix=f"character_library/{profile.char_id}/{vslug}",
                seed=seed,
                width=1024,
                height=1536,
            )
            return {
                "dry_run": True,
                "target_ref": f"{profile.char_id}@{vslug}",
                "base_ref": base.ref,
                "base_image": str(base.image_path),
                "style_ref_frame": str(style_frame_path) if style_frame_path else None,
                "backend": chosen_backend,
                "staged": bool(staged and not auto_approve),
                "output_path": str(out_path),
                "prompt": prompt,
                "workflow_preview": wf,
            }

        target_dir.mkdir(parents=True, exist_ok=True)
        sdir.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(prompt + "\n", encoding="utf-8")

        exec_res = execute_image_task(
            cfg=cfg,
            task_id=f"char_{profile.char_id}_{vslug}",
            purpose="character_variant_generation",
            prompt=prompt,
            reference_images=ref_images,
            output_path=out_path,
            task_manifest_path=task_path,
            width=1024,
            height=1536,
            backend=chosen_backend,
            allow_host_agent=True,
            reuse_existing=True,
            seed=seed,
            comfy_filename_prefix=f"character_library/{profile.char_id}/{vslug}",
            extra_manifest_meta={
                "target_ref": f"{profile.char_id}@{vslug}",
                "base_ref": base.ref,
                "outfit_en": outfit_desc_en,
                "outfit_zh": outfit_zh,
                "style_ref_frame": str(style_frame_path) if style_frame_path else "",
            },
        )

        staging_meta = {
            "char_id": profile.char_id,
            "variant": vslug,
            "target_ref": f"{profile.char_id}@{vslug}",
            "base_ref": base.ref,
            "base_image": str(base.image_path),
            "staged_image": str(out_path.resolve()),
            "prompt_path": str(prompt_path.resolve()),
            "outfit_en": outfit_desc_en.strip(),
            "outfit_zh": outfit_zh.strip(),
            "style_ref_frame": str(style_frame_path) if style_frame_path else "",
            "style_notes_en": style_notes_en.strip(),
            "backend": exec_res["backend"],
            "status": "pending_host_agent" if exec_res["status"] == "pending_host_agent" else "staged_pending_qa",
            "task_manifest_path": exec_res.get("task_manifest_path", ""),
            "updated_at": utc_now_iso(),
        }
        write_json(meta_path, staging_meta)

        if exec_res["status"] == "pending_host_agent":
            return {
                "dry_run": False,
                "status": "pending_host_agent",
                "backend": exec_res["backend"],
                "target_ref": f"{profile.char_id}@{vslug}",
                "staged_image": str(out_path.resolve()),
                "task_manifest_path": exec_res["task_manifest_path"],
                "meta_path": str(meta_path.resolve()),
                "prompt_path": str(prompt_path.resolve()),
                "next_step": (
                    f"Generate the image via Host Agent native image tool -> save to {out_path.resolve()}, "
                    f"visually inspect it against {base.image_path}, then run: "
                    f"op-agent char approve-variant {profile.char_id}@{vslug}"
                ),
            }

        if staged and not auto_approve:
            return {
                "dry_run": False,
                "status": "staged_pending_qa",
                "backend": exec_res["backend"],
                "target_ref": f"{profile.char_id}@{vslug}",
                "base_image": str(base.image_path),
                "staged_image": str(out_path.resolve()),
                "sha256": exec_res.get("sha256", ""),
                "meta_path": str(meta_path.resolve()),
                "prompt_path": str(prompt_path.resolve()),
                "next_step": (
                    f"Inspect {out_path.resolve()} against {base.image_path}. "
                    f"Approve with `op-agent char approve-variant {profile.char_id}@{vslug}` "
                    f"or reject with `op-agent char reject-variant {profile.char_id}@{vslug} --reason '...'`."
                ),
            }

        resolved = self.register_variant(
            profile.char_id,
            vslug,
            out_path,
            outfit_en=outfit_desc_en,
            outfit_zh=outfit_zh,
            generation_prompt=prompt,
            tags=[vslug, f"generated_via_{exec_res['backend']}"],
            style_ref_note=str(style_frame_path) if style_frame_path else style_notes_en,
        )
        staging_meta["status"] = "approved"
        write_json(meta_path, staging_meta)
        return {
            "dry_run": False,
            "status": "approved",
            "backend": exec_res["backend"],
            "character": resolved.to_summary_dict(),
            "prompt_path": str(prompt_path.resolve()),
        }

    def generate_pack(
        self,
        cfg: RuntimeConfig,
        variant_name: str,
        outfit_desc_en: str,
        *,
        char_ids: list[str] | None = None,
        outfit_zh: str = "",
        per_char_outfits: dict[str, str] | None = None,
        base_variant: str | None = None,
        backend: str = "auto",
        style_notes_en: str = "",
        style_ref_frame: Path | None = None,
        seed_base: int = 2609250100,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Batch-generate an entire anime costume pack into `_staging/<variant>/` with a QA review sheet."""
        vslug = safe_slug(variant_name.lower(), "variant")
        if not char_ids or [c.lower() for c in char_ids] == ["all"]:
            targets = [p.char_id for p in self.list_characters()]
        else:
            targets = [self.get_profile(c).char_id for c in char_ids]

        sdir = self.staging_dir(vslug)
        sdir.mkdir(parents=True, exist_ok=True)
        overrides = {k.lower(): v for k, v in (per_char_outfits or {}).items()}
        results: list[dict[str, Any]] = []
        completed_pairs: list[tuple[str, Path, Path]] = []

        for idx, cid in enumerate(targets):
            desc = overrides.get(cid, outfit_desc_en)
            res = self.generate_variant(
                cfg=cfg,
                target_ref=f"{cid}@{vslug}",
                outfit_desc_en=desc,
                outfit_zh=outfit_zh,
                base_variant=base_variant,
                backend=backend,
                style_notes_en=style_notes_en,
                style_ref_frame=style_ref_frame,
                seed=seed_base + idx,
                staged=True,
                auto_approve=False,
                dry_run=dry_run,
            )
            results.append(res)
            if not dry_run and res.get("status") == "staged_pending_qa":
                staged_p = Path(res["staged_image"])
                base_p = Path(res["base_image"])
                if staged_p.is_file() and base_p.is_file():
                    completed_pairs.append((cid, base_p, staged_p))

        review_sheet_path: str | None = None
        if completed_pairs:
            sheet_file = sdir / "pack_review_sheet.png"
            _build_pack_review_sheet(completed_pairs, sheet_file)
            review_sheet_path = str(sheet_file.resolve())

        manifest_path = write_json(
            sdir / "pack_manifest.json",
            {
                "variant": vslug,
                "count": len(results),
                "staged_ready": sum(1 for r in results if r.get("status") == "staged_pending_qa"),
                "pending_host_agent": sum(1 for r in results if r.get("status") == "pending_host_agent"),
                "dry_run": dry_run,
                "style_ref_frame": str(style_ref_frame) if style_ref_frame else None,
                "review_sheet_path": review_sheet_path,
                "updated_at": utc_now_iso(),
                "items": results,
            },
        )
        return {
            "variant": vslug,
            "count": len(results),
            "staged_ready": sum(1 for r in results if r.get("status") == "staged_pending_qa"),
            "pending_host_agent": sum(1 for r in results if r.get("status") == "pending_host_agent"),
            "staging_dir": str(sdir.resolve()),
            "pack_manifest_path": str(manifest_path.resolve()),
            "review_sheet_path": review_sheet_path,
            "items": results,
        }

    def approve_variant(
        self,
        target_ref: str,
        *,
        image_override: Path | None = None,
        outfit_en: str | None = None,
        outfit_zh: str | None = None,
        normalize_portrait: bool = False,
    ) -> dict[str, Any]:
        """Promote a QA-approved staged variant into `library/characters/<char_id>/character.json`."""
        char_id, variant_name = parse_char_ref(target_ref)
        profile = self.get_profile(char_id)
        vslug = safe_slug(variant_name)
        sdir = self.staging_dir(vslug)
        meta_path = sdir / f"{profile.char_id}.meta.json"
        meta = read_json(meta_path) if meta_path.is_file() else {}

        src_img = Path(image_override).expanduser().resolve() if image_override else Path(
            meta.get("staged_image") or (sdir / f"{profile.char_id}.png")
        )
        if not src_img.is_file():
            raise FileNotFoundError(
                f"Staged variant image not found for {profile.char_id}@{vslug}: {src_img}. "
                f"Generate or pass --image <path> first."
            )

        if normalize_portrait:
            normalize_image_aspect_ratio(src_img, src_img, 1024, 1536)

        final_outfit_en = (outfit_en or meta.get("outfit_en") or "").strip()
        if not final_outfit_en:
            raise ValueError(f"Missing outfit_en for {profile.char_id}@{vslug}; pass --outfit-desc or stage via generate-variant.")
        final_outfit_zh = (outfit_zh if outfit_zh is not None else meta.get("outfit_zh", "")).strip()

        prompt_text = ""
        if meta.get("prompt_path") and Path(meta["prompt_path"]).is_file():
            prompt_text = Path(meta["prompt_path"]).read_text(encoding="utf-8").strip()

        backend_tag = f"generated_via_{meta['backend']}" if meta.get("backend") else "approved_manual"
        resolved = self.register_variant(
            profile.char_id,
            vslug,
            src_img,
            outfit_en=final_outfit_en,
            outfit_zh=final_outfit_zh,
            generation_prompt=prompt_text,
            tags=[vslug, backend_tag, "qa_approved"],
            style_ref_note=meta.get("style_ref_frame") or meta.get("style_notes_en", ""),
        )
        if meta:
            meta["status"] = "approved"
            meta["approved_at"] = utc_now_iso()
            meta["committed_image"] = str(resolved.image_path)
            write_json(meta_path, meta)
        return {
            "status": "approved",
            "character": resolved.to_summary_dict(),
        }

    def reject_variant(
        self,
        target_ref: str,
        *,
        reason: str = "",
        delete_staged_image: bool = False,
    ) -> dict[str, Any]:
        """Reject a staged variant without touching `character.json`."""
        char_id, variant_name = parse_char_ref(target_ref)
        profile = self.get_profile(char_id)
        vslug = safe_slug(variant_name)
        sdir = self.staging_dir(vslug)
        meta_path = sdir / f"{profile.char_id}.meta.json"
        meta = read_json(meta_path) if meta_path.is_file() else {
            "char_id": profile.char_id,
            "variant": vslug,
            "target_ref": f"{profile.char_id}@{vslug}",
        }
        staged_img = Path(meta.get("staged_image") or (sdir / f"{profile.char_id}.png"))
        if delete_staged_image and staged_img.is_file():
            staged_img.unlink(missing_ok=True)
        meta["status"] = "rejected"
        meta["reject_reason"] = reason.strip()
        meta["rejected_at"] = utc_now_iso()
        sdir.mkdir(parents=True, exist_ok=True)
        write_json(meta_path, meta)
        return {
            "status": "rejected",
            "target_ref": f"{profile.char_id}@{vslug}",
            "reason": reason.strip(),
            "meta_path": str(meta_path.resolve()),
        }


def _build_pack_review_sheet(
    pairs: list[tuple[str, Path, Path]],
    output_path: Path,
    *,
    cell_w: int = 320,
    cell_h: int = 480,
) -> Path:
    """Create a side-by-side review contact sheet (Base Portrait | Staged New Variant) for pack QA."""
    header_h = 34
    cols = min(3, max(1, len(pairs)))
    rows = (len(pairs) + cols - 1) // cols
    pair_w = cell_w * 2 + 12
    pair_h = cell_h + header_h + 12
    canvas = Image.new("RGB", (cols * pair_w + 12, rows * pair_h + 12), (24, 24, 30))
    draw = ImageDraw.Draw(canvas)

    for idx, (cid, base_p, staged_p) in enumerate(pairs):
        r = idx // cols
        c = idx % cols
        x0 = 12 + c * pair_w
        y0 = 12 + r * pair_h
        draw.text((x0 + 6, y0 + 8), f"{cid}  [BASE | STAGED]", fill=(240, 240, 245))
        with Image.open(base_p) as b_img:
            bt = ImageOps.fit(b_img.convert("RGB"), (cell_w, cell_h), method=Image.Resampling.LANCZOS)
            canvas.paste(bt, (x0, y0 + header_h))
        with Image.open(staged_p) as s_img:
            st = ImageOps.fit(s_img.convert("RGB"), (cell_w, cell_h), method=Image.Resampling.LANCZOS)
            canvas.paste(st, (x0 + cell_w + 4, y0 + header_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def migrate_legacy_cast(
    *,
    repo_dir: Path,
    library_dir: Path,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Migrate the 18 legacy AI girls from `cast/designs/` and `data/full_plan.json` into `library/characters/`."""
    plan_path = repo_dir / "data" / "full_plan.json"
    designs_dir = repo_dir / "cast" / "designs"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Legacy plan file not found: {plan_path}")
    if not designs_dir.is_dir():
        raise FileNotFoundError(f"Legacy cast designs directory not found: {designs_dir}")

    plan = read_json(plan_path)
    legacy_cast: dict[str, Any] = plan.get("cast", {})
    lib = CharacterLibrary(library_dir)
    migrated: list[dict[str, Any]] = []

    for char_id, legacy_meta in legacy_cast.items():
        cid = char_id.lower()
        img_src = designs_dir / f"{cid}.png"
        prompt_src = designs_dir / f"{cid}.prompt.txt"
        if not img_src.is_file():
            raise FileNotFoundError(f"Missing legacy portrait for '{cid}': {img_src}")

        curated = LEGACY_CHARACTER_CURATION.get(cid)
        gen_prompt = prompt_src.read_text(encoding="utf-8-sig").strip() if prompt_src.is_file() else ""

        if curated:
            display_name = curated["display_name"]
            aliases = curated["aliases"]
            core_en = curated["core_appearance_en"]
            core_zh = curated["core_appearance_zh"]
            anatomy_en = curated["anatomy_constraints_en"]
            emblem_en = curated["emblem_en"]
            outfit_en = f"{SCHOOL_UNIFORM_BASE_EN}, with {curated['school_outfit_accent_en']}"
            outfit_zh = curated["school_outfit_zh"]
        else:
            display_name = cid.upper()
            aliases = [cid]
            core_en = legacy_meta.get("appearance", "").strip()
            core_zh = ""
            anatomy_en = "normal human ears; no animal ears, wings or tail"
            emblem_en = ""
            outfit_en = SCHOOL_UNIFORM_BASE_EN
            outfit_zh = "校园夏季校服"

        cdir = lib.char_dir(cid)
        vdir = cdir / "variants"
        vdir.mkdir(parents=True, exist_ok=True)
        dst_img = vdir / "school.png"
        if overwrite or not dst_img.exists():
            shutil.copy2(img_src, dst_img)

        # Preserve any non-school variants if character.json already exists
        existing_variants: dict[str, CharacterVariant] = {}
        pfile = lib.profile_path(cid)
        if pfile.is_file():
            existing_profile = CharacterProfile.from_dict(read_json(pfile))
            existing_variants = {k: v for k, v in existing_profile.variants.items() if k != "school"}

        school_variant = CharacterVariant(
            variant="school",
            image="variants/school.png",
            image_sha256=sha256_file(dst_img),
            outfit_en=outfit_en,
            outfit_zh=outfit_zh,
            generation_prompt=gen_prompt,
            tags=["school", "summer_uniform", "migrated_from_cast"],
            created_at=utc_now_iso(),
        )
        existing_variants["school"] = school_variant

        profile = CharacterProfile(
            char_id=cid,
            display_name=display_name,
            core_appearance_en=core_en,
            core_appearance_zh=core_zh,
            anatomy_constraints_en=anatomy_en,
            emblem_en=emblem_en,
            aliases=aliases,
            default_variant="school",
            variants=existing_variants,
        )
        lib.save_profile(profile)
        migrated.append(
            {
                "ref": f"{cid}@school",
                "display_name": display_name,
                "image": str(dst_img),
                "sha256": school_variant.image_sha256,
            }
        )

    index_path = lib.rebuild_index()
    return {
        "migrated_count": len(migrated),
        "library_dir": str(library_dir),
        "index_path": str(index_path),
        "characters": migrated,
    }
