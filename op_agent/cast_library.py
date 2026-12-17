"""Dual-layer character asset library (`char_id@variant`) with migration and variant generation."""

from __future__ import annotations

import base64
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config import RuntimeConfig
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


class CharacterLibrary:
    """Manages the reusable `library/characters/<char_id>/` dual-layer asset store."""

    def __init__(self, library_dir: Path):
        self.library_dir = Path(library_dir)

    def char_dir(self, char_id: str) -> Path:
        return self.library_dir / char_id.lower()

    def profile_path(self, char_id: str) -> Path:
        return self.char_dir(char_id) / "character.json"

    def list_characters(self) -> list[CharacterProfile]:
        if not self.library_dir.is_dir():
            return []
        profiles: list[CharacterProfile] = []
        for entry in sorted(self.library_dir.iterdir()):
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
        raw_char, raw_var = parse_char_ref(ref, default_variant="") if "@" in ref else (ref.strip().lower(), "")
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
        image_path = (self.char_dir(profile.char_id) / variant.image).resolve()
        if require_image and not image_path.is_file():
            raise FileNotFoundError(f"Character variant image missing: {image_path}")
        return ResolvedCharacter(
            ref=f"{profile.char_id}@{variant_name}",
            char_id=profile.char_id,
            variant_name=variant_name,
            profile=profile,
            variant=variant,
            image_path=image_path,
        )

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
                    "core_appearance_en": p.core_appearance_en,
                    "core_appearance_zh": p.core_appearance_zh,
                }
            )
        return write_json(
            self.library_dir / "index.json",
            {"schema": 2, "updated_at": utc_now_iso(), "count": len(entries), "characters": entries},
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
    ) -> ResolvedCharacter:
        profile = self.get_profile(char_id)
        vname = safe_slug(variant_name.lower(), "variant")
        vdir = self.char_dir(profile.char_id) / "variants"
        vdir.mkdir(parents=True, exist_ok=True)
        ext = image_source.suffix.lower() or ".png"
        dst = vdir / f"{vname}{ext}"
        if image_source.resolve() != dst.resolve():
            shutil.copy2(image_source, dst)
        variant = CharacterVariant(
            variant=vname,
            image=f"variants/{dst.name}",
            image_sha256=sha256_file(dst),
            outfit_en=outfit_en.strip(),
            outfit_zh=outfit_zh.strip(),
            generation_prompt=generation_prompt.strip(),
            tags=list(tags or [vname]),
            created_at=utc_now_iso(),
        )
        profile.variants[vname] = variant
        self.save_profile(profile)
        return self.resolve(f"{profile.char_id}@{vname}")

    def build_variant_generation_prompt(
        self,
        profile: CharacterProfile,
        variant_name: str,
        outfit_desc_en: str,
        style_notes_en: str = "",
    ) -> str:
        """Build an identity-locked anime character-sheet outfit redesign prompt."""
        style = style_notes_en.strip() or (
            "clean broadcast television anime linework, controlled two-step flat cel shadows, "
            "natural 6.5-head anime proportions, plain warm-white background, full-body front view "
            "with entire head, hair, accessories, tail (if any), and shoes inside frame, relaxed standing pose, both hands empty"
        )
        return (
            f"Create ONE full-body front-view anime character reference sheet for '{profile.display_name}' "
            f"(variant: {variant_name}).\n"
            f"IDENTITY ANCHOR (preserve strictly from the reference portrait): {profile.core_appearance_en}. "
            f"Anatomy rule: {profile.anatomy_constraints_en}. "
            f"Keep her recognizable brand motif ({profile.emblem_en or 'signature hair accessory and color palette'}) "
            f"integrated naturally as a compact badge or accessory.\n"
            f"NEW OUTFIT (replace previous clothes completely): {outfit_desc_en.strip()}.\n"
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
        backend: str = "auto",  # auto | openai | comfyui | dry_run
        style_notes_en: str = "",
        seed: int = 2609250001,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Generate a new costume variant portrait anchored on core_appearance_en + base portrait."""
        char_id, variant_name = parse_char_ref(target_ref)
        profile = self.get_profile(char_id)
        base_name = base_variant or profile.default_variant
        base = self.resolve(f"{profile.char_id}@{base_name}")
        prompt = self.build_variant_generation_prompt(profile, variant_name, outfit_desc_en, style_notes_en)

        vdir = self.char_dir(profile.char_id) / "variants"
        vdir.mkdir(parents=True, exist_ok=True)
        out_path = vdir / f"{safe_slug(variant_name)}.png"
        prompt_path = vdir / f"{safe_slug(variant_name)}.prompt.txt"

        chosen_backend = backend
        if chosen_backend == "auto":
            if cfg.llm.image_api_key:
                chosen_backend = "openai"
            else:
                chosen_backend = "comfyui"

        if dry_run or chosen_backend == "dry_run":
            from .workflows import build_redraw_workflow

            wf = build_redraw_workflow(
                cfg=cfg,
                source_image_name=base.image_path.name,
                ref_image_names=[base.image_path.name],
                prompt=prompt,
                filename_prefix=f"character_library/{profile.char_id}/{variant_name}",
                seed=seed,
                width=1024,
                height=1536,
            )
            return {
                "dry_run": True,
                "target_ref": f"{profile.char_id}@{variant_name}",
                "base_ref": base.ref,
                "base_image": str(base.image_path),
                "backend": chosen_backend,
                "output_path": str(out_path),
                "prompt": prompt,
                "workflow_preview": wf,
            }

        prompt_path.write_text(prompt + "\n", encoding="utf-8")

        if chosen_backend == "openai":
            _generate_image_openai_edit(
                api_base=cfg.llm.image_api_base,
                api_key=cfg.llm.image_api_key,
                model=cfg.llm.image_model,
                reference_images=[base.image_path],
                prompt=prompt,
                output_path=out_path,
                size="1024x1536",
                timeout=cfg.llm.timeout_sec,
            )
        elif chosen_backend == "comfyui":
            from .comfy_client import ComfyClient
            from .workflows import build_redraw_workflow

            client = ComfyClient(cfg.comfy)
            uploaded = client.upload_file(base.image_path)
            wf = build_redraw_workflow(
                cfg=cfg,
                source_image_name=uploaded,
                ref_image_names=[uploaded],
                prompt=prompt,
                filename_prefix=f"character_library/{profile.char_id}/{variant_name}",
                seed=seed,
                width=1024,
                height=1536,
            )
            result = client.submit_and_wait(wf, poll_interval=cfg.gpu.poll_interval_sec, timeout=cfg.gpu.job_timeout_sec)
            client.download_first_output(result, out_path, extensions=(".png", ".jpg", ".webp"))
        else:
            raise ValueError(f"Unsupported variant generation backend: {chosen_backend}")

        resolved = self.register_variant(
            profile.char_id,
            variant_name,
            out_path,
            outfit_en=outfit_desc_en,
            outfit_zh=outfit_zh,
            generation_prompt=prompt,
            tags=[variant_name, f"generated_via_{chosen_backend}"],
        )
        return {
            "dry_run": False,
            "backend": chosen_backend,
            "character": resolved.to_summary_dict(),
            "prompt_path": str(prompt_path),
        }


def _generate_image_openai_edit(
    *,
    api_base: str,
    api_key: str,
    model: str,
    reference_images: list[Path],
    prompt: str,
    output_path: Path,
    size: str = "1024x1024",
    timeout: int = 120,
) -> Path:
    """Call OpenAI-compatible `/images/edits` endpoint with one or more reference images."""
    if not api_key:
        raise RuntimeError("IMAGE_API_KEY / OPENAI_API_KEY is required for openai image-edit backend")
    url = f"{api_base.rstrip('/')}/images/edits"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = []
    opened = []
    try:
        field_name = "image[]" if len(reference_images) > 1 else "image"
        for img_path in reference_images:
            fh = img_path.open("rb")
            opened.append(fh)
            files.append((field_name, (img_path.name, fh, "image/png")))
        resp = requests.post(
            url,
            headers=headers,
            files=files,
            data={"model": model, "prompt": prompt, "size": size},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    finally:
        for fh in opened:
            fh.close()

    item = payload["data"][0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if item.get("b64_json"):
        output_path.write_bytes(base64.b64decode(item["b64_json"]))
    elif item.get("url"):
        dl = requests.get(item["url"], timeout=timeout)
        dl.raise_for_status()
        output_path.write_bytes(dl.content)
    else:
        raise RuntimeError(f"Unexpected image edit API response keys: {list(item.keys())}")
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
