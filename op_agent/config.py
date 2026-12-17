"""Environment, path, binary, and font auto-discovery for headless Linux GPU servers."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .utils import read_yaml


def repo_root() -> Path:
    env_root = os.environ.get("OP_AGENT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def _probe_binary(env_var: str, binary_name: str, extra_candidates: list[str]) -> str:
    explicit = os.environ.get(env_var)
    if explicit:
        return explicit
    found = shutil.which(binary_name)
    if found:
        return found
    for candidate in extra_candidates:
        if Path(candidate).is_file():
            return candidate
    return binary_name


def discover_ffmpeg() -> str:
    return _probe_binary(
        "OP_FFMPEG_BIN",
        "ffmpeg",
        ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/conda/bin/ffmpeg"],
    )


def discover_ffprobe() -> str:
    ffmpeg = discover_ffmpeg()
    ffmpeg_path = Path(ffmpeg)
    if ffmpeg_path.is_file():
        sibling = ffmpeg_path.with_name("ffprobe" + ffmpeg_path.suffix)
        if sibling.is_file():
            return str(sibling)
    return _probe_binary(
        "OP_FFPROBE_BIN",
        "ffprobe",
        ["/usr/bin/ffprobe", "/usr/local/bin/ffprobe", "/opt/conda/bin/ffprobe"],
    )


def discover_font(prefer_cjk: bool = True) -> str | None:
    """Locate a CJK-capable or Latin TrueType/OpenType font on headless Linux (with cross-platform fallback)."""
    explicit = os.environ.get("OP_FONT_PATH")
    if explicit and Path(explicit).is_file():
        return explicit

    linux_cjk = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    linux_latin = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    # Non-hardcoded OS fallback only if running tests on macOS/Windows workstations
    other_os = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    if os.name == "nt":
        win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        other_os = [
            str(win_fonts / "msyh.ttc"),
            str(win_fonts / "arial.ttf"),
        ]

    ordered = (linux_cjk + linux_latin + other_os) if prefer_cjk else (linux_latin + linux_cjk + other_os)
    for candidate in ordered:
        if Path(candidate).is_file():
            return candidate

    # Try fontconfig on Linux if available
    if shutil.which("fc-match"):
        pattern = ":lang=zh" if prefer_cjk else "sans"
        try:
            proc = subprocess.run(
                ["fc-match", "-f", "%{file}\n", pattern],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            matched = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
            if matched and Path(matched).is_file():
                return matched
        except Exception:
            pass
    return None


@dataclass
class GPUSafetyConfig:
    gpu_index: int = 0
    pause_temp_c: float = 82.0
    hard_stop_temp_c: float = 87.0
    cooldown_to_c: float = 65.0
    cooldown_timeout_sec: int = 1800
    min_free_vram_mb: int = 1024
    poll_interval_sec: float = 5.0
    job_timeout_sec: int = 7200
    enabled: bool = True


@dataclass
class ComfyConfig:
    server_url: str = "http://127.0.0.1:8188"
    input_dir: Path | None = None
    output_dir: Path | None = None
    request_timeout_sec: int = 30
    max_retries: int = 5
    retry_backoff_sec: float = 3.0
    h3_unet: str = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
    h3_clip: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    h3_video_vae: str = "minimax_h3_video_vae_fp16.safetensors"
    h3_audio_vae: str = "minimax_h3_audio_vae_fp32.safetensors"
    seedvr2_unet_1080p: str = "seedvr2_3b_fp16.safetensors"
    seedvr2_unet_4k: str = "seedvr2_7b_fp16.safetensors"
    seedvr2_vae: str = "seedvr2_ema_vae_fp16.safetensors"
    redraw_unet: str = "flux1-kontext-dev.safetensors"
    redraw_clip: str = "t5xxl_fp8_e4m3fn.safetensors"
    redraw_vae: str = "ae.safetensors"


@dataclass
class LLMConfig:
    vlm_api_base: str = "https://api.openai.com/v1"
    vlm_api_key: str = ""
    vlm_model: str = "gpt-4o"
    image_api_base: str = "https://api.openai.com/v1"
    image_api_key: str = ""
    image_model: str = "gpt-image-1"
    timeout_sec: int = 120


@dataclass
class RuntimeConfig:
    root: Path = field(default_factory=repo_root)
    projects_dir: Path = field(default_factory=lambda: repo_root() / "projects")
    library_dir: Path = field(default_factory=lambda: repo_root() / "library" / "characters")
    workflows_dir: Path = field(default_factory=lambda: repo_root() / "workflows")
    prompts_fewshot_dir: Path = field(default_factory=lambda: repo_root() / "prompts")
    h3_skill_dir: Path = field(default_factory=lambda: repo_root() / "skills" / "h3-prompt-writing")
    ffmpeg_bin: str = field(default_factory=discover_ffmpeg)
    ffprobe_bin: str = field(default_factory=discover_ffprobe)
    font_path: str | None = field(default_factory=lambda: discover_font(prefer_cjk=True))
    realcugan_bin: str = field(default_factory=lambda: os.environ.get("OP_REALCUGAN_BIN", "realcugan-ncnn-vulkan"))
    comfy: ComfyConfig = field(default_factory=ComfyConfig)
    gpu: GPUSafetyConfig = field(default_factory=GPUSafetyConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def load(cls, config_path: Path | None = None, env_file: Path | None = None) -> "RuntimeConfig":
        root = repo_root()
        dotenv_target = env_file or (root / ".env")
        if dotenv_target.is_file():
            load_dotenv(dotenv_target, override=False)

        raw: dict[str, Any] = {}
        cfg_file = config_path or (root / "config.yaml")
        if cfg_file.is_file():
            raw = read_yaml(cfg_file) or {}

        def _env(key: str, default: Any = None) -> Any:
            return os.environ.get(key, default)

        paths_cfg = raw.get("paths", {})
        comfy_cfg = raw.get("comfyui", {})
        gpu_cfg = raw.get("gpu_safety", {})
        llm_cfg = raw.get("llm", {})

        def _resolve_dir(val: str | None, default: Path) -> Path:
            if not val:
                return default
            p = Path(val).expanduser()
            return p if p.is_absolute() else (root / p)

        comfy_in = _env("COMFYUI_INPUT_DIR", comfy_cfg.get("input_dir"))
        comfy_out = _env("COMFYUI_OUTPUT_DIR", comfy_cfg.get("output_dir"))

        return cls(
            root=root,
            projects_dir=_resolve_dir(_env("OP_PROJECTS_DIR", paths_cfg.get("projects_dir")), root / "projects"),
            library_dir=_resolve_dir(_env("OP_CHARACTER_LIBRARY_DIR", paths_cfg.get("library_dir")), root / "library" / "characters"),
            workflows_dir=_resolve_dir(_env("OP_WORKFLOWS_DIR", paths_cfg.get("workflows_dir")), root / "workflows"),
            prompts_fewshot_dir=_resolve_dir(_env("OP_FEWSHOT_DIR", paths_cfg.get("prompts_fewshot_dir")), root / "prompts"),
            h3_skill_dir=_resolve_dir(_env("OP_H3_SKILL_DIR", paths_cfg.get("h3_skill_dir")), root / "skills" / "h3-prompt-writing"),
            ffmpeg_bin=_env("OP_FFMPEG_BIN", paths_cfg.get("ffmpeg_bin")) or discover_ffmpeg(),
            ffprobe_bin=_env("OP_FFPROBE_BIN", paths_cfg.get("ffprobe_bin")) or discover_ffprobe(),
            font_path=_env("OP_FONT_PATH", paths_cfg.get("font_path")) or discover_font(prefer_cjk=True),
            realcugan_bin=_env("OP_REALCUGAN_BIN", paths_cfg.get("realcugan_bin")) or "realcugan-ncnn-vulkan",
            comfy=ComfyConfig(
                server_url=str(_env("COMFYUI_URL", comfy_cfg.get("server_url", "http://127.0.0.1:8188"))).rstrip("/"),
                input_dir=_resolve_dir(comfy_in, Path(comfy_in)) if comfy_in else None,
                output_dir=_resolve_dir(comfy_out, Path(comfy_out)) if comfy_out else None,
                request_timeout_sec=int(_env("COMFYUI_TIMEOUT_SEC", comfy_cfg.get("request_timeout_sec", 30))),
                max_retries=int(_env("COMFYUI_MAX_RETRIES", comfy_cfg.get("max_retries", 5))),
                retry_backoff_sec=float(_env("COMFYUI_RETRY_BACKOFF_SEC", comfy_cfg.get("retry_backoff_sec", 3.0))),
                h3_unet=str(_env("H3_UNET_MODEL", comfy_cfg.get("h3_unet", "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"))),
                h3_clip=str(_env("H3_CLIP_MODEL", comfy_cfg.get("h3_clip", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"))),
                h3_video_vae=str(_env("H3_VIDEO_VAE", comfy_cfg.get("h3_video_vae", "minimax_h3_video_vae_fp16.safetensors"))),
                h3_audio_vae=str(_env("H3_AUDIO_VAE", comfy_cfg.get("h3_audio_vae", "minimax_h3_audio_vae_fp32.safetensors"))),
                seedvr2_unet_1080p=str(_env("SEEDVR2_UNET_1080P", comfy_cfg.get("seedvr2_unet_1080p", "seedvr2_3b_fp16.safetensors"))),
                seedvr2_unet_4k=str(_env("SEEDVR2_UNET_4K", comfy_cfg.get("seedvr2_unet_4k", "seedvr2_7b_fp16.safetensors"))),
                seedvr2_vae=str(_env("SEEDVR2_VAE", comfy_cfg.get("seedvr2_vae", "seedvr2_ema_vae_fp16.safetensors"))),
                redraw_unet=str(_env("REDRAW_UNET_MODEL", comfy_cfg.get("redraw_unet", "flux1-kontext-dev.safetensors"))),
                redraw_clip=str(_env("REDRAW_CLIP_MODEL", comfy_cfg.get("redraw_clip", "t5xxl_fp8_e4m3fn.safetensors"))),
                redraw_vae=str(_env("REDRAW_VAE_MODEL", comfy_cfg.get("redraw_vae", "ae.safetensors"))),
            ),
            gpu=GPUSafetyConfig(
                gpu_index=int(_env("GPU_INDEX", gpu_cfg.get("gpu_index", 0))),
                pause_temp_c=float(_env("GPU_PAUSE_TEMP_C", gpu_cfg.get("pause_temp_c", 82.0))),
                hard_stop_temp_c=float(_env("GPU_HARD_STOP_TEMP_C", gpu_cfg.get("hard_stop_temp_c", 87.0))),
                cooldown_to_c=float(_env("GPU_COOLDOWN_TO_C", gpu_cfg.get("cooldown_to_c", 65.0))),
                cooldown_timeout_sec=int(_env("GPU_COOLDOWN_TIMEOUT_SEC", gpu_cfg.get("cooldown_timeout_sec", 1800))),
                min_free_vram_mb=int(_env("GPU_MIN_FREE_VRAM_MB", gpu_cfg.get("min_free_vram_mb", 1024))),
                poll_interval_sec=float(_env("GPU_POLL_INTERVAL_SEC", gpu_cfg.get("poll_interval_sec", 5.0))),
                job_timeout_sec=int(_env("GPU_JOB_TIMEOUT_SEC", gpu_cfg.get("job_timeout_sec", 7200))),
                enabled=str(_env("GPU_GUARD_ENABLED", gpu_cfg.get("enabled", True))).lower() not in ("0", "false", "no"),
            ),
            llm=LLMConfig(
                vlm_api_base=str(_env("VLM_API_BASE", llm_cfg.get("vlm_api_base", "https://api.openai.com/v1"))).rstrip("/"),
                vlm_api_key=str(_env("VLM_API_KEY", llm_cfg.get("vlm_api_key", os.environ.get("OPENAI_API_KEY", "")))),
                vlm_model=str(_env("VLM_MODEL", llm_cfg.get("vlm_model", "gpt-4o"))),
                image_api_base=str(_env("IMAGE_API_BASE", llm_cfg.get("image_api_base", _env("VLM_API_BASE", "https://api.openai.com/v1")))).rstrip("/"),
                image_api_key=str(_env("IMAGE_API_KEY", llm_cfg.get("image_api_key", _env("VLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))))),
                image_model=str(_env("IMAGE_MODEL", llm_cfg.get("image_model", "gpt-image-1"))),
                timeout_sec=int(_env("LLM_TIMEOUT_SEC", llm_cfg.get("timeout_sec", 120))),
            ),
        )


@dataclass
class ProjectPaths:
    root: Path
    project_yaml: Path
    shot_plan_json: Path
    shots_raw_dir: Path
    contact_sheets_dir: Path
    prompts_dir: Path
    renders_dir: Path
    qa_grids_dir: Path
    output_dir: Path
    runtime_dir: Path
    audio_master: Path
    log_file: Path

    @classmethod
    def for_project(cls, cfg: RuntimeConfig, project_id: str) -> "ProjectPaths":
        root = cfg.projects_dir / project_id
        return cls(
            root=root,
            project_yaml=root / "project.yaml",
            shot_plan_json=root / "shot_plan.json",
            shots_raw_dir=root / "shots_raw",
            contact_sheets_dir=root / "shots_raw" / "contact_sheets",
            prompts_dir=root / "prompts",
            renders_dir=root / "renders",
            qa_grids_dir=root / "qa_grids",
            output_dir=root / "output",
            runtime_dir=root / "runtime",
            audio_master=root / "shots_raw" / "original_audio_master.m4a",
            log_file=root / "runtime" / "op_agent.log",
        )

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.shots_raw_dir,
            self.contact_sheets_dir,
            self.prompts_dir,
            self.renders_dir,
            self.qa_grids_dir,
            self.output_dir,
            self.runtime_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
