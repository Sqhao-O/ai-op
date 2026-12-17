"""Parameterized ComfyUI API workflow builders for H3 Ref2VA, H3 I2VA, First-Frame Redraw, and SeedVR2."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .config import RuntimeConfig
from .ffmpeg_utils import validate_h3_grid
from .utils import read_json

REF_IMAGE_NODE_START = 200


def _load_template(cfg: RuntimeConfig, filename: str) -> dict[str, Any]:
    path = cfg.workflows_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"ComfyUI workflow template missing: {path}")
    return copy.deepcopy(read_json(path))


def build_h3_ref2va_workflow(
    *,
    cfg: RuntimeConfig,
    prompt: str,
    video_name: str,
    ref_image_names: list[str],
    filename_prefix: str,
    width: int = 1024,
    height: int = 576,
    length: int = 56,
    seed: int = 2609230101,
    steps: int = 20,
    sampler_name: str = "res_multistep",
    scheduler: str = "simple",
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/h3_ref2va_video_edit.json` with 0..9 character reference images."""
    if width < 32 or width % 32 or height < 32 or height % 32:
        raise ValueError(f"H3 dimensions must be positive multiples of 32, got {width}x{height}")
    validate_h3_grid(length)
    if len(ref_image_names) > 9:
        raise ValueError(f"MiniMax H3 supports at most 9 reference images, got {len(ref_image_names)}")

    wf = _load_template(cfg, "h3_ref2va_video_edit.json")

    # Apply configured server model names
    wf["6"]["inputs"]["unet_name"] = cfg.comfy.h3_unet
    wf["13"]["inputs"]["clip_name"] = cfg.comfy.h3_clip
    wf["11"]["inputs"]["vae_name"] = cfg.comfy.h3_video_vae
    wf["24"]["inputs"]["vae_name"] = cfg.comfy.h3_audio_vae

    # Sampling & output parameters
    wf["9"]["inputs"]["steps"] = int(steps)
    wf["9"]["inputs"]["scheduler"] = scheduler
    wf["17"]["inputs"]["sampler_name"] = sampler_name
    wf["15"]["inputs"]["noise_seed"] = int(seed)
    wf["92"]["inputs"]["filename_prefix"] = filename_prefix
    wf["210"]["inputs"]["file"] = video_name

    # Clear template LoadImage links & dynamically wire 0..N reference portraits in Picture order
    cond_inputs = wf["104"]["inputs"]
    for key in [k for k in list(cond_inputs.keys()) if k.startswith("ref_images.")]:
        node_ref = cond_inputs.pop(key)
        if isinstance(node_ref, list) and node_ref:
            wf.pop(str(node_ref[0]), None)

    for idx, image_name in enumerate(ref_image_names):
        node_id = str(REF_IMAGE_NODE_START + idx)
        wf[node_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        }
        cond_inputs[f"ref_images.ref_image_{idx}"] = [node_id, 0]

    cond_inputs["prompt"] = prompt
    cond_inputs["width"] = int(width)
    cond_inputs["height"] = int(height)
    cond_inputs["length"] = int(length)
    cond_inputs["ref_image_size"] = "match"
    return wf


def build_h3_i2v_workflow(
    *,
    cfg: RuntimeConfig,
    prompt: str,
    first_frame_image_name: str,
    filename_prefix: str,
    width: int = 1024,
    height: int = 576,
    length: int = 56,
    seed: int = 2609234141,
    steps: int = 20,
    sampler_name: str = "res_multistep",
    scheduler: str = "simple",
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/h3_i2v_first_frame.json` (MiniMaxH3ImageToVideo, no source video)."""
    if width < 32 or width % 32 or height < 32 or height % 32:
        raise ValueError(f"H3 dimensions must be positive multiples of 32, got {width}x{height}")
    validate_h3_grid(length)

    wf = _load_template(cfg, "h3_i2v_first_frame.json")
    wf["6"]["inputs"]["unet_name"] = cfg.comfy.h3_unet
    wf["13"]["inputs"]["clip_name"] = cfg.comfy.h3_clip
    wf["11"]["inputs"]["vae_name"] = cfg.comfy.h3_video_vae
    wf["24"]["inputs"]["vae_name"] = cfg.comfy.h3_audio_vae

    wf["9"]["inputs"]["steps"] = int(steps)
    wf["9"]["inputs"]["scheduler"] = scheduler
    wf["17"]["inputs"]["sampler_name"] = sampler_name
    wf["15"]["inputs"]["noise_seed"] = int(seed)
    wf["92"]["inputs"]["filename_prefix"] = filename_prefix

    wf["200"]["inputs"]["image"] = first_frame_image_name
    cond_inputs = wf["104"]["inputs"]
    cond_inputs["prompt"] = prompt
    cond_inputs["width"] = int(width)
    cond_inputs["height"] = int(height)
    cond_inputs["length"] = int(length)
    cond_inputs["first_frame"] = ["200", 0]
    return wf


def build_redraw_workflow(
    *,
    cfg: RuntimeConfig,
    source_image_name: str,
    ref_image_names: list[str],
    prompt: str,
    filename_prefix: str,
    seed: int = 2609250001,
    width: int = 1024,
    height: int = 576,
    steps: int = 24,
    cfg_scale: float = 3.5,
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/first_frame_redraw.json` for local ComfyUI first-frame / variant redraw."""
    wf = _load_template(cfg, "first_frame_redraw.json")
    if "1" in wf and wf["1"].get("class_type") == "UNETLoader":
        wf["1"]["inputs"]["unet_name"] = cfg.comfy.redraw_unet
    if "2" in wf and wf["2"].get("class_type") == "CLIPLoader":
        wf["2"]["inputs"]["clip_name"] = cfg.comfy.redraw_clip
    if "3" in wf and wf["3"].get("class_type") == "VAELoader":
        wf["3"]["inputs"]["vae_name"] = cfg.comfy.redraw_vae

    wf["10"]["inputs"]["image"] = source_image_name
    primary_ref = ref_image_names[0] if ref_image_names else source_image_name
    wf["11"]["inputs"]["image"] = primary_ref
    wf["20"]["inputs"]["text"] = prompt
    wf["30"]["inputs"]["width"] = int(width)
    wf["30"]["inputs"]["height"] = int(height)
    wf["40"]["inputs"]["seed"] = int(seed)
    wf["40"]["inputs"]["steps"] = int(steps)
    wf["40"]["inputs"]["cfg"] = float(cfg_scale)
    wf["50"]["inputs"]["filename_prefix"] = filename_prefix

    # Attach extra reference images cleanly if >1 character appears in the keyframe
    for idx, extra_ref in enumerate(ref_image_names[1:], start=2):
        wf[str(100 + idx)] = {"class_type": "LoadImage", "inputs": {"image": extra_ref}}
    return wf


def build_seedvr2_workflow(
    *,
    cfg: RuntimeConfig,
    video_name: str,
    filename_prefix: str,
    width: int = 1920,
    height: int = 1080,
    frames_per_chunk: int = 33,
    temporal_overlap: int = 2,
    seed: int = 2609240900,
    unet_name: str | None = None,
    color_correction: str = "lab",
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/seedvr2_upscale.json` for 1080p (3B) or 4K (7B) upscaling."""
    wf = _load_template(cfg, "seedvr2_upscale.json")
    chosen_unet = unet_name or (cfg.comfy.seedvr2_unet_4k if width >= 3000 else cfg.comfy.seedvr2_unet_1080p)

    wf["1"]["inputs"]["file"] = video_name
    wf["3"]["inputs"]["width"] = int(width)
    wf["3"]["inputs"]["height"] = int(height)
    wf["6"]["inputs"]["temporal_overlap"] = int(temporal_overlap)
    wf["6"]["inputs"]["chunking_mode.frames_per_chunk"] = int(frames_per_chunk)
    wf["8"]["inputs"]["seed"] = int(seed)
    wf["11"]["inputs"]["color_correction_method"] = color_correction
    wf["13"]["inputs"]["filename_prefix"] = filename_prefix
    wf["20"]["inputs"]["unet_name"] = chosen_unet
    wf["21"]["inputs"]["vae_name"] = cfg.comfy.seedvr2_vae
    return wf
