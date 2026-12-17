"""Parameterized ComfyUI API workflow builders for H3 Ref2VA/I2VA/FL2VA, Redraw, SeedVR2, and Anime Upscale."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .config import RuntimeConfig
from .ffmpeg_utils import validate_h3_grid
from .utils import read_json

REF_IMAGE_NODE_START = 200
STITCH_CHAIN_NODE_START = 120
EXTRA_REF_NODE_START = 100


def _load_template(cfg: RuntimeConfig, filename: str) -> dict[str, Any]:
    path = Path(filename)
    if not path.is_absolute():
        path = cfg.workflows_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"ComfyUI workflow template missing: {path}")
    return copy.deepcopy(read_json(path))


def _apply_h3_model_tuning(
    wf: dict[str, Any],
    cfg: RuntimeConfig,
    tuning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optionally apply weight_dtype, SageAttention, and TorchCompileModel patches to H3 model node '6'."""
    t = tuning or {}
    weight_dtype = str(t.get("h3_weight_dtype") or cfg.comfy.h3_weight_dtype or "default")
    wf["6"]["inputs"]["weight_dtype"] = weight_dtype

    model_ref: list[Any] = ["6", 0]

    use_sage = bool(t.get("use_sage_attention", cfg.comfy.use_sage_attention))
    sage_node_cls = str(t.get("sage_attention_node") or "PatchSageAttentionKJ")
    if use_sage:
        wf["301"] = {
            "class_type": sage_node_cls,
            "inputs": {
                "model": model_ref,
                "sage_attention": "auto",
            },
        }
        model_ref = ["301", 0]

    use_compile = bool(t.get("use_torch_compile", cfg.comfy.use_torch_compile))
    compile_node_cls = str(t.get("torch_compile_node") or "TorchCompileModel")
    if use_compile:
        wf["302"] = {
            "class_type": compile_node_cls,
            "inputs": {
                "model": model_ref,
                "backend": "inductor",
            },
        }
        model_ref = ["302", 0]

    if model_ref != ["6", 0]:
        if "9" in wf and "model" in wf["9"].get("inputs", {}):
            wf["9"]["inputs"]["model"] = model_ref
        if "16" in wf and "model" in wf["16"].get("inputs", {}):
            wf["16"]["inputs"]["model"] = model_ref
    return wf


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
    tuning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/h3_ref2va_video_edit.json` with 0..9 reference images."""
    if width < 32 or width % 32 or height < 32 or height % 32:
        raise ValueError(f"H3 dimensions must be positive multiples of 32, got {width}x{height}")
    validate_h3_grid(length)
    if len(ref_image_names) > 9:
        raise ValueError(f"MiniMax H3 supports at most 9 reference images, got {len(ref_image_names)}")

    wf = _load_template(cfg, "h3_ref2va_video_edit.json")

    wf["6"]["inputs"]["unet_name"] = cfg.comfy.h3_unet
    wf["13"]["inputs"]["clip_name"] = cfg.comfy.h3_clip
    wf["11"]["inputs"]["vae_name"] = cfg.comfy.h3_video_vae
    wf["24"]["inputs"]["vae_name"] = cfg.comfy.h3_audio_vae

    wf["9"]["inputs"]["steps"] = int(steps)
    wf["9"]["inputs"]["scheduler"] = scheduler
    wf["17"]["inputs"]["sampler_name"] = sampler_name
    wf["15"]["inputs"]["noise_seed"] = int(seed)
    wf["92"]["inputs"]["filename_prefix"] = filename_prefix
    wf["210"]["inputs"]["file"] = video_name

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
    return _apply_h3_model_tuning(wf, cfg, tuning)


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
    tuning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/h3_i2v_first_frame.json` (MiniMaxH3ImageToVideo, first frame only)."""
    if width < 32 or width % 32 or height < 32 or height % 32:
        raise ValueError(f"H3 dimensions must be positive multiples of 32, got {width}x{height}")
    validate_h3_grid(length)

    wf = _load_template(cfg, "h3_i2v_first_frame.json")
    wf["6"]["inputs"]["unet_name"] = cfg.comfy.h3_fl2va_unet or cfg.comfy.h3_unet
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
    return _apply_h3_model_tuning(wf, cfg, tuning)


def build_h3_fl2va_workflow(
    *,
    cfg: RuntimeConfig,
    prompt: str,
    first_frame_image_name: str,
    last_frame_image_name: str,
    filename_prefix: str,
    width: int = 1024,
    height: int = 576,
    length: int = 56,
    seed: int = 2609235151,
    steps: int = 20,
    sampler_name: str = "res_multistep",
    scheduler: str = "simple",
    tuning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/h3_fl2va_first_last.json` (MiniMaxH3ImageToVideo with first+last frames)."""
    if width < 32 or width % 32 or height < 32 or height % 32:
        raise ValueError(f"H3 dimensions must be positive multiples of 32, got {width}x{height}")
    validate_h3_grid(length)

    wf = _load_template(cfg, "h3_fl2va_first_last.json")
    wf["6"]["inputs"]["unet_name"] = cfg.comfy.h3_fl2va_unet or cfg.comfy.h3_unet
    wf["13"]["inputs"]["clip_name"] = cfg.comfy.h3_clip
    wf["11"]["inputs"]["vae_name"] = cfg.comfy.h3_video_vae
    wf["24"]["inputs"]["vae_name"] = cfg.comfy.h3_audio_vae

    wf["9"]["inputs"]["steps"] = int(steps)
    wf["9"]["inputs"]["scheduler"] = scheduler
    wf["17"]["inputs"]["sampler_name"] = sampler_name
    wf["15"]["inputs"]["noise_seed"] = int(seed)
    wf["92"]["inputs"]["filename_prefix"] = filename_prefix

    wf["200"]["inputs"]["image"] = first_frame_image_name
    wf["201"]["inputs"]["image"] = last_frame_image_name
    cond_inputs = wf["104"]["inputs"]
    cond_inputs["prompt"] = prompt
    cond_inputs["width"] = int(width)
    cond_inputs["height"] = int(height)
    cond_inputs["length"] = int(length)
    cond_inputs["first_frame"] = ["200", 0]
    cond_inputs["last_frame"] = ["201", 0]
    return _apply_h3_model_tuning(wf, cfg, tuning)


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
    workflow_name: str | None = None,
) -> dict[str, Any]:
    """Dynamically parameterize local ComfyUI redraw workflow (FLUX Kontext / Qwen-Image-Edit / custom).

    Properly handles:
    - Single-image editing (0 distinct extra refs -> feeds source directly into VAEEncode, no duplicate stitch)
    - Multi-image editing (1..N distinct refs -> chains ImageStitch nodes so EVERY reference image reaches ReferenceLatent)
    """
    template_name = workflow_name or cfg.comfy.redraw_workflow or "first_frame_redraw.json"
    wf = _load_template(cfg, template_name)
    is_qwen = "qwen" in Path(template_name).name.lower()

    if "1" in wf and wf["1"].get("class_type") == "UNETLoader":
        wf["1"]["inputs"]["unet_name"] = cfg.comfy.qwen_edit_unet if is_qwen else cfg.comfy.redraw_unet
    if "2" in wf and wf["2"].get("class_type") == "CLIPLoader":
        wf["2"]["inputs"]["clip_name"] = cfg.comfy.qwen_edit_clip if is_qwen else cfg.comfy.redraw_clip
    if "3" in wf and wf["3"].get("class_type") == "VAELoader":
        wf["3"]["inputs"]["vae_name"] = cfg.comfy.qwen_edit_vae if is_qwen else cfg.comfy.redraw_vae

    wf["10"]["inputs"]["image"] = source_image_name
    # Deduplicate refs identical to source so single-portrait variant generation never stitches the same image twice
    distinct_refs = [r for r in ref_image_names if r and r != source_image_name]

    if not distinct_refs:
        wf.pop("11", None)
        wf.pop("12", None)
        wf["13"]["inputs"]["pixels"] = ["10", 0]
    else:
        wf["11"]["inputs"]["image"] = distinct_refs[0]
        wf["12"]["inputs"]["image1"] = ["10", 0]
        wf["12"]["inputs"]["image2"] = ["11", 0]
        prev_out: list[Any] = ["12", 0]
        for idx, extra_ref in enumerate(distinct_refs[1:]):
            load_id = str(EXTRA_REF_NODE_START + idx)
            stitch_id = str(STITCH_CHAIN_NODE_START + idx)
            wf[load_id] = {"class_type": "LoadImage", "inputs": {"image": extra_ref}}
            wf[stitch_id] = {
                "class_type": "ImageStitch",
                "inputs": {
                    "image1": prev_out,
                    "image2": [load_id, 0],
                    "direction": "right",
                    "match_image_size": True,
                    "spacing_width": 0,
                    "spacing_color": "white",
                },
            }
            prev_out = [stitch_id, 0]
        wf["13"]["inputs"]["pixels"] = prev_out

    wf["20"]["inputs"]["text"] = prompt
    wf["30"]["inputs"]["width"] = int(width)
    wf["30"]["inputs"]["height"] = int(height)
    wf["40"]["inputs"]["seed"] = int(seed)
    wf["40"]["inputs"]["steps"] = int(steps)
    wf["40"]["inputs"]["cfg"] = float(cfg_scale)
    wf["50"]["inputs"]["filename_prefix"] = filename_prefix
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


def build_anime_upscale_workflow(
    *,
    cfg: RuntimeConfig,
    video_name: str,
    filename_prefix: str,
    width: int = 1920,
    height: int = 1080,
    model_name: str | None = None,
    fps: float = 24.0,
) -> dict[str, Any]:
    """Dynamically parameterize `workflows/comfy_anime_upscale.json` (AnimeJaNai / Real-ESRGAN via UpscaleModelLoader)."""
    wf = _load_template(cfg, "comfy_anime_upscale.json")
    wf["1"]["inputs"]["file"] = video_name
    wf["3"]["inputs"]["model_name"] = model_name or cfg.comfy.anime_upscale_model
    wf["5"]["inputs"]["width"] = int(width)
    wf["5"]["inputs"]["height"] = int(height)
    wf["6"]["inputs"]["fps"] = float(fps)
    wf["7"]["inputs"]["filename_prefix"] = filename_prefix
    return wf
