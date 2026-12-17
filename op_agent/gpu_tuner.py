"""Single-GPU & ComfyUI pre-render utilization profiler and auto-tuner (`op-agent tune`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .gpu_guard import GPUTelemetry, probe_gpu_telemetry
from .utils import read_yaml, utc_now_iso, write_json, write_yaml

logger = logging.getLogger("op_agent.gpu_tuner")

SAGE_NODE_CANDIDATES = ("PatchSageAttentionKJ", "SageAttentionPatch", "SageAttention")
COMPILE_NODE_CANDIDATES = ("TorchCompileModel", "TorchCompileModelAdvanced", "TorchCompileModelHyVideo")
TEACACHE_NODE_CANDIDATES = ("TeaCache", "TeaCacheForImgGen", "TeaCacheForVidGen")


def compute_safe_seedvr2_chunk(vram_total_mb: float | None, target: str) -> int:
    """Choose a VRAM-safe temporal chunk size for SeedVR2 (prevents 32GB 7B 4K OOM from docs/04)."""
    t = target.lower()
    if vram_total_mb is None:
        return 13 if t == "4k" else 33
    gb = vram_total_mb / 1024.0
    if t == "4k":
        if gb >= 64:
            return 33
        if gb >= 44:
            return 21
        if gb >= 28:
            return 13
        return 9
    # 1080p (3B model)
    if gb >= 22:
        return 33
    if gb >= 15:
        return 21
    return 13


def analyze_tuning_profile(
    telemetry: GPUTelemetry,
    *,
    comfy_stats: dict[str, Any] | None = None,
    comfy_nodes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive optimal single-GPU utilization, ComfyUI acceleration, and VRAM chunk parameters."""
    nodes = comfy_nodes or {}
    vram_total_mb = telemetry.vram_total_mb
    vram_free_mb = telemetry.vram_free_mb

    # Fallback to ComfyUI /system_stats device VRAM if local pynvml is unavailable (remote GPU server)
    comfy_devices = (comfy_stats or {}).get("devices", [])
    if vram_total_mb is None and comfy_devices:
        dev0 = comfy_devices[0]
        if dev0.get("vram_total"):
            vram_total_mb = round(float(dev0["vram_total"]) / (1024 * 1024), 1)
        if dev0.get("vram_free"):
            vram_free_mb = round(float(dev0["vram_free"]) / (1024 * 1024), 1)

    vram_gb = round(vram_total_mb / 1024.0, 1) if vram_total_mb else None

    sage_node = next((n for n in SAGE_NODE_CANDIDATES if n in nodes), None)
    compile_node = next((n for n in COMPILE_NODE_CANDIDATES if n in nodes), None)
    teacache_node = next((n for n in TEACACHE_NODE_CANDIDATES if n in nodes), None)

    unet_info = nodes.get("UNETLoader", {})
    raw_dtypes = unet_info.get("input", {}).get("required", {}).get("weight_dtype", [])
    supported_dtypes: list[str] = list(raw_dtypes[0]) if raw_dtypes and isinstance(raw_dtypes[0], list) else ["default"]

    # Choose optimal weight_dtype without breaking int8/gguf/fp16 checkpoints
    recommended_dtype = "default"
    if "fp8_e4m3fn_fast" in supported_dtypes and vram_gb is not None and vram_gb < 28:
        recommended_dtype = "fp8_e4m3fn_fast"

    # Check capabilities of installed ComfyUI nodes
    capabilities = {
        "h3_ref2va": "MiniMaxH3ReferenceToVideo" in nodes,
        "h3_i2v_and_fl2va": "MiniMaxH3ImageToVideo" in nodes,
        "h3_fl2va_last_frame_slot": (
            "last_frame"
            in (
                nodes.get("MiniMaxH3ImageToVideo", {})
                .get("input", {})
                .get("optional", {})
            )
            or "last_frame"
            in (
                nodes.get("MiniMaxH3ImageToVideo", {})
                .get("input", {})
                .get("required", {})
            )
        ),
        "seedvr2": "SeedVR2TemporalChunk" in nodes,
        "anime_upscale_model": "UpscaleModelLoader" in nodes and "ImageUpscaleWithModel" in nodes,
        "sage_attention_node": sage_node,
        "torch_compile_node": compile_node,
        "teacache_node": teacache_node,
        "supported_unet_dtypes": supported_dtypes,
    }

    bottlenecks: list[str] = []
    server_commands: list[str] = []

    if telemetry.persistence_mode is False:
        bottlenecks.append("NVIDIA persistence mode is disabled; driver re-init between idle windows adds latency.")
        server_commands.append(f"sudo nvidia-smi -i {telemetry.gpu_index} -pm 1")

    if telemetry.active_processes is not None and telemetry.active_processes > 1:
        bottlenecks.append(
            f"{telemetry.active_processes} compute processes share GPU {telemetry.gpu_index}; competing VRAM reduces utilization."
        )

    if vram_total_mb and vram_free_mb and vram_free_mb < 0.5 * vram_total_mb:
        bottlenecks.append(
            f"Only {vram_free_mb:.0f} MB / {vram_total_mb:.0f} MB VRAM free before rendering; unload unused GPU jobs first."
        )

    comfy_argv = " ".join(str(a) for a in (comfy_stats or {}).get("system", {}).get("argv", []))
    if "--lowvram" in comfy_argv or "--novram" in comfy_argv:
        bottlenecks.append(
            f"ComfyUI started with slow offload flag ({comfy_argv}); switch to --normalvram or --highvram for H3 throughput."
        )
    if vram_gb is not None and vram_gb >= 44 and "--highvram" not in comfy_argv:
        server_commands.append("Restart ComfyUI with: python main.py --listen 0.0.0.0 --highvram --fast")
    elif "--fast" not in comfy_argv:
        server_commands.append("Recommended ComfyUI flags: --normalvram --fast --use-sage-attention (if installed)")

    if nodes and not sage_node:
        bottlenecks.append("SageAttention node not detected in ComfyUI; installing SageAttention typically boosts H3 attention speed 15-35%.")

    recommended_render = {
        "unload_between_shots": False,
        "pipeline_overlap": True,
        "group_by_stage": True,
        "h3_weight_dtype": recommended_dtype,
        "use_sage_attention": bool(sage_node),
        "sage_attention_node": sage_node,
        "use_torch_compile": bool(compile_node),
        "torch_compile_node": compile_node,
        "use_teacache": False,  # opt-in only to avoid subtle identity loss on anime character swaps
        "teacache_node": teacache_node,
    }

    recommended_upscale = {
        "seedvr2_1080p_chunk_frames": compute_safe_seedvr2_chunk(vram_total_mb, "1080p"),
        "seedvr2_4k_chunk_frames": compute_safe_seedvr2_chunk(vram_total_mb, "4k"),
        "seedvr2_temporal_overlap": 2,
    }

    return {
        "timestamp": utc_now_iso(),
        "gpu": telemetry.to_dict(),
        "vram_gb": vram_gb,
        "comfyui_reachable": comfy_stats is not None,
        "comfyui_system": (comfy_stats or {}).get("system", {}),
        "capabilities": capabilities,
        "recommended_render": recommended_render,
        "recommended_upscale": recommended_upscale,
        "bottlenecks": bottlenecks,
        "recommended_server_commands": server_commands,
    }


def run_gpu_tuning(
    cfg: RuntimeConfig,
    *,
    project_id: str | None = None,
    apply_to_project: bool = False,
    check_comfy: bool = True,
) -> dict[str, Any]:
    """Probe single-GPU & ComfyUI capabilities, save tuning profile, and optionally apply to project.yaml."""
    telemetry = probe_gpu_telemetry(cfg.gpu.gpu_index)
    comfy_stats: dict[str, Any] | None = None
    comfy_nodes: dict[str, Any] | None = None
    comfy_error: str | None = None

    if check_comfy:
        client = ComfyClient(cfg.comfy)
        try:
            comfy_stats = client.health()
            comfy_nodes = client.get_object_info()
        except Exception as exc:
            comfy_error = str(exc)
            logger.warning("ComfyUI probe skipped/failed during tune: %s", exc)

    profile = analyze_tuning_profile(telemetry, comfy_stats=comfy_stats, comfy_nodes=comfy_nodes)
    if comfy_error:
        profile["comfyui_error"] = comfy_error

    if project_id:
        paths = ProjectPaths.for_project(cfg, project_id)
        paths.runtime_dir.mkdir(parents=True, exist_ok=True)
        out_path = write_json(paths.gpu_tuning_json, profile)
        profile["tuning_path"] = str(out_path)
        if apply_to_project and paths.project_yaml.is_file():
            spec = read_yaml(paths.project_yaml)
            render_cfg = spec.setdefault("render", {})
            render_cfg["tuning"] = dict(profile["recommended_render"])
            upscale_cfg = spec.setdefault("upscale", {})
            upscale_cfg.update(profile["recommended_upscale"])
            write_yaml(paths.project_yaml, spec)
            profile["applied_to_project_yaml"] = str(paths.project_yaml)
    else:
        global_out = cfg.root / "runtime" / "gpu_tuning.json"
        out_path = write_json(global_out, profile)
        profile["tuning_path"] = str(out_path)

    return profile
