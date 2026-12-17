"""Headless server video super-resolution (`SeedVR2`, `ComfyUI Anime Model`, `Real-CUGAN`) & external upscaler bridge."""

from __future__ import annotations

import logging
import shutil
from fractions import Fraction
from pathlib import Path
from typing import Any

from .assembler import _concat_segments_and_mux
from .auto_cast import expand_shot_selector
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import audio_stream_sha256, build_still_clip, extract_shot_clip, probe_video, run_cmd
from .gpu_guard import GPUGuard, probe_gpu_telemetry
from .gpu_tuner import compute_safe_seedvr2_chunk
from .utils import file_lock, read_json, read_yaml, safe_slug, sha256_file, utc_now_iso, write_json
from .workflows import build_anime_upscale_workflow, build_seedvr2_workflow

logger = logging.getLogger("op_agent.upscaler")

TARGET_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "4k": (3840, 2160),
}
LOCAL_UPSCALE_BACKENDS = ("seedvr2", "comfy_model", "realcugan")


def _parse_fps_float(fps_str: str) -> float:
    try:
        return float(Fraction(str(fps_str)))
    except Exception:
        return 24000 / 1001


def _resolve_seedvr2_chunk_frames(
    cfg: RuntimeConfig,
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    target_key: str,
    requested_chunk: int | None,
) -> int:
    """Resolve VRAM-safe SeedVR2 chunk_frames: CLI override > project.yaml > gpu_tuning.json > live GPU probe."""
    if requested_chunk is not None:
        return int(requested_chunk)

    upscale_cfg = project_spec.get("upscale") or {}
    cfg_key = "seedvr2_4k_chunk_frames" if target_key == "4k" else "seedvr2_1080p_chunk_frames"
    if upscale_cfg.get(cfg_key):
        return int(upscale_cfg[cfg_key])

    if paths.gpu_tuning_json.is_file():
        try:
            tuning = read_json(paths.gpu_tuning_json)
            rec = tuning.get("recommended_upscale") or {}
            if rec.get(cfg_key):
                return int(rec[cfg_key])
        except Exception:
            pass

    try:
        tel = probe_gpu_telemetry(cfg.gpu.gpu_index)
        return compute_safe_seedvr2_chunk(tel.vram_total_mb, target_key)
    except Exception:
        return compute_safe_seedvr2_chunk(None, target_key)


def _retag_bt709_exact(
    cfg: RuntimeConfig,
    src_video: Path,
    dst_video: Path,
    *,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    crf: int = 10,
) -> Path:
    """Enforce exact target dimensions, frame count, fractional fps, and BT.709 color tags."""
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            src_video,
            "-vf",
            f"scale={width}:{height}:flags=lanczos,setsar=1",
            "-r",
            fps_str,
            "-frames:v",
            expected_frames,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            dst_video,
        ]
    )
    info = probe_video(cfg, dst_video, count_frames=True)
    if info.frames != expected_frames:
        raise RuntimeError(
            f"Upscaled clip frame mismatch for {dst_video}: expected {expected_frames}, got {info.frames}"
        )
    return dst_video


def _upscale_clip_seedvr2(
    *,
    cfg: RuntimeConfig,
    input_clip: Path,
    out_clip: Path,
    work_dir: Path,
    prefix: str,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    chunk_frames: int,
    temporal_overlap: int,
    seed: int,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    dry_run: bool,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    wf = build_seedvr2_workflow(
        cfg=cfg,
        video_name=input_clip.name,
        filename_prefix=prefix,
        width=width,
        height=height,
        frames_per_chunk=chunk_frames,
        temporal_overlap=temporal_overlap,
        seed=seed,
    )
    wf_path = write_json(work_dir / "workflow_seedvr2.json", wf)

    if dry_run:
        return {
            "dry_run": True,
            "backend": "seedvr2",
            "input_clip": str(input_clip),
            "output_clip": str(out_clip),
            "workflow_path": str(wf_path),
            "unet_name": wf["20"]["inputs"]["unet_name"],
            "width": width,
            "height": height,
            "frames_per_chunk": chunk_frames,
        }

    if out_clip.is_file():
        info = probe_video(cfg, out_clip)
        if (info.width, info.height, info.frames) == (width, height, expected_frames):
            return {"dry_run": False, "backend": "seedvr2", "cached": True, "output_clip": str(out_clip)}

    if comfy_client is None:
        raise RuntimeError("ComfyClient required for live SeedVR2 upscaling")

    staged_vid = comfy_client.upload_file(input_clip)
    live_wf = build_seedvr2_workflow(
        cfg=cfg,
        video_name=staged_vid,
        filename_prefix=prefix,
        width=width,
        height=height,
        frames_per_chunk=chunk_frames,
        temporal_overlap=temporal_overlap,
        seed=seed,
    )
    write_json(wf_path, live_wf)

    raw_up = work_dir / "raw_seedvr2.mp4"
    if not raw_up.is_file():
        res = comfy_client.submit_and_wait(
            live_wf,
            stage="upscale",
            gpu_guard=gpu_guard,
            submission_record_path=work_dir / "submission.json",
            poll_interval=cfg.gpu.poll_interval_sec,
            timeout=cfg.gpu.job_timeout_sec,
        )
        comfy_client.download_first_output(res, raw_up, extensions=(".mp4",))

    _retag_bt709_exact(
        cfg,
        raw_up,
        out_clip,
        width=width,
        height=height,
        fps_str=fps_str,
        expected_frames=expected_frames,
        crf=10,
    )
    return {
        "dry_run": False,
        "backend": "seedvr2",
        "cached": False,
        "output_clip": str(out_clip),
        "workflow_path": str(wf_path),
        "frames_per_chunk": chunk_frames,
    }


def _upscale_clip_comfy_model(
    *,
    cfg: RuntimeConfig,
    input_clip: Path,
    out_clip: Path,
    work_dir: Path,
    prefix: str,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    anime_model: str | None,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Faithful 2D-anime line-preserving super-resolution via ComfyUI `UpscaleModelLoader` (e.g. AnimeJaNai)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    fps_float = _parse_fps_float(fps_str)
    wf = build_anime_upscale_workflow(
        cfg=cfg,
        video_name=input_clip.name,
        filename_prefix=prefix,
        width=width,
        height=height,
        model_name=anime_model,
        fps=fps_float,
    )
    wf_path = write_json(work_dir / "workflow_comfy_anime_upscale.json", wf)

    if dry_run:
        return {
            "dry_run": True,
            "backend": "comfy_model",
            "input_clip": str(input_clip),
            "output_clip": str(out_clip),
            "workflow_path": str(wf_path),
            "model_name": wf["3"]["inputs"]["model_name"],
            "width": width,
            "height": height,
        }

    if out_clip.is_file():
        info = probe_video(cfg, out_clip)
        if (info.width, info.height, info.frames) == (width, height, expected_frames):
            return {"dry_run": False, "backend": "comfy_model", "cached": True, "output_clip": str(out_clip)}

    if comfy_client is None:
        raise RuntimeError("ComfyClient required for live comfy_model upscaling")

    staged_vid = comfy_client.upload_file(input_clip)
    live_wf = build_anime_upscale_workflow(
        cfg=cfg,
        video_name=staged_vid,
        filename_prefix=prefix,
        width=width,
        height=height,
        model_name=anime_model,
        fps=fps_float,
    )
    write_json(wf_path, live_wf)

    raw_up = work_dir / "raw_comfy_model.mp4"
    if not raw_up.is_file():
        res = comfy_client.submit_and_wait(
            live_wf,
            stage="upscale",
            gpu_guard=gpu_guard,
            submission_record_path=work_dir / "submission.json",
            poll_interval=cfg.gpu.poll_interval_sec,
            timeout=cfg.gpu.job_timeout_sec,
        )
        comfy_client.download_first_output(res, raw_up, extensions=(".mp4",))

    _retag_bt709_exact(
        cfg,
        raw_up,
        out_clip,
        width=width,
        height=height,
        fps_str=fps_str,
        expected_frames=expected_frames,
        crf=10,
    )
    return {
        "dry_run": False,
        "backend": "comfy_model",
        "cached": False,
        "output_clip": str(out_clip),
        "workflow_path": str(wf_path),
        "model_name": live_wf["3"]["inputs"]["model_name"],
    }


def _upscale_clip_realcugan(
    *,
    cfg: RuntimeConfig,
    input_clip: Path,
    out_clip: Path,
    work_dir: Path,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Linux headless `realcugan-ncnn-vulkan` frame-by-frame anime clip upscaler (supports per-shot & whole-video)."""
    in_info = probe_video(cfg, input_clip)
    scale = 2 if width <= in_info.width * 2 else 4
    frames_in = work_dir / "frames_in"
    frames_out = work_dir / "frames_out"
    rc_cmd = [
        cfg.realcugan_bin,
        "-i",
        str(frames_in),
        "-o",
        str(frames_out),
        "-s",
        str(scale),
        "-n",
        "0",
        "-m",
        "models-se",
        "-f",
        "png",
    ]
    if dry_run:
        return {
            "dry_run": True,
            "backend": "realcugan",
            "binary": cfg.realcugan_bin,
            "binary_found": bool(shutil.which(cfg.realcugan_bin) or Path(cfg.realcugan_bin).is_file()),
            "scale": scale,
            "command_preview": rc_cmd,
            "input_clip": str(input_clip),
            "output_clip": str(out_clip),
        }

    if out_clip.is_file():
        info = probe_video(cfg, out_clip)
        if (info.width, info.height, info.frames) == (width, height, expected_frames):
            return {"dry_run": False, "backend": "realcugan", "cached": True, "output_clip": str(out_clip)}

    if not shutil.which(cfg.realcugan_bin) and not Path(cfg.realcugan_bin).is_file():
        raise FileNotFoundError(
            f"Real-CUGAN binary '{cfg.realcugan_bin}' not found on PATH. "
            "Install realcugan-ncnn-vulkan or use --backend seedvr2 or --backend comfy_model."
        )

    frames_in.mkdir(parents=True, exist_ok=True)
    frames_out.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            input_clip,
            str(frames_in / "frame_%06d.png"),
        ]
    )
    run_cmd(rc_cmd)

    out_clip.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-framerate",
            fps_str,
            "-i",
            str(frames_out / "frame_%06d.png"),
            "-vf",
            f"scale={width}:{height}:flags=lanczos,setsar=1",
            "-frames:v",
            expected_frames,
            "-r",
            fps_str,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            out_clip,
        ]
    )
    info = probe_video(cfg, out_clip, count_frames=True)
    if info.frames != expected_frames:
        raise RuntimeError(f"Real-CUGAN clip frame mismatch for {out_clip}: expected {expected_frames}, got {info.frames}")
    return {"dry_run": False, "backend": "realcugan", "cached": False, "output_clip": str(out_clip), "scale": scale}


def _dispatch_clip_upscale(
    *,
    backend_key: str,
    cfg: RuntimeConfig,
    input_clip: Path,
    out_clip: Path,
    work_dir: Path,
    prefix: str,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    chunk_frames: int,
    temporal_overlap: int,
    seed: int,
    anime_model: str | None,
    comfy_client: ComfyClient | None,
    gpu_guard: GPUGuard | None,
    dry_run: bool,
) -> dict[str, Any]:
    if backend_key == "seedvr2":
        return _upscale_clip_seedvr2(
            cfg=cfg,
            input_clip=input_clip,
            out_clip=out_clip,
            work_dir=work_dir,
            prefix=prefix,
            width=width,
            height=height,
            fps_str=fps_str,
            expected_frames=expected_frames,
            chunk_frames=chunk_frames,
            temporal_overlap=temporal_overlap,
            seed=seed,
            comfy_client=comfy_client,
            gpu_guard=gpu_guard,
            dry_run=dry_run,
        )
    if backend_key == "comfy_model":
        return _upscale_clip_comfy_model(
            cfg=cfg,
            input_clip=input_clip,
            out_clip=out_clip,
            work_dir=work_dir,
            prefix=prefix,
            width=width,
            height=height,
            fps_str=fps_str,
            expected_frames=expected_frames,
            anime_model=anime_model,
            comfy_client=comfy_client,
            gpu_guard=gpu_guard,
            dry_run=dry_run,
        )
    return _upscale_clip_realcugan(
        cfg=cfg,
        input_clip=input_clip,
        out_clip=out_clip,
        work_dir=work_dir,
        width=width,
        height=height,
        fps_str=fps_str,
        expected_frames=expected_frames,
        dry_run=dry_run,
    )


def upscale_project(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    input_video: Path | None = None,
    target: str = "1080p",
    backend: str = "seedvr2",
    chunk_frames: int | None = None,
    temporal_overlap: int = 2,
    seed: int = 2609240900,
    anime_model: str | None = None,
    per_shot: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upscale assembled OP to 1080p or 4K via `seedvr2`, `comfy_model` (AnimeJaNai/ESRGAN), or `realcugan`.

    All three engines support shot-aware mode (never crossing hard cuts; preserving native crispness on
    `passthrough` and `static_card` shots).
    """
    target_key = target.lower()
    if target_key not in TARGET_RESOLUTIONS:
        raise ValueError(f"Unsupported upscale target '{target}'; choose one of {list(TARGET_RESOLUTIONS)}")
    width, height = TARGET_RESOLUTIONS[target_key]

    backend_key = backend.lower()
    if backend_key not in LOCAL_UPSCALE_BACKENDS:
        raise ValueError(f"Unsupported upscale backend '{backend}'; choose one of {LOCAL_UPSCALE_BACKENDS}")

    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    source_video = Path(project_spec["source_video"])
    fps_str = str(plan["fps"])
    total_frames = int(plan["frames"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    eff_chunk = _resolve_seedvr2_chunk_frames(cfg, paths, project_spec, target_key, chunk_frames)
    final_out = paths.output_dir / f"final_op_{target_key}_{backend_key}.mp4"
    work_root = paths.output_dir / f"_upscale_{target_key}_{backend_key}"
    work_root.mkdir(parents=True, exist_ok=True)

    uses_comfy = backend_key in ("seedvr2", "comfy_model")
    comfy_client = None if (dry_run or not uses_comfy) else ComfyClient(cfg.comfy)
    gpu_guard = None if (dry_run or not uses_comfy) else GPUGuard(cfg.gpu, paths.runtime_dir)

    manifest_path = paths.output_dir / "assembly_manifest.json"
    use_shot_mode = per_shot and input_video is None and manifest_path.is_file()

    if not use_shot_mode:
        src = input_video or (paths.output_dir / "assembled_op.mp4")
        if not src.is_file():
            raise FileNotFoundError(
                f"Input video for {backend_key} upscale missing: {src}. Run `op-agent assemble` first."
            )
        in_info = probe_video(cfg, src, count_frames=True)
        whole_video_only = work_root / f"whole_{target_key}_video_only.mp4"
        res = _dispatch_clip_upscale(
            backend_key=backend_key,
            cfg=cfg,
            input_clip=src,
            out_clip=whole_video_only,
            work_dir=work_root / "whole",
            prefix=f"op_agent/{project_id}/upscale_{target_key}_{backend_key}/whole",
            width=width,
            height=height,
            fps_str=in_info.fps_str,
            expected_frames=in_info.frames,
            chunk_frames=eff_chunk,
            temporal_overlap=temporal_overlap,
            seed=seed,
            anime_model=anime_model,
            comfy_client=comfy_client,
            gpu_guard=gpu_guard,
            dry_run=dry_run,
        )
        if dry_run:
            return {
                "project_id": project_id,
                "target": target_key,
                "resolution": f"{width}x{height}",
                "backend": backend_key,
                "mode": "whole",
                **res,
            }
        muxed = _concat_segments_and_mux(
            cfg,
            [whole_video_only],
            video_only_out=work_root / "final_checked.mp4",
            final_out=final_out,
            audio_master=audio_master,
            expected_total_frames=in_info.frames,
            fps_str=in_info.fps_str,
            crf=10,
        )
        return {
            "project_id": project_id,
            "target": target_key,
            "backend": backend_key,
            "mode": "whole",
            "output": muxed,
        }

    # Shot-aware mode across ALL 3 engines (never crosses hard cuts; keeps passthrough & static_card native crispness)
    manifest = read_json(manifest_path)
    by_id = {s["id"]: s for s in plan.get("shots", [])}
    upscaled_segments: list[Path] = []
    shot_reports: list[dict[str, Any]] = []

    with file_lock(paths.runtime_dir / "upscale.lock"):
        for idx, mshot in enumerate(manifest["shots"], start=1):
            sid = str(mshot["id"])
            mode = str(mshot["mode"])
            start_f = int(mshot["start_frame"])
            end_f = int(mshot["end_frame"])
            n = int(mshot["frames"])
            shot_meta = by_id.get(sid, {})
            out_seg = work_root / "segments" / f"shot_{sid}_{target_key}.mp4"

            if mode == "passthrough":
                if dry_run:
                    shot_reports.append(
                        {"shot_id": sid, "mode": "passthrough", "action": "extract_native_source", "target_clip": str(out_seg)}
                    )
                    continue
                if not out_seg.is_file():
                    extract_shot_clip(cfg, source_video, out_seg, start_f, end_f, fps_str, width=width, height=height, crf=10)
                    _retag_bt709_exact(
                        cfg,
                        out_seg,
                        out_seg.with_suffix(".bt709.mp4"),
                        width=width,
                        height=height,
                        fps_str=fps_str,
                        expected_frames=n,
                        crf=10,
                    )
                    out_seg.with_suffix(".bt709.mp4").replace(out_seg)
                upscaled_segments.append(out_seg)
                shot_reports.append({"shot_id": sid, "mode": "passthrough", "output_clip": str(out_seg)})
                continue

            if mode == "static_card" and shot_meta.get("static_card_image") and Path(shot_meta["static_card_image"]).is_file():
                if dry_run:
                    shot_reports.append(
                        {"shot_id": sid, "mode": "static_card", "action": "render_native_card", "target_clip": str(out_seg)}
                    )
                    continue
                if not out_seg.is_file():
                    build_still_clip(cfg, Path(shot_meta["static_card_image"]), out_seg, n, fps_str, width, height, crf=10)
                upscaled_segments.append(out_seg)
                shot_reports.append({"shot_id": sid, "mode": "static_card", "output_clip": str(out_seg)})
                continue

            src_clip = Path(mshot["clip_path"])
            res = _dispatch_clip_upscale(
                backend_key=backend_key,
                cfg=cfg,
                input_clip=src_clip,
                out_clip=out_seg,
                work_dir=work_root / f"shot_{sid}",
                prefix=f"op_agent/{project_id}/upscale_{target_key}_{backend_key}/shot_{sid}",
                width=width,
                height=height,
                fps_str=fps_str,
                expected_frames=n,
                chunk_frames=eff_chunk,
                temporal_overlap=temporal_overlap,
                seed=seed + idx,
                anime_model=anime_model,
                comfy_client=comfy_client,
                gpu_guard=gpu_guard,
                dry_run=dry_run,
            )
            shot_reports.append({"shot_id": sid, "mode": mode, **res})
            if not dry_run:
                upscaled_segments.append(out_seg)

    if dry_run:
        return {
            "project_id": project_id,
            "dry_run": True,
            "target": target_key,
            "resolution": f"{width}x{height}",
            "backend": backend_key,
            "seedvr2_chunk_frames": eff_chunk if backend_key == "seedvr2" else None,
            "mode": "per_shot",
            "shot_count": len(shot_reports),
            "shots": shot_reports,
        }

    muxed = _concat_segments_and_mux(
        cfg,
        upscaled_segments,
        video_only_out=work_root / f"final_op_{target_key}_video_only.mp4",
        final_out=final_out,
        audio_master=audio_master,
        expected_total_frames=total_frames,
        fps_str=fps_str,
        crf=10,
    )
    report_path = write_json(
        paths.output_dir / f"upscale_{target_key}_{backend_key}_manifest.json",
        {
            "project_id": project_id,
            "target": target_key,
            "backend": backend_key,
            "seedvr2_chunk_frames": eff_chunk if backend_key == "seedvr2" else None,
            "completed_at": utc_now_iso(),
            "output": muxed,
            "shots": shot_reports,
        },
    )
    return {
        "project_id": project_id,
        "dry_run": False,
        "target": target_key,
        "backend": backend_key,
        "mode": "per_shot",
        "output": muxed,
        "manifest_path": str(report_path),
    }


def export_upscale_master(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    fmt: str = "h264_bt709",
    input_video: Path | None = None,
) -> dict[str, Any]:
    """Export a clean, BT.709-tagged, frame-exact master for external upscalers (e.g. Topaz Video AI / Astra 2)."""
    fmt_key = fmt.strip().lower()
    if fmt_key not in ("h264_bt709", "prores"):
        raise ValueError(f"Unsupported export format '{fmt}'; choose 'h264_bt709' or 'prores'")

    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    expected_frames = int(plan["frames"])
    fps_str = str(plan["fps"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    if input_video:
        src = Path(input_video).expanduser().resolve()
    else:
        masters = sorted(paths.output_dir.glob("upscale_master_*p.mp4"))
        src = masters[0] if masters else (paths.output_dir / "assembled_op.mp4")
    if not src.is_file():
        raise FileNotFoundError(f"Source master missing for export: {src}. Run `op-agent assemble` first.")

    src_info = probe_video(cfg, src, count_frames=True)
    ext = ".mov" if fmt_key == "prores" else ".mp4"
    out_path = paths.output_dir / f"upscale_master_export_{fmt_key}{ext}"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[Any] = [cfg.ffmpeg_bin, "-v", "error", "-y", "-i", src]
    has_ext_audio = bool(audio_master and audio_master.is_file())
    if has_ext_audio:
        cmd.extend(["-i", audio_master, "-map", "0:v:0", "-map", "1:a:0"])
    elif src_info.has_audio:
        cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
    else:
        cmd.extend(["-map", "0:v:0"])

    if fmt_key == "prores":
        cmd.extend(
            [
                "-c:v",
                "prores_ks",
                "-profile:v",
                "3",
                "-pix_fmt",
                "yuv422p10le",
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                "10",
                "-preset",
                "slow",
                "-pix_fmt",
                "yuv420p",
            ]
        )

    cmd.extend(
        [
            "-r",
            fps_str,
            "-frames:v",
            expected_frames,
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ]
    )
    if has_ext_audio or src_info.has_audio:
        cmd.extend(["-c:a", "copy", "-shortest"])
    else:
        cmd.append("-an")
    if ext == ".mp4":
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(out_path)
    run_cmd(cmd)

    out_info = probe_video(cfg, out_path, count_frames=True)
    if out_info.frames != expected_frames:
        raise RuntimeError(
            f"Exported master frame count mismatch for {out_path}: expected {expected_frames}, got {out_info.frames}"
        )
    return {
        "project_id": project_id,
        "format": fmt_key,
        "input_video": str(src),
        "export_path": str(out_path),
        "video_sha256": sha256_file(out_path),
        "frames": out_info.frames,
        "width": out_info.width,
        "height": out_info.height,
        "fps": out_info.fps_str,
        "has_audio": out_info.has_audio,
    }


def import_external_upscaled(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    video_path: Path,
    label: str = "external",
) -> dict[str, Any]:
    """Import an externally upscaled video (e.g. Topaz Astra 2), verify exact frames, tag BT.709, and remux original audio."""
    paths = ProjectPaths.for_project(cfg, project_id)
    plan = read_json(paths.shot_plan_json)
    expected_frames = int(plan["frames"])
    fps_str = str(plan["fps"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"External upscaled video not found: {src}")

    in_info = probe_video(cfg, src, count_frames=True)
    if in_info.frames != expected_frames:
        raise RuntimeError(
            f"Imported external upscaled video frame count mismatch: expected {expected_frames} frames "
            f"(from shot_plan.json), got {in_info.frames} frames in {src}"
        )

    slug = safe_slug(label.lower(), "external")
    final_out = paths.output_dir / f"final_op_imported_{slug}.mp4"
    final_out.parent.mkdir(parents=True, exist_ok=True)

    # Remux video stream copy (or clean H.264 BT.709 if non-MP4 codec) + lossless original audio master
    expected_audio_hash = audio_stream_sha256(cfg, audio_master) if (audio_master and audio_master.is_file()) else ""
    cmd: list[Any] = [cfg.ffmpeg_bin, "-v", "error", "-y", "-i", src]
    if audio_master and audio_master.is_file():
        cmd.extend(["-i", audio_master, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"])
    elif in_info.has_audio:
        cmd.extend(["-map", "0:v:0", "-map", "0:a:0", "-c:a", "copy"])
    else:
        cmd.extend(["-map", "0:v:0", "-an"])

    if in_info.codec_name in ("h264", "hevc") and src.suffix.lower() in (".mp4", ".mov", ".mkv"):
        cmd.extend(["-c:v", "copy"])
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                "10",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-r",
                fps_str,
                "-frames:v",
                expected_frames,
            ]
        )
    cmd.extend(["-movflags", "+faststart", final_out])
    run_cmd(cmd)

    out_info = probe_video(cfg, final_out, count_frames=True)
    if out_info.frames != expected_frames:
        raise RuntimeError(f"Remuxed imported video frame count mismatch: expected {expected_frames}, got {out_info.frames}")
    actual_audio_hash = audio_stream_sha256(cfg, final_out) if out_info.has_audio else ""
    audio_verified = (actual_audio_hash == expected_audio_hash) if expected_audio_hash else None

    manifest_path = write_json(
        paths.output_dir / f"upscale_imported_{slug}_manifest.json",
        {
            "project_id": project_id,
            "label": slug,
            "source_imported": str(src),
            "output_video": str(final_out),
            "video_sha256": sha256_file(final_out),
            "frames": out_info.frames,
            "width": out_info.width,
            "height": out_info.height,
            "fps": out_info.fps_str,
            "audio_stream_sha256": actual_audio_hash,
            "audio_verified": audio_verified,
            "imported_at": utc_now_iso(),
        },
    )
    return {
        "project_id": project_id,
        "label": slug,
        "output": {
            "video_path": str(final_out),
            "video_sha256": sha256_file(final_out),
            "frames": out_info.frames,
            "width": out_info.width,
            "height": out_info.height,
            "fps": out_info.fps_str,
            "has_audio": out_info.has_audio,
            "audio_stream_sha256": actual_audio_hash,
            "audio_verified": audio_verified,
        },
        "manifest_path": str(manifest_path),
    }


def patch_upscaled_shots(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    base_video: Path,
    shots_selector: str,
    backend: str = "comfy_model",
    anime_model: str | None = None,
    chunk_frames: int | None = None,
    temporal_overlap: int = 2,
    seed: int = 2609240900,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replace ONLY selected bad/over-smoothed shots in an upscaled video using a faithful local engine or native source."""
    backend_key = backend.strip().lower()
    if backend_key not in (*LOCAL_UPSCALE_BACKENDS, "passthrough"):
        raise ValueError(f"Unsupported patch backend '{backend}'; choose one of {(*LOCAL_UPSCALE_BACKENDS, 'passthrough')}")

    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    shots = plan.get("shots", [])
    if not shots:
        raise RuntimeError(f"No shots found in {paths.shot_plan_json}")

    base = Path(base_video).expanduser().resolve()
    if not base.is_file():
        raise FileNotFoundError(f"Base upscaled video not found: {base}")

    base_info = probe_video(cfg, base, count_frames=True)
    total_frames = int(plan["frames"])
    if base_info.frames != total_frames:
        raise RuntimeError(
            f"Base video frame count ({base_info.frames}) does not match shot_plan.json ({total_frames}); cannot patch."
        )

    width, height = base_info.width, base_info.height
    target_key = "4k" if width >= 3000 else "1080p"
    fps_str = str(plan["fps"])
    source_video = Path(project_spec["source_video"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    target_ids = set(expand_shot_selector(shots_selector, [s["id"] for s in shots]))
    work_root = paths.output_dir / f"_patch_{base.stem}_{backend_key}"
    work_root.mkdir(parents=True, exist_ok=True)

    eff_chunk = _resolve_seedvr2_chunk_frames(cfg, paths, project_spec, target_key, chunk_frames)
    uses_comfy = backend_key in ("seedvr2", "comfy_model")
    comfy_client = None if (dry_run or not uses_comfy) else ComfyClient(cfg.comfy)
    gpu_guard = None if (dry_run or not uses_comfy) else GPUGuard(cfg.gpu, paths.runtime_dir)

    manifest_path = paths.output_dir / "assembly_manifest.json"
    manifest_clips: dict[str, str] = {}
    if manifest_path.is_file():
        for m in read_json(manifest_path).get("shots", []):
            manifest_clips[str(m["id"])] = str(m.get("clip_path", ""))

    segments: list[Path] = []
    patched_reports: list[dict[str, Any]] = []

    for idx, s in enumerate(shots, start=1):
        sid = str(s["id"])
        sf = int(s["start_frame"])
        ef = int(s["end_frame"])
        n = int(s["frames"])
        seg_out = work_root / "segments" / f"shot_{sid}.mp4"

        if sid not in target_ids:
            if not dry_run:
                extract_shot_clip(cfg, base, seg_out, sf, ef, fps_str, width=width, height=height, crf=10)
                segments.append(seg_out)
            continue

        # Patched shot
        if backend_key == "passthrough" or s.get("mode") == "passthrough":
            if dry_run:
                patched_reports.append({"shot_id": sid, "action": "patch_from_native_source", "target_clip": str(seg_out)})
            else:
                extract_shot_clip(cfg, source_video, seg_out, sf, ef, fps_str, width=width, height=height, crf=10)
                _retag_bt709_exact(
                    cfg,
                    seg_out,
                    seg_out.with_suffix(".bt709.mp4"),
                    width=width,
                    height=height,
                    fps_str=fps_str,
                    expected_frames=n,
                    crf=10,
                )
                seg_out.with_suffix(".bt709.mp4").replace(seg_out)
                segments.append(seg_out)
                patched_reports.append({"shot_id": sid, "action": "patched_from_native_source", "output_clip": str(seg_out)})
            continue

        src_clip_str = s.get("approved_video") or manifest_clips.get(sid) or s.get("raw_clip_path") or ""
        src_clip = Path(src_clip_str)
        if not src_clip.is_file():
            raise FileNotFoundError(f"Approved/source clip missing for patched shot {sid}: {src_clip}")

        res = _dispatch_clip_upscale(
            backend_key=backend_key,
            cfg=cfg,
            input_clip=src_clip,
            out_clip=seg_out,
            work_dir=work_root / f"shot_{sid}",
            prefix=f"op_agent/{project_id}/patch_{backend_key}/shot_{sid}",
            width=width,
            height=height,
            fps_str=fps_str,
            expected_frames=n,
            chunk_frames=eff_chunk,
            temporal_overlap=temporal_overlap,
            seed=seed + idx,
            anime_model=anime_model,
            comfy_client=comfy_client,
            gpu_guard=gpu_guard,
            dry_run=dry_run,
        )
        patched_reports.append({"shot_id": sid, **res})
        if not dry_run:
            segments.append(seg_out)

    patched_out = paths.output_dir / f"{base.stem}_patched.mp4"
    if dry_run:
        return {
            "project_id": project_id,
            "dry_run": True,
            "base_video": str(base),
            "output_video": str(patched_out),
            "resolution": f"{width}x{height}",
            "backend": backend_key,
            "patched_shots": patched_reports,
        }

    muxed = _concat_segments_and_mux(
        cfg,
        segments,
        video_only_out=work_root / "patched_video_only.mp4",
        final_out=patched_out,
        audio_master=audio_master,
        expected_total_frames=total_frames,
        fps_str=fps_str,
        crf=10,
    )
    return {
        "project_id": project_id,
        "dry_run": False,
        "base_video": str(base),
        "backend": backend_key,
        "patched_shot_ids": sorted(target_ids),
        "patched_shots": patched_reports,
        "output": muxed,
    }
