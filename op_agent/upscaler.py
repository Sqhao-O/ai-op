"""Headless server video super-resolution (`SeedVR2` via ComfyUI default, or optional `Real-CUGAN` CLI)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from .assembler import _concat_segments_and_mux
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import build_still_clip, extract_shot_clip, probe_video, run_cmd
from .gpu_guard import GPUGuard
from .utils import file_lock, read_json, read_yaml, sha256_file, utc_now_iso, write_json
from .workflows import build_seedvr2_workflow

logger = logging.getLogger("op_agent.upscaler")

TARGET_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "4k": (3840, 2160),
}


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
            return {"dry_run": False, "cached": True, "output_clip": str(out_clip)}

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
        "cached": False,
        "output_clip": str(out_clip),
        "workflow_path": str(wf_path),
    }


def _upscale_video_realcugan(
    *,
    cfg: RuntimeConfig,
    input_video: Path,
    out_video: Path,
    audio_master: Path | None,
    work_dir: Path,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Optional Linux headless `realcugan-ncnn-vulkan` CLI frame-by-frame anime upscaler."""
    in_info = probe_video(cfg, input_video)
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
            "binary_found": bool(shutil.which(cfg.realcugan_bin)),
            "scale": scale,
            "command_preview": rc_cmd,
            "output_video": str(out_video),
        }

    if not shutil.which(cfg.realcugan_bin) and not Path(cfg.realcugan_bin).is_file():
        raise FileNotFoundError(
            f"Real-CUGAN binary '{cfg.realcugan_bin}' not found on PATH. "
            "Install realcugan-ncnn-vulkan or use default --backend seedvr2."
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
            input_video,
            str(frames_in / "frame_%06d.png"),
        ]
    )
    run_cmd(rc_cmd)

    video_only = work_dir / "realcugan_video_only.mp4"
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
            video_only,
        ]
    )
    return _concat_segments_and_mux(
        cfg,
        [video_only],
        video_only_out=work_dir / "realcugan_checked.mp4",
        final_out=out_video,
        audio_master=audio_master,
        expected_total_frames=expected_frames,
        fps_str=fps_str,
        crf=10,
    )


def upscale_project(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    input_video: Path | None = None,
    target: str = "1080p",
    backend: str = "seedvr2",
    chunk_frames: int = 33,
    temporal_overlap: int = 2,
    seed: int = 2609240900,
    per_shot: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upscale assembled OP to 1080p (3B) or 4K (7B) via server SeedVR2 ComfyUI or Real-CUGAN CLI."""
    target_key = target.lower()
    if target_key not in TARGET_RESOLUTIONS:
        raise ValueError(f"Unsupported upscale target '{target}'; choose one of {list(TARGET_RESOLUTIONS)}")
    width, height = TARGET_RESOLUTIONS[target_key]

    backend_key = backend.lower()
    if backend_key not in ("seedvr2", "realcugan"):
        raise ValueError(f"Unsupported upscale backend '{backend}'; choose 'seedvr2' or 'realcugan'")

    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    source_video = Path(project_spec["source_video"])
    fps_str = str(plan["fps"])
    total_frames = int(plan["frames"])
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    final_out = paths.output_dir / f"final_op_{target_key}_{backend_key}.mp4"
    work_root = paths.output_dir / f"_upscale_{target_key}_{backend_key}"
    work_root.mkdir(parents=True, exist_ok=True)

    # Real-CUGAN whole-video flow
    if backend_key == "realcugan":
        src = input_video or (paths.output_dir / "assembled_op.mp4")
        if not src.is_file():
            raise FileNotFoundError(f"Input video for Real-CUGAN upscale missing: {src}. Run `op-agent assemble` first.")
        in_info = probe_video(cfg, src, count_frames=True)
        res = _upscale_video_realcugan(
            cfg=cfg,
            input_video=src,
            out_video=final_out,
            audio_master=audio_master,
            work_dir=work_root,
            width=width,
            height=height,
            fps_str=in_info.fps_str,
            expected_frames=in_info.frames,
            dry_run=dry_run,
        )
        return {"project_id": project_id, "target": target_key, "backend": backend_key, **res}

    # SeedVR2 flow via ComfyUI
    comfy_client = None if dry_run else ComfyClient(cfg.comfy)
    gpu_guard = None if dry_run else GPUGuard(cfg.gpu, paths.runtime_dir)

    manifest_path = paths.output_dir / "assembly_manifest.json"
    use_shot_mode = per_shot and input_video is None and manifest_path.is_file()

    if not use_shot_mode:
        src = input_video or (paths.output_dir / "assembled_op.mp4")
        if not src.is_file():
            raise FileNotFoundError(f"Input video for SeedVR2 upscale missing: {src}. Run `op-agent assemble` first.")
        in_info = probe_video(cfg, src, count_frames=True)
        whole_video_only = work_root / f"whole_{target_key}_video_only.mp4"
        res = _upscale_clip_seedvr2(
            cfg=cfg,
            input_clip=src,
            out_clip=whole_video_only,
            work_dir=work_root / "whole",
            prefix=f"op_agent/{project_id}/upscale_{target_key}/whole",
            width=width,
            height=height,
            fps_str=in_info.fps_str,
            expected_frames=in_info.frames,
            chunk_frames=chunk_frames,
            temporal_overlap=temporal_overlap,
            seed=seed,
            comfy_client=comfy_client,
            gpu_guard=gpu_guard,
            dry_run=dry_run,
        )
        if dry_run:
            return {"project_id": project_id, "target": target_key, "backend": backend_key, "mode": "whole", **res}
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
        return {"project_id": project_id, "target": target_key, "backend": backend_key, "mode": "whole", **muxed}

    # Shot-aware SeedVR2 mode (never crosses hard cuts; keeps passthrough native crispness)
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
                    shot_reports.append({"shot_id": sid, "mode": "passthrough", "action": "extract_native_source", "target_clip": str(out_seg)})
                    continue
                if not out_seg.is_file():
                    extract_shot_clip(cfg, source_video, out_seg, start_f, end_f, fps_str, width=width, height=height, crf=10)
                    _retag_bt709_exact(cfg, out_seg, out_seg.with_suffix(".bt709.mp4"), width=width, height=height, fps_str=fps_str, expected_frames=n, crf=10)
                    out_seg.with_suffix(".bt709.mp4").replace(out_seg)
                upscaled_segments.append(out_seg)
                shot_reports.append({"shot_id": sid, "mode": "passthrough", "output_clip": str(out_seg)})
                continue

            if mode == "static_card" and shot_meta.get("static_card_image") and Path(shot_meta["static_card_image"]).is_file():
                if dry_run:
                    shot_reports.append({"shot_id": sid, "mode": "static_card", "action": "render_native_card", "target_clip": str(out_seg)})
                    continue
                if not out_seg.is_file():
                    build_still_clip(cfg, Path(shot_meta["static_card_image"]), out_seg, n, fps_str, width, height, crf=10)
                upscaled_segments.append(out_seg)
                shot_reports.append({"shot_id": sid, "mode": "static_card", "output_clip": str(out_seg)})
                continue

            # AI shot (`ref2va` or `i2v_fallback`): upscale via SeedVR2
            src_clip = Path(mshot["clip_path"])
            res = _upscale_clip_seedvr2(
                cfg=cfg,
                input_clip=src_clip,
                out_clip=out_seg,
                work_dir=work_root / f"shot_{sid}",
                prefix=f"op_agent/{project_id}/upscale_{target_key}/shot_{sid}",
                width=width,
                height=height,
                fps_str=fps_str,
                expected_frames=n,
                chunk_frames=chunk_frames,
                temporal_overlap=temporal_overlap,
                seed=seed + idx,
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
