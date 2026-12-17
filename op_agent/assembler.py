"""Lossless frame-verified OP assembly, audio muxing, 1080p master prep, comparison video, and static HTML QA report."""

from __future__ import annotations

import html
import logging
import os
from pathlib import Path
from typing import Any

from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import (
    audio_stream_sha256,
    build_still_clip,
    extract_shot_clip,
    probe_video,
    run_cmd,
)
from .utils import read_json, read_yaml, sha256_file, utc_now_iso, write_json

logger = logging.getLogger("op_agent.assembler")


def _rel_href(from_dir: Path, target_path: str | Path) -> str:
    if not target_path:
        return ""
    p = Path(target_path)
    try:
        return Path(os.path.relpath(p.resolve(), from_dir.resolve())).as_posix()
    except ValueError:
        return p.as_posix()


def _escape_drawtext_path(path_str: str) -> str:
    # Escape backslashes and colons for FFmpeg drawtext filter on Linux and Windows
    return path_str.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _normalize_segment(
    cfg: RuntimeConfig,
    src_clip: Path,
    dst_clip: Path,
    *,
    width: int,
    height: int,
    fps_str: str,
    expected_frames: int,
    crf: int = 12,
) -> Path:
    """Ensure a segment matches exact (width, height, fps_str, yuv420p, expected_frames) for clean concat."""
    info = probe_video(cfg, src_clip)
    if (info.width, info.height, info.fps_str, info.frames) == (width, height, fps_str, expected_frames):
        return src_clip

    dst_clip.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            src_clip,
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
            dst_clip,
        ]
    )
    out_info = probe_video(cfg, dst_clip)
    if out_info.frames != expected_frames:
        raise RuntimeError(
            f"Normalized segment frame mismatch for {src_clip}: expected {expected_frames}, got {out_info.frames}"
        )
    return dst_clip


def _concat_segments_and_mux(
    cfg: RuntimeConfig,
    segment_paths: list[Path],
    *,
    video_only_out: Path,
    final_out: Path,
    audio_master: Path | None,
    expected_total_frames: int,
    fps_str: str,
    crf: int = 12,
) -> dict[str, Any]:
    """Concatenate exact-frame segments cleanly, verify total frame count, and mux original audio master."""
    video_only_out.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = video_only_out.with_suffix(".concat.txt")
    lines = []
    for seg in segment_paths:
        escaped = seg.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # First try stream-copy concat (zero generation loss when all clips share H.264/yuv420p/fps/size)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_txt,
            "-c:v",
            "copy",
            "-an",
            video_only_out,
        ]
    )
    vinfo = probe_video(cfg, video_only_out, count_frames=True)
    if vinfo.frames != expected_total_frames:
        logger.warning(
            "Stream-copy concat frame mismatch (%d != %d); re-encoding cleanly at CRF %d",
            vinfo.frames,
            expected_total_frames,
            crf,
        )
        run_cmd(
            [
                cfg.ffmpeg_bin,
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_txt,
                "-r",
                fps_str,
                "-frames:v",
                expected_total_frames,
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                crf,
                "-pix_fmt",
                "yuv420p",
                video_only_out,
            ]
        )
        vinfo = probe_video(cfg, video_only_out, count_frames=True)
        if vinfo.frames != expected_total_frames:
            raise RuntimeError(
                f"Assembled video frame count mismatch: expected {expected_total_frames}, got {vinfo.frames}"
            )

    audio_verified: bool | None = None
    audio_hash = ""
    if audio_master and audio_master.is_file():
        expected_audio_hash = audio_stream_sha256(cfg, audio_master)
        run_cmd(
            [
                cfg.ffmpeg_bin,
                "-v",
                "error",
                "-y",
                "-i",
                video_only_out,
                "-i",
                audio_master,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                final_out,
            ]
        )
        audio_hash = audio_stream_sha256(cfg, final_out)
        audio_verified = audio_hash == expected_audio_hash
        if not audio_verified:
            logger.warning(
                "Muxed audio stream hash differed (%s != %s); retrying without -shortest",
                audio_hash,
                expected_audio_hash,
            )
            run_cmd(
                [
                    cfg.ffmpeg_bin,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    video_only_out,
                    "-i",
                    audio_master,
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    final_out,
                ]
            )
            audio_hash = audio_stream_sha256(cfg, final_out)
            audio_verified = audio_hash == expected_audio_hash
    else:
        run_cmd(
            [
                cfg.ffmpeg_bin,
                "-v",
                "error",
                "-y",
                "-i",
                video_only_out,
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                final_out,
            ]
        )

    final_info = probe_video(cfg, final_out, count_frames=True)
    if final_info.frames != expected_total_frames:
        raise RuntimeError(
            f"Final muxed video frame mismatch: expected {expected_total_frames}, got {final_info.frames}"
        )

    return {
        "video_path": str(final_out),
        "video_sha256": sha256_file(final_out),
        "frames": final_info.frames,
        "width": final_info.width,
        "height": final_info.height,
        "fps": final_info.fps_str,
        "duration": final_info.duration,
        "has_audio": final_info.has_audio,
        "audio_stream_sha256": audio_hash,
        "audio_verified": audio_verified,
    }


COMPARISON_LAYOUTS: dict[str, dict[str, int]] = {
    "540p": {"panel_w": 960, "panel_h": 540, "out_w": 1920, "out_h": 540, "font_size": 24, "crf": 16},
    "1080p": {"panel_w": 960, "panel_h": 540, "out_w": 1920, "out_h": 1080, "font_size": 28, "crf": 14},
    "4k": {"panel_w": 1920, "panel_h": 1080, "out_w": 3840, "out_h": 2160, "font_size": 48, "crf": 12},
}


def _build_side_by_side_comparison(
    cfg: RuntimeConfig,
    source_video: Path,
    assembled_video: Path,
    out_path: Path,
    *,
    fps_str: str,
    layout: str = "540p",
) -> Path:
    """Create a side-by-side comparison video (`540p` 1920x540, `1080p` 1920x1080, or `4k` 3840x2160 dual-1080p)."""
    key = layout.strip().lower()
    if key not in COMPARISON_LAYOUTS:
        raise ValueError(f"Unsupported comparison layout '{layout}'; choose one of {list(COMPARISON_LAYOUTS)}")
    spec = COMPARISON_LAYOUTS[key]
    pw, ph = spec["panel_w"], spec["panel_h"]
    ow, oh = spec["out_w"], spec["out_h"]
    fs = spec["font_size"]
    crf = spec["crf"]

    font_opt = f":fontfile='{_escape_drawtext_path(cfg.font_path)}'" if cfg.font_path else ""
    stack_chain = "[left][right]hstack=inputs=2"
    if oh > ph:
        y_off = (oh - ph) // 2
        stack_chain += f",pad={ow}:{oh}:0:{y_off}:color=#0f131a"
    stack_chain += "[v]"

    fc = (
        f"[0:v]scale={pw}:{ph}:flags=lanczos,setsar=1,"
        f"drawtext=text='ORIGINAL'{font_opt}:x=24:y=20:fontsize={fs}:fontcolor=white:box=1:boxcolor=black@0.55[left];"
        f"[1:v]scale={pw}:{ph}:flags=lanczos,setsar=1,"
        f"drawtext=text='AI GIRL OP'{font_opt}:x=24:y=20:fontsize={fs}:fontcolor=#8fe0ff:box=1:boxcolor=black@0.55[right];"
        f"{stack_chain}"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[Any] = [
        cfg.ffmpeg_bin,
        "-v",
        "error",
        "-y",
        "-i",
        source_video,
        "-i",
        assembled_video,
        "-filter_complex",
        fc,
        "-map",
        "[v]",
    ]
    a_info = probe_video(cfg, assembled_video)
    if a_info.has_audio:
        cmd.extend(["-map", "1:a:0", "-c:a", "copy"])
    else:
        cmd.append("-an")
    cmd.extend(
        [
            "-r",
            fps_str,
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-shortest",
            "-movflags",
            "+faststart",
            out_path,
        ]
    )
    run_cmd(cmd)
    return out_path


def build_comparison_video(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    input_video: Path | None = None,
    layout: str = "4k",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build a standalone side-by-side Original vs AI Girl OP comparison video (supports 4K dual-1080p)."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)
    source_video = Path(project_spec["source_video"])
    fps_str = str(plan["fps"])

    if input_video:
        ai_video = Path(input_video).expanduser().resolve()
    else:
        candidates = [
            *sorted(paths.output_dir.glob("final_op_4k_*.mp4")),
            *sorted(paths.output_dir.glob("final_op_1080p_*.mp4")),
            *sorted(paths.output_dir.glob("final_op_imported_*.mp4")),
            *sorted(paths.output_dir.glob("upscale_master_*.mp4")),
            paths.output_dir / "assembled_op.mp4",
        ]
        ai_video = next((p for p in candidates if p.is_file()), paths.output_dir / "assembled_op.mp4")
    if not ai_video.is_file():
        raise FileNotFoundError(f"AI video for comparison not found: {ai_video}. Run `op-agent assemble` first.")

    key = layout.strip().lower()
    comp_out = (
        Path(output_path).expanduser().resolve()
        if output_path
        else (paths.output_dir / f"comparison_side_by_side_{key}.mp4")
    )
    _build_side_by_side_comparison(cfg, source_video, ai_video, comp_out, fps_str=fps_str, layout=key)
    info = probe_video(cfg, comp_out, count_frames=True)
    return {
        "project_id": project_id,
        "layout": key,
        "source_video": str(source_video),
        "input_video": str(ai_video),
        "comparison_video": str(comp_out),
        "video_sha256": sha256_file(comp_out),
        "width": info.width,
        "height": info.height,
        "frames": info.frames,
        "fps": info.fps_str,
        "has_audio": info.has_audio,
    }


def generate_static_qa_report(
    paths: ProjectPaths,
    project_spec: dict[str, Any],
    plan: dict[str, Any],
    assembly_manifest: dict[str, Any],
) -> Path:
    """Generate a self-contained static HTML QA summary report viewable offline or over SSH port-forwarding."""
    out_html = paths.output_dir / "qa_report.html"
    shots = plan.get("shots", [])

    counts = {
        "total": len(shots),
        "approved": sum(1 for s in shots if s.get("status") == "approved"),
        "ref2va": sum(1 for s in shots if s.get("mode") == "ref2va"),
        "fl2va": sum(1 for s in shots if s.get("mode") == "fl2va"),
        "i2v_fallback": sum(1 for s in shots if s.get("mode") == "i2v_fallback"),
        "passthrough": sum(1 for s in shots if s.get("mode") == "passthrough"),
        "static_card": sum(1 for s in shots if s.get("mode") == "static_card"),
        "fallback_recommended": sum(1 for s in shots if s.get("status") == "fallback_recommended"),
        "needs_human": sum(1 for s in shots if s.get("status") == "needs_human"),
    }

    assembled_rel = _rel_href(paths.output_dir, assembly_manifest.get("assembled", {}).get("video_path", ""))
    master_rel = _rel_href(paths.output_dir, assembly_manifest.get("master_1080p", {}).get("video_path", ""))

    cards_html: list[str] = []
    for s in shots:
        sid = html.escape(str(s.get("id", "")))
        mode = str(s.get("mode", "ref2va"))
        status = str(s.get("status", "pending"))
        cast_str = html.escape(", ".join(s.get("cast", [])) or "—")
        attempts = s.get("attempts", [])
        approved_no = s.get("approved_attempt")
        display_att = next(
            (a for a in attempts if approved_no is not None and int(a.get("attempt_no", -1)) == int(approved_no)),
            attempts[-1] if attempts else {},
        )
        qa = display_att.get("qa_result") or {}
        metrics = display_att.get("metrics") or {}
        score_txt = f"{qa['overall_score']:.1f}/10" if isinstance(qa.get("overall_score"), (int, float)) else "—"
        ssim_txt = f"{metrics['ssim_mean']:.3f}" if isinstance(metrics.get("ssim_mean"), (int, float)) else "—"
        black_txt = (
            f"{metrics['black_frame_ratio'] * 100:.1f}%"
            if isinstance(metrics.get("black_frame_ratio"), (int, float))
            else "—"
        )
        copy_risk_badge = '<span class="badge risk-copy">COPY RISK</span>' if metrics.get("copy_risk") else ""
        feedback_txt = html.escape(str(qa.get("feedback_en") or s.get("notes") or ""))

        img_src = display_att.get("qa_grid_path") or s.get("contact_sheet_path") or ""
        img_href = _rel_href(paths.output_dir, img_src) if img_src and Path(img_src).is_file() else ""
        vid_src = s.get("approved_video") or display_att.get("aligned_video_path") or s.get("raw_clip_path") or ""
        vid_href = _rel_href(paths.output_dir, vid_src) if vid_src and Path(vid_src).is_file() else ""

        prompt_text = ""
        p_path = display_att.get("prompt_path") or s.get("prompt_path") or ""
        if p_path and Path(p_path).is_file():
            try:
                prompt_text = Path(p_path).read_text(encoding="utf-8", errors="replace")
            except OSError:
                prompt_text = ""

        img_block = (
            f'<a href="{html.escape(img_href)}" target="_blank"><img class="grid-img" src="{html.escape(img_href)}" loading="lazy" alt="Shot {sid} QA grid"></a>'
            if img_href
            else '<div class="no-img">No preview grid available</div>'
        )
        vid_block = (
            f'<video class="shot-vid" controls preload="none" src="{html.escape(vid_href)}"></video>'
            if vid_href
            else ""
        )
        prompt_block = (
            f'<details><summary>Compiled H3 Prompt ({len(prompt_text)} chars, source={html.escape(str(s.get("prompt_source") or "on_disk"))})</summary><pre>{html.escape(prompt_text)}</pre></details>'
            if prompt_text
            else ""
        )

        hist_block = ""
        if len(attempts) > 0:
            rows_html = []
            approved_att = s.get("approved_attempt")
            for att in attempts:
                ano = att.get("attempt_no", "?")
                amode = html.escape(str(att.get("mode", "")))
                aseed = html.escape(str(att.get("seed", "—")))
                amet = att.get("metrics") or {}
                assim = f"{amet['ssim_mean']:.3f}" if isinstance(amet.get("ssim_mean"), (int, float)) else "—"
                aqa = att.get("qa_result") or {}
                ascore = f"{aqa['overall_score']:.1f}" if isinstance(aqa.get("overall_score"), (int, float)) else "—"
                apass = "APPROVED" if approved_att == ano else ("PASS" if aqa.get("passed") else (aqa.get("failure_type") or "pending"))
                rows_html.append(
                    f"<tr><td>#{ano}</td><td>{amode}</td><td>{aseed}</td><td>{assim}</td><td>{ascore}</td><td>{html.escape(str(apass))}</td></tr>"
                )
            hist_block = (
                f'<details><summary>Attempt History ({len(attempts)})</summary>'
                '<table class="hist-table"><thead><tr><th>#</th><th>Mode</th><th>Seed</th><th>SSIM</th><th>QA</th><th>Result</th></tr></thead>'
                f"<tbody>{''.join(rows_html)}</tbody></table></details>"
            )

        cards_html.append(
            f"""
            <article class="shot-card" data-mode="{html.escape(mode)}" data-status="{html.escape(status)}">
              <div class="shot-head">
                <div class="shot-id">Shot {sid}</div>
                <div class="badges">
                  {copy_risk_badge}
                  <span class="badge mode-{html.escape(mode)}">{html.escape(mode)}</span>
                  <span class="badge status-{html.escape(status)}">{html.escape(status)}</span>
                </div>
              </div>
              <div class="meta">
                <span><b>Frames:</b> {s.get('start_frame')}..{s.get('end_frame')} ({s.get('frames')}f)</span>
                <span><b>Time:</b> {s.get('start_seconds', 0):.2f}s–{s.get('end_seconds', 0):.2f}s</span>
                <span><b>Cast:</b> {cast_str}</span>
                <span><b>Attempts:</b> {len(attempts)}</span>
                <span><b>QA Score:</b> {html.escape(score_txt)}</span>
                <span><b>SSIM:</b> {html.escape(ssim_txt)}</span>
                <span><b>Black:</b> {html.escape(black_txt)}</span>
              </div>
              {f'<div class="feedback">{feedback_txt}</div>' if feedback_txt else ''}
              {img_block}
              {vid_block}
              {hist_block}
              {prompt_block}
            </article>
            """
        )

    title_esc = html.escape(str(project_spec.get("title") or plan.get("project_id")))
    pid_esc = html.escape(str(plan.get("project_id")))
    assembled_block = (
        f'<section class="player-box"><h2>Assembled OP Preview</h2>'
        f'<video controls src="{html.escape(assembled_rel)}" style="max-width:960px;width:100%;border-radius:8px;background:#000;"></video>'
        + (f'<p><a href="{html.escape(master_rel)}" style="color:#8fe0ff;">Download 1080p Master</a></p>' if master_rel else "")
        + "</section>"
        if assembled_rel
        else ""
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QA Report — {title_esc}</title>
<style>
  :root {{ --bg:#0f131a; --card:#171d27; --border:#273142; --fg:#eaf0fa; --muted:#95a4bd; --accent:#72d5ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .kpi .v {{ font-size:22px; font-weight:700; color:var(--accent); }}
  .kpi .l {{ font-size:12px; color:var(--muted); margin-top:2px; }}
  .player-box {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:20px; }}
  .player-box h2 {{ margin:0 0 10px; font-size:16px; }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:18px; }}
  .filters button {{ background:#1f2836; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:7px 12px; cursor:pointer; font-size:13px; }}
  .filters button.active {{ background:#265b84; border-color:#5bbcff; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(520px,1fr)); gap:16px; }}
  .shot-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:10px; }}
  .shot-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .shot-id {{ font-weight:700; font-size:16px; }}
  .badges {{ display:flex; gap:6px; }}
  .badge {{ font-size:11px; padding:3px 8px; border-radius:99px; font-weight:600; text-transform:uppercase; }}
  .mode-ref2va {{ background:#1c3d5c; color:#8fd4ff; }}
  .mode-fl2va {{ background:#1d4b50; color:#8cf7e8; }}
  .mode-i2v_fallback {{ background:#4a2b52; color:#f2b6ff; }}
  .mode-passthrough {{ background:#2a3340; color:#b8c4d9; }}
  .mode-static_card {{ background:#3e391b; color:#ffe680; }}
  .risk-copy {{ background:#6b1e1e; color:#ffb4b4; }}
  .status-approved {{ background:#174730; color:#8ef5be; }}
  .status-needs_human {{ background:#5e1c24; color:#ff9ea8; }}
  .status-rendered,.status-pending,.status-prompt_ready {{ background:#3a321a; color:#ffd77a; }}
  .status-retry_ref2va,.status-fallback_i2v,.status-fallback_fl2va,.status-fallback_recommended {{ background:#523117; color:#ffb878; }}
  .meta {{ display:flex; flex-wrap:wrap; gap:10px; font-size:12px; color:var(--muted); }}
  .meta b {{ color:var(--fg); }}
  .feedback {{ font-size:12px; background:#111620; border-left:3px solid var(--accent); padding:8px 10px; border-radius:4px; }}
  .grid-img {{ width:100%; border-radius:6px; border:1px solid var(--border); display:block; }}
  .shot-vid {{ width:100%; max-height:260px; border-radius:6px; background:#000; }}
  .no-img {{ padding:18px; text-align:center; color:var(--muted); background:#111620; border-radius:6px; font-size:12px; }}
  details summary {{ cursor:pointer; font-size:12px; color:var(--accent); }}
  pre {{ white-space:pre-wrap; word-break:break-word; font-size:11px; background:#0c1017; padding:10px; border-radius:6px; border:1px solid var(--border); max-height:240px; overflow:auto; }}
  .hist-table {{ width:100%; border-collapse:collapse; margin-top:6px; font-size:11px; }}
  .hist-table th,.hist-table td {{ border:1px solid var(--border); padding:4px 6px; text-align:left; }}
  .hist-table th {{ background:#111620; color:var(--muted); }}
</style>
</head>
<body>
  <h1>OP Agent QA Report — {title_esc}</h1>
  <div class="sub">Project ID: <code>{pid_esc}</code> | Total Frames: {plan.get('frames')} @ {html.escape(str(plan.get('fps')))} fps | Generated: {html.escape(utc_now_iso())}</div>
  <div class="kpis">
    <div class="kpi"><div class="v">{counts['total']}</div><div class="l">Total Shots</div></div>
    <div class="kpi"><div class="v">{counts['approved']}</div><div class="l">Approved</div></div>
    <div class="kpi"><div class="v">{counts['ref2va']}</div><div class="l">Ref2VA</div></div>
    <div class="kpi"><div class="v">{counts['fl2va']}</div><div class="l">FL2VA</div></div>
    <div class="kpi"><div class="v">{counts['i2v_fallback']}</div><div class="l">I2V Fallback</div></div>
    <div class="kpi"><div class="v">{counts['passthrough']}</div><div class="l">Passthrough</div></div>
    <div class="kpi"><div class="v">{counts['fallback_recommended']}</div><div class="l">Fallback Rec</div></div>
    <div class="kpi"><div class="v">{counts['needs_human']}</div><div class="l">Needs Human</div></div>
  </div>
  {assembled_block}
  <div class="filters">
    <button class="active" onclick="filterCards('all', this)">All ({counts['total']})</button>
    <button onclick="filterCards('status:approved', this)">Approved ({counts['approved']})</button>
    <button onclick="filterCards('mode:ref2va', this)">Ref2VA ({counts['ref2va']})</button>
    <button onclick="filterCards('mode:fl2va', this)">FL2VA ({counts['fl2va']})</button>
    <button onclick="filterCards('mode:i2v_fallback', this)">I2V Fallback ({counts['i2v_fallback']})</button>
    <button onclick="filterCards('mode:passthrough', this)">Passthrough ({counts['passthrough']})</button>
    <button onclick="filterCards('status:fallback_recommended', this)">Fallback Rec ({counts['fallback_recommended']})</button>
    <button onclick="filterCards('status:needs_human', this)">Needs Human ({counts['needs_human']})</button>
  </div>
  <main class="grid">
    {''.join(cards_html)}
  </main>
<script>
function filterCards(rule, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.shot-card').forEach(card => {{
    if (rule === 'all') {{ card.style.display = 'flex'; return; }}
    const [k, v] = rule.split(':');
    card.style.display = card.dataset[k] === v ? 'flex' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def assemble_project(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    allow_unapproved: bool = False,
    build_master: bool = True,
    build_comparison: bool = False,
    comparison_layout: str = "540p",
    generate_html_report: bool = True,
) -> dict[str, Any]:
    """Assemble approved shots losslessly with zero-frame-drift verification, original audio mux, and HTML QA report."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)

    shots = plan.get("shots", [])
    if not shots:
        raise RuntimeError(f"No shots found in {paths.shot_plan_json}. Run `op-agent slice` first.")

    total_frames = int(plan["frames"])
    fps_str = str(plan["fps"])
    render_w = int(project_spec["render"]["width"])
    render_h = int(project_spec["render"]["height"])
    source_video = Path(project_spec["source_video"])
    source_info = project_spec.get("source_info", {})
    master_w = max(render_w, int(source_info.get("width", render_w)))
    master_h = max(render_h, int(source_info.get("height", render_h)))
    audio_master = Path(plan["audio_master"]) if plan.get("audio_master") else None

    # 1. Verify exact frame timeline contiguity (zero gap / zero overlap)
    cursor = 0
    for s in shots:
        if int(s["start_frame"]) != cursor:
            raise RuntimeError(
                f"Timeline gap/overlap at shot {s['id']}: expected start_frame={cursor}, got {s['start_frame']}"
            )
        expected_n = int(s["end_frame"]) - int(s["start_frame"])
        if expected_n != int(s["frames"]):
            raise RuntimeError(f"Shot {s['id']} frame count inconsistent: {s['frames']} != {expected_n}")
        cursor = int(s["end_frame"])
    if cursor != total_frames:
        raise RuntimeError(f"Timeline end mismatch: shots end at frame {cursor}, source has {total_frames} frames")

    # 2. Validate approval & resolve per-shot clips
    unapproved = [s["id"] for s in shots if s.get("status") != "approved" and s.get("mode") != "passthrough"]
    if unapproved and not allow_unapproved:
        raise RuntimeError(
            f"{len(unapproved)} shot(s) are not yet approved: {', '.join(unapproved[:15])}. "
            "Complete QA or pass --allow-unapproved for a partial preview assembly."
        )

    norm_dir = paths.output_dir / "_norm_segments"
    master_dir = paths.output_dir / "_master_segments"
    render_segments: list[Path] = []
    master_segments: list[Path] = []
    manifest_shots: list[dict[str, Any]] = []

    for s in shots:
        sid = str(s["id"])
        n = int(s["frames"])
        mode = str(s.get("mode", "ref2va"))
        start_f = int(s["start_frame"])
        end_f = int(s["end_frame"])
        used_fallback = False

        # Resolve render-res clip
        if mode == "passthrough":
            clip = Path(s.get("raw_clip_path") or (paths.shots_raw_dir / f"shot_{sid}.mp4"))
            if not clip.is_file():
                extract_shot_clip(cfg, source_video, clip, start_f, end_f, fps_str, width=render_w, height=render_h, crf=12)
        elif s.get("status") == "approved" and s.get("approved_video") and Path(s["approved_video"]).is_file():
            clip = Path(s["approved_video"])
            if s.get("approved_sha256"):
                actual_sha = sha256_file(clip)
                if actual_sha != s["approved_sha256"]:
                    raise RuntimeError(
                        f"SHA-256 mismatch on approved clip for shot {sid}: expected {s['approved_sha256']}, got {actual_sha}"
                    )
        else:
            # Partial preview fallback when --allow-unapproved
            used_fallback = True
            attempts = s.get("attempts", [])
            cand = Path(attempts[-1]["aligned_video_path"]) if attempts and attempts[-1].get("aligned_video_path") else None
            if cand and cand.is_file():
                clip = cand
            else:
                clip = Path(s.get("raw_clip_path") or (paths.shots_raw_dir / f"shot_{sid}.mp4"))
                if not clip.is_file():
                    extract_shot_clip(cfg, source_video, clip, start_f, end_f, fps_str, width=render_w, height=render_h, crf=12)

        norm_clip = _normalize_segment(
            cfg,
            clip,
            norm_dir / f"seg_{sid}.mp4",
            width=render_w,
            height=render_h,
            fps_str=fps_str,
            expected_frames=n,
            crf=12,
        )
        render_segments.append(norm_clip)

        # Resolve high-res master segment (keep passthrough & static_card native crispness)
        master_seg: Path | None = None
        if build_master:
            if mode == "passthrough":
                master_seg = master_dir / f"master_{sid}_passthrough.mp4"
                if not master_seg.is_file():
                    extract_shot_clip(cfg, source_video, master_seg, start_f, end_f, fps_str, width=master_w, height=master_h, crf=10)
            elif mode == "static_card" and s.get("static_card_image") and Path(s["static_card_image"]).is_file():
                master_seg = master_dir / f"master_{sid}_card.mp4"
                if not master_seg.is_file():
                    build_still_clip(cfg, Path(s["static_card_image"]), master_seg, n, fps_str, master_w, master_h, crf=10)
            else:
                master_seg = _normalize_segment(
                    cfg,
                    norm_clip,
                    master_dir / f"master_{sid}_ai.mp4",
                    width=master_w,
                    height=master_h,
                    fps_str=fps_str,
                    expected_frames=n,
                    crf=10,
                )
            master_segments.append(master_seg)

        manifest_shots.append(
            {
                "id": sid,
                "mode": mode,
                "status": s.get("status"),
                "start_frame": start_f,
                "end_frame": end_f,
                "frames": n,
                "clip_path": str(norm_clip),
                "clip_sha256": sha256_file(norm_clip),
                "master_segment_path": str(master_seg) if master_seg else "",
                "used_unapproved_fallback": used_fallback,
            }
        )

    # 3. Concatenate render-resolution assembled OP + mux original audio
    assembled_info = _concat_segments_and_mux(
        cfg,
        render_segments,
        video_only_out=paths.output_dir / "assembled_op_video_only.mp4",
        final_out=paths.output_dir / "assembled_op.mp4",
        audio_master=audio_master,
        expected_total_frames=total_frames,
        fps_str=fps_str,
        crf=12,
    )

    # 4. Optional high-res master (native source passthrough + lanczos AI shots)
    master_info: dict[str, Any] = {}
    if build_master and master_segments:
        master_info = _concat_segments_and_mux(
            cfg,
            master_segments,
            video_only_out=paths.output_dir / "upscale_master_video_only.mp4",
            final_out=paths.output_dir / f"upscale_master_{master_h}p.mp4",
            audio_master=audio_master,
            expected_total_frames=total_frames,
            fps_str=fps_str,
            crf=10,
        )

    # 5. Optional side-by-side comparison video
    comparison_path = ""
    if build_comparison:
        comp_out = paths.output_dir / "comparison_side_by_side.mp4"
        _build_side_by_side_comparison(
            cfg,
            source_video,
            Path(assembled_info["video_path"]),
            comp_out,
            fps_str=fps_str,
            layout=comparison_layout,
        )
        comparison_path = str(comp_out)

    manifest = {
        "schema": 2,
        "project_id": project_id,
        "assembled_at": utc_now_iso(),
        "allow_unapproved": allow_unapproved,
        "unapproved_count": len(unapproved),
        "total_frames": total_frames,
        "fps": fps_str,
        "assembled": assembled_info,
        "master_1080p": master_info,
        "comparison_video": comparison_path,
        "shots": manifest_shots,
    }
    manifest_path = write_json(paths.output_dir / "assembly_manifest.json", manifest)

    # 6. Static HTML QA summary report
    html_report_path = ""
    if generate_html_report:
        html_report_path = str(generate_static_qa_report(paths, project_spec, plan, manifest))

    return {
        "project_id": project_id,
        "total_frames": total_frames,
        "fps": fps_str,
        "unapproved_count": len(unapproved),
        "assembled": assembled_info,
        "master_1080p": master_info or None,
        "comparison_video": comparison_path or None,
        "qa_report_html": html_report_path or None,
        "manifest_path": str(manifest_path),
    }
