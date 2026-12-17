"""Headless cross-platform FFmpeg / Pillow media engine for slicing, H3 grid alignment, grids, and muxing."""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageStat

from .config import RuntimeConfig

logger = logging.getLogger("op_agent.ffmpeg")


@dataclass
class VideoInfo:
    path: str
    frames: int
    width: int
    height: int
    fps_str: str
    fps_fraction: Fraction
    duration: float
    has_audio: bool
    codec_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "fps": self.fps_str,
            "fps_float": float(self.fps_fraction),
            "duration": self.duration,
            "has_audio": self.has_audio,
            "codec_name": self.codec_name,
        }


def run_cmd(args: list[Any], *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [str(a) for a in args]
    logger.debug("Running command: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd[:6])}\n{proc.stderr[-3000:]}")
    return proc


def probe_video(cfg: RuntimeConfig, path: str | Path, *, count_frames: bool = False) -> VideoInfo:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Video file not found: {target}")
    cmd = [cfg.ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json"]
    if count_frames:
        cmd.append("-count_frames")
    cmd.append(str(target))
    data = json.loads(run_cmd(cmd).stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError(f"No video stream found in {target}")
    fps_str = v.get("r_frame_rate") or v.get("avg_frame_rate") or "24/1"
    fps_frac = Fraction(fps_str)
    raw_frames = v.get("nb_read_frames") or v.get("nb_frames")
    if raw_frames is None or str(raw_frames).upper() == "N/A":
        # Fallback: recount frames accurately
        if not count_frames:
            return probe_video(cfg, target, count_frames=True)
        dur = float(v.get("duration") or data.get("format", {}).get("duration") or 0.0)
        frames = max(1, round(dur * float(fps_frac)))
    else:
        frames = int(raw_frames)
    duration = float(v.get("duration") or data.get("format", {}).get("duration") or (frames / float(fps_frac)))
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return VideoInfo(
        path=str(target),
        frames=frames,
        width=int(v["width"]),
        height=int(v["height"]),
        fps_str=fps_str,
        fps_fraction=fps_frac,
        duration=duration,
        has_audio=has_audio,
        codec_name=str(v.get("codec_name") or ""),
    )


def snap_h3_frames(n: int, minimum: int = 56, maximum: int = 362) -> int:
    """Snap source frame count onto MiniMax H3's legal 17k + 5 latent frame grid."""
    if n <= 0:
        raise ValueError(f"Frame count must be positive, got {n}")
    snapped = max(minimum, 5 + math.ceil((n - 5) / 17) * 17)
    if snapped > maximum:
        raise ValueError(f"Shot length {n} snaps to {snapped} frames, exceeding H3 max ({maximum}). Split the shot.")
    return snapped


def validate_h3_grid(frames: int) -> None:
    if frames < 56 or frames > 362 or (frames - 5) % 17 != 0:
        raise ValueError(f"H3 length must satisfy 56 <= frames <= 362 and (frames - 5) % 17 == 0, got {frames}")


def uniform_frame_selection(target_frames: int, model_frames: int) -> list[int]:
    """Exact uniform frame index mapping from stretched H3 output back to source frame count."""
    if target_frames <= 0 or model_frames <= 0:
        raise ValueError("Frame counts must be positive")
    if target_frames == 1:
        return [0]
    return [math.floor(i * (model_frames - 1) / (target_frames - 1) + 0.5) for i in range(target_frames)]


def detect_scene_scores(cfg: RuntimeConfig, video_path: Path, fps_float: float) -> dict[int, float]:
    """Compute per-frame FFmpeg scene change scores."""
    proc = run_cmd(
        [
            cfg.ffmpeg_bin,
            "-hide_banner",
            "-i",
            video_path,
            "-vf",
            "scale=480:270,select=gte(scene\\,0),metadata=print",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    pairs = re.findall(
        r"frame:\d+\s+pts:\d+\s+pts_time:([0-9.]+).*?lavfi\.scene_score=([0-9.]+)",
        proc.stderr,
        re.S,
    )
    return {round(float(t) * fps_float): float(score) for t, score in pairs}


def _detect_cuts_scenedetect(video_path: Path, info: VideoInfo, threshold: float, min_gap_frames: int) -> list[int] | None:
    """Optional PySceneDetect backend when `scenedetect` is installed."""
    try:
        from scenedetect import ContentDetector, SceneManager, open_video  # type: ignore
    except Exception:
        return None
    try:
        video = open_video(str(video_path))
        manager = SceneManager()
        # Map FFmpeg 0..1 threshold (default 0.24) roughly to PySceneDetect ContentDetector threshold (~24-30)
        sd_thresh = max(12.0, min(60.0, threshold * 110.0))
        manager.add_detector(ContentDetector(threshold=sd_thresh, min_scene_len=max(1, min_gap_frames)))
        manager.detect_scenes(video, show_progress=False)
        scene_list = manager.get_scene_list()
        if not scene_list:
            return None
        cuts = sorted({0, *(int(start.get_frames()) for start, _ in scene_list if 0 < int(start.get_frames()) < info.frames), info.frames})
        return cuts
    except Exception as exc:
        logger.debug("PySceneDetect failed, falling back to FFmpeg scene detector: %s", exc)
        return None


def _frame_pair_mean_diff(cfg: RuntimeConfig, video_path: Path, frame_a: int, frame_b: int) -> float | None:
    """Compute mean absolute RGB difference (0..255) between two frame indices for flash-frame suppression."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        pa = Path(td) / "a.png"
        pb = Path(td) / "b.png"
        try:
            extract_frame_png(cfg, video_path, frame_a, pa)
            extract_frame_png(cfg, video_path, frame_b, pb)
            with Image.open(pa) as ia, Image.open(pb) as ib:
                a_small = ia.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
                b_small = ib.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
                diff = ImageChops.difference(a_small, b_small)
                stat = ImageStat.Stat(diff)
                return float(sum(stat.mean) / 3.0)
        except Exception:
            return None


def detect_scene_cuts(
    cfg: RuntimeConfig,
    video_path: Path,
    info: VideoInfo,
    *,
    threshold: float = 0.24,
    min_gap_frames: int = 5,
    filter_flashes: bool = True,
    use_scenedetect: bool = False,
) -> tuple[list[int], dict[int, float]]:
    """Detect shot cut frame indices using highest-score NMS, optional PySceneDetect, and flash-frame suppression."""
    scores = detect_scene_scores(cfg, video_path, float(info.fps_fraction))

    if use_scenedetect:
        sd_cuts = _detect_cuts_scenedetect(video_path, info, threshold, min_gap_frames)
        if sd_cuts is not None:
            return sd_cuts, scores

    candidates = sorted((f for f, sc in scores.items() if 0 < f < info.frames and sc >= threshold), key=lambda f: -scores[f])
    selected: list[int] = []
    for frame in candidates:
        if frame <= min_gap_frames - 1 or frame >= info.frames - (min_gap_frames - 1):
            continue
        if any(abs(frame - other) < min_gap_frames for other in selected):
            continue
        # Suppress 1-2 frame strobe/flash spikes inside a continuous shot
        if filter_flashes:
            next_spike = max(scores.get(frame + 1, 0.0), scores.get(frame + 2, 0.0))
            if next_spike >= threshold * 0.85 and frame >= 2 and frame + 3 < info.frames:
                mean_diff = _frame_pair_mean_diff(cfg, video_path, frame - 1, frame + 2)
                if mean_diff is not None and mean_diff < 12.0:
                    logger.info("Suppressed flash-frame false cut at frame %d (diff=%.2f)", frame, mean_diff)
                    continue
        selected.append(frame)
    cuts = sorted({0, *selected, info.frames})
    return cuts, scores


def split_long_intervals(
    cuts: list[int],
    scores: dict[int, float],
    *,
    max_frames: int = 362,
    min_shot_frames: int = 12,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Automatically split any shot exceeding H3's max frame ceiling (`362f`) at secondary scene peaks or evenly."""
    final_cuts: list[int] = [cuts[0]]
    split_records: list[dict[str, Any]] = []

    for start, end in zip(cuts, cuts[1:]):
        cur_start = start
        if end - cur_start <= max_frames:
            final_cuts.append(end)
            continue

        orig_span = end - start
        inserted: list[int] = []
        while end - cur_start > max_frames:
            remaining = end - cur_start
            parts = math.ceil(remaining / max_frames)
            ideal = cur_start + round(remaining / parts)
            # Keep left chunk <= max_frames and >= min_shot_frames, and leave room for remaining chunks
            lo = max(cur_start + min_shot_frames, end - (parts - 1) * max_frames)
            hi = min(cur_start + max_frames, end - min_shot_frames)
            if lo > hi:
                split_pt = min(cur_start + max_frames, end - 1)
            else:
                radius = min(48, max(8, remaining // (parts * 3)))
                win_lo = max(lo, ideal - radius)
                win_hi = min(hi, ideal + radius)
                best_f = max(range(win_lo, win_hi + 1), key=lambda f: (scores.get(f, 0.0), -abs(f - ideal)))
                split_pt = best_f if scores.get(best_f, 0.0) >= 0.08 else max(lo, min(hi, ideal))
            final_cuts.append(split_pt)
            inserted.append(split_pt)
            cur_start = split_pt
        final_cuts.append(end)
        split_records.append(
            {
                "original_interval": [start, end],
                "original_frames": orig_span,
                "inserted_cuts": inserted,
                "reason": f"exceeded_h3_max_{max_frames}f",
            }
        )

    return sorted(set(final_cuts)), split_records


def build_cut_boundary_strips(
    cfg: RuntimeConfig,
    source_video: Path,
    cuts: list[int],
    out_dir: Path,
    *,
    total_frames: int,
    scores: dict[int, float] | None = None,
    per_page: int = 8,
    thumb_w: int = 240,
    thumb_h: int = 135,
) -> list[Path]:
    """Export before/after cut boundary verification strips (`c-2, c-1 | c, c+1`) for fast Host Agent pruning."""
    internal_cuts = [c for c in cuts if 0 < c < total_frames]
    if not internal_cuts:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    needed_frames: set[int] = set()
    for c in internal_cuts:
        for offset in (-2, -1, 0, 1):
            needed_frames.add(max(0, min(total_frames - 1, c + offset)))

    tmp_dir = out_dir / ".tmp_boundaries"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = extract_keyframes_at_indices(cfg, source_video, sorted(needed_frames), tmp_dir, prefix="bf")
    by_idx = dict(zip(sorted(needed_frames), frame_paths))

    font = _load_pil_font(cfg, 14)
    small = _load_pil_font(cfg, 12)
    pages: list[Path] = []
    pad = 8
    divider_w = 8
    row_header_h = 22
    row_h = row_header_h + thumb_h + pad
    canvas_w = pad * 5 + thumb_w * 4 + divider_w

    for page_idx in range((len(internal_cuts) + per_page - 1) // per_page):
        chunk = internal_cuts[page_idx * per_page : (page_idx + 1) * per_page]
        canvas_h = pad + len(chunk) * row_h
        canvas = Image.new("RGB", (canvas_w, canvas_h), "#141821")
        draw = ImageDraw.Draw(canvas)
        for row_i, c in enumerate(chunk):
            y0 = pad + row_i * row_h
            sc_txt = f" | score={scores[c]:.3f}" if scores and c in scores else ""
            draw.text((pad, y0 + 2), f"CUT @ frame {c}{sc_txt}   (LEFT: c-2, c-1  |  RIGHT: c, c+1)", fill="#ffd580", font=font)
            y_img = y0 + row_header_h
            offsets = (-2, -1, 0, 1)
            for pos, off in enumerate(offsets):
                fidx = max(0, min(total_frames - 1, c + off))
                x = pad + pos * (thumb_w + pad) + (divider_w if pos >= 2 else 0)
                fp = by_idx.get(fidx)
                if fp and fp.is_file():
                    with Image.open(fp) as im:
                        tile = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                        canvas.paste(tile, (x, y_img))
                draw.rectangle((x, y_img, x + 64, y_img + 18), fill="#000000")
                draw.text((x + 4, y_img + 2), f"f={fidx}", fill="#8fe0ff" if off >= 0 else "#ffb380", font=small)
            div_x = pad + 2 * (thumb_w + pad)
            draw.rectangle((div_x - 2, y_img, div_x + divider_w - 4, y_img + thumb_h), fill="#ff5566")

        page_path = out_dir / f"cut_boundaries_page_{page_idx + 1:02d}.jpg"
        canvas.save(page_path, quality=90)
        pages.append(page_path)

    for fp in frame_paths:
        fp.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return pages


def align_merged_cut_selection(
    cfg: RuntimeConfig,
    raw_h3_video: Path,
    segment_counts: list[int],
    planned_model_cuts: list[int],
    total_model_frames: int,
    *,
    search_back: int = 6,
    search_forward: int = 5,
) -> tuple[list[int], list[int], dict[int, float]]:
    """Re-locate hard cuts that drifted by a few frames inside a merged H3 generation."""
    scores = detect_scene_scores(cfg, raw_h3_video, 24.0)
    detected_cuts: list[int] = []
    for planned in planned_model_cuts:
        lo = max(1, planned - search_back)
        hi = min(total_model_frames - 1, planned + search_forward)
        best = max(range(lo, hi + 1), key=lambda k: scores.get(k, 0.0))
        detected_cuts.append(best)
    bounds = [0, *detected_cuts, total_model_frames]
    chosen: list[int] = []
    for n, lo, hi in zip(segment_counts, bounds, bounds[1:]):
        span = max(1, hi - 1 - lo)
        if n == 1:
            chosen.append(lo)
        else:
            chosen.extend(lo + math.floor(i * span / (n - 1) + 0.5) for i in range(n))
    return chosen, detected_cuts, scores


def extract_shot_clip(
    cfg: RuntimeConfig,
    source: Path,
    out_path: Path,
    start_frame: int,
    end_frame: int,
    fps_str: str,
    *,
    width: int | None = None,
    height: int | None = None,
    crf: int = 12,
) -> VideoInfo:
    """Trim exact frame interval [start_frame, end_frame) preserving exact fractional fps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = end_frame - start_frame
    fps_frac = Fraction(fps_str)
    vf_parts = [
        f"trim=start_frame={start_frame}:end_frame={end_frame}",
        f"setpts=N*{fps_frac.denominator}/({fps_frac.numerator}*TB)",
    ]
    if width and height:
        vf_parts.append(f"scale={width}:{height}:flags=lanczos")
    vf_parts.append("setsar=1")
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-vf",
            ",".join(vf_parts),
            "-frames:v",
            n,
            "-r",
            fps_str,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
    )
    info = probe_video(cfg, out_path)
    if info.frames != n:
        raise RuntimeError(f"Trimmed clip frame count mismatch: expected {n}, got {info.frames} ({out_path})")
    return info


def stretch_for_h3(
    cfg: RuntimeConfig,
    source: Path,
    out_path: Path,
    start_frame: int,
    end_frame: int,
    model_frames: int,
    width: int,
    height: int,
) -> VideoInfo:
    """Uniformly stretch source interval [start_frame, end_frame) onto H3's 24fps 17k+5 model frame grid."""
    validate_h3_grid(model_frames)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = end_frame - start_frame
    denom = max(1, n - 1)
    vf = (
        f"trim=start_frame={start_frame}:end_frame={end_frame},"
        f"setpts=N*{model_frames - 1}/({denom}*24*TB),fps=24,"
        f"scale={width}:{height}:flags=lanczos,setsar=1,"
        f"tpad=stop_mode=clone:stop_duration=0.2"
    )
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-vf",
            vf,
            "-frames:v",
            model_frames,
            "-r",
            "24",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
    )
    info = probe_video(cfg, out_path)
    if (info.frames, info.width, info.height) != (model_frames, width, height):
        raise RuntimeError(
            f"Stretched H3 reference mismatch: expected ({model_frames}, {width}, {height}), "
            f"got ({info.frames}, {info.width}, {info.height})"
        )
    return info


def recover_h3_frames(
    cfg: RuntimeConfig,
    raw_h3_video: Path,
    out_path: Path,
    selection: list[int],
    fps_str: str,
    *,
    width: int | None = None,
    height: int | None = None,
    crf: int = 12,
) -> VideoInfo:
    """Sample exact selected frame indices from H3 output and restore exact source fractional fps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_frac = Fraction(fps_str)
    choose = "+".join(f"eq(n\\,{idx})" for idx in selection)
    vf_parts = [
        f"select={choose}",
        f"setpts=N*{fps_frac.denominator}/({fps_frac.numerator}*TB)",
    ]
    if width and height:
        vf_parts.append(f"scale={width}:{height}:flags=lanczos")
    vf_parts.append("setsar=1")
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            raw_h3_video,
            "-vf",
            ",".join(vf_parts),
            "-frames:v",
            len(selection),
            "-r",
            fps_str,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
    )
    info = probe_video(cfg, out_path)
    if info.frames != len(selection):
        raise RuntimeError(f"Recovered frame count mismatch: expected {len(selection)}, got {info.frames}")
    return info


def build_still_clip(
    cfg: RuntimeConfig,
    image_path: Path,
    out_path: Path,
    frames: int,
    fps_str: str,
    width: int,
    height: int,
    *,
    crf: int = 12,
) -> VideoInfo:
    """Encode a static card PNG into an exact frame-count video clip at source fractional fps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_frac = Fraction(fps_str)
    vf = f"scale={width}:{height}:flags=lanczos,setsar=1,setpts=N*{fps_frac.denominator}/({fps_frac.numerator}*TB)"
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            image_path,
            "-vf",
            vf,
            "-frames:v",
            frames,
            "-r",
            fps_str,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
    )
    info = probe_video(cfg, out_path)
    if info.frames != frames:
        raise RuntimeError(f"Still clip frame mismatch: expected {frames}, got {info.frames}")
    return info


def apply_tail_dissolve(
    cfg: RuntimeConfig,
    generated_head: Path,
    source_clip: Path,
    out_path: Path,
    *,
    total_frames: int,
    dissolve_start: int,
    dissolve_end: int,
    source_from: int,
    fps_str: str,
    work_dir: Path,
) -> VideoInfo:
    """Generalizes 041_043's tail cross-dissolve from generated I2V head back into original source frames."""
    fps_float = float(Fraction(fps_str))
    fps_frac = Fraction(fps_str)
    held = dissolve_end - dissolve_start
    if held <= 0 or source_from >= total_frames:
        raise ValueError("Invalid dissolve parameters")
    tail_clip = work_dir / "dissolve_source_tail.mp4"
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            source_clip,
            "-vf",
            (
                f"trim=start_frame={source_from}:end_frame={total_frames},"
                f"setpts=N/(24*TB),loop=loop={held}:size=1:start=0,"
                f"setpts=N*{fps_frac.denominator}/({fps_frac.numerator}*TB)"
            ),
            "-r",
            fps_str,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            tail_clip,
        ]
    )
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            generated_head,
            "-i",
            tail_clip,
            "-filter_complex",
            f"[0:v][1:v]xfade=transition=fade:duration={held / fps_float:.6f}:offset={dissolve_start / fps_float:.6f},setsar=1",
            "-frames:v",
            total_frames,
            "-r",
            fps_str,
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
    )
    info = probe_video(cfg, out_path)
    if info.frames != total_frames:
        raise RuntimeError(f"Dissolve output frame mismatch: expected {total_frames}, got {info.frames}")
    return info


def probe_audio_codec(cfg: RuntimeConfig, path: str | Path) -> str | None:
    """Return the first audio stream's codec_name via ffprobe, or None if no audio stream exists."""
    cmd = [
        cfg.ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = run_cmd(cmd)
    codec = proc.stdout.strip().splitlines()[0].strip().lower() if proc.stdout.strip() else ""
    return codec or None


def extract_audio_master(cfg: RuntimeConfig, source: Path, audio_out: Path, duration: float) -> Path | None:
    """Extract bit-exact audio master preferring lossless stream copy (zero generational re-encoding)."""
    info = probe_video(cfg, source)
    if not info.has_audio:
        return None
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    codec = probe_audio_codec(cfg, source) or ""
    mp4_copy_codecs = {"aac", "alac", "mp3", "ac3", "eac3", "opus"}
    lossless_codecs = {"flac", "wavpack", "truehd"}

    if codec in mp4_copy_codecs:
        try:
            run_cmd(
                [
                    cfg.ffmpeg_bin,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    source,
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-t",
                    f"{duration:.9f}",
                    "-c:a",
                    "copy",
                    audio_out,
                ]
            )
            return audio_out
        except RuntimeError as exc:
            logger.warning("Lossless audio stream copy failed for codec=%s (%s); trying fallback", codec, exc)

    if codec in lossless_codecs or codec.startswith("pcm_"):
        try:
            run_cmd(
                [
                    cfg.ffmpeg_bin,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    source,
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-t",
                    f"{duration:.9f}",
                    "-c:a",
                    "alac",
                    audio_out,
                ]
            )
            return audio_out
        except RuntimeError as exc:
            logger.warning("ALAC lossless audio transcode failed (%s); falling back to high-bitrate AAC", exc)

    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-vn",
            "-t",
            f"{duration:.9f}",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            audio_out,
        ]
    )
    return audio_out


def audio_stream_sha256(cfg: RuntimeConfig, media_path: Path) -> str:
    return run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-i",
            media_path,
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
    ).stdout.strip()


def mux_shot_audio(
    cfg: RuntimeConfig,
    video_path: Path,
    audio_master: Path,
    out_path: Path,
    start_seconds: float,
    end_seconds: float,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.01, end_seconds - start_seconds)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            video_path,
            "-i",
            audio_master,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            f"atrim=start={start_seconds:.12f}:end={end_seconds:.12f},asetpts=PTS-STARTPTS",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{dur:.9f}",
            "-movflags",
            "+faststart",
            out_path,
        ]
    )
    return out_path


def extract_frame_png(cfg: RuntimeConfig, video_path: Path, frame_index: int, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            cfg.ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            video_path,
            "-vf",
            f"select=eq(n\\,{frame_index})",
            "-frames:v",
            "1",
            "-vsync",
            "0",
            out_png,
        ]
    )
    if not out_png.is_file():
        raise RuntimeError(f"Failed to extract frame {frame_index} from {video_path}")
    return out_png


def extract_keyframes_at_indices(
    cfg: RuntimeConfig,
    video_path: Path,
    indices: list[int],
    out_dir: Path,
    prefix: str = "kf",
) -> list[Path]:
    """Extract arbitrary frame indices from `video_path` cleanly in one pass (with safe fallback)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unique_sorted = sorted(set(max(0, int(i)) for i in indices))
    if not unique_sorted:
        return []

    paths: list[Path] = []
    # For small lists (<= 8 frames) or very long select chains, per-frame or single-pass select is fast
    if len(unique_sorted) <= 24:
        expr = "+".join(f"eq(n\\,{idx})" for idx in unique_sorted)
        pattern = out_dir / f"{prefix}_seq_%04d.png"
        try:
            run_cmd(
                [
                    cfg.ffmpeg_bin,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    video_path,
                    "-vf",
                    f"select={expr}",
                    "-vsync",
                    "0",
                    "-frames:v",
                    len(unique_sorted),
                    pattern,
                ]
            )
            extracted = sorted(out_dir.glob(f"{prefix}_seq_*.png"))
            if len(extracted) == len(unique_sorted):
                idx_to_path: dict[int, Path] = {}
                for idx, tmp_p in zip(unique_sorted, extracted):
                    dst = out_dir / f"{prefix}_{idx:05d}.png"
                    if tmp_p.resolve() != dst.resolve():
                        tmp_p.replace(dst)
                    idx_to_path[idx] = dst
                return [idx_to_path[i] for i in indices]
        except Exception as exc:
            logger.debug("Batch keyframe select fell back to per-frame extraction: %s", exc)

    idx_to_path = {}
    for idx in unique_sorted:
        dst = out_dir / f"{prefix}_{idx:05d}.png"
        extract_frame_png(cfg, video_path, idx, dst)
        idx_to_path[idx] = dst
    for i in indices:
        paths.append(idx_to_path[max(0, int(i))])
    return paths


def extract_clear_frame(
    cfg: RuntimeConfig,
    clip_path: Path,
    out_png: Path,
    *,
    which: str = "first",  # first | last
    window: int = 5,
) -> tuple[Path, int]:
    """Extract the sharpest non-black frame near the start or end of a shot for FL2VA / I2V keyframe redraws."""
    info = probe_video(cfg, clip_path)
    total = max(1, info.frames)
    w = min(max(1, window), total)
    candidates = list(range(0, w)) if which == "first" else list(range(total - w, total))
    tmp_dir = out_png.parent / f".tmp_clear_{which}"
    frames = extract_keyframes_at_indices(cfg, clip_path, candidates, tmp_dir, prefix="cand")

    best_idx = candidates[0] if which == "first" else candidates[-1]
    best_path = frames[0] if which == "first" else frames[-1]
    best_score = -1.0

    for idx, fpath in zip(candidates, frames):
        with Image.open(fpath) as im:
            gray = im.convert("L")
            luma_mean = float(ImageStat.Stat(gray).mean[0])
            edge_std = float(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).stddev[0])
            # Heavily penalize near-black fade frames; prefer crisp edges
            score = edge_std * (1.0 if luma_mean >= 18.0 else 0.15)
            if score > best_score:
                best_score = score
                best_idx = idx
                best_path = fpath

    out_png.parent.mkdir(parents=True, exist_ok=True)
    best_path.replace(out_png)
    for f in frames:
        if f.exists() and f.resolve() != out_png.resolve():
            f.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return out_png, best_idx


def compute_adaptive_sample_indices(
    total_frames: int,
    *,
    internal_cuts: list[int] | None = None,
) -> list[int]:
    """Choose adaptive QA inspection frame indices (3 for short shots, 4-6 for longer or merged multi-shot units)."""
    n = max(1, int(total_frames))
    last = n - 1
    if internal_cuts:
        bounds = [0, *(c for c in internal_cuts if 0 < c < n), n]
        pts: list[int] = []
        for lo, hi in zip(bounds, bounds[1:]):
            span = max(1, hi - lo)
            pts.append(lo + span // 3)
            if span >= 12:
                pts.append(min(hi - 1, lo + (2 * span) // 3))
        dedup = sorted(set(max(0, min(last, p)) for p in pts))
        if len(dedup) > 6:
            step = (len(dedup) - 1) / 5.0
            dedup = [dedup[round(i * step)] for i in range(6)]
        return dedup or [0, last // 2, last]

    if n <= 24:
        return [0, last // 2, last]
    if n <= 90:
        return sorted(set([0, round(last * 0.33), round(last * 0.67), last]))
    return sorted(set([0, round(last * 0.2), round(last * 0.4), round(last * 0.6), round(last * 0.8), last]))


def compute_clip_ssim(
    cfg: RuntimeConfig,
    source_clip: Path,
    rendered_clip: Path,
) -> dict[str, Any]:
    """Compute per-frame SSIM between source and rendered clips to flag unreplaced copy-through outputs."""
    src_info = probe_video(cfg, source_clip)
    ren_info = probe_video(cfg, rendered_clip)
    fc = (
        f"[0:v]scale={src_info.width}:{src_info.height}:flags=bicubic,setsar=1,setpts=PTS-STARTPTS[ren];"
        f"[1:v]setsar=1,setpts=PTS-STARTPTS[src];"
        f"[ren][src]ssim=stats_file=-"
    )
    proc = run_cmd(
        [
            cfg.ffmpeg_bin,
            "-hide_banner",
            "-i",
            rendered_clip,
            "-i",
            source_clip,
            "-filter_complex",
            fc,
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    frame_scores = [float(m) for m in re.findall(r"All:([0-9.]+)", proc.stdout)]
    if not frame_scores:
        summary_match = re.search(r"All:([0-9.]+)", proc.stderr)
        if summary_match:
            frame_scores = [float(summary_match.group(1))]
    if not frame_scores:
        return {
            "ssim_mean": None,
            "ssim_min": None,
            "ssim_max": None,
            "copy_risk": False,
            "frame_count_match": src_info.frames == ren_info.frames,
        }
    mean_v = sum(frame_scores) / len(frame_scores)
    return {
        "ssim_mean": round(mean_v, 4),
        "ssim_min": round(min(frame_scores), 4),
        "ssim_max": round(max(frame_scores), 4),
        "copy_risk": bool(mean_v >= 0.90),
        "frame_count_match": src_info.frames == ren_info.frames,
    }


def compute_black_frame_ratio(cfg: RuntimeConfig, clip_path: Path) -> dict[str, Any]:
    """Detect accidentally dark/black rendered frames via FFmpeg signalstats YAVG."""
    proc = run_cmd(
        [
            cfg.ffmpeg_bin,
            "-hide_banner",
            "-i",
            clip_path,
            "-vf",
            "scale=160:90,signalstats,metadata=print:key=lavfi.signalstats.YAVG",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    yavgs = [float(m) for m in re.findall(r"lavfi\.signalstats\.YAVG=([0-9.]+)", proc.stderr)]
    if not yavgs:
        return {"black_frame_ratio": 0.0, "min_yavg": None}
    black_count = sum(1 for y in yavgs if y < 17.5)
    return {
        "black_frame_ratio": round(black_count / len(yavgs), 4),
        "min_yavg": round(min(yavgs), 2),
    }


def extract_three_keyframes(cfg: RuntimeConfig, clip_path: Path, out_dir: Path, prefix: str = "kf") -> list[Path]:
    """Extract first, middle, and last frame PNGs from a shot clip."""
    info = probe_video(cfg, clip_path)
    indices = [0, max(0, (info.frames - 1) // 2), max(0, info.frames - 1)]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for tag, idx in zip(("start", "mid", "end"), indices):
        png = out_dir / f"{prefix}_{tag}.png"
        extract_frame_png(cfg, clip_path, idx, png)
        paths.append(png)
    return paths


def _load_pil_font(cfg: RuntimeConfig, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if cfg.font_path:
        try:
            return ImageFont.truetype(cfg.font_path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def build_shot_contact_sheet(
    cfg: RuntimeConfig,
    clip_path: Path,
    out_path: Path,
    *,
    shot_id: str,
    start_frame: int,
    end_frame: int,
    start_seconds: float,
    end_seconds: float,
    thumb_width: int = 384,
    thumb_height: int = 216,
) -> Path:
    """Generate a compact 3-frame (start / mid / end) horizontal contact sheet for low-token Agent VLM inspection."""
    tmp_dir = out_path.parent / f".tmp_{shot_id}"
    frames = extract_three_keyframes(cfg, clip_path, tmp_dir, prefix=shot_id)
    header_h = 34
    pad = 8
    canvas_w = thumb_width * 3 + pad * 4
    canvas_h = header_h + thumb_height + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#181c24")
    draw = ImageDraw.Draw(canvas)
    font = _load_pil_font(cfg, 16)
    small = _load_pil_font(cfg, 13)

    title = f"Shot {shot_id} | frames {start_frame}..{end_frame} ({end_frame - start_frame}f) | {start_seconds:.2f}s - {end_seconds:.2f}s"
    draw.text((pad, 8), title, fill="#eef3ff", font=font)

    labels = ("START", "MIDDLE", "END")
    for idx, (frame_path, label) in enumerate(zip(frames, labels)):
        with Image.open(frame_path) as im:
            resized = im.convert("RGB").resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        x = pad + idx * (thumb_width + pad)
        y = header_h + pad
        canvas.paste(resized, (x, y))
        draw.rectangle((x, y, x + 76, y + 20), fill="#000000")
        draw.text((x + 6, y + 3), label, fill="#8fe0ff", font=small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    for f in frames:
        f.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return out_path


def build_overview_contact_sheets(
    cfg: RuntimeConfig,
    shots_meta: list[dict[str, Any]],
    out_dir: Path,
    *,
    cols: int = 4,
    rows: int = 5,
    thumb_width: int = 360,
    thumb_height: int = 202,
) -> list[Path]:
    """Generate paginated overview grids (middle frame per shot) for fast whole-OP cast scanning."""
    per_page = cols * rows
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _load_pil_font(cfg, 14)
    pages: list[Path] = []
    label_h = 24
    cell_h = thumb_height + label_h
    for page_idx in range((len(shots_meta) + per_page - 1) // per_page):
        chunk = shots_meta[page_idx * per_page : (page_idx + 1) * per_page]
        sheet = Image.new("RGB", (cols * thumb_width, rows * cell_h), "#161920")
        draw = ImageDraw.Draw(sheet)
        for local_idx, item in enumerate(chunk):
            x = (local_idx % cols) * thumb_width
            y = (local_idx // cols) * cell_h
            cs_path = Path(item["contact_sheet_path"])
            if cs_path.is_file():
                with Image.open(cs_path) as cs_im:
                    # Crop the MIDDLE frame panel from the 3-frame contact sheet
                    w, h = cs_im.size
                    mid_box = (w // 3, 34, (2 * w) // 3, h - 8)
                    tile = cs_im.crop(mid_box).resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
                    sheet.paste(tile, (x, y))
            caption = f"{item['id']}  {item['start_seconds']:.2f}-{item['end_seconds']:.2f}s  ({item['frames']}f)"
            draw.text((x + 6, y + thumb_height + 4), caption, fill="#ffffff", font=font)
        page_path = out_dir / f"overview_page_{page_idx + 1:02d}.jpg"
        sheet.save(page_path, quality=90)
        pages.append(page_path)
    return pages


def build_qa_comparison_grid(
    cfg: RuntimeConfig,
    *,
    shot_id: str,
    attempt_no: int,
    mode: str,
    source_clip: Path,
    rendered_clip: Path,
    ref_images: list[tuple[str, Path]],  # list of (label e.g. "<Picture 1> deepseek@school", path)
    out_path: Path,
    thumb_w: int = 384,
    thumb_h: int = 216,
    internal_cuts: list[int] | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Build an adaptive 3-row QA inspection grid:
    Row 1: Source clip keyframes (adaptive 3-6 frames, covering every sub-shot in merged units)
    Row 2: Bound AI girl reference portrait(s)
    Row 3: Rendered clip keyframes (aligned indices)
    """
    src_info = probe_video(cfg, source_clip)
    ren_info = probe_video(cfg, rendered_clip)
    indices = compute_adaptive_sample_indices(src_info.frames, internal_cuts=internal_cuts)
    ren_indices = [min(max(0, ren_info.frames - 1), idx) for idx in indices]

    n_cols = len(indices)
    if n_cols >= 5 and thumb_w > 288:
        scale_ratio = 288 / thumb_w
        thumb_w = 288
        thumb_h = max(120, round(thumb_h * scale_ratio))

    tmp_dir = out_path.parent / f".tmp_qa_{shot_id}_{attempt_no}"
    src_frames = extract_keyframes_at_indices(cfg, source_clip, indices, tmp_dir, prefix="src")
    ren_frames = extract_keyframes_at_indices(cfg, rendered_clip, ren_indices, tmp_dir, prefix="ren")

    pad = 10
    header_h = 54 if metrics else 40
    row_label_h = 24
    ref_row_h = 260 if ref_images else 64
    canvas_w = thumb_w * n_cols + pad * (n_cols + 1)
    canvas_h = header_h + (row_label_h + thumb_h + pad) * 2 + (row_label_h + ref_row_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), "#12151c")
    draw = ImageDraw.Draw(canvas)
    title_font = _load_pil_font(cfg, 18)
    label_font = _load_pil_font(cfg, 14)
    small_font = _load_pil_font(cfg, 12)

    draw.text(
        (pad, 8),
        f"QA GRID | Shot {shot_id} | Attempt #{attempt_no} | Mode: {mode} | Samples: {n_cols}f | Cast: {', '.join(lbl for lbl, _ in ref_images) or 'none'}",
        fill="#f2f6ff",
        font=title_font,
    )
    if metrics:
        ssim_m = metrics.get("ssim_mean")
        ssim_min = metrics.get("ssim_min")
        black_r = metrics.get("black_frame_ratio")
        copy_flag = " [COPY RISK!]" if metrics.get("copy_risk") else ""
        metric_line = (
            f"Pre-check: SSIM mean={ssim_m if ssim_m is not None else 'n/a'} "
            f"min={ssim_min if ssim_min is not None else 'n/a'}{copy_flag} | "
            f"black_ratio={black_r if black_r is not None else 'n/a'}"
        )
        draw.text((pad, 32), metric_line, fill="#ff8f8f" if metrics.get("copy_risk") else "#9de0ff", font=label_font)

    y = header_h
    # Row 1: Source clip
    draw.text((pad, y + 3), f"ROW 1: SOURCE ANIME KEYFRAMES ({n_cols} adaptive frames)", fill="#ffd27f", font=label_font)
    y += row_label_h
    for idx, (fidx, fpath) in enumerate(zip(indices, src_frames)):
        x = pad + idx * (thumb_w + pad)
        with Image.open(fpath) as im:
            tile = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y))
        draw.rectangle((x, y, x + 56, y + 18), fill="#000000")
        draw.text((x + 4, y + 2), f"f={fidx}", fill="#ffd27f", font=small_font)
    y += thumb_h + pad

    # Row 2: Reference portraits
    draw.text((pad, y + 3), "ROW 2: BOUND AI GIRL REFERENCES", fill="#8ef0b5", font=label_font)
    y += row_label_h
    if ref_images:
        slot_w = max(120, (canvas_w - pad * (len(ref_images) + 1)) // len(ref_images))
        for idx, (lbl, rpath) in enumerate(ref_images):
            rx = pad + idx * (slot_w + pad)
            if rpath.is_file():
                with Image.open(rpath) as rim:
                    rim_rgb = rim.convert("RGB")
                    scale = min(slot_w / rim_rgb.width, (ref_row_h - 22) / rim_rgb.height)
                    nw, nh = max(1, int(rim_rgb.width * scale)), max(1, int(rim_rgb.height * scale))
                    resized = rim_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                    ox = rx + (slot_w - nw) // 2
                    canvas.paste(resized, (ox, y))
            draw.text((rx + 4, y + ref_row_h - 19), lbl[:38], fill="#d7e4ff", font=label_font)
    else:
        draw.text((pad, y + 18), "(No character reference portraits bound — text-only or passthrough shot)", fill="#9aa7bd", font=label_font)
    y += ref_row_h + pad

    # Row 3: Rendered clip
    draw.text((pad, y + 3), f"ROW 3: RENDERED OUTPUT KEYFRAMES ({n_cols} adaptive frames)", fill="#7fd4ff", font=label_font)
    y += row_label_h
    for idx, (fidx, fpath) in enumerate(zip(ren_indices, ren_frames)):
        x = pad + idx * (thumb_w + pad)
        with Image.open(fpath) as im:
            tile = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y))
        draw.rectangle((x, y, x + 56, y + 18), fill="#000000")
        draw.text((x + 4, y + 2), f"f={fidx}", fill="#7fd4ff", font=small_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    for f in (*src_frames, *ren_frames):
        f.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return out_path
