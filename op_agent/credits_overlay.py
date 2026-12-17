"""Post-upscale vector staff credit overlay compositor (zero-garble alternative to video-diffusion text)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageFont

from .config import ProjectPaths, RuntimeConfig
from .ffmpeg_utils import audio_stream_sha256, probe_video, run_cmd
from .models import CreditReplacement
from .utils import read_json, read_yaml, sha256_file, utc_now_iso, write_json

logger = logging.getLogger("op_agent.credits_overlay")

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text))


def _load_font(cfg: RuntimeConfig, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if cfg.font_path and Path(cfg.font_path).is_file():
        try:
            return ImageFont.truetype(cfg.font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _parse_rgba(color_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    try:
        rgb = ImageColor.getrgb(color_str)
        if len(rgb) == 4:
            return rgb  # type: ignore[return-value]
        return (rgb[0], rgb[1], rgb[2], alpha)
    except ValueError:
        return (255, 255, 255, alpha)


def _resolve_anchor_ratios(credit: CreditReplacement, orientation: str) -> tuple[float, float, str, str]:
    """Return `(x_ratio, y_ratio, h_align, v_align)` from explicit ratios or semantic `position_hint`."""
    hint = (credit.position_hint or "").lower()
    if credit.x_ratio is not None and credit.y_ratio is not None:
        return float(credit.x_ratio), float(credit.y_ratio), "center", "center"

    # Horizontal position
    if "left" in hint:
        x_ratio, h_align = 0.06, "left"
    elif "right" in hint:
        x_ratio, h_align = 0.94, "right"
    elif "center" in hint or "middle" in hint:
        x_ratio, h_align = 0.50, "center"
    else:
        if orientation.startswith("vertical"):
            x_ratio, h_align = 0.90, "right"
        else:
            x_ratio, h_align = 0.08, "left"

    # Vertical position
    if "top" in hint or "upper" in hint:
        y_ratio, v_align = 0.10, "top"
    elif "bottom" in hint or "lower" in hint:
        y_ratio, v_align = 0.88, "bottom"
    elif "center" in hint or "middle" in hint:
        y_ratio, v_align = 0.50, "center"
    else:
        if orientation.startswith("vertical"):
            y_ratio, v_align = 0.14, "top"
        else:
            y_ratio, v_align = 0.86, "bottom"

    if credit.x_ratio is not None:
        x_ratio = float(credit.x_ratio)
    if credit.y_ratio is not None:
        y_ratio = float(credit.y_ratio)
    return x_ratio, y_ratio, h_align, v_align


def _effective_orientation(credit: CreditReplacement) -> str:
    orient = (credit.orientation or "auto").strip().lower()
    if orient in ("horizontal", "vertical_upright", "vertical_cw90"):
        return orient
    hint = (credit.position_hint or "").lower()
    text = f"{credit.role} {credit.replacement_text}".strip()
    if "vertical" in hint or "column" in hint:
        return "vertical_upright" if _has_cjk(text) else "vertical_cw90"
    if "horizontal" in hint or "bottom" in hint or "top" in hint:
        return "horizontal"
    return "horizontal"


def _render_horizontal_block(
    cfg: RuntimeConfig,
    role: str,
    lines: list[str],
    *,
    main_size: int,
    role_size: int,
    fill_rgba: tuple[int, int, int, int],
    stroke_rgba: tuple[int, int, int, int],
    stroke_w: int,
) -> Image.Image:
    main_font = _load_font(cfg, main_size)
    role_font = _load_font(cfg, role_size)
    dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))

    entries: list[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont, int, int]] = []
    if role:
        bbox = dummy.textbbox((0, 0), role, font=role_font, stroke_width=stroke_w)
        entries.append((role, role_font, bbox[2] - bbox[0], bbox[3] - bbox[1]))
    for ln in lines:
        bbox = dummy.textbbox((0, 0), ln, font=main_font, stroke_width=stroke_w)
        entries.append((ln, main_font, bbox[2] - bbox[0], bbox[3] - bbox[1]))

    pad = max(12, stroke_w * 3)
    gap = max(6, int(main_size * 0.22))
    shadow_off = max(2, stroke_w)
    block_w = max((w for _, _, w, _ in entries), default=1) + pad * 2 + shadow_off
    block_h = sum(h for _, _, _, h in entries) + gap * max(0, len(entries) - 1) + pad * 2 + shadow_off

    img = Image.new("RGBA", (max(4, block_w), max(4, block_h)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    y = pad
    for text, font, _, h in entries:
        # Subtle broadcast-anime drop shadow
        draw.text(
            (pad + shadow_off, y + shadow_off),
            text,
            font=font,
            fill=(0, 0, 0, 150),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 120),
        )
        draw.text(
            (pad, y),
            text,
            font=font,
            fill=fill_rgba,
            stroke_width=stroke_w,
            stroke_fill=stroke_rgba,
        )
        y += h + gap
    return img


def _render_vertical_upright_block(
    cfg: RuntimeConfig,
    role: str,
    lines: list[str],
    *,
    main_size: int,
    role_size: int,
    fill_rgba: tuple[int, int, int, int],
    stroke_rgba: tuple[int, int, int, int],
    stroke_w: int,
) -> Image.Image:
    """Stack upright CJK/vertical characters top-to-bottom in clean anime staff-credit columns (right-to-left)."""
    main_font = _load_font(cfg, main_size)
    role_font = _load_font(cfg, role_size)
    dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))

    columns: list[tuple[list[str], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]] = []
    if role:
        columns.append((list(role), role_font, role_size))
    for ln in lines:
        columns.append((list(ln), main_font, main_size))

    pad = max(12, stroke_w * 3)
    shadow_off = max(2, stroke_w)
    col_gap = max(10, int(main_size * 0.35))
    char_gap = max(2, int(main_size * 0.08))

    col_dims: list[tuple[int, int, list[tuple[str, int, int]]]] = []
    for chars, font, _ in columns:
        metrics: list[tuple[str, int, int]] = []
        max_cw = 1
        total_ch = 0
        for ch in chars:
            bb = dummy.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
            cw = max(1, bb[2] - bb[0])
            ch_h = max(1, bb[3] - bb[1])
            metrics.append((ch, cw, ch_h))
            max_cw = max(max_cw, cw)
            total_ch += ch_h + char_gap
        total_ch = max(1, total_ch - char_gap)
        col_dims.append((max_cw, total_ch, metrics))

    block_w = sum(w for w, _, _ in col_dims) + col_gap * max(0, len(col_dims) - 1) + pad * 2 + shadow_off
    block_h = max((h for _, h, _ in col_dims), default=1) + pad * 2 + shadow_off
    img = Image.new("RGBA", (max(4, block_w), max(4, block_h)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Traditional vertical anime credits read right-to-left (role column rightmost)
    x_cursor = block_w - pad - shadow_off
    for (chars, font, _), (col_w, _, metrics) in zip(columns, col_dims):
        col_x = x_cursor - col_w
        y = pad
        for ch, cw, ch_h in metrics:
            cx = col_x + (col_w - cw) // 2
            draw.text(
                (cx + shadow_off, y + shadow_off),
                ch,
                font=font,
                fill=(0, 0, 0, 150),
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 120),
            )
            draw.text(
                (cx, y),
                ch,
                font=font,
                fill=fill_rgba,
                stroke_width=stroke_w,
                stroke_fill=stroke_rgba,
            )
            y += ch_h + char_gap
        x_cursor = col_x - col_gap
    return img


def render_credit_overlay_png(
    cfg: RuntimeConfig,
    credit: CreditReplacement,
    width: int,
    height: int,
    out_png: Path,
) -> Path:
    """Render a crisp full-resolution RGBA transparent staff-credit overlay PNG."""
    scale = height / 1080.0
    main_size = int(credit.font_size) if credit.font_size else max(18, int(round(44 * scale)))
    role_size = max(14, int(round(main_size * 0.62)))
    stroke_w = max(1, int(round(int(credit.stroke_width) * scale)))

    fill_rgba = _parse_rgba(credit.color, alpha=255)
    stroke_rgba = _parse_rgba(credit.stroke_color, alpha=240)

    raw_text = (credit.replacement_text or "").strip()
    lines = [p.strip() for p in re.split(r"[\n/]+", raw_text) if p.strip()]
    role = (credit.role or "").strip()
    if not lines and role:
        lines = [role]
        role = ""

    orientation = _effective_orientation(credit)
    if orientation == "vertical_upright":
        block = _render_vertical_upright_block(
            cfg,
            role,
            lines,
            main_size=main_size,
            role_size=role_size,
            fill_rgba=fill_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
        )
    elif orientation == "vertical_cw90":
        horiz = _render_horizontal_block(
            cfg,
            role,
            lines,
            main_size=main_size,
            role_size=role_size,
            fill_rgba=fill_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
        )
        block = horiz.rotate(-90, expand=True)
    else:
        block = _render_horizontal_block(
            cfg,
            role,
            lines,
            main_size=main_size,
            role_size=role_size,
            fill_rgba=fill_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
        )

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    x_ratio, y_ratio, h_align, v_align = _resolve_anchor_ratios(credit, orientation)
    ax = int(round(width * x_ratio))
    ay = int(round(height * y_ratio))

    if h_align == "left":
        px = ax
    elif h_align == "right":
        px = ax - block.width
    else:
        px = ax - block.width // 2

    if v_align == "top":
        py = ay
    elif v_align == "bottom":
        py = ay - block.height
    else:
        py = ay - block.height // 2

    # Clamp inside safe broadcast margin
    margin = max(8, int(round(16 * scale)))
    px = max(margin, min(width - block.width - margin, px))
    py = max(margin, min(height - block.height - margin, py))
    canvas.alpha_composite(block, (px, py))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def collect_overlay_credits(
    project_spec: dict[str, Any],
    plan: dict[str, Any],
    *,
    credits_override: list[dict[str, Any]] | None = None,
) -> list[CreditReplacement]:
    """Collect timed overlay credits from override JSON, shot credits, and global_credits."""
    total_frames = int(plan.get("frames") or 0)
    by_shot_id = {str(s["id"]): s for s in plan.get("shots", [])}
    project_policy = str(plan.get("text_policy") or project_spec.get("text_policy") or "ncop_skip").strip().lower()

    collected: list[CreditReplacement] = []
    seen_keys: set[tuple[str, str, int, int]] = set()

    def _add_raw(raw: dict[str, Any], default_start: int | None = None, default_end: int | None = None, default_mode: str = "overlay") -> None:
        item = dict(raw)
        if "shot_id" in item and str(item["shot_id"]) in by_shot_id:
            sh = by_shot_id[str(item["shot_id"])]
            default_start = int(sh["start_frame"]) if default_start is None else default_start
            default_end = int(sh["end_frame"]) if default_end is None else default_end

        mode = str(item.get("mode") or default_mode).strip().lower()
        if mode != "overlay":
            return
        rep = str(item.get("replacement_text") or "").strip()
        if not rep:
            return

        sf = item.get("start_frame")
        ef = item.get("end_frame")
        start_f = int(sf) if sf is not None else default_start
        end_f = int(ef) if ef is not None else default_end
        if start_f is None or end_f is None:
            return
        start_f = max(0, start_f)
        end_f = min(total_frames, end_f) if total_frames > 0 else end_f
        if end_f <= start_f:
            return

        item["mode"] = "overlay"
        item["start_frame"] = start_f
        item["end_frame"] = end_f
        cred = CreditReplacement.from_dict(item)
        dedup_key = (cred.role, cred.replacement_text, start_f, end_f)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            collected.append(cred)

    if credits_override is not None:
        for raw in credits_override:
            _add_raw(raw, default_start=0, default_end=total_frames or None, default_mode="overlay")
        return collected

    for s in plan.get("shots", []):
        shot_policy = str(s.get("text_action") or project_policy).strip().lower()
        default_mode = "overlay" if shot_policy == "replace_overlay" else "keep"
        for raw in s.get("credits", []) or []:
            _add_raw(
                raw,
                default_start=int(s["start_frame"]),
                default_end=int(s["end_frame"]),
                default_mode=default_mode,
            )

    for raw in plan.get("global_credits") or project_spec.get("global_credits") or []:
        _add_raw(raw, default_mode="overlay")

    collected.sort(key=lambda c: (int(c.start_frame or 0), int(c.end_frame or 0)))
    return collected


def _resolve_default_input_video(paths: ProjectPaths) -> Path:
    candidates = [
        *sorted(paths.output_dir.glob("final_op_4k_*.mp4")),
        *sorted(paths.output_dir.glob("final_op_1080p_*.mp4")),
        *sorted(paths.output_dir.glob("final_op_imported_*.mp4")),
        *sorted(paths.output_dir.glob("upscale_master_*.mp4")),
        paths.output_dir / "assembled_op.mp4",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No assembled or upscaled video found in {paths.output_dir}. Pass --input <video> or run `op-agent assemble` first."
    )


def apply_credits_overlay(
    cfg: RuntimeConfig,
    project_id: str,
    *,
    input_video: Path | None = None,
    output_video: Path | None = None,
    credits_override: list[dict[str, Any]] | None = None,
    crf: int = 10,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Composite crisp RGBA vector staff credits over an assembled/upscaled video with zero frame drift & bit-locked audio."""
    paths = ProjectPaths.for_project(cfg, project_id)
    project_spec = read_yaml(paths.project_yaml)
    plan = read_json(paths.shot_plan_json)

    src_video = Path(input_video).expanduser().resolve() if input_video else _resolve_default_input_video(paths)
    if not src_video.is_file():
        raise FileNotFoundError(f"Input video for credits overlay not found: {src_video}")

    info = probe_video(cfg, src_video, count_frames=True)
    credits = collect_overlay_credits(project_spec, plan, credits_override=credits_override)
    dst_video = (
        Path(output_video).expanduser().resolve()
        if output_video
        else (paths.output_dir / f"{src_video.stem}_credits.mp4")
    )

    overlay_dir = paths.output_dir / "_credits_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    rendered_items: list[dict[str, Any]] = []
    for idx, cred in enumerate(credits, start=1):
        png_path = overlay_dir / f"credit_{idx:03d}.png"
        render_credit_overlay_png(cfg, cred, info.width, info.height, png_path)
        rendered_items.append(
            {
                "index": idx,
                "role": cred.role,
                "replacement_text": cred.replacement_text,
                "orientation": _effective_orientation(cred),
                "start_frame": int(cred.start_frame or 0),
                "end_frame": int(cred.end_frame or info.frames),
                "fade_frames": int(cred.fade_frames),
                "png_path": str(png_path),
            }
        )

    if not rendered_items:
        return {
            "project_id": project_id,
            "dry_run": dry_run,
            "applied_count": 0,
            "input_video": str(src_video),
            "output_video": str(src_video),
            "message": "No overlay-mode credits found (all credits skipped/erased/empty).",
        }

    # Build FFmpeg filter_complex chaining frame-accurate overlays with optional alpha fade-in/out
    cmd: list[Any] = [cfg.ffmpeg_bin, "-v", "error", "-y", "-i", src_video]
    filter_parts: list[str] = []
    prev_label = "[0:v]"

    for idx, item in enumerate(rendered_items, start=1):
        sf = int(item["start_frame"])
        ef = int(item["end_frame"])
        end_incl = max(sf, ef - 1)
        span = max(1, ef - sf)
        fade = max(0, min(int(item["fade_frames"]), span // 3))
        out_label = f"[v{idx}]"

        if fade > 0:
            cmd.extend(["-loop", "1", "-framerate", info.fps_str, "-i", item["png_path"]])
            fade_out_start = max(sf, ef - fade)
            ov_label = f"[ov{idx}]"
            filter_parts.append(
                f"[{idx}:v]format=rgba,"
                f"fade=t=in:s={sf}:n={fade}:alpha=1,"
                f"fade=t=out:s={fade_out_start}:n={fade}:alpha=1{ov_label}"
            )
            filter_parts.append(
                f"{prev_label}{ov_label}overlay=0:0:shortest=1:enable='between(n,{sf},{end_incl})'{out_label}"
            )
        else:
            cmd.extend(["-i", item["png_path"]])
            filter_parts.append(
                f"{prev_label}[{idx}:v]overlay=0:0:enable='between(n,{sf},{end_incl})'{out_label}"
            )
        prev_label = out_label

    filter_complex = ";".join(filter_parts)

    if dry_run:
        return {
            "project_id": project_id,
            "dry_run": True,
            "applied_count": len(rendered_items),
            "input_video": str(src_video),
            "output_video": str(dst_video),
            "resolution": f"{info.width}x{info.height}",
            "frames": info.frames,
            "filter_complex": filter_complex,
            "overlays": rendered_items,
        }

    expected_audio_hash = audio_stream_sha256(cfg, src_video) if info.has_audio else ""
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(["-filter_complex", filter_complex, "-map", prev_label])
    if info.has_audio:
        cmd.extend(["-map", "0:a:0", "-c:a", "copy"])
    else:
        cmd.append("-an")
    cmd.extend(
        [
            "-r",
            info.fps_str,
            "-frames:v",
            info.frames,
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
            "-movflags",
            "+faststart",
            dst_video,
        ]
    )
    run_cmd(cmd)

    out_info = probe_video(cfg, dst_video, count_frames=True)
    if out_info.frames != info.frames:
        raise RuntimeError(
            f"Credits overlay frame count mismatch for {dst_video}: expected {info.frames}, got {out_info.frames}"
        )
    out_audio_hash = audio_stream_sha256(cfg, dst_video) if out_info.has_audio else ""
    audio_verified = (out_audio_hash == expected_audio_hash) if info.has_audio else None

    manifest_path = write_json(
        paths.output_dir / "credits_overlay_manifest.json",
        {
            "project_id": project_id,
            "completed_at": utc_now_iso(),
            "input_video": str(src_video),
            "output_video": str(dst_video),
            "output_sha256": sha256_file(dst_video),
            "frames": out_info.frames,
            "resolution": f"{out_info.width}x{out_info.height}",
            "fps": out_info.fps_str,
            "audio_stream_sha256": out_audio_hash,
            "audio_verified": audio_verified,
            "overlays": rendered_items,
        },
    )
    return {
        "project_id": project_id,
        "dry_run": False,
        "applied_count": len(rendered_items),
        "input_video": str(src_video),
        "output_video": str(dst_video),
        "video_sha256": sha256_file(dst_video),
        "frames": out_info.frames,
        "width": out_info.width,
        "height": out_info.height,
        "fps": out_info.fps_str,
        "audio_stream_sha256": out_audio_hash,
        "audio_verified": audio_verified,
        "manifest_path": str(manifest_path),
        "overlays": rendered_items,
    }
