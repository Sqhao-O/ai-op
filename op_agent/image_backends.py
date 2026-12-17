"""Unified image generation / editing backend router with Host-Agent-first priority.

Priority order (configurable via `IMAGE_BACKEND_PRIORITY` / `config.yaml`):
1. `host_agent` — Native image generation/editing capability of the driving AI agent (e.g. Nano Banana / Codex image).
   Writes a structured task manifest when the target image does not yet exist, or accepts & aspect-normalizes the image
   once the Host Agent saves it to `output_path`.
2. `gemini`     — Direct Gemini / Nano Banana `generateContent` image API.
3. `openai`     — OpenAI-compatible `/images/edits` (or `/images/generations` when no ref images).
4. `comfyui`    — Local ComfyUI redraw workflow (`first_frame_redraw.json` / `qwen_image_edit.json`).
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import shutil
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

from .config import RuntimeConfig
from .utils import sha256_file, utc_now_iso, write_json

logger = logging.getLogger("op_agent.image_backends")

SUPPORTED_IMAGE_BACKENDS = ("host_agent", "gemini", "openai", "comfyui")


def resolve_image_backend(
    cfg: RuntimeConfig,
    requested: str = "auto",
    *,
    allow_host_agent: bool = True,
) -> str:
    """Resolve the effective image backend according to explicit override or configured priority."""
    req = (requested or "auto").strip().lower()
    if req in SUPPORTED_IMAGE_BACKENDS:
        return req
    if req == "dry_run":
        return "dry_run"
    if req != "auto":
        raise ValueError(
            f"Unsupported image backend: {requested!r}. Choose from: auto, {', '.join(SUPPORTED_IMAGE_BACKENDS)}"
        )

    for candidate in cfg.llm.image_backend_priority:
        name = candidate.strip().lower()
        if name == "host_agent":
            if allow_host_agent:
                return "host_agent"
        elif name == "gemini":
            if cfg.llm.gemini_api_key:
                return "gemini"
        elif name == "openai":
            if cfg.llm.image_api_key:
                return "openai"
        elif name == "comfyui":
            return "comfyui"

    # Safe fallback if priority list had no ready cloud keys
    if allow_host_agent:
        return "host_agent"
    return "comfyui"


def _nearest_openai_size(width: int, height: int) -> str:
    ratio = width / max(1, height)
    if ratio >= 1.2:
        return "1536x1024"
    if ratio <= 0.85:
        return "1024x1536"
    return "1024x1024"


def _nearest_gemini_aspect_ratio(width: int, height: int) -> str:
    ratio = width / max(1, height)
    candidates = [
        ("16:9", 16 / 9),
        ("3:2", 3 / 2),
        ("4:3", 4 / 3),
        ("1:1", 1.0),
        ("3:4", 3 / 4),
        ("2:3", 2 / 3),
        ("9:16", 9 / 16),
    ]
    return min(candidates, key=lambda item: abs(item[1] - ratio))[0]


def normalize_image_aspect_ratio(
    src_path: Path,
    dst_path: Path,
    width: int,
    height: int,
) -> Path:
    """Normalize any generated image to exact `(width, height)` via center cover-crop (zero distortion)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as raw_img:
        img = raw_img.convert("RGB")
        if img.size != (width, height):
            img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        img.save(dst_path, format="PNG")
    return dst_path


def _guess_mime_type(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "image/png"


def generate_image_gemini(
    *,
    api_base: str,
    api_key: str,
    model: str,
    reference_images: list[Path],
    prompt: str,
    output_path: Path,
    width: int = 1024,
    height: int = 576,
    timeout: int = 120,
) -> Path:
    """Generate or edit an image using Gemini / Nano Banana `generateContent` REST API."""
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is required for the gemini image backend")

    url = f"{api_base.rstrip('/')}/models/{model}:generateContent"
    parts: list[dict[str, Any]] = []
    for ref in reference_images:
        if ref.is_file():
            parts.append(
                {
                    "inlineData": {
                        "mimeType": _guess_mime_type(ref),
                        "data": base64.b64encode(ref.read_bytes()).decode("ascii"),
                    }
                }
            )
    aspect_ratio = _nearest_gemini_aspect_ratio(width, height)
    parts.append({"text": f"{prompt}\n\nTarget aspect ratio: {aspect_ratio} ({width}x{height})."})

    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"],
            "imageConfig": {"aspectRatio": aspect_ratio},
        },
    }

    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout)
    if resp.status_code == 400 and "imageConfig" in resp.text:
        # Retry cleanly for endpoints/models that do not accept imageConfig
        payload["generationConfig"].pop("imageConfig", None)
        resp = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    image_bytes: bytes | None = None
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                image_bytes = base64.b64decode(inline["data"])
                break
        if image_bytes:
            break

    if not image_bytes:
        raise RuntimeError(f"Gemini response did not contain image data: {str(data)[:400]}")

    raw_tmp = output_path.with_suffix(".raw_gemini.png")
    raw_tmp.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp.write_bytes(image_bytes)
    try:
        normalize_image_aspect_ratio(raw_tmp, output_path, width, height)
    finally:
        raw_tmp.unlink(missing_ok=True)
    return output_path


def generate_image_openai_edit(
    *,
    api_base: str,
    api_key: str,
    model: str,
    reference_images: list[Path],
    prompt: str,
    output_path: Path,
    width: int = 1024,
    height: int = 576,
    timeout: int = 120,
) -> Path:
    """Call OpenAI-compatible `/images/edits` (or `/images/generations` if no refs) and cover-crop to exact WxH."""
    if not api_key:
        raise RuntimeError("IMAGE_API_KEY / OPENAI_API_KEY is required for openai image backend")

    headers = {"Authorization": f"Bearer {api_key}"}
    size = _nearest_openai_size(width, height)
    existing_refs = [p for p in reference_images if p.is_file()]

    if existing_refs:
        url = f"{api_base.rstrip('/')}/images/edits"
        files = []
        opened = []
        try:
            field_name = "image[]" if len(existing_refs) > 1 else "image"
            for img_path in existing_refs:
                fh = img_path.open("rb")
                opened.append(fh)
                files.append((field_name, (img_path.name, fh, _guess_mime_type(img_path))))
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
    else:
        url = f"{api_base.rstrip('/')}/images/generations"
        resp = requests.post(
            url,
            headers={**headers, "Content-Type": "application/json"},
            json={"model": model, "prompt": prompt, "size": size},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()

    item = payload["data"][0]
    raw_tmp = output_path.with_suffix(".raw_openai.png")
    raw_tmp.parent.mkdir(parents=True, exist_ok=True)
    if item.get("b64_json"):
        raw_tmp.write_bytes(base64.b64decode(item["b64_json"]))
    elif item.get("url"):
        dl = requests.get(item["url"], timeout=timeout)
        dl.raise_for_status()
        raw_tmp.write_bytes(dl.content)
    else:
        raise RuntimeError(f"Unexpected image API response keys: {list(item.keys())}")

    try:
        normalize_image_aspect_ratio(raw_tmp, output_path, width, height)
    finally:
        raw_tmp.unlink(missing_ok=True)
    return output_path


def generate_image_comfyui(
    *,
    cfg: RuntimeConfig,
    source_image: Path,
    reference_images: list[Path],
    prompt: str,
    output_path: Path,
    filename_prefix: str,
    seed: int = 2609250001,
    width: int = 1024,
    height: int = 576,
    workflow_name: str | None = None,
    comfy_client: Any | None = None,
) -> Path:
    """Execute local ComfyUI redraw / edit workflow with proper stage-aware VRAM management."""
    from .comfy_client import ComfyClient
    from .workflows import build_redraw_workflow

    client = comfy_client or ComfyClient(cfg.comfy)
    client.ensure_stage("redraw")

    uploaded_src = client.upload_file(source_image)
    uploaded_refs: list[str] = []
    seen: set[Path] = {source_image.resolve()}
    for ref in reference_images:
        resolved = ref.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        uploaded_refs.append(client.upload_file(resolved))

    wf = build_redraw_workflow(
        cfg=cfg,
        source_image_name=uploaded_src,
        ref_image_names=uploaded_refs,
        prompt=prompt,
        filename_prefix=filename_prefix,
        seed=seed,
        width=width,
        height=height,
        workflow_name=workflow_name,
    )
    result = client.submit_and_wait(
        wf,
        poll_interval=cfg.gpu.poll_interval_sec,
        timeout=cfg.gpu.job_timeout_sec,
        stage="redraw",
    )
    raw_tmp = output_path.with_suffix(".raw_comfy.png")
    client.download_first_output(result, raw_tmp, extensions=(".png", ".jpg", ".webp"))
    try:
        normalize_image_aspect_ratio(raw_tmp, output_path, width, height)
    finally:
        raw_tmp.unlink(missing_ok=True)
    return output_path


def write_image_task_manifest(
    *,
    task_manifest_path: Path,
    task_id: str,
    purpose: str,
    prompt: str,
    reference_images: list[Path],
    output_path: Path,
    width: int,
    height: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a clean JSON task manifest for the driving Host Agent's native image generator."""
    payload = {
        "schema": 1,
        "status": "pending_host_agent",
        "backend": "host_agent",
        "task_id": task_id,
        "purpose": purpose,
        "created_at": utc_now_iso(),
        "target_width": int(width),
        "target_height": int(height),
        "aspect_ratio": _nearest_gemini_aspect_ratio(width, height),
        "reference_images": [str(p.resolve()) for p in reference_images if p.is_file()],
        "output_path": str(output_path.resolve()),
        "prompt": prompt,
        "instructions_for_host_agent": (
            "Generate or edit this image using your native image generation capability (e.g., Nano Banana / Codex image), "
            "referencing all listed `reference_images` in order, and save the final PNG to `output_path`. "
            "Then re-run the CLI command (or approve the staged variant) to continue automatically."
        ),
        "extra": extra or {},
    }
    return write_json(task_manifest_path, payload)


def execute_image_task(
    *,
    cfg: RuntimeConfig,
    task_id: str,
    purpose: str,
    prompt: str,
    reference_images: list[Path],
    output_path: Path,
    task_manifest_path: Path,
    width: int = 1024,
    height: int = 576,
    backend: str = "auto",
    allow_host_agent: bool = True,
    reuse_existing: bool = True,
    seed: int = 2609250001,
    comfy_filename_prefix: str = "op_agent/image_task",
    comfy_workflow_name: str | None = None,
    comfy_client: Any | None = None,
    extra_manifest_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified image generation/editing entrypoint honoring `host_agent -> gemini -> openai -> comfyui`."""
    chosen = resolve_image_backend(cfg, requested=backend, allow_host_agent=allow_host_agent)
    output_path = Path(output_path)

    # Deduplicate existing reference images while preserving order
    dedup_refs: list[Path] = []
    seen: set[Path] = set()
    for p in reference_images:
        rp = Path(p).resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            dedup_refs.append(rp)

    if chosen == "host_agent":
        if reuse_existing and output_path.is_file():
            normalize_image_aspect_ratio(output_path, output_path, width, height)
            return {
                "status": "completed",
                "backend": "host_agent",
                "reused_existing": True,
                "output_path": str(output_path.resolve()),
                "sha256": sha256_file(output_path),
                "width": width,
                "height": height,
            }
        manifest = write_image_task_manifest(
            task_manifest_path=task_manifest_path,
            task_id=task_id,
            purpose=purpose,
            prompt=prompt,
            reference_images=dedup_refs,
            output_path=output_path,
            width=width,
            height=height,
            extra=extra_manifest_meta,
        )
        return {
            "status": "pending_host_agent",
            "backend": "host_agent",
            "task_manifest_path": str(manifest.resolve()),
            "output_path": str(output_path.resolve()),
            "reference_images": [str(p) for p in dedup_refs],
            "prompt": prompt,
            "width": width,
            "height": height,
        }

    if chosen == "gemini":
        generate_image_gemini(
            api_base=cfg.llm.gemini_api_base,
            api_key=cfg.llm.gemini_api_key,
            model=cfg.llm.gemini_image_model,
            reference_images=dedup_refs,
            prompt=prompt,
            output_path=output_path,
            width=width,
            height=height,
            timeout=cfg.llm.timeout_sec,
        )
    elif chosen == "openai":
        generate_image_openai_edit(
            api_base=cfg.llm.image_api_base,
            api_key=cfg.llm.image_api_key,
            model=cfg.llm.image_model,
            reference_images=dedup_refs,
            prompt=prompt,
            output_path=output_path,
            width=width,
            height=height,
            timeout=cfg.llm.timeout_sec,
        )
    elif chosen == "comfyui":
        if not dedup_refs:
            raise RuntimeError("comfyui redraw backend requires at least one reference/source image")
        generate_image_comfyui(
            cfg=cfg,
            source_image=dedup_refs[0],
            reference_images=dedup_refs[1:],
            prompt=prompt,
            output_path=output_path,
            filename_prefix=comfy_filename_prefix,
            seed=seed,
            width=width,
            height=height,
            workflow_name=comfy_workflow_name,
            comfy_client=comfy_client,
        )
    else:
        raise ValueError(f"Unsupported resolved image backend: {chosen}")

    return {
        "status": "completed",
        "backend": chosen,
        "reused_existing": False,
        "output_path": str(output_path.resolve()),
        "sha256": sha256_file(output_path),
        "width": width,
        "height": height,
    }


def copy_or_stage_image(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst
