"""Cross-platform utilities: atomic I/O, SHA-256, file locks, structured logging, JSON output."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import yaml


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: str | Path, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _atomic_replace(tmp, target)
    return target


def read_yaml(path: str | Path) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}


def write_yaml(path: str | Path, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    _atomic_replace(tmp, target)
    return target


def _atomic_replace(src: Path, dst: Path) -> None:
    for attempt in range(30):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 29:
                with contextlib.suppress(OSError):
                    src.unlink()
                raise
            time.sleep(0.05)


def safe_slug(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    return cleaned or fallback


@contextlib.contextmanager
def file_lock(lock_path: str | Path, blocking: bool = False) -> Iterator[Path]:
    """Cross-platform advisory file lock (POSIX fcntl.flock on Linux/macOS, msvcrt fallback on Windows)."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+b")
    try:
        if os.name == "posix":
            import fcntl

            flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fcntl.flock(fh.fileno(), flags)
            except BlockingIOError as exc:
                raise RuntimeError(f"Lock already held by another process: {path}") from exc
        elif os.name == "nt":
            import msvcrt

            fh.seek(0)
            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            try:
                msvcrt.locking(fh.fileno(), mode, 1)
            except OSError as exc:
                raise RuntimeError(f"Lock already held by another process: {path}") from exc
        yield path
    finally:
        with contextlib.suppress(Exception):
            if os.name == "posix":
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            elif os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()


def close_logger_handlers() -> None:
    logger = logging.getLogger("op_agent")
    for h in list(logger.handlers):
        with contextlib.suppress(Exception):
            h.flush()
            h.close()
        logger.removeHandler(h)


def configure_logger(log_file: Path | None = None, verbose: bool = False, json_mode: bool = False) -> logging.Logger:
    """Configure logger so files always capture full trace and stdout stays 100% clean."""
    logger = logging.getLogger("op_agent")
    logger.setLevel(logging.DEBUG)
    close_logger_handlers()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    if not json_mode:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.DEBUG if verbose else logging.INFO)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    elif log_file is None:
        logger.addHandler(logging.NullHandler())

    return logger


def emit_result(
    *,
    ok: bool,
    command: str,
    json_mode: bool,
    project_id: str | None = None,
    data: dict[str, Any] | None = None,
    artifacts: list[str] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Emit structured JSON to stdout (or concise human summary when --json is off)."""
    payload: dict[str, Any] = {
        "ok": ok,
        "command": command,
        "project_id": project_id,
        "timestamp": utc_now_iso(),
        "data": data or {},
        "artifacts": artifacts or [],
        "warnings": warnings or [],
        "error": None if ok else {"code": error_code or "ERROR", "message": error_message or "Unknown error"},
    }
    if json_mode:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        sys.stdout.flush()
    else:
        if ok:
            summary = f"[OK] op-agent {command}"
            if project_id:
                summary += f" (project={project_id})"
            print(summary)
            if payload["data"]:
                print(json.dumps(payload["data"], ensure_ascii=False, indent=2))
            if payload["artifacts"]:
                print("Artifacts:")
                for item in payload["artifacts"]:
                    print(f"  - {item}")
        else:
            print(
                f"[ERROR:{payload['error']['code']}] op-agent {command}: {payload['error']['message']}",
                file=sys.stderr,
            )
    return payload
