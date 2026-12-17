"""Resilient headless ComfyUI API client with stage-aware model residency, auto-reconnect, and job adoption."""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import requests

from .config import ComfyConfig
from .gpu_guard import GPUGuard
from .utils import read_json, sha256_file, sha256_json, utc_now_iso, write_json

logger = logging.getLogger("op_agent.comfy_client")


class ComfyClient:
    """HTTP API client for ComfyUI with exponential backoff reconnection, stage residency, and job adoption."""

    def __init__(self, cfg: ComfyConfig):
        self.cfg = cfg
        self.base_url = cfg.server_url.rstrip("/")
        self.session = requests.Session()
        self._uploaded_cache: dict[str, str] = {}
        self._active_stage: str | None = None

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        url = f"{self.base_url}{path}"
        timeout = kwargs.pop("timeout", self.cfg.request_timeout_sec)
        last_exc: Exception | None = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                resp = self.session.request(method, url, timeout=timeout, **kwargs)
                if resp.status_code in (502, 503, 504):
                    raise requests.ConnectionError(f"Transient HTTP {resp.status_code} from ComfyUI {path}")
                resp.raise_for_status()
                return resp
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                wait = self.cfg.retry_backoff_sec * (2 ** (attempt - 1))
                logger.warning(
                    "ComfyUI connection error on %s %s (attempt %d/%d): %s; retrying in %.1fs",
                    method,
                    path,
                    attempt,
                    self.cfg.max_retries,
                    exc,
                    wait,
                )
                if attempt < self.cfg.max_retries:
                    time.sleep(wait)
        raise RuntimeError(f"ComfyUI unreachable at {self.base_url} after {self.cfg.max_retries} attempts: {last_exc}")

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/system_stats").json()

    def get_object_info(self, node_class: str | None = None) -> dict[str, Any]:
        path = f"/object_info/{node_class}" if node_class else "/object_info"
        return self._request("GET", path, timeout=max(30, self.cfg.request_timeout_sec)).json()

    def get_queue(self) -> dict[str, Any]:
        return self._request("GET", "/queue").json()

    def queue_empty(self) -> bool:
        q = self.get_queue()
        return not q.get("queue_running") and not q.get("queue_pending")

    def get_history(self, prompt_id: str) -> dict[str, Any]:
        return self._request("GET", f"/history/{prompt_id}").json()

    def free_memory(self, unload_models: bool = True) -> None:
        try:
            self._request("POST", "/free", json={"unload_models": unload_models, "free_memory": True})
            if unload_models:
                self._active_stage = None
        except Exception as exc:
            logger.debug("ComfyUI /free failed (non-fatal): %s", exc)

    def ensure_stage(self, stage_name: str) -> None:
        """Keep weights resident across consecutive same-stage shots; unload only when switching model families."""
        if self._active_stage is not None and self._active_stage != stage_name:
            logger.info("Switching ComfyUI model stage %s -> %s; unloading previous models", self._active_stage, stage_name)
            self.free_memory(unload_models=True)
        self._active_stage = stage_name

    def cancel_job(self, prompt_id: str) -> None:
        q = self.get_queue()
        if any(item[1] == prompt_id for item in q.get("queue_pending", [])):
            self._request("POST", "/queue", json={"delete": [prompt_id]})
        if any(item[1] == prompt_id for item in q.get("queue_running", [])):
            self._request("POST", "/interrupt", json={})

    def upload_file(self, local_path: str | Path, *, subfolder: str = "") -> str:
        """Stage a local image or video into ComfyUI input (direct copy if local input_dir configured, else HTTP upload)."""
        src = Path(local_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Cannot stage missing file to ComfyUI: {src}")
        digest = sha256_file(src)
        staged_name = f"op_{digest[:20]}{src.suffix.lower()}"
        if staged_name in self._uploaded_cache:
            return self._uploaded_cache[staged_name]

        if self.cfg.input_dir and self.cfg.input_dir.is_dir():
            dst = self.cfg.input_dir / subfolder / staged_name if subfolder else self.cfg.input_dir / staged_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                shutil.copy2(src, dst)
            rel_name = f"{subfolder}/{staged_name}" if subfolder else staged_name
            self._uploaded_cache[staged_name] = rel_name
            return rel_name

        mime = "video/mp4" if src.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm") else "image/png"
        with src.open("rb") as fh:
            files = {"image": (staged_name, fh, mime)}
            data = {"overwrite": "true", "type": "input"}
            if subfolder:
                data["subfolder"] = subfolder
            resp = self._request("POST", "/upload/image", files=files, data=data, timeout=120)
        info = resp.json()
        name = info.get("name", staged_name)
        sub = info.get("subfolder", "")
        rel_name = f"{sub}/{name}" if sub else name
        self._uploaded_cache[staged_name] = rel_name
        return rel_name

    def submit_prompt(self, workflow: dict[str, Any]) -> str:
        resp = self._request("POST", "/prompt", json={"prompt": workflow, "client_id": str(uuid.uuid4())})
        data = resp.json()
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {data}")
        return str(prompt_id)

    def submit_and_wait(
        self,
        workflow: dict[str, Any],
        *,
        stage: str | None = None,
        unload_after: bool | None = None,
        gpu_guard: GPUGuard | None = None,
        submission_record_path: Path | None = None,
        poll_interval: float = 5.0,
        timeout: int = 7200,
    ) -> dict[str, Any]:
        """Idempotently submit (or adopt existing) ComfyUI workflow with stage-aware residency & GPU utilization telemetry."""
        if stage:
            self.ensure_stage(stage)

        wf_hash = sha256_json(workflow)
        prompt_id: str | None = None
        started_epoch = time.time()

        if submission_record_path and submission_record_path.is_file():
            prev = read_json(submission_record_path)
            if prev.get("workflow_sha256") == wf_hash and prev.get("prompt_id"):
                cand_id = str(prev["prompt_id"])
                hist = self.get_history(cand_id)
                q = self.get_queue()
                in_queue = any(x[1] == cand_id for x in q.get("queue_running", []) + q.get("queue_pending", []))
                if cand_id in hist or in_queue:
                    logger.info("Adopting existing ComfyUI prompt_id %s from %s", cand_id, submission_record_path)
                    prompt_id = cand_id
                    started_epoch = float(prev.get("started_epoch", started_epoch))

        if prompt_id is None:
            if gpu_guard is not None:
                gpu_guard.wait_until_ready(comfy_client=self)
            prompt_id = self.submit_prompt(workflow)
            started_epoch = time.time()
            if submission_record_path:
                write_json(
                    submission_record_path,
                    {
                        "prompt_id": prompt_id,
                        "workflow_sha256": wf_hash,
                        "started_at": utc_now_iso(),
                        "started_epoch": started_epoch,
                    },
                )

        peak_vram = 0.0
        util_samples: list[float] = []
        should_unload = self.cfg.unload_between_shots if unload_after is None else unload_after

        while True:
            if gpu_guard is not None:
                tel = gpu_guard.check_during_job(prompt_id, comfy_client=self)
                if tel.vram_used_mb is not None:
                    peak_vram = max(peak_vram, tel.vram_used_mb)
                if tel.gpu_utilization_pct is not None:
                    util_samples.append(tel.gpu_utilization_pct)

            hist = self.get_history(prompt_id)
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error" or not status.get("completed", True):
                    raise RuntimeError(f"ComfyUI execution failed for {prompt_id}: {status}")
                if should_unload:
                    self.free_memory(unload_models=True)
                avg_util = round(sum(util_samples) / len(util_samples), 1) if util_samples else None
                peak_util = round(max(util_samples), 1) if util_samples else None
                return {
                    "prompt_id": prompt_id,
                    "workflow_sha256": wf_hash,
                    "elapsed_seconds": round(time.time() - started_epoch, 2),
                    "peak_vram_mb": round(peak_vram, 1),
                    "gpu_util_avg_pct": avg_util,
                    "gpu_util_peak_pct": peak_util,
                    "history": entry,
                }

            if time.time() - started_epoch > timeout:
                self.cancel_job(prompt_id)
                raise TimeoutError(f"ComfyUI job {prompt_id} exceeded timeout ({timeout}s); interrupted owned job.")

            time.sleep(poll_interval)

    def download_first_output(
        self,
        run_result: dict[str, Any],
        dest_path: Path,
        *,
        extensions: tuple[str, ...] = (".mp4",),
    ) -> Path:
        """Retrieve rendered video/image from ComfyUI (local output_dir fast path or HTTP /view download)."""
        entry = run_result["history"]
        outputs = entry.get("outputs", {})
        matched: dict[str, Any] | None = None
        for node_out in outputs.values():
            for bucket in ("videos", "gifs", "images"):
                for item in node_out.get(bucket, []) or []:
                    fname = str(item.get("filename", ""))
                    if any(fname.lower().endswith(ext) for ext in extensions):
                        matched = item
                        break
                if matched:
                    break
            if matched:
                break

        if not matched:
            raise RuntimeError(f"No output matching {extensions} found in ComfyUI history outputs: {list(outputs.keys())}")

        filename = matched["filename"]
        subfolder = matched.get("subfolder", "")
        ftype = matched.get("type", "output")
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if self.cfg.output_dir and self.cfg.output_dir.is_dir() and ftype == "output":
            local_src = (self.cfg.output_dir / subfolder / filename) if subfolder else (self.cfg.output_dir / filename)
            if local_src.is_file():
                shutil.copy2(local_src, dest_path)
                return dest_path

        params = {"filename": filename, "type": ftype}
        if subfolder:
            params["subfolder"] = subfolder
        resp = self._request("GET", "/view", params=params, stream=True, timeout=300)
        with dest_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        return dest_path
