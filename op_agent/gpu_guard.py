"""Server-grade GPU telemetry & thermal safety guard (pynvml preferred, nvidia-smi fallback)."""

from __future__ import annotations

import csv
import json
import logging
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import GPUSafetyConfig
from .utils import read_json, utc_now_iso, write_json

logger = logging.getLogger("op_agent.gpu_guard")


class GPUSafetyStop(RuntimeError):
    """Raised when hard thermal safety limit or thermal slowdown interlock trips."""


@dataclass
class GPUTelemetry:
    gpu_index: int
    temperature_c: float | None
    vram_used_mb: float | None
    vram_total_mb: float | None
    vram_free_mb: float | None
    power_w: float | None
    power_limit_w: float | None
    fan_percent: float | None
    thermal_slowdown: bool
    backend: str
    timestamp: str
    gpu_name: str | None = None
    gpu_utilization_pct: float | None = None
    memory_utilization_pct: float | None = None
    persistence_mode: bool | None = None
    active_processes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_gpu_telemetry(gpu_index: int = 0) -> GPUTelemetry:
    """Query GPU name, utilization, temperature, VRAM, power, persistence, and throttling via pynvml or nvidia-smi."""
    now = utc_now_iso()

    # 1. Preferred: pynvml (no subprocess overhead on Linux GPU servers)
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            temp = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_mb = mem.used / (1024 * 1024)
            total_mb = mem.total / (1024 * 1024)
            free_mb = mem.free / (1024 * 1024)
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util = float(util.gpu)
                mem_util = float(util.memory)
            except Exception:
                gpu_util, mem_util = None, None
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except Exception:
                power_w = None
            try:
                limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0
            except Exception:
                limit_w = None
            try:
                fan = float(pynvml.nvmlDeviceGetFanSpeed(handle))
            except Exception:
                fan = None
            try:
                pm = bool(pynvml.nvmlDeviceGetPersistenceMode(handle))
            except Exception:
                pm = None
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                active_procs = len(procs)
            except Exception:
                active_procs = None
            try:
                reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
                hw_flag = getattr(pynvml, "nvmlClocksThrottleReasonHwThermalSlowdown", 0)
                sw_flag = getattr(pynvml, "nvmlClocksThrottleReasonSwThermalSlowdown", 0)
                thermal_slowdown = bool(reasons & (hw_flag | sw_flag))
            except Exception:
                thermal_slowdown = False
            return GPUTelemetry(
                gpu_index=gpu_index,
                gpu_name=gpu_name,
                temperature_c=temp,
                vram_used_mb=round(used_mb, 1),
                vram_total_mb=round(total_mb, 1),
                vram_free_mb=round(free_mb, 1),
                power_w=round(power_w, 1) if power_w is not None else None,
                power_limit_w=round(limit_w, 1) if limit_w is not None else None,
                fan_percent=fan,
                gpu_utilization_pct=gpu_util,
                memory_utilization_pct=mem_util,
                persistence_mode=pm,
                active_processes=active_procs,
                thermal_slowdown=thermal_slowdown,
                backend="pynvml",
                timestamp=now,
            )
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    # 2. Fallback: nvidia-smi
    fields = (
        "name,temperature.gpu,memory.used,memory.total,memory.free,"
        "power.draw,power.limit,fan.speed,utilization.gpu,utilization.memory,persistence_mode,"
        "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
    )
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--id={gpu_index}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        row = next(csv.reader(proc.stdout.strip().splitlines()))

        def _flt(val: str) -> float | None:
            v = val.strip()
            if not v or v.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
                return None
            return float(v)

        def _bool(val: str) -> bool | None:
            v = val.strip().lower()
            if v in ("enabled", "on", "1", "true"):
                return True
            if v in ("disabled", "off", "0", "false"):
                return False
            return None

        active_procs: int | None = None
        try:
            p2 = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={gpu_index}",
                    "--query-compute-apps=pid",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if p2.returncode == 0:
                active_procs = len([ln for ln in p2.stdout.splitlines() if ln.strip()])
        except Exception:
            pass

        thermal = any(v.strip().lower() == "active" for v in row[11:13])
        return GPUTelemetry(
            gpu_index=gpu_index,
            gpu_name=row[0].strip() or None,
            temperature_c=_flt(row[1]),
            vram_used_mb=_flt(row[2]),
            vram_total_mb=_flt(row[3]),
            vram_free_mb=_flt(row[4]),
            power_w=_flt(row[5]),
            power_limit_w=_flt(row[6]),
            fan_percent=_flt(row[7]),
            gpu_utilization_pct=_flt(row[8]),
            memory_utilization_pct=_flt(row[9]),
            persistence_mode=_bool(row[10]),
            active_processes=active_procs,
            thermal_slowdown=thermal,
            backend="nvidia-smi",
            timestamp=now,
        )
    except Exception as exc:
        logger.debug("GPU telemetry unavailable: %s", exc)
        return GPUTelemetry(
            gpu_index=gpu_index,
            temperature_c=None,
            vram_used_mb=None,
            vram_total_mb=None,
            vram_free_mb=None,
            power_w=None,
            power_limit_w=None,
            fan_percent=None,
            thermal_slowdown=False,
            backend="unavailable",
            timestamp=now,
        )


class GPUGuard:
    """Thermal protection, automatic pause/cooldown, and hard safety latch for headless GPU servers."""

    def __init__(self, cfg: GPUSafetyConfig, runtime_dir: Path):
        self.cfg = cfg
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.stop_latch_path = self.runtime_dir / "STOP_GPU_GUARD.json"
        self.telemetry_log = self.runtime_dir / "gpu_telemetry.jsonl"
        self.status_path = self.runtime_dir / "gpu_guard_status.json"

    def check_latch(self) -> None:
        if self.stop_latch_path.is_file():
            info = read_json(self.stop_latch_path)
            raise GPUSafetyStop(
                f"GPU safety latch active ({self.stop_latch_path}): {info.get('reason', 'unknown')}. "
                "Inspect GPU cooling and delete STOP_GPU_GUARD.json to resume."
            )

    def _record(self, sample: GPUTelemetry, state: str = "ok") -> None:
        payload = {**sample.to_dict(), "state": state}
        write_json(self.status_path, payload)
        with self.telemetry_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def trip_latch(self, reason: str, sample: GPUTelemetry | None = None) -> None:
        write_json(
            self.stop_latch_path,
            {
                "timestamp": utc_now_iso(),
                "reason": reason,
                "automatic_restart": False,
                "telemetry": sample.to_dict() if sample else None,
            },
        )
        logger.error("GPU safety latch tripped: %s", reason)

    def sample(self) -> GPUTelemetry:
        tel = probe_gpu_telemetry(self.cfg.gpu_index)
        self._record(tel)
        return tel

    def wait_until_ready(self, comfy_client: Any = None, *, require_cool: bool = False) -> GPUTelemetry:
        """Before submitting a GPU job: verify no latch, pause & cool down if hot, free VRAM if needed."""
        if not self.cfg.enabled:
            return GPUTelemetry(
                gpu_index=self.cfg.gpu_index,
                temperature_c=None,
                vram_used_mb=None,
                vram_total_mb=None,
                vram_free_mb=None,
                power_w=None,
                power_limit_w=None,
                fan_percent=None,
                thermal_slowdown=False,
                backend="disabled",
                timestamp=utc_now_iso(),
            )

        self.check_latch()
        started = time.time()
        while True:
            self.check_latch()
            tel = probe_gpu_telemetry(self.cfg.gpu_index)
            if tel.backend == "unavailable":
                self._record(tel, state="remote_or_unavailable")
                return tel

            if tel.thermal_slowdown:
                self.trip_latch("Hardware/software thermal slowdown detected", tel)
                raise GPUSafetyStop("Thermal slowdown detected; halted to protect GPU")
            if tel.temperature_c is not None and tel.temperature_c >= self.cfg.hard_stop_temp_c:
                self.trip_latch(
                    f"Hard stop temperature reached: {tel.temperature_c}C >= {self.cfg.hard_stop_temp_c}C", tel
                )
                raise GPUSafetyStop(f"Hard stop GPU temperature reached: {tel.temperature_c}C")

            threshold = self.cfg.cooldown_to_c if require_cool else self.cfg.pause_temp_c
            if tel.temperature_c is not None and tel.temperature_c > threshold:
                self._record(tel, state="cooling")
                logger.warning(
                    "GPU temp %.1fC > %.1fC; freeing ComfyUI VRAM and cooling down to <= %.1fC",
                    tel.temperature_c,
                    threshold,
                    self.cfg.cooldown_to_c,
                )
                if comfy_client is not None:
                    try:
                        comfy_client.free_memory(unload_models=True)
                    except Exception:
                        pass
                require_cool = True
                if time.time() - started > self.cfg.cooldown_timeout_sec:
                    self.trip_latch(f"GPU failed to cool down below {self.cfg.cooldown_to_c}C within timeout", tel)
                    raise GPUSafetyStop("GPU cooldown timeout exceeded")
                time.sleep(max(5.0, self.cfg.poll_interval_sec))
                continue

            if tel.vram_free_mb is not None and tel.vram_free_mb < self.cfg.min_free_vram_mb and comfy_client is not None:
                logger.info("Low free VRAM (%.0f MB); requesting ComfyUI memory release", tel.vram_free_mb)
                try:
                    comfy_client.free_memory(unload_models=False)
                except Exception:
                    pass
                time.sleep(1.5)

            self._record(tel, state="ready")
            return tel

    def check_during_job(self, prompt_id: str, comfy_client: Any = None) -> GPUTelemetry:
        """Monitor active GPU job; interrupt ONLY owned job if hard safety threshold trips."""
        if not self.cfg.enabled:
            return GPUTelemetry(
                gpu_index=self.cfg.gpu_index,
                temperature_c=None,
                vram_used_mb=None,
                vram_total_mb=None,
                vram_free_mb=None,
                power_w=None,
                power_limit_w=None,
                fan_percent=None,
                thermal_slowdown=False,
                backend="disabled",
                timestamp=utc_now_iso(),
            )
        self.check_latch()
        tel = probe_gpu_telemetry(self.cfg.gpu_index)
        if tel.backend == "unavailable":
            return tel
        if tel.thermal_slowdown or (tel.temperature_c is not None and tel.temperature_c >= self.cfg.hard_stop_temp_c):
            reason = (
                "Thermal slowdown detected mid-job"
                if tel.thermal_slowdown
                else f"Hard stop temperature mid-job: {tel.temperature_c}C >= {self.cfg.hard_stop_temp_c}C"
            )
            self.trip_latch(reason, tel)
            if comfy_client is not None:
                try:
                    comfy_client.cancel_job(prompt_id)
                except Exception as exc:
                    logger.warning("Failed to interrupt ComfyUI job %s: %s", prompt_id, exc)
            raise GPUSafetyStop(reason)
        self._record(tel, state="running")
        return tel
