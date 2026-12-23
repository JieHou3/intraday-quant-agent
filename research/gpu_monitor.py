"""RTX 4070 8GB VRAM monitoring, adaptive batch sizing, and OOM-safe execution helpers.

Designed for laptop/desktop 8GB GPUs (e.g. NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB):
- Samples `nvidia-smi` in a lightweight background daemon thread while GPU tasks run.
- Tracks baseline/peak VRAM, mean/peak GPU utilization, peak temperature, and peak power draw.
- Provides adaptive VRAM batch sizing and a single-step halving / optional CPU fallback helper
  so VRAM stays safely within budget (default 6144 MiB / 6 GB) without sacrificing throughput.
"""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")

DEFAULT_VRAM_BUDGET_MIB = 6144.0
DEFAULT_MAX_TEMP_C = 86.0


def _parse_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]", "UNKNOWN"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_nvidia_smi_csv(line: str) -> dict[str, Any] | None:
    """Parse one line from `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 8:
        return None
    return {
        "name": parts[0],
        "temp_c": _parse_float(parts[1]),
        "gpu_util_pct": _parse_float(parts[2]),
        "mem_util_pct": _parse_float(parts[3]),
        "mem_used_mib": _parse_float(parts[4]),
        "mem_total_mib": _parse_float(parts[5]),
        "power_w": _parse_float(parts[6]),
        "sm_clock_mhz": _parse_float(parts[7]),
    }


def query_gpu_snapshot(timeout: int = 5) -> dict[str, Any] | None:
    """Query current GPU metrics via nvidia-smi (returns None if unavailable)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.current.graphics",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception:
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    first_line = res.stdout.strip().splitlines()[0]
    return parse_nvidia_smi_csv(first_line)


def check_gpu_health(
    snap: dict[str, Any] | None,
    *,
    vram_budget_mib: float = DEFAULT_VRAM_BUDGET_MIB,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
) -> tuple[bool, str]:
    """Return (healthy, reason) for safe unattended GPU execution."""
    if snap is None:
        return False, "GPU_UNAVAILABLE"
    used = snap.get("mem_used_mib")
    temp = snap.get("temp_c")
    if used is not None and used > vram_budget_mib:
        return False, f"VRAM_OVER_BUDGET:{used:.0f}>{vram_budget_mib:.0f}MiB"
    if temp is not None and temp > max_temp_c:
        return False, f"TEMP_HIGH:{temp:.0f}>{max_temp_c:.0f}C"
    return True, "OK"


def adaptive_vram_batch_size(
    row_bytes: int,
    *,
    mem_used_mib: float = 0.0,
    mem_total_mib: float = 8188.0,
    target_free_fraction: float = 0.70,
    max_vram_mib: float = DEFAULT_VRAM_BUDGET_MIB,
    min_batch: int = 1,
    max_batch: int = 65536,
    safety_multiplier: float = 3.0,
) -> int:
    """Compute a safe max batch size fitting inside remaining 8GB VRAM budget."""
    if row_bytes <= 0:
        raise ValueError("row_bytes must be positive")
    cap_mib = min(float(max_vram_mib), float(mem_total_mib))
    free_to_cap_mib = max(0.0, cap_mib - max(0.0, float(mem_used_mib)))
    usable_bytes = free_to_cap_mib * 1024.0 * 1024.0 * float(target_free_fraction)
    eff_row_bytes = float(row_bytes) * float(safety_multiplier)
    est = int(usable_bytes // eff_row_bytes) if eff_row_bytes > 0 else min_batch
    return max(min_batch, min(max_batch, est))


class GPUMonitor:
    """Context manager sampling `nvidia-smi` every `interval_sec` in a background thread."""

    def __init__(
        self,
        *,
        interval_sec: float = 0.25,
        vram_budget_mib: float = DEFAULT_VRAM_BUDGET_MIB,
        max_temp_c: float = DEFAULT_MAX_TEMP_C,
        sampler: Callable[[], dict[str, Any] | None] = query_gpu_snapshot,
    ) -> None:
        self.interval_sec = float(interval_sec)
        self.vram_budget_mib = float(vram_budget_mib)
        self.max_temp_c = float(max_temp_c)
        self._sampler = sampler
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, Any]] = []
        self._t0: float = 0.0
        self._t1: float = 0.0
        self.baseline: dict[str, Any] | None = None
        self.summary: dict[str, Any] = {}

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            snap = self._sampler()
            if snap is not None:
                self._samples.append(snap)
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "GPUMonitor":
        self._samples = []
        self._stop.clear()
        self.baseline = self._sampler()
        if self.baseline is not None:
            self._samples.append(self.baseline)
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run_loop, name="gpu_monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t1 = time.perf_counter()
        end_snap = self._sampler()
        if end_snap is not None:
            self._samples.append(end_snap)
        self.summary = self._build_summary()

    def _build_summary(self) -> dict[str, Any]:
        elapsed = max(0.0, self._t1 - self._t0)
        if not self._samples:
            return {
                "available": False,
                "samples_count": 0,
                "elapsed_sec": round(elapsed, 4),
            }
        used_vals = [s["mem_used_mib"] for s in self._samples if s.get("mem_used_mib") is not None]
        util_vals = [s["gpu_util_pct"] for s in self._samples if s.get("gpu_util_pct") is not None]
        temp_vals = [s["temp_c"] for s in self._samples if s.get("temp_c") is not None]
        pwr_vals = [s["power_w"] for s in self._samples if s.get("power_w") is not None]
        base_used = self.baseline.get("mem_used_mib") if self.baseline else (used_vals[0] if used_vals else None)
        peak_used = max(used_vals) if used_vals else None
        peak_temp = max(temp_vals) if temp_vals else None
        return {
            "available": True,
            "name": self._samples[0].get("name", "unknown"),
            "samples_count": len(self._samples),
            "elapsed_sec": round(elapsed, 4),
            "vram_baseline_mib": round(base_used, 1) if base_used is not None else None,
            "vram_peak_mib": round(peak_used, 1) if peak_used is not None else None,
            "vram_delta_mib": round(peak_used - base_used, 1) if (peak_used is not None and base_used is not None) else None,
            "vram_total_mib": self._samples[0].get("mem_total_mib"),
            "vram_within_budget": bool(peak_used <= self.vram_budget_mib) if peak_used is not None else True,
            "gpu_util_mean_pct": round(sum(util_vals) / len(util_vals), 1) if util_vals else None,
            "gpu_util_peak_pct": round(max(util_vals), 1) if util_vals else None,
            "temp_peak_c": round(peak_temp, 1) if peak_temp is not None else None,
            "temp_within_budget": bool(peak_temp <= self.max_temp_c) if peak_temp is not None else True,
            "power_peak_w": round(max(pwr_vals), 1) if pwr_vals else None,
        }


def run_with_oom_backoff(
    fn: Callable[[int, str], T],
    *,
    initial_batch_size: int,
    device: str = "GPU",
    allow_cpu_fallback: bool = True,
) -> tuple[T, dict[str, Any]]:
    """Run `fn(batch_size, device)` with one-step batch halving on OOM and optional CPU fallback."""
    attempts: list[dict[str, Any]] = []
    batch = max(1, int(initial_batch_size))
    try:
        res = fn(batch, device)
        attempts.append({"batch_size": batch, "device": device, "status": "OK"})
        return res, {"final_batch_size": batch, "final_device": device, "attempts": attempts}
    except Exception as exc:
        msg = str(exc).lower()
        is_oom = ("out of memory" in msg) or ("oom" in msg) or ("cuda error" in msg and "memory" in msg)
        attempts.append({"batch_size": batch, "device": device, "status": f"ERR:{type(exc).__name__}", "is_oom": is_oom})
        if not is_oom:
            raise

    half = max(1, batch // 2)
    if device.upper() == "GPU" and half < batch:
        try:
            res = fn(half, device)
            attempts.append({"batch_size": half, "device": device, "status": "OK"})
            return res, {"final_batch_size": half, "final_device": device, "attempts": attempts}
        except Exception as exc:
            attempts.append({"batch_size": half, "device": device, "status": f"ERR:{type(exc).__name__}"})
            if not allow_cpu_fallback:
                raise
    elif not allow_cpu_fallback:
        raise RuntimeError(f"OOM on {device} at batch_size={batch}")

    res = fn(half, "CPU")
    attempts.append({"batch_size": half, "device": "CPU", "status": "OK_FALLBACK"})
    return res, {"final_batch_size": half, "final_device": "CPU", "attempts": attempts}
