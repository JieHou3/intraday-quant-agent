"""Unit tests for RTX 4070 8GB VRAM monitoring and OOM backoff helpers."""
from __future__ import annotations

from research.gpu_monitor import (
    GPUMonitor,
    adaptive_vram_batch_size,
    check_gpu_health,
    parse_nvidia_smi_csv,
    run_with_oom_backoff,
)


def test_parse_nvidia_smi_csv_and_health():
    line = "NVIDIA GeForce RTX 4070 Laptop GPU, 61, 45, 22, 1250, 8188, 65.4, 2175"
    snap = parse_nvidia_smi_csv(line)
    assert snap is not None
    assert snap["name"] == "NVIDIA GeForce RTX 4070 Laptop GPU"
    assert snap["mem_used_mib"] == 1250.0
    assert snap["mem_total_mib"] == 8188.0
    assert snap["temp_c"] == 61.0
    ok, rsn = check_gpu_health(snap)
    assert ok is True and rsn == "OK"

    ok_v, rsn_v = check_gpu_health({**snap, "mem_used_mib": 7000.0}, vram_budget_mib=6144.0)
    assert ok_v is False and rsn_v.startswith("VRAM_OVER_BUDGET")
    ok_t, rsn_t = check_gpu_health({**snap, "temp_c": 90.0}, max_temp_c=86.0)
    assert ok_t is False and rsn_t.startswith("TEMP_HIGH")


def test_adaptive_batch_size_respects_budget():
    bs = adaptive_vram_batch_size(row_bytes=4096, mem_used_mib=1024.0, mem_total_mib=8188.0, max_vram_mib=6144.0)
    assert bs >= 1
    # Full memory still returns min_batch=1 safely
    assert adaptive_vram_batch_size(row_bytes=4096, mem_used_mib=6500.0, max_vram_mib=6144.0) == 1
    # Higher row_bytes produces smaller batch
    bs_big = adaptive_vram_batch_size(row_bytes=65536, mem_used_mib=1024.0, mem_total_mib=8188.0, max_vram_mib=6144.0)
    assert bs_big < bs


def test_gpu_monitor_context_manager_mocked():
    seq = iter([
        {"name": "RTX4070", "mem_used_mib": 100.0, "mem_total_mib": 8188.0, "gpu_util_pct": 10.0, "temp_c": 55.0, "power_w": 15.0},
        {"name": "RTX4070", "mem_used_mib": 900.0, "mem_total_mib": 8188.0, "gpu_util_pct": 85.0, "temp_c": 70.0, "power_w": 80.0},
        {"name": "RTX4070", "mem_used_mib": 300.0, "mem_total_mib": 8188.0, "gpu_util_pct": 20.0, "temp_c": 60.0, "power_w": 25.0},
    ])
    last = {"name": "RTX4070", "mem_used_mib": 300.0, "mem_total_mib": 8188.0, "gpu_util_pct": 20.0, "temp_c": 60.0, "power_w": 25.0}

    def _samp():
        return next(seq, last)

    with GPUMonitor(interval_sec=0.02, sampler=_samp) as mon:
        pass
    s = mon.summary
    assert s["available"] is True
    assert s["vram_baseline_mib"] == 100.0
    assert s["vram_peak_mib"] == 900.0
    assert s["vram_delta_mib"] == 800.0
    assert s["vram_within_budget"] is True
    assert s["temp_peak_c"] == 70.0


def test_run_with_oom_backoff_halves_then_falls_back():
    calls = []

    def _always_oom_gpu(bs, dev):
        calls.append((bs, dev))
        if dev == "GPU":
            raise RuntimeError("CUDA out of memory")
        return "cpu_ok"

    val, meta = run_with_oom_backoff(_always_oom_gpu, initial_batch_size=64, device="GPU")
    assert val == "cpu_ok"
    assert calls == [(64, "GPU"), (32, "GPU"), (32, "CPU")]
    assert meta["final_device"] == "CPU"
