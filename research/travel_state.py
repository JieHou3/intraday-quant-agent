"""Travel Runbook infrastructure: Zero-token quota gate & single-writer checkpoint state machine.

Implements the safety and resource rules of discussion/TRAVEL_RUNBOOK.md:
- Reads local Antigravity quota strictly via official `agy.exe usage --json` (0 tokens).
- Evaluates 5% hard floor + safety margin across BOTH 5-hour and weekly buckets
  (plus 3p Claude/GPT buckets when `require_3p=True`).
- Never guesses reset windows; missing/corrupt/expired readings yield WAIT_QUOTA_UNKNOWN.
- Stores sanitized state outside OneDrive with atomic .tmp -> os.replace writes,
  PID-liveness lease checking, STOP sentinel detection, and fold-level shard resume.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_AGY_PATH = r"C:\Users\Jie Hou\AppData\Local\agy\bin\agy.exe"
DEFAULT_STATE_DIR = Path(r"C:\Users\Jie Hou\.quant_r4_state")


def _parse_iso_utc(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            # Conservative: assume alive if unable to verify on Windows
            return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _unknown_quota(reason: str, read_at_utc: str | None = None) -> dict[str, Any]:
    now_str = read_at_utc or _format_iso_utc(datetime.now(timezone.utc))
    return {
        "ok": False,
        "source": "agy_usage_json",
        "read_at_utc": now_str,
        "error": reason,
        "buckets": {
            "gemini_5h": {"remaining_pct": None, "reset_at_utc": None},
            "gemini_weekly": {"remaining_pct": None, "reset_at_utc": None},
            "p3_5h": {"remaining_pct": None, "reset_at_utc": None},
            "p3_weekly": {"remaining_pct": None, "reset_at_utc": None},
        },
    }


def parse_agy_usage_json(raw_json: str, read_at_utc: str | None = None) -> dict[str, Any]:
    """Parse sanitized quota buckets from `agy.exe usage --json` output."""
    now_str = read_at_utc or _format_iso_utc(datetime.now(timezone.utc))
    try:
        payload = json.loads(raw_json)
    except Exception as exc:
        return _unknown_quota(f"JSON_PARSE_ERROR: {exc}", now_str)

    if not isinstance(payload, dict) or payload.get("status") != "SUCCESS":
        status = payload.get("status") if isinstance(payload, dict) else type(payload).__name__
        return _unknown_quota(f"NON_SUCCESS_STATUS: {status}", now_str)

    cmd_data = ((payload.get("command") or {}).get("data")) or {}
    groups = cmd_data.get("groups") or []
    id_map = {
        "gemini-5h": "gemini_5h",
        "gemini-weekly": "gemini_weekly",
        "3p-5h": "p3_5h",
        "3p-weekly": "p3_weekly",
    }
    buckets: dict[str, dict[str, Any]] = {
        v: {"remaining_pct": None, "reset_at_utc": None} for v in id_map.values()
    }

    for grp in groups:
        if not isinstance(grp, dict):
            continue
        for b in grp.get("buckets") or []:
            if not isinstance(b, dict):
                continue
            bid = b.get("id")
            if bid not in id_map:
                continue
            frac = b.get("remaining_fraction")
            rem_pct: float | None = None
            if isinstance(frac, (int, float)) and not isinstance(frac, bool) and math.isfinite(float(frac)):
                val = float(frac) * 100.0
                if 0.0 <= val <= 100.0:
                    rem_pct = round(val, 4)
            reset_dt = _parse_iso_utc(b.get("reset_time"))
            buckets[id_map[bid]] = {
                "remaining_pct": rem_pct,
                "reset_at_utc": _format_iso_utc(reset_dt),
            }

    return {
        "ok": True,
        "source": "agy_usage_json",
        "read_at_utc": now_str,
        "error": None,
        "buckets": buckets,
    }


def query_local_quota(agy_path: str = DEFAULT_AGY_PATH, timeout: int = 20) -> dict[str, Any]:
    """Invoke official `agy.exe usage --json` (0 tokens) and return sanitized quota snapshot."""
    now_str = _format_iso_utc(datetime.now(timezone.utc))
    if not Path(agy_path).exists():
        return _unknown_quota(f"AGY_NOT_FOUND: {agy_path}", now_str)
    try:
        proc = subprocess.run(
            [agy_path, "usage", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _unknown_quota("AGY_USAGE_TIMEOUT", now_str)
    except Exception as exc:
        return _unknown_quota(f"AGY_USAGE_EXEC_ERROR: {exc}", now_str)

    if proc.returncode != 0:
        return _unknown_quota(f"AGY_USAGE_EXIT_{proc.returncode}", now_str)
    return parse_agy_usage_json(proc.stdout, read_at_utc=now_str)


def evaluate_quota_gate(
    quota: dict[str, Any],
    *,
    now_utc: datetime,
    stop_at_utc: datetime | None = None,
    min_pct: float = 5.0,
    safety_margin_pct: float = 5.0,
    require_3p: bool = False,
    buffer_minutes: int = 10,
    max_reading_age_minutes: int = 30,
) -> dict[str, Any]:
    """Evaluate TRAVEL_RUNBOOK Section 2 quota gate without guessing reset windows."""
    now_u = now_utc.astimezone(timezone.utc)
    if stop_at_utc is not None and now_u >= stop_at_utc.astimezone(timezone.utc):
        return {
            "action": "STOP_DEADLINE",
            "allow_new_work": False,
            "reason": "Reached stop_at_utc deadline.",
            "blocked_buckets": [],
            "tight_buckets": [],
            "next_check_utc": None,
        }

    if not isinstance(quota, dict) or not quota.get("ok"):
        return {
            "action": "WAIT_QUOTA_UNKNOWN",
            "allow_new_work": False,
            "reason": f"Quota reading unavailable: {quota.get('error') if isinstance(quota, dict) else 'INVALID'}",
            "blocked_buckets": [],
            "tight_buckets": [],
            "next_check_utc": None,
        }

    read_dt = _parse_iso_utc(quota.get("read_at_utc"))
    if read_dt is None or (now_u - read_dt) > timedelta(minutes=max_reading_age_minutes):
        return {
            "action": "WAIT_QUOTA_UNKNOWN",
            "allow_new_work": False,
            "reason": "Quota reading timestamp missing or stale.",
            "blocked_buckets": [],
            "tight_buckets": [],
            "next_check_utc": None,
        }

    required = ["gemini_5h", "gemini_weekly"]
    if require_3p:
        required.extend(["p3_5h", "p3_weekly"])

    buckets = quota.get("buckets") or {}
    unknown_buckets: list[str] = []
    blocked: list[tuple[str, float, datetime | None]] = []
    tight: list[tuple[str, float, datetime | None]] = []

    for name in required:
        b = buckets.get(name) or {}
        rem = b.get("remaining_pct")
        if not isinstance(rem, (int, float)) or isinstance(rem, bool) or not math.isfinite(float(rem)):
            unknown_buckets.append(name)
            continue
        rem_f = float(rem)
        if rem_f < 0.0 or rem_f > 100.0:
            unknown_buckets.append(name)
            continue
        r_dt = _parse_iso_utc(b.get("reset_at_utc"))
        if rem_f <= min_pct:
            blocked.append((name, rem_f, r_dt))
        elif rem_f <= (min_pct + safety_margin_pct):
            tight.append((name, rem_f, r_dt))

    if unknown_buckets:
        return {
            "action": "WAIT_QUOTA_UNKNOWN",
            "allow_new_work": False,
            "reason": f"Missing or invalid remaining_pct for: {', '.join(unknown_buckets)}",
            "blocked_buckets": unknown_buckets,
            "tight_buckets": [],
            "next_check_utc": None,
        }

    if blocked:
        reset_times: list[datetime] = []
        for name, _, r_dt in blocked:
            if r_dt is None or r_dt <= now_u:
                return {
                    "action": "WAIT_QUOTA_UNKNOWN",
                    "allow_new_work": False,
                    "reason": f"Blocked bucket '{name}' lacks a valid future reset_at_utc; refusing to guess.",
                    "blocked_buckets": [x[0] for x in blocked],
                    "tight_buckets": [x[0] for x in tight],
                    "next_check_utc": None,
                }
            reset_times.append(r_dt)
        next_check = max(reset_times) + timedelta(minutes=buffer_minutes)
        if stop_at_utc is not None and next_check >= stop_at_utc.astimezone(timezone.utc):
            return {
                "action": "STOP_BEFORE_RESET",
                "allow_new_work": False,
                "reason": "Next quota reset + buffer exceeds stop_at_utc.",
                "blocked_buckets": [x[0] for x in blocked],
                "tight_buckets": [x[0] for x in tight],
                "next_check_utc": _format_iso_utc(next_check),
            }
        details = ", ".join(f"{n}={v:.2f}%" for n, v, _ in blocked)
        return {
            "action": "WAIT_QUOTA",
            "allow_new_work": False,
            "reason": f"Quota <= {min_pct:.1f}% ({details}).",
            "blocked_buckets": [x[0] for x in blocked],
            "tight_buckets": [x[0] for x in tight],
            "next_check_utc": _format_iso_utc(next_check),
        }

    if tight:
        reset_times = [r_dt for _, _, r_dt in tight if r_dt is not None and r_dt > now_u]
        next_check_str = _format_iso_utc(max(reset_times) + timedelta(minutes=buffer_minutes)) if reset_times else None
        details = ", ".join(f"{n}={v:.2f}%" for n, v, _ in tight)
        return {
            "action": "WAIT_SAFETY_MARGIN",
            "allow_new_work": False,
            "reason": f"Within safety margin ({min_pct:.1f}%..{min_pct + safety_margin_pct:.1f}%): {details}.",
            "blocked_buckets": [],
            "tight_buckets": [x[0] for x in tight],
            "next_check_utc": next_check_str,
        }

    return {
        "action": "PROCEED",
        "allow_new_work": True,
        "reason": f"All required buckets > {min_pct + safety_margin_pct:.1f}%.",
        "blocked_buckets": [],
        "tight_buckets": [],
        "next_check_utc": None,
    }


@dataclass
class TravelStateStore:
    """Single-writer atomic checkpoint & lease manager stored outside OneDrive."""

    state_dir: Path = DEFAULT_STATE_DIR
    filename: str = "run_state.json"

    def __post_init__(self) -> None:
        self.state_dir = Path(self.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / self.filename
        self.stop_path = self.state_dir / "STOP"

    def is_stop_requested(self) -> bool:
        return self.stop_path.exists()

    def load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save_atomic(self, state: dict[str, Any]) -> None:
        state = dict(state)
        state["heartbeat_utc"] = _format_iso_utc(datetime.now(timezone.utc))
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def acquire_lease(self, owner: str, pid: int | None = None) -> tuple[bool, str]:
        if self.is_stop_requested():
            return False, "STOP_SENTINEL_PRESENT"
        cur = self.load()
        cur_owner = cur.get("lease_owner")
        cur_pid = cur.get("lease_pid")
        if cur_owner and cur_owner != owner:
            if isinstance(cur_pid, int) and _pid_is_alive(cur_pid):
                return False, f"ACTIVE_LEASE_HELD_BY:{cur_owner}(pid={cur_pid})"
        cur["lease_owner"] = owner
        cur["lease_pid"] = int(pid if pid is not None else os.getpid())
        self.save_atomic(cur)
        return True, "ACQUIRED"

    def release_lease(self, owner: str) -> None:
        cur = self.load()
        if cur.get("lease_owner") == owner:
            cur["lease_owner"] = None
            cur["lease_pid"] = None
            self.save_atomic(cur)

    def update_with_quota(
        self,
        quota: dict[str, Any],
        gate: dict[str, Any],
        **fields: Any,
    ) -> dict[str, Any]:
        cur = self.load()
        buckets = (quota or {}).get("buckets") or {}
        g5 = buckets.get("gemini_5h") or {}
        gw = buckets.get("gemini_weekly") or {}
        cur.update(fields)
        cur.setdefault("artifact_hashes", {})
        cur.setdefault("completed_folds", [])
        cur.setdefault("gpu_minutes_today", 0.0)
        cur.update({
            "quota_source": (quota or {}).get("source", "agy_usage_json"),
            "read_at": (quota or {}).get("read_at_utc"),
            "remaining_5h_pct": g5.get("remaining_pct"),
            "remaining_week_pct": gw.get("remaining_pct"),
            "reset_5h_at": g5.get("reset_at_utc"),
            "reset_week_at": gw.get("reset_at_utc"),
            "next_check_at": gate.get("next_check_utc"),
            "next_action": gate.get("action"),
            "last_error": (quota or {}).get("error") if not (quota or {}).get("ok") else cur.get("last_error"),
        })
        self.save_atomic(cur)
        return cur
