"""Unit tests for TRAVEL_RUNBOOK quota gate and single-writer checkpoint state machine."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research.travel_state import (
    TravelStateStore,
    evaluate_quota_gate,
    parse_agy_usage_json,
)


def _make_quota(
    *,
    now: datetime,
    g5_pct: float | None = 66.0,
    gw_pct: float | None = 61.0,
    g5_reset_h: float = 3.0,
    gw_reset_h: float = 48.0,
    p3_5_pct: float | None = 100.0,
    p3_w_pct: float | None = 100.0,
    read_age_min: float = 0.0,
) -> dict:
    read_at = (now - timedelta(minutes=read_age_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
    r5 = (now + timedelta(hours=g5_reset_h)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rw = (now + timedelta(hours=gw_reset_h)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "ok": True,
        "source": "agy_usage_json",
        "read_at_utc": read_at,
        "error": None,
        "buckets": {
            "gemini_5h": {"remaining_pct": g5_pct, "reset_at_utc": r5},
            "gemini_weekly": {"remaining_pct": gw_pct, "reset_at_utc": rw},
            "p3_5h": {"remaining_pct": p3_5_pct, "reset_at_utc": r5},
            "p3_weekly": {"remaining_pct": p3_w_pct, "reset_at_utc": rw},
        },
    }


def test_parse_agy_usage_json_sanitizes_and_handles_errors():
    raw = json.dumps({
        "conversation_id": "should-not-propagate",
        "status": "SUCCESS",
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "buckets": [
                            {"id": "gemini-weekly", "remaining_fraction": 0.61, "reset_time": "2026-12-27T00:40:24Z"},
                            {"id": "gemini-5h", "remaining_fraction": 0.66, "reset_time": "2026-12-23T12:41:49Z"},
                        ],
                    },
                    {
                        "name": "Claude and GPT models",
                        "buckets": [
                            {"id": "3p-weekly", "remaining_fraction": 1.0},
                            {"id": "3p-5h", "remaining_fraction": 1.0},
                        ],
                    },
                ]
            },
        },
    })
    parsed = parse_agy_usage_json(raw, read_at_utc="2026-12-23T09:10:00Z")
    assert parsed["ok"] is True
    assert "conversation_id" not in parsed
    assert parsed["buckets"]["gemini_5h"]["remaining_pct"] == 66.0
    assert parsed["buckets"]["gemini_weekly"]["remaining_pct"] == 61.0
    assert parsed["buckets"]["p3_5h"]["remaining_pct"] == 100.0
    assert parsed["buckets"]["p3_5h"]["reset_at_utc"] is None

    bad = parse_agy_usage_json("{not json")
    assert bad["ok"] is False
    assert bad["buckets"]["gemini_5h"]["remaining_pct"] is None


def test_quota_gate_5pct_4pct_unknown_weekly_and_refresh():
    now = datetime(2026, 12, 23, 14, 20, 0, tzinfo=timezone.utc)

    # 1. Exactly 5.0% remaining -> blocked, wait until reset_5h + 10m
    q_5 = _make_quota(now=now, g5_pct=5.0, gw_pct=42.0, g5_reset_h=2.0, gw_reset_h=48.0)
    g_5 = evaluate_quota_gate(q_5, now_utc=now)
    assert g_5["action"] == "WAIT_QUOTA"
    assert g_5["allow_new_work"] is False
    assert g_5["next_check_utc"] == "2026-12-23T16:30:00Z"

    # 2. 4.0% remaining 5h, 42% weekly -> wait until reset_5h + 10m
    q_4 = _make_quota(now=now, g5_pct=4.0, gw_pct=42.0, g5_reset_h=1.6667, gw_reset_h=48.0)
    g_4 = evaluate_quota_gate(q_4, now_utc=now)
    assert g_4["action"] == "WAIT_QUOTA"
    assert g_4["allow_new_work"] is False
    assert g_4["blocked_buckets"] == ["gemini_5h"]

    # 3. Missing / stale quota -> WAIT_QUOTA_UNKNOWN, never guess next_check
    q_miss = _make_quota(now=now, g5_pct=None, gw_pct=42.0)
    g_miss = evaluate_quota_gate(q_miss, now_utc=now)
    assert g_miss["action"] == "WAIT_QUOTA_UNKNOWN"
    assert g_miss["allow_new_work"] is False
    assert g_miss["next_check_utc"] is None

    q_stale = _make_quota(now=now, g5_pct=80.0, gw_pct=80.0, read_age_min=45.0)
    g_stale = evaluate_quota_gate(q_stale, now_utc=now)
    assert g_stale["action"] == "WAIT_QUOTA_UNKNOWN"
    assert g_stale["next_check_utc"] is None

    # 4. Weekly exhausted (3% resetting in 2 days, 80% 5h) -> waits for weekly reset + 10m
    q_wk = _make_quota(now=now, g5_pct=80.0, gw_pct=3.0, g5_reset_h=2.0, gw_reset_h=48.0)
    g_wk = evaluate_quota_gate(q_wk, now_utc=now)
    assert g_wk["action"] == "WAIT_QUOTA"
    assert g_wk["blocked_buckets"] == ["gemini_weekly"]
    assert g_wk["next_check_utc"] == "2026-12-25T14:30:00Z"

    # 5. Both 5h and weekly <= 5% -> waits for the later reset + 10m
    q_both = _make_quota(now=now, g5_pct=2.0, gw_pct=3.0, g5_reset_h=2.0, gw_reset_h=72.0)
    g_both = evaluate_quota_gate(q_both, now_utc=now)
    assert g_both["action"] == "WAIT_QUOTA"
    assert set(g_both["blocked_buckets"]) == {"gemini_5h", "gemini_weekly"}
    assert g_both["next_check_utc"] == "2026-12-26T14:30:00Z"

    # 6. Safety margin (5% < rem <= 10%) -> allow wrap-up only, block new work
    q_tight = _make_quota(now=now, g5_pct=8.0, gw_pct=50.0, g5_reset_h=2.0, gw_reset_h=48.0)
    g_tight = evaluate_quota_gate(q_tight, now_utc=now)
    assert g_tight["action"] == "WAIT_SAFETY_MARGIN"
    assert g_tight["allow_new_work"] is False

    # 7. Refreshed quota -> PROCEED
    q_ok = _make_quota(now=now, g5_pct=66.0, gw_pct=61.0)
    g_ok = evaluate_quota_gate(q_ok, now_utc=now, require_3p=True)
    assert g_ok["action"] == "PROCEED"
    assert g_ok["allow_new_work"] is True

    # 8. Deadline reached before reset -> STOP_BEFORE_RESET
    stop_early = now + timedelta(hours=24)
    g_stop = evaluate_quota_gate(q_wk, now_utc=now, stop_at_utc=stop_early)
    assert g_stop["action"] == "STOP_BEFORE_RESET"
    assert g_stop["allow_new_work"] is False


def test_travel_state_store_atomic_lease_stop_and_resume(tmp_path: Path):
    store = TravelStateStore(state_dir=tmp_path, filename="preflight.json")
    now = datetime(2026, 12, 23, 10, 0, 0, tzinfo=timezone.utc)
    q = _make_quota(now=now)
    g = evaluate_quota_gate(q, now_utc=now)

    ok, msg = store.acquire_lease("owner-a", pid=os.getpid())
    assert ok is True and msg == "ACQUIRED"

    # Another owner cannot steal lease held by a live PID
    ok2, msg2 = store.acquire_lease("owner-b", pid=os.getpid())
    assert ok2 is False and msg2.startswith("ACTIVE_LEASE_HELD_BY:owner-a")

    store.update_with_quota(
        q,
        g,
        run_id="PREFLIGHT-TEST",
        task_id="RESUME_DEMO",
        state="PAUSED_CHECKPOINT",
        completed_folds=["shard_1"],
    )
    store.release_lease("owner-a")

    # Resume skips shard_1 and only processes shard_2
    loaded = store.load()
    assert loaded["lease_owner"] is None
    pending = [s for s in ("shard_1", "shard_2") if s not in loaded["completed_folds"]]
    assert pending == ["shard_2"]

    # STOP sentinel blocks lease acquisition
    (tmp_path / "STOP").write_text("user_stop", encoding="utf-8")
    ok3, msg3 = store.acquire_lease("owner-c", pid=os.getpid())
    assert ok3 is False and msg3 == "STOP_SENTINEL_PRESENT"
