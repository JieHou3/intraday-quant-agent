"""Offline unit tests for research/alpaca_data.py (sealed window, locked dirs, pagination, redaction)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.alpaca_data import (
    cache_alpaca_bars,
    fetch_alpaca_bars_df,
    fetch_alpaca_multi_quotes_snapshot,
    fetch_alpaca_quotes_window,
    validate_fetch_request,
)


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _FakeHttp:
    def __init__(self, responses: list[_FakeResp]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {})})
        return self._responses.pop(0)


def test_sealed_window_blocked(tmp_path: Path):
    for bad_end in ("2026-05-23T14:00:00Z", "2026-06-01T14:00:00Z", "2026-11-30T20:00:00Z"):
        with pytest.raises(ValueError, match="SEALED_WINDOW_BLOCKED"):
            validate_fetch_request(
                symbol="TSLA",
                start_ts="2025-01-02T14:30:00Z",
                end_ts=bad_end,
                feed="sip",
                adjustment="split",
                out_dir=tmp_path,
            )


def test_forbidden_locked_out_dirs_blocked():
    repo_root = Path(__file__).resolve().parent.parent
    for locked in ("data/sip_3y", "data/raw", "data/sip_3y/sub"):
        with pytest.raises(ValueError, match="FORBIDDEN_OUT_DIR"):
            validate_fetch_request(
                symbol="TSLA",
                start_ts="2025-01-02T14:30:00Z",
                end_ts="2025-01-02T20:00:00Z",
                feed="sip",
                adjustment="split",
                out_dir=repo_root / locked,
            )


def test_pagination_dedup_manifest_and_credential_redaction(tmp_path: Path):
    keys_file = tmp_path / "dummy_keys.txt"
    fake_secret = "SUPER_SECRET_VALUE_999"
    keys_file.write_text(f"key: FAKE_KEY_111\nsecret: {fake_secret}\n", encoding="utf-8")

    p1 = _FakeResp(
        200,
        {
            "bars": {
                "AAPL": [
                    {"t": "2025-05-15T13:30:00Z", "o": 200.0, "h": 200.5, "l": 199.8, "c": 200.2, "v": 1000, "vw": 200.1, "n": 25},
                    {"t": "2025-05-15T13:31:00Z", "o": 200.2, "h": 200.6, "l": 200.1, "c": 200.4, "v": 900, "vw": 200.3, "n": 20},
                ]
            },
            "next_page_token": "tok_page_2",
        },
    )
    p2 = _FakeResp(
        200,
        {
            "bars": {
                "AAPL": [
                    # Intentional duplicate timestamp to verify deduplication
                    {"t": "2025-05-15T13:31:00Z", "o": 200.2, "h": 200.6, "l": 200.1, "c": 200.45, "v": 950, "vw": 200.32, "n": 22},
                    {"t": "2025-05-15T13:32:00Z", "o": 200.45, "h": 200.8, "l": 200.4, "c": 200.7, "v": 1100, "vw": 200.6, "n": 30},
                ]
            },
            "next_page_token": None,
        },
    )
    http = _FakeHttp([p1, p2])
    meta = cache_alpaca_bars(
        "AAPL",
        "2025-05-15T13:30:00Z",
        "2025-05-15T13:35:00Z",
        out_dir=tmp_path / "cache",
        feed="sip",
        adjustment="split",
        keys_file=keys_file,
        session_http=http,
    )
    assert meta["rows"] == 3
    assert len(http.calls) == 2
    assert (tmp_path / "cache" / "fetch_manifest.json").exists()
    man = json.loads((tmp_path / "cache" / "fetch_manifest.json").read_text(encoding="utf-8"))
    assert man[0]["sha256"] == meta["sha256"]

    # HTTP error must NOT leak key/secret strings
    err_http = _FakeHttp([_FakeResp(403, {"message": "forbidden"})])
    with pytest.raises(RuntimeError, match="ALPACA_HTTP_ERROR status=403") as exc_info:
        fetch_alpaca_bars_df(
            "AAPL",
            "2025-05-15T13:30:00Z",
            "2025-05-15T13:35:00Z",
            feed="sip",
            keys_file=keys_file,
            session_http=err_http,
        )
    assert "FAKE_KEY_111" not in str(exc_info.value)
    assert fake_secret not in str(exc_info.value)


def test_quotes_window_sealed_guard_parsing_and_redaction(tmp_path: Path):
    keys_file = tmp_path / "dummy_keys.txt"
    fake_secret = "QUOTE_SECRET_777"
    keys_file.write_text(f"key: QKEY_111\nsecret: {fake_secret}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SEALED_WINDOW_BLOCKED"):
        fetch_alpaca_quotes_window(
            "TSLA", "2026-06-01T13:45:00Z", "2026-06-01T13:45:10Z", keys_file=keys_file, session_http=_FakeHttp([])
        )

    q_http = _FakeHttp([
        _FakeResp(200, {
            "quotes": {
                "TSLA": [
                    {"t": "2025-05-15T13:45:00.1Z", "bp": 300.00, "bs": 2, "ap": 300.04, "as": 3},
                    {"t": "2025-05-15T13:45:00.5Z", "bp": 300.00, "bs": 1, "ap": 0.0, "as": 0},  # invalid filtered
                ]
            }
        })
    ])
    qdf = fetch_alpaca_quotes_window(
        "TSLA", "2025-05-15T13:45:00Z", "2025-05-15T13:45:10Z", feed="sip", keys_file=keys_file, session_http=q_http
    )
    assert len(qdf) == 1
    assert qdf["ask_price"].iloc[0] == 300.04

    err_http = _FakeHttp([_FakeResp(403, {"message": "denied"})])
    with pytest.raises(RuntimeError, match="ALPACA_QUOTES_HTTP_ERROR status=403") as exc_info:
        fetch_alpaca_quotes_window(
            "TSLA", "2025-05-15T13:45:00Z", "2025-05-15T13:45:10Z", feed="sip", keys_file=keys_file, session_http=err_http
        )
    assert "QKEY_111" not in str(exc_info.value)
    assert fake_secret not in str(exc_info.value)


def test_multi_quotes_snapshot_earliest_valid_and_sealed_guard(tmp_path: Path):
    keys_file = tmp_path / "dummy_keys.txt"
    fake_secret = "MULTI_SECRET_888"
    keys_file.write_text(f"key: MKEY_111\nsecret: {fake_secret}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SEALED_WINDOW_BLOCKED"):
        fetch_alpaca_multi_quotes_snapshot(
            ["SPY", "QQQ"],
            "2026-06-01T13:45:00.5Z",
            "2026-06-01T13:45:05Z",
            keys_file=keys_file,
            session_http=_FakeHttp([]),
        )

    http = _FakeHttp([
        _FakeResp(200, {
            "quotes": {
                "SPY": [
                    {"t": "2025-05-15T13:45:00.600Z", "bp": 590.00, "bs": 5, "ap": 590.02, "as": 4},
                    {"t": "2025-05-15T13:45:00.900Z", "bp": 590.01, "bs": 3, "ap": 590.04, "as": 2},
                ],
                "QQQ": [
                    {"t": "2025-05-15T13:45:00.550Z", "bp": 0.0, "bs": 0, "ap": 510.0, "as": 1},
                    {"t": "2025-05-15T13:45:00.700Z", "bp": 509.98, "bs": 4, "ap": 510.02, "as": 5},
                ],
            },
            "next_page_token": None,
        })
    ])
    snap = fetch_alpaca_multi_quotes_snapshot(
        ["SPY", "QQQ"],
        "2025-05-15T13:45:00.5Z",
        "2025-05-15T13:45:05Z",
        keys_file=keys_file,
        session_http=http,
    )
    assert set(snap.keys()) == {"SPY", "QQQ"}
    assert snap["SPY"]["timestamp"] == "2025-05-15T13:45:00.600Z"
    assert snap["QQQ"]["timestamp"] == "2025-05-15T13:45:00.700Z"
    assert snap["SPY"]["half_spread_bps"] == pytest.approx((0.01 / 590.01) * 1e4, rel=1e-6)

    err_http = _FakeHttp([_FakeResp(429, {"message": "rate limit"})])
    with pytest.raises(RuntimeError, match="ALPACA_MULTI_QUOTES_HTTP_ERROR status=429") as exc_info:
        fetch_alpaca_multi_quotes_snapshot(
            ["SPY"],
            "2025-05-15T13:45:00.5Z",
            "2025-05-15T13:45:05Z",
            keys_file=keys_file,
            session_http=err_http,
            max_retries=1,
        )
    assert "MKEY_111" not in str(exc_info.value)
    assert fake_secret not in str(exc_info.value)
