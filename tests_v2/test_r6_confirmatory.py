"""Unit tests for R6-ORMOM-OOU statistical, bootstrap, null, and verdict logic."""
from __future__ import annotations

import numpy as np
import pytest

from research.run_r6_confirmatory import (
    evaluate_r6_verdict,
    holm_adjust,
    moving_block_bootstrap_1d,
    synchronous_sign_flip_null,
    worst_b_bootstrap,
)


def test_moving_block_bootstrap_and_worst_b():
    rng = np.random.default_rng(7)
    x = rng.normal(loc=0.05, scale=0.10, size=400)
    res = moving_block_bootstrap_1d(x, block_len=5, n_boot=500, seed=42)
    assert res["mean"] == pytest.approx(float(x.mean()), rel=1e-9)
    assert res["lb95"] < res["lb90"] < res["mean"]
    assert res["p_one_sided"] >= 1.0 / (500 + 1)
    assert res["p_one_sided"] <= 1.0
    assert res["t_stat"] > 0.0

    wb = worst_b_bootstrap(x, block_lengths=[1, 5, 10, 20], n_boot=400, seed=42)
    assert set(wb["by_b"].keys()) == {"b1", "b5", "b10", "b20"}
    assert wb["worst_lb90"] == min(v["lb90"] for v in wb["by_b"].values())
    assert wb["worst_p_one_sided"] == max(v["p_one_sided"] for v in wb["by_b"].values())


def test_holm_adjust_monotonic():
    adj = holm_adjust([0.02, 0.04, 0.20])
    assert adj == pytest.approx([0.06, 0.08, 0.20])


def test_synchronous_sign_flip_null_detects_strong_signal_and_preserves_zero():
    rng = np.random.default_rng(123)
    d = np.ones((200, 10))
    r_strong = rng.normal(loc=0.3, scale=0.5, size=(200, 10))
    res_s = synchronous_sign_flip_null(d, r_strong, n_worlds=300, seed=1)
    assert res_s["emp_p_one_sided"] < 0.01

    r_zero = rng.normal(loc=0.0, scale=0.5, size=(200, 10))
    res_z = synchronous_sign_flip_null(d, r_zero, n_worlds=300, seed=1)
    assert res_z["null_std"] > 0.0
    assert 0.0 < res_z["emp_p_one_sided"] <= 1.0


def test_evaluate_r6_verdict_all_branches():
    assert evaluate_r6_verdict(
        h1_pass=True, h1_ic=0.04, h1_gross_bps=5.0, h1_worst_p=0.05,
        g2_pass=True, g3_pass=True, g4_pass=True, g5_passed_count=3, mkt_burnin_net_usd=100.0
    ) == "GO"
    assert evaluate_r6_verdict(
        h1_pass=True, h1_ic=0.04, h1_gross_bps=5.0, h1_worst_p=0.05,
        g2_pass=True, g3_pass=False, g4_pass=True, g5_passed_count=3, mkt_burnin_net_usd=10.0
    ) == "CONDITIONAL_GO_MKT"
    assert evaluate_r6_verdict(
        h1_pass=False, h1_ic=-0.01, h1_gross_bps=1.0, h1_worst_p=0.70,
        g2_pass=False, g3_pass=False, g4_pass=True, g5_passed_count=1, mkt_burnin_net_usd=-50.0
    ) == "NO_GO"
    assert evaluate_r6_verdict(
        h1_pass=False, h1_ic=0.02, h1_gross_bps=2.5, h1_worst_p=0.22,
        g2_pass=True, g3_pass=False, g4_pass=True, g5_passed_count=2, mkt_burnin_net_usd=-5.0
    ) == "INCONCLUSIVE"
