"""Unit tests for R7-MKT-PRE2021 verdict rules."""
from __future__ import annotations

from research.run_r7_pre2021_mkt import evaluate_r7_verdict


def test_evaluate_r7_verdict_branches():
    assert evaluate_r7_verdict(
        pre_ic=-0.01, pre_gross_bps=1.0, clean_ic=0.01, clean_worst_p=0.02,
        clean_null_p=0.02, clean_net_usd=100.0, clean_pos_years=5,
        clean_ex_top10_gross=50.0, clean_dedrifted_ic=0.01,
    ) == "NO_GO_TERMINAL"
    assert evaluate_r7_verdict(
        pre_ic=0.02, pre_gross_bps=-0.5, clean_ic=0.01, clean_worst_p=0.02,
        clean_null_p=0.02, clean_net_usd=100.0, clean_pos_years=5,
        clean_ex_top10_gross=50.0, clean_dedrifted_ic=0.01,
    ) == "NO_GO_TERMINAL"
    assert evaluate_r7_verdict(
        pre_ic=0.03, pre_gross_bps=4.0, clean_ic=0.03, clean_worst_p=0.02,
        clean_null_p=0.03, clean_net_usd=500.0, clean_pos_years=5,
        clean_ex_top10_gross=100.0, clean_dedrifted_ic=0.02,
    ) == "SURVIVE_TO_SHADOW"
    assert evaluate_r7_verdict(
        pre_ic=0.015, pre_gross_bps=1.5, clean_ic=0.012, clean_worst_p=0.20,
        clean_null_p=0.22, clean_net_usd=50.0, clean_pos_years=4,
        clean_ex_top10_gross=-20.0, clean_dedrifted_ic=0.005,
    ) == "UNDERPOWERED_SHADOW_ONLY"
