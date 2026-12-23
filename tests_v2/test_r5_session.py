"""Unit tests for research/r5_session.py (causal 8 features, z-score, block-length sensitivity, Holm, P1-P4)."""
from __future__ import annotations

import numpy as np

from research.r5_session import (
    block_bootstrap_sensitivity,
    compute_r5_raw_features_and_target,
    evaluate_r5_verdict,
    holm_adjust,
    rolling_zscore_features,
)


def test_r5_features_strictly_causal_under_future_mutation():
    rng = np.random.default_rng(20261224)
    D, S = 90, 3
    eps = rng.standard_normal((D, S, 390)) * 0.0005
    logp = np.cumsum(eps.reshape(D * S, 390), axis=1).reshape(D, S, 390) + np.log(100.0)
    # Build continuous close->open progression
    day_offset = np.arange(D)[:, None, None] * 0.01
    C = np.exp(logp + day_offset)
    O = C * np.exp(-eps * 0.5)
    H = np.maximum(O, C) * 1.0003
    L = np.minimum(O, C) * 0.9997
    V = rng.uniform(1000.0, 5000.0, size=(D, S, 390))

    X1, y1, s1, v1 = compute_r5_raw_features_and_target(O, H, L, C, V, spy_idx=2)
    Z1 = rolling_zscore_features(X1, window=60)

    # Mutate day d=75 from slot 15 (09:45) onward AND all future days d >= 76
    O2, H2, L2, C2, V2 = O.copy(), H.copy(), L.copy(), C.copy(), V.copy()
    O2[75, :, 15:] *= 1.5
    O2[75, :, 380:] *= 1.1  # shift exit relative to entry so target y[75] differs
    H2[75, :, 15:] *= 1.5
    L2[75, :, 15:] *= 1.5
    C2[75, :, 15:] *= 1.5
    V2[75, :, 15:] *= 3.0
    O2[76:] *= 2.0
    H2[76:] *= 2.0
    L2[76:] *= 2.0
    C2[76:] *= 2.0

    X2, y2, s2, v2 = compute_r5_raw_features_and_target(O2, H2, L2, C2, V2, spy_idx=2)
    Z2 = rolling_zscore_features(X2, window=60)

    # All features on day <= 75 MUST be bitwise identical!
    assert np.allclose(X1[:76], X2[:76], equal_nan=True)
    assert np.allclose(Z1[:76], Z2[:76], equal_nan=True)
    assert np.allclose(s1[:76], s2[:76], equal_nan=True)
    # Target y on day 75 MUST differ (it uses O[15:50] / O[09:45])
    assert not np.allclose(y1[75], y2[75])


def test_block_bootstrap_holm_and_verdict_gates():
    rng = np.random.default_rng(42)
    # Strong positive series should clear all block lengths
    pos = rng.normal(0.05, 0.2, size=500)
    res_pos = block_bootstrap_sensitivity(pos, n_boot=1000, seed=42)
    assert res_pos["worst_lb_95"] > 0.0
    assert res_pos["dependence_fragile"] is False

    # Holm adjustment
    h = holm_adjust({"A0": 0.04, "A1": 0.01, "A2": 0.03})
    assert h["A1"] == 0.03
    assert h["A2"] == 0.06
    assert h["A0"] == 0.06

    # Underpowered blocks NO_GO
    v_up = evaluate_r5_verdict(
        emp_p_holm=0.5, worst_lb_ic=-0.01, net_at_eff_cost=-100.0, worst_p_net_gt_0=0.2,
        net_at_5bps=-500.0, loso_pos_count=2, n_symbols=12, max_sym_gross_share=0.8,
        pos_quarter_frac=0.3, beats_always_long=False, short_leg_gross=-10.0,
        gate_fpr=0.04, gate_power_065=0.72, dependence_fragile=False,
    )
    assert v_up["verdict"] == "UNDERPOWERED"
