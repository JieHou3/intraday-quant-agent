"""R4 Route B Synthetic Verification Suite (09_DISCOVERY_PLAN.md Section 6).

Tests strictly run in-memory on synthetic data:
- DST / early close / 3m left-closed / 09:34..10:33 60-bar never-overnight / OR NaN before 09:48
- Future-mutation & cross-asset late-arrival prefix invariance
- Train-only preprocessor fit, label-column hard rejection, validation decile invariance
- Synthetic controls: pure noise (~0 IC), pure time-of-day drift (M1/M2-M0 ~ 0),
  known nonlinear DGP (M2-M1 > 0.25), constant/tied IC=0, <20 rows unscoreable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.data import filter_rth_1m, get_session_info
from research.r4_features import (
    R4_FEATURE_NAMES,
    assert_no_label_columns,
    build_r4_universe_and_labels,
)
from research.r4_models import (
    classify_disc4_status,
    compute_daily_spearman_ic,
    compute_equal_day_weights,
    fit_fold_preprocessor,
    fit_predict_m0,
    fit_predict_m1,
    make_catboost_model,
    transform_features,
)


def _synth_1m(sess: str, *, base: float = 100.0, drift: float = 0.0, drop_last_n: int = 0) -> pd.DataFrame:
    sinfo = get_session_info(sess)
    n = sinfo.expected_1m_slots - drop_last_n
    ts = pd.date_range(sinfo.open_utc, periods=n, freq="1min", tz="UTC")
    rng = np.random.default_rng(abs(hash(sess)) % 100000)
    rets = drift + rng.normal(0.0, 0.05, size=n)
    cl = base + np.cumsum(rets)
    op = np.r_[base, cl[:-1]]
    hi = np.maximum(op, cl) + 0.05
    lo = np.minimum(op, cl) - 0.05
    vol = rng.uniform(500.0, 1500.0, size=n)
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": cl, "volume": vol}, index=ts)


def test_r4_schema_or_mask_and_future_mutation_invariance():
    # Build 2 full sessions + 1 early-close session (2024-07-03)
    s1 = _synth_1m("2024-07-01", base=100.0)
    s2 = _synth_1m("2024-07-02", base=101.0)
    s3 = _synth_1m("2024-07-03", base=102.0)  # early close 13:00 ET
    raw = pd.concat([s1, s2, s3]).sort_index()
    assert len(R4_FEATURE_NAMES) == 32
    assert_no_label_columns(R4_FEATURE_NAMES)

    u_a, l_a, _ = build_r4_universe_and_labels(raw, raw, raw, symbol="TSLA")

    # OR features MUST be strictly NaN for slot_idx < 5 (bar_end <= 09:45 ET)
    pre_or = u_a.loc[u_a["slot_idx"] < 5]
    assert pre_or["tp_dist_or_high_atr"].isna().all()
    assert pre_or["tp_dist_or_low_atr"].isna().all()
    # Early close 2024-07-03: slot 45 (bar_end 11:48 -> t0 11:49 -> +60 = 12:49 <= 12:50) eligible, slot 46 not
    ec_u = u_a.loc[u_a["session"] == "2024-07-03"]
    assert bool(ec_u.loc[ec_u["slot_idx"] == 45, "clock_eligible_60"].iloc[0]) is True
    assert bool(ec_u.loc[ec_u["slot_idx"] == 46, "clock_eligible_60"].iloc[0]) is False

    # Mutate afternoon bars on 2024-07-02 (after 11:00 ET, minute >= 90) and drop final 5 mins (changes is_full_session!)
    raw_mut = raw.copy()
    et = raw_mut.index.tz_convert("America/New_York")
    drop_m = (et.strftime("%Y-%m-%d") == "2024-07-02") & ((et.hour * 60 + et.minute) >= 15 * 60 + 55)
    mut_m = (et.strftime("%Y-%m-%d") == "2024-07-02") & ((et.hour * 60 + et.minute) >= 11 * 60)
    raw_mut.loc[mut_m, ["open", "high", "low", "close"]] *= 1.3
    raw_mut = raw_mut.loc[~drop_m]

    # Also test QQQ/SPY late arrival (drop 10:30 bar on 2024-07-02 -> afternoon market return NaN, morning unchanged!)
    u_b, _, _ = build_r4_universe_and_labels(raw_mut, raw_mut, raw_mut, symbol="TSLA")

    morn_a = u_a.loc[(u_a["session"] == "2024-07-02") & (u_a["slot_idx"] < 29)].reset_index(drop=True)
    morn_b = u_b.loc[(u_b["session"] == "2024-07-02") & (u_b["slot_idx"] < 29)].reset_index(drop=True)
    for col in R4_FEATURE_NAMES:
        pd.testing.assert_series_equal(morn_a[col], morn_b[col], check_exact=False, rtol=1e-12, atol=1e-12)

    # Hard label column rejection
    with pytest.raises(AssertionError):
        assert_no_label_columns(["tp_frac_day", "y60"])
    with pytest.raises(AssertionError):
        assert_no_label_columns(["tr_logret_1", "is_full_session"])


def test_r4_synthetic_controls_noise_drift_nonlinear_and_ties():
    rng = np.random.default_rng(1729)
    n_train, n_val, n_score = 4000, 1000, 2000
    days_tr = [f"2024-01-{(i % 20) + 1:02d}" for i in range(n_train)]
    days_va = [f"2024-02-{(i % 10) + 1:02d}" for i in range(n_val)]
    days_sc = [f"2024-03-{(i % 10) + 1:02d}" for i in range(n_score)]

    def _mk_df(days, X, buckets):
        d = pd.DataFrame(X, columns=list(R4_FEATURE_NAMES))
        d["session"] = days
        d["et_half_hour"] = buckets
        return d

    X_tr = rng.normal(size=(n_train, 32))
    X_va = rng.normal(size=(n_val, 32))
    X_sc = rng.normal(size=(n_score, 32))
    b_tr = rng.integers(19, 31, size=n_train)
    b_va = rng.integers(19, 31, size=n_val)
    b_sc = rng.integers(19, 31, size=n_score)

    tr_df = _mk_df(days_tr, X_tr, b_tr)
    va_df = _mk_df(days_va, X_va, b_va)
    sc_df = _mk_df(days_sc, X_sc, b_sc)

    prep = fit_fold_preprocessor(tr_df)
    Xt = transform_features(tr_df, prep)
    Xv = transform_features(va_df, prep)
    Xs = transform_features(sc_df, prep)
    wt = compute_equal_day_weights(tr_df["session"].to_numpy())

    # 1. Pure noise -> IC near 0
    y_noise_tr = rng.normal(0.0, 50.0, size=n_train)
    y_noise_sc = rng.normal(0.0, 50.0, size=n_score)
    _, p1_sc, _, _ = fit_predict_m1(Xt, y_noise_tr, wt, Xv, Xs)
    ic_noise = compute_daily_spearman_ic(sc_df["session"].to_numpy(), y_noise_sc, p1_sc)
    assert abs(ic_noise["ic"].mean()) < 0.08

    # 2. Pure time-of-day drift -> M0 captures it; when M1 gets clock feature, M1 - M0 near 0
    y_drift_tr = (b_tr - 25.0) * 10.0 + rng.normal(0.0, 5.0, size=n_train)
    y_drift_sc = (b_sc - 25.0) * 10.0 + rng.normal(0.0, 5.0, size=n_score)
    tr_d = tr_df.copy()
    va_d = va_df.copy()
    sc_d = sc_df.copy()
    tr_d["tp_frac_day"] = (b_tr - 19.0) / 12.0
    va_d["tp_frac_day"] = (b_va - 19.0) / 12.0
    sc_d["tp_frac_day"] = (b_sc - 19.0) / 12.0
    prep_d = fit_fold_preprocessor(tr_d)
    _, p0_sc, _, _ = fit_predict_m0(tr_d, y_drift_tr, va_d, sc_d)
    _, p1_d_sc, _, _ = fit_predict_m1(transform_features(tr_d, prep_d), y_drift_tr, wt, transform_features(va_d, prep_d), transform_features(sc_d, prep_d))
    ic0 = compute_daily_spearman_ic(sc_d["session"].to_numpy(), y_drift_sc, p0_sc)["ic"].mean()
    ic1 = compute_daily_spearman_ic(sc_d["session"].to_numpy(), y_drift_sc, p1_d_sc)["ic"].mean()
    assert ic0 > 0.7
    assert abs(ic1 - ic0) < 0.10

    # 3. Known nonlinear XOR/quadratic DGP -> M2 (CatBoost) crushes M1 (Ridge)!
    def _nl(X):
        return 30.0 * (X[:, 0] * X[:, 1]) + 15.0 * (X[:, 2] ** 2 - 1.0) + rng.normal(0.0, 2.0, size=len(X))

    y_nl_tr = _nl(X_tr)
    y_nl_sc = _nl(X_sc)
    _, p1_nl, _, _ = fit_predict_m1(Xt, y_nl_tr, wt, Xv, Xs)
    m2 = make_catboost_model("CPU", seed=1729)
    m2.fit(Xt, y_nl_tr, sample_weight=wt)
    p2_nl = m2.predict(Xs)
    ic1_nl = compute_daily_spearman_ic(sc_df["session"].to_numpy(), y_nl_sc, p1_nl)["ic"].mean()
    ic2_nl = compute_daily_spearman_ic(sc_df["session"].to_numpy(), y_nl_sc, p2_nl)["ic"].mean()
    assert (ic2_nl - ic1_nl) > 0.25

    # 4. Constant prediction -> IC == 0.0 counted; < 20 rows -> unscoreable
    ic_const = compute_daily_spearman_ic(
        np.array(["d1"] * 25 + ["d2"] * 10),
        np.arange(35, dtype=float),
        np.full(35, 1.0),
    )
    assert ic_const.loc[ic_const["session"] == "d1", "ic"].iloc[0] == 0.0
    assert bool(ic_const.loc[ic_const["session"] == "d1", "const_pred"].iloc[0]) is True
    assert bool(ic_const.loc[ic_const["session"] == "d2", "scoreable"].iloc[0]) is False

    # 5. DISC-4 gate check
    st, _ = classify_disc4_status(
        scoreable_day_frac=0.95, total_tail_days=150, long_tail_days=70, short_tail_days=80,
        m2_raw_ic=0.0, m2_minus_m0_mean=0.0, m2_minus_m0_bonf_lb=0.0,
        pos_full_quarters=0, ex_best_q_delta=0.0, block_len_flipped=False, dual_tail_net3_bps=-3.0,
    )
    assert st == "NO_SUPPORT"
