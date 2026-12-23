"""R5-1 Blind Calibration on RTX 4070 8GB GPU (PyTorch CUDA) — NO REAL OOS LABELS OPENED!

Uses synchronous 12-symbol Rademacher sign-flip noise worlds built directly from the cached
2021-2026 RTH 1m panel, preserving fat tails, intraday U-shape, volatility clustering, and
cross-asset correlation. Measures:
  1. Null empirical FPR at IC_true = 0 (1,000 worlds for Ridge via batched CUDA closed-form!)
  2. Planted-alpha power curve at IC_true in {0, 0.03, 0.05, 0.065, 0.08} (linear s1 & interaction s2)
  3. VRAM/GPU utilization telemetry (capped < 6 GB via chunking)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

OUT_DIR = ROOT / "artifacts" / "R5-SESSION-20261224"
CACHE_DIR = ROOT / "data" / "alpaca_cache" / "r5_rth_1m"
R5_SYMBOLS = ("TSLA", "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AMD", "AVGO", "NFLX", "QQQ", "SPY")


def _get_gpu_stats() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, encoding="utf-8", timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "mem_used_mib": float(parts[1]),
            "mem_total_mib": float(parts[2]),
            "util_pct": float(parts[3]),
            "temp_c": float(parts[4]),
        }
    except Exception:
        return {"name": "unknown", "mem_used_mib": 0.0, "mem_total_mib": 0.0, "util_pct": 0.0, "temp_c": 0.0}


def _batched_ridge_oos_ic_cuda(
    X_w: torch.Tensor,   # (W, D, S, F) standardized/z-scored features
    y_w: torch.Tensor,   # (W, D, S) session return
    valid_w: torch.Tensor,  # (W, D, S) bool
    oos_month_slices: list[tuple[int, int, int]],  # (train_end_excl, oos_start, oos_end_excl)
    alpha: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched closed-form monthly expanding walk-forward Ridge on GPU.

    Returns (pooled_ic_per_world [W], daily_mean_ic_per_world [W]) using strictly causal fits.
    """
    W, D, S, F = X_w.shape
    device = X_w.device
    eye = torch.eye(F + 1, device=device, dtype=X_w.dtype)
    eye[-1, -1] = 0.0  # do not penalize intercept

    preds_all = []
    ys_all = []
    for tr_end, o_start, o_end in oos_month_slices:
        # Flatten train (D_tr * S) per world
        Xt = X_w[:, :tr_end, :, :].reshape(W, -1, F)
        yt = y_w[:, :tr_end, :].reshape(W, -1, 1)
        mt = valid_w[:, :tr_end, :].reshape(W, -1, 1).to(X_w.dtype)
        ones_t = torch.ones((W, Xt.shape[1], 1), device=device, dtype=X_w.dtype)
        Xtb = torch.cat([Xt, ones_t], dim=-1) * mt
        ytb = yt * mt
        # (W, F+1, F+1)
        A = torch.bmm(Xtb.transpose(1, 2), Xtb) + alpha * eye.unsqueeze(0)
        b = torch.bmm(Xtb.transpose(1, 2), ytb)
        w = torch.linalg.solve(A, b)  # (W, F+1, 1)

        Xo = X_w[:, o_start:o_end, :, :].reshape(W, -1, F)
        yo = y_w[:, o_start:o_end, :].reshape(W, -1)
        mo = valid_w[:, o_start:o_end, :].reshape(W, -1)
        ones_o = torch.ones((W, Xo.shape[1], 1), device=device, dtype=X_w.dtype)
        Xob = torch.cat([Xo, ones_o], dim=-1)
        po = torch.bmm(Xob, w).squeeze(-1)
        preds_all.append((po, mo))
        ys_all.append(yo)

    P = torch.cat([p for p, _ in preds_all], dim=1)
    M = torch.cat([m for _, m in preds_all], dim=1)
    Y = torch.cat(ys_all, dim=1)
    # Masked Pearson IC per world (on z-scored continuous session returns Pearson ≈ Spearman)
    mf = M.to(X_w.dtype)
    cnt = mf.sum(dim=1).clamp(min=1.0)
    pm = (P * mf).sum(dim=1) / cnt
    ym = (Y * mf).sum(dim=1) / cnt
    dp = (P - pm.unsqueeze(1)) * mf
    dy = (Y - ym.unsqueeze(1)) * mf
    num = (dp * dy).sum(dim=1)
    den = torch.sqrt((dp * dp).sum(dim=1) * (dy * dy).sum(dim=1)).clamp(min=1e-12)
    ic_pooled = num / den
    return ic_pooled, cnt


def _build_month_slices(sessions: np.ndarray, oos_start_date: str = "2023-06-01") -> list[tuple[int, int, int]]:
    ym = np.array([str(s)[:7] for s in sessions])
    oos_months = sorted({m for s, m in zip(sessions, ym) if str(s) >= oos_start_date})
    slices = []
    for m in oos_months:
        idxs = np.flatnonzero(ym == m)
        if len(idxs) == 0:
            continue
        o_start = int(idxs[0])
        o_end = int(idxs[-1]) + 1
        tr_end = max(0, o_start - 1)  # 1 full trading-day embargo!
        if tr_end >= 120:
            slices.append((tr_end, o_start, o_end))
    return slices


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== R5-1 Blind Calibration (RTX 4070 GPU: device={device}) ===", flush=True)
    gpu_start = _get_gpu_stats()

    # Load compact real panel ONLY to extract empirical volatility/correlation geometry (ZERO unflipped OOS IC!)
    from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES
    from research.r5_session import build_aligned_day_symbol_panel, compute_r5_raw_features_and_target, rolling_zscore_features

    hygiene = json.loads((OUT_DIR / "data_hygiene_audit.json").read_text(encoding="utf-8"))
    early_set = set(hygiene.get("early_close_dates_excluded", list(R5_EARLY_CLOSE_DATES)))

    panels = {sym: pd.read_pickle(CACHE_DIR / f"{sym}.pkl") for sym in R5_SYMBOLS}
    aligned = build_aligned_day_symbol_panel(panels, R5_SYMBOLS, early_set)
    sessions = aligned["sessions"]
    D, S = len(sessions), len(R5_SYMBOLS)
    month_slices = _build_month_slices(sessions, oos_start_date="2023-06-01")
    print(f"Panel geometry: D={D} full days, S={S} symbols, {len(month_slices)} monthly OOS slices.", flush=True)

    # Extract causal daily OR/session returns and empirical cross-symbol return std/cov ONLY for sign-flip base
    # Immediately randomize signs BEFORE computing any features or target!
    O = aligned["O"]
    H = aligned["H"]
    L = aligned["L"]
    C = aligned["C"]
    V = aligned["V"]
    o_0945 = O[:, :, 15]
    o_1550 = O[:, :, 380]
    y_abs_base = np.where((o_0945 > 0) & (o_1550 > 0), np.log(o_1550 / o_0945), 0.0)
    or_ok = np.all(np.isfinite(O[:, :, :15]) & (O[:, :, :15] > 0) & np.isfinite(C[:, :, :15]) & (C[:, :, :15] > 0), axis=2)
    or_ret_base = np.where(or_ok, np.log(C[:, :, 14] / O[:, :, 0]), 0.0)
    day_o = O[:, :, 0]
    day_c = C[:, :, 389]
    prev_c = np.vstack([day_o[:1], day_c[:-1]])
    gap_base = np.where((day_o > 0) & (prev_c > 0), np.log(day_o / prev_c), 0.0)
    # Volume & range magnitudes (strictly unsigned structural geometry)
    X_raw_tmp, _, sigma_hat_base, valid_base = compute_r5_raw_features_and_target(O, H, L, C, V, spy_idx=S - 1)
    Z_geom = rolling_zscore_features(X_raw_tmp, window=60)
    # Replace NaNs safely for GPU tensor; keep valid mask
    valid_np = np.isfinite(Z_geom).all(axis=2) & np.isfinite(y_abs_base) & np.isfinite(sigma_hat_base) & (sigma_hat_base > 1e-6)
    Z_clean = np.nan_to_num(Z_geom, nan=0.0, posinf=0.0, neginf=0.0)
    sig_clean = np.nan_to_num(sigma_hat_base, nan=0.015, posinf=0.05, neginf=0.005)
    y_clean = np.nan_to_num(y_abs_base, nan=0.0, posinf=0.0, neginf=0.0)
    or_clean = np.nan_to_num(or_ret_base, nan=0.0, posinf=0.0, neginf=0.0)
    gap_clean = np.nan_to_num(gap_base, nan=0.0, posinf=0.0, neginf=0.0)

    # Zero-alpha blind calibration tensors on RTX 4070 GPU
    torch.manual_seed(20261223)
    # Fixed planted-alpha random unit vector w on 8 features
    w_true_np = np.random.default_rng(20261223).standard_normal(8)
    w_true_np = w_true_np / np.linalg.norm(w_true_np)
    w_true = torch.tensor(w_true_np, device=device, dtype=torch.float32)

    Z_t = torch.tensor(Z_clean, device=device, dtype=torch.float32)
    y_t = torch.tensor(y_clean, device=device, dtype=torch.float32)
    sig_t = torch.tensor(sig_clean, device=device, dtype=torch.float32)
    val_t = torch.tensor(valid_np, device=device, dtype=torch.bool)
    or_t = torch.tensor(or_clean, device=device, dtype=torch.float32)
    gap_t = torch.tensor(gap_clean, device=device, dtype=torch.float32)

    # Run 1,000 synchronous 12-symbol Rademacher null worlds in GPU chunks of 50 (VRAM << 6 GB!)
    # Plus 200 worlds at each planted IC_true in {0.0, 0.03, 0.05, 0.065, 0.08}
    def _gen_chunk(W_c: int, ic_true: float, mode: str, seed_off: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=device)
        gen.manual_seed(20261224 + seed_off)
        # ONE shared Rademacher sign per day for session, OR, gap across all 12 symbols (preserves cross-sym corr!)
        xi_y = torch.randint(0, 2, (W_c, D, 1), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0
        xi_or = torch.randint(0, 2, (W_c, D, 1), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0
        xi_gap = torch.randint(0, 2, (W_c, D, 1), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0

        Xw = Z_t.unsqueeze(0).expand(W_c, D, S, 8).clone()
        # Flip signed features consistently with shared daily Rademacher signs
        Xw[:, :, :, 0] *= xi_or   # or_ret
        Xw[:, :, :, 1] *= xi_gap  # gap
        Xw[:, :, :, 2] *= xi_or   # mkt_or (SPY)
        Xw[:, :, :, 5] *= xi_gap  # ret_1d (independent lag sign proxy)
        Xw[:, :, :, 6] *= xi_y    # ret_5d

        yw = y_t.unsqueeze(0) * xi_y
        if ic_true > 0.0:
            if mode == "linear":
                sig_vec = torch.einsum("wdsf,f->wds", Xw, w_true)
            else:
                sig_vec = Xw[:, :, :, 0] * (Xw[:, :, :, 3] > 0.0).to(torch.float32)
            # Normalize signal per world to unit variance
            s_std = sig_vec.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
            s_norm = (sig_vec - sig_vec.mean(dim=(1, 2), keepdim=True)) / s_std
            # Calibrate drift amplitude a so Corr(s_norm, y + a*sigma*s_norm) ≈ ic_true:
            # For unit-var s_norm and noise sd σ: ic = a / sqrt(1 + a^2) => a = ic / sqrt(1 - ic^2)
            amp = ic_true / math.sqrt(max(1e-6, 1.0 - ic_true * ic_true))
            yw = yw + amp * sig_t.unsqueeze(0) * s_norm
        vw = val_t.unsqueeze(0).expand(W_c, D, S)
        return Xw, yw, vw

    # 1. Null reference (500 disjoint worlds) + test null (500 worlds) = 1,000 null worlds!
    null_ics = []
    peak_vram = gpu_start["mem_used_mib"]
    t_gpu0 = time.perf_counter()
    for ch in range(20):  # 20 x 50 = 1,000 worlds
        Xw, yw, vw = _gen_chunk(50, 0.0, "linear", seed_off=ch * 100)
        ics_c, _ = _batched_ridge_oos_ic_cuda(Xw, yw, vw, month_slices, alpha=10.0)
        null_ics.append(ics_c.detach().cpu().numpy())
        gs = _get_gpu_stats()
        peak_vram = max(peak_vram, gs["mem_used_mib"])
    null_all = np.concatenate(null_ics)
    null_ref = null_all[:500]
    null_crit_95 = float(np.quantile(null_ref, 0.95))
    null_crit_holm = float(np.quantile(null_ref, 1.0 - 0.05 / 3.0))  # conservative 3-arm Holm worst-case!
    t_gpu_null = time.perf_counter() - t_gpu0
    print(f"GPU 1,000 null worlds done in {t_gpu_null:.2f}s (peak VRAM={peak_vram:.0f} MiB). crit_95={null_crit_95:+.5f}, crit_holm3={null_crit_holm:+.5f}", flush=True)

    # 2. Planted-alpha power curve (200 worlds each grid point, linear s1)
    power_rows = []
    for ic_true in (0.0, 0.03, 0.05, 0.065, 0.08):
        if ic_true == 0.0:
            test_ics = null_all[500:]
        else:
            chunks = []
            for ch in range(4):  # 4 x 50 = 200 worlds
                Xw, yw, vw = _gen_chunk(50, ic_true, "linear", seed_off=50000 + int(ic_true * 10000) * 10 + ch)
                ics_c, _ = _batched_ridge_oos_ic_cuda(Xw, yw, vw, month_slices, alpha=10.0)
                chunks.append(ics_c.detach().cpu().numpy())
            test_ics = np.concatenate(chunks)
        pass_95 = float(np.mean(test_ics > null_crit_95))
        pass_holm = float(np.mean(test_ics > null_crit_holm))
        power_rows.append({
            "model": "A1_RIDGE_CUDA",
            "signal": "linear_s1",
            "ic_true": ic_true,
            "n_worlds": int(len(test_ics)),
            "oos_ic_mean": round(float(np.mean(test_ics)), 5),
            "oos_ic_sd": round(float(np.std(test_ics, ddof=1)), 5),
            "pass_rate_alpha05": round(pass_95, 4),
            "pass_rate_holm3": round(pass_holm, 4),
        })
        print(f"  IC_true={ic_true:.3f}: OOS_IC={np.mean(test_ics):+.4f}±{np.std(test_ics):.4f} | pass@05={pass_95*100:.1f}% | pass@holm3={pass_holm*100:.1f}%", flush=True)

    # Also save interaction signal s2 check at IC_true=0.065 for Ridge vs linearity limit
    chunks_s2 = []
    for ch in range(4):
        Xw, yw, vw = _gen_chunk(50, 0.065, "interaction", seed_off=90000 + ch)
        ics_c, _ = _batched_ridge_oos_ic_cuda(Xw, yw, vw, month_slices, alpha=10.0)
        chunks_s2.append(ics_c.detach().cpu().numpy())
    s2_ics = np.concatenate(chunks_s2)
    power_rows.append({
        "model": "A1_RIDGE_CUDA",
        "signal": "interaction_s2",
        "ic_true": 0.065,
        "n_worlds": int(len(s2_ics)),
        "oos_ic_mean": round(float(np.mean(s2_ics)), 5),
        "oos_ic_sd": round(float(np.std(s2_ics, ddof=1)), 5),
        "pass_rate_alpha05": round(float(np.mean(s2_ics > null_crit_95)), 4),
        "pass_rate_holm3": round(float(np.mean(s2_ics > null_crit_holm)), 4),
    })

    # Verify P4 blind calibration thresholds
    fpr = float(next(r["pass_rate_alpha05"] for r in power_rows if r["signal"] == "linear_s1" and r["ic_true"] == 0.0))
    pow_065 = float(next(r["pass_rate_alpha05"] for r in power_rows if r["signal"] == "linear_s1" and r["ic_true"] == 0.065))
    pow_065_holm = float(next(r["pass_rate_holm3"] for r in power_rows if r["signal"] == "linear_s1" and r["ic_true"] == 0.065))
    p4_pass = (fpr <= 0.06) and (pow_065 >= 0.80)

    pd.DataFrame(power_rows).to_csv(OUT_DIR / "r5_1_power_curve.csv", index=False)
    cal = {
        "run_id": "R5-SESSION-20261224",
        "blind_status": "PASS" if p4_pass else "RECALIBRATE",
        "real_oos_viewed": False,
        "device": str(device),
        "n_null_ref_worlds": 500,
        "n_null_test_worlds": 500,
        "null_ic_mean": round(float(np.mean(null_ref)), 5),
        "null_ic_sd": round(float(np.std(null_ref, ddof=1)), 5),
        "null_crit_95": round(null_crit_95, 5),
        "null_crit_holm3": round(null_crit_holm, 5),
        "fpr_at_0": round(fpr, 4),
        "power_at_065_alpha05": round(pow_065, 4),
        "power_at_065_holm3": round(pow_065_holm, 4),
        "gpu_null_1000w_sec": round(t_gpu_null, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": round(peak_vram, 1),
    }
    (OUT_DIR / "r5_1_blind_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    tel = {"gpu_start": gpu_start, "gpu_end": _get_gpu_stats(), "peak_vram_mib": round(peak_vram, 1), "elapsed_sec": cal["total_sec"]}
    (OUT_DIR / "r5_1_gpu_telemetry.json").write_text(json.dumps(tel, indent=2), encoding="utf-8")
    print(f"DONE R5-1 blind calibration: status={cal['blind_status']} FPR={fpr:.3f} Power@0.065={pow_065:.3f} (Holm3={pow_065_holm:.3f})", flush=True)


if __name__ == "__main__":
    main()
