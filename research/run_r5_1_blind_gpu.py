"""R5-1 Blind Calibration (1/1 WLS Recalibration) on RTX 4070 8GB GPU — NO REAL OOS LABELS OPENED!

Fixes the two blind structural defects identified in the initial calibration:
1. Heteroskedastic Cauchy-Schwarz attenuation: standardize noise return by causal 20d sigma_hat
   so planted signal has EXACT verified oracle pooled IC == ic_true.
2. WLS alignment: fit Ridge on volatility-standardized returns y_vol = y / sigma_hat_20d,
   matching the frozen inverse-volatility position sizing notional_i = min($2000, $60 / sigma_hat).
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
    X_w: torch.Tensor,
    y_w: torch.Tensor,
    valid_w: torch.Tensor,
    oos_month_slices: list[tuple[int, int, int]],
    alpha: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    W, D, S, F = X_w.shape
    device = X_w.device
    eye = torch.eye(F + 1, device=device, dtype=X_w.dtype)
    eye[-1, -1] = 0.0

    preds_all, ys_all = [], []
    for tr_end, o_start, o_end in oos_month_slices:
        Xt = X_w[:, :tr_end, :, :].reshape(W, -1, F)
        yt = y_w[:, :tr_end, :].reshape(W, -1, 1)
        mt = valid_w[:, :tr_end, :].reshape(W, -1, 1).to(X_w.dtype)
        ones_t = torch.ones((W, Xt.shape[1], 1), device=device, dtype=X_w.dtype)
        Xtb = torch.cat([Xt, ones_t], dim=-1) * mt
        ytb = yt * mt
        A = torch.bmm(Xtb.transpose(1, 2), Xtb) + alpha * eye.unsqueeze(0)
        b = torch.bmm(Xtb.transpose(1, 2), ytb)
        w = torch.linalg.solve(A, b)

        Xo = X_w[:, o_start:o_end, :, :].reshape(W, -1, F)
        yo = y_w[:, o_start:o_end, :].reshape(W, -1)
        mo = valid_w[:, o_start:o_end, :].reshape(W, -1)
        ones_o = torch.ones((W, Xo.shape[1], 1), device=device, dtype=X_w.dtype)
        po = torch.bmm(torch.cat([Xo, ones_o], dim=-1), w).squeeze(-1)
        preds_all.append((po, mo))
        ys_all.append(yo)

    P = torch.cat([p for p, _ in preds_all], dim=1)
    M = torch.cat([m for _, m in preds_all], dim=1)
    Y = torch.cat(ys_all, dim=1)
    mf = M.to(X_w.dtype)
    cnt = mf.sum(dim=1).clamp(min=1.0)
    pm = (P * mf).sum(dim=1) / cnt
    ym = (Y * mf).sum(dim=1) / cnt
    dp = (P - pm.unsqueeze(1)) * mf
    dy = (Y - ym.unsqueeze(1)) * mf
    ic_pooled = (dp * dy).sum(dim=1) / torch.sqrt((dp * dp).sum(dim=1) * (dy * dy).sum(dim=1)).clamp(min=1e-12)
    return ic_pooled, cnt


def _masked_corr(s: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    mf = m.to(s.dtype)
    cnt = mf.sum(dim=(1, 2)).clamp(min=1.0)
    sm = (s * mf).sum(dim=(1, 2)) / cnt
    ym = (y * mf).sum(dim=(1, 2)) / cnt
    ds = (s - sm.view(-1, 1, 1)) * mf
    dy = (y - ym.view(-1, 1, 1)) * mf
    return (ds * dy).sum(dim=(1, 2)) / torch.sqrt((ds * ds).sum(dim=(1, 2)) * (dy * dy).sum(dim=(1, 2))).clamp(min=1e-12)


def _interp_mdic80(grid: list[tuple[float, float]]) -> float | None:
    g = sorted(grid, key=lambda x: x[0])
    for i in range(len(g) - 1):
        x0, y0 = g[i]
        x1, y1 = g[i + 1]
        if y0 <= 0.80 <= y1 and y1 > y0:
            return round(x0 + (0.80 - y0) / (y1 - y0) * (x1 - x0), 4)
    if g and g[-1][1] < 0.80:
        return None
    return g[0][0] if g else None


def _build_month_slices(sessions: np.ndarray, oos_start_date: str = "2023-06-01") -> list[tuple[int, int, int]]:
    ym = np.array([str(s)[:7] for s in sessions])
    oos_months = sorted({m for s, m in zip(sessions, ym) if str(s) >= oos_start_date})
    slices = []
    for m in oos_months:
        idxs = np.flatnonzero(ym == m)
        if len(idxs) == 0:
            continue
        o_start, o_end = int(idxs[0]), int(idxs[-1]) + 1
        tr_end = max(0, o_start - 1)
        if tr_end >= 120:
            slices.append((tr_end, o_start, o_end))
    return slices


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== R5-1 Blind WLS Calibration (1/1) on RTX 4070 GPU ({device}) ===", flush=True)
    gpu_start = _get_gpu_stats()

    from research.r5_data_and_cost import R5_EARLY_CLOSE_DATES
    from research.r5_session import build_aligned_day_symbol_panel, compute_r5_raw_features_and_target, rolling_zscore_features

    hygiene = json.loads((OUT_DIR / "data_hygiene_audit.json").read_text(encoding="utf-8"))
    early_set = set(hygiene.get("early_close_dates_excluded", list(R5_EARLY_CLOSE_DATES)))

    panels = {sym: pd.read_pickle(CACHE_DIR / f"{sym}.pkl") for sym in R5_SYMBOLS}
    aligned = build_aligned_day_symbol_panel(panels, R5_SYMBOLS, early_set)
    sessions = aligned["sessions"]
    D, S = len(sessions), len(R5_SYMBOLS)
    month_slices = _build_month_slices(sessions, oos_start_date="2023-06-01")

    O, H, L, C, V = aligned["O"], aligned["H"], aligned["L"], aligned["C"], aligned["V"]
    X_raw_tmp, y_raw_tmp, sigma_hat_base, valid_base = compute_r5_raw_features_and_target(O, H, L, C, V, spy_idx=S - 1)
    Z_geom = rolling_zscore_features(X_raw_tmp, window=60)
    valid_np = np.isfinite(Z_geom).all(axis=2) & np.isfinite(y_raw_tmp) & np.isfinite(sigma_hat_base) & (sigma_hat_base > 1e-6)

    # Volatility-standardized noise magnitude ONLY (signs immediately randomized before ANY fit!)
    y_vol_base = np.where(valid_np, np.clip(y_raw_tmp / np.where(valid_np, sigma_hat_base, 1.0), -6.0, 6.0), 0.0)
    y_vol_std = float(np.std(y_vol_base[valid_np]))
    y_vol_base = y_vol_base / max(1e-6, y_vol_std)

    Z_t = torch.tensor(np.nan_to_num(Z_geom, nan=0.0, posinf=0.0, neginf=0.0), device=device, dtype=torch.float32)
    yv_t = torch.tensor(y_vol_base, device=device, dtype=torch.float32)
    val_t = torch.tensor(valid_np, device=device, dtype=torch.bool)

    w_true_np = np.random.default_rng(20261223).standard_normal(8)
    w_true_np = w_true_np / np.linalg.norm(w_true_np)
    w_true = torch.tensor(w_true_np, device=device, dtype=torch.float32)

    def _gen_chunk(W_c: int, ic_true: float, mode: str, seed_off: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=device)
        gen.manual_seed(20261224 + seed_off)
        xi_y = torch.randint(0, 2, (W_c, D, 1), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0
        xi_or = torch.randint(0, 2, (W_c, D, 1), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0
        xi_gap = torch.randint(0, 2, (W_c, D, 1), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0

        Xw = Z_t.unsqueeze(0).expand(W_c, D, S, 8).clone()
        Xw[:, :, :, 0] *= xi_or
        Xw[:, :, :, 1] *= xi_gap
        Xw[:, :, :, 2] *= xi_or
        Xw[:, :, :, 5] *= xi_gap
        Xw[:, :, :, 6] *= xi_y

        y_noise = yv_t.unsqueeze(0) * xi_y
        vw = val_t.unsqueeze(0).expand(W_c, D, S)
        # Re-normalize masked noise to unit variance per world
        mf = vw.to(torch.float32)
        cnt = mf.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
        nm = (y_noise * mf).sum(dim=(1, 2), keepdim=True) / cnt
        nsd = torch.sqrt(((y_noise - nm) ** 2 * mf).sum(dim=(1, 2), keepdim=True) / cnt).clamp(min=1e-6)
        y_noise_u = ((y_noise - nm) / nsd) * mf

        if ic_true > 0.0:
            sig_vec = torch.einsum("wdsf,f->wds", Xw, w_true) if mode == "linear" else (Xw[:, :, :, 0] * (Xw[:, :, :, 3] > 0.0).to(torch.float32))
            sm = (sig_vec * mf).sum(dim=(1, 2), keepdim=True) / cnt
            ssd = torch.sqrt(((sig_vec - sm) ** 2 * mf).sum(dim=(1, 2), keepdim=True) / cnt).clamp(min=1e-6)
            s_norm = ((sig_vec - sm) / ssd) * mf
            yw = math.sqrt(max(0.0, 1.0 - ic_true * ic_true)) * y_noise_u + ic_true * s_norm
            oracle_ic = _masked_corr(s_norm, yw, vw)
        else:
            yw = y_noise_u
            oracle_ic = torch.zeros(W_c, device=device)
        return Xw, yw, vw, oracle_ic

    # 1. 1,000 synchronous 12-symbol Rademacher null worlds (500 ref + 500 test)
    null_ics = []
    peak_vram = gpu_start["mem_used_mib"]
    t_gpu0 = time.perf_counter()
    for ch in range(20):
        Xw, yw, vw, _ = _gen_chunk(50, 0.0, "linear", seed_off=ch * 100)
        ics_c, _ = _batched_ridge_oos_ic_cuda(Xw, yw, vw, month_slices, alpha=10.0)
        null_ics.append(ics_c.detach().cpu().numpy())
        peak_vram = max(peak_vram, _get_gpu_stats()["mem_used_mib"])
    null_all = np.concatenate(null_ics)
    null_ref = null_all[:500]
    null_crit_95 = float(np.quantile(null_ref, 0.95))
    null_crit_holm = float(np.quantile(null_ref, 1.0 - 0.05 / 3.0))
    t_gpu_null = time.perf_counter() - t_gpu0
    print(f"GPU WLS 1,000 null worlds in {t_gpu_null:.2f}s (peak VRAM={peak_vram:.0f} MiB). null={np.mean(null_ref):+.5f}±{np.std(null_ref):.5f} crit_95={null_crit_95:+.5f}", flush=True)

    # 2. Planted-alpha power curve (verified oracle IC == ic_true!)
    power_rows = []
    grid_a05, grid_h3 = [], []
    for ic_true in (0.0, 0.03, 0.05, 0.065, 0.08, 0.10):
        if ic_true == 0.0:
            test_ics = null_all[500:]
            or_mean = 0.0
        else:
            chunks, or_chunks = [], []
            for ch in range(4):
                Xw, yw, vw, oic = _gen_chunk(50, ic_true, "linear", seed_off=50000 + int(ic_true * 10000) * 10 + ch)
                ics_c, _ = _batched_ridge_oos_ic_cuda(Xw, yw, vw, month_slices, alpha=10.0)
                chunks.append(ics_c.detach().cpu().numpy())
                or_chunks.append(oic.detach().cpu().numpy())
            test_ics = np.concatenate(chunks)
            or_mean = float(np.mean(np.concatenate(or_chunks)))
            assert abs(or_mean - ic_true) < 0.008, f"Oracle IC mismatch: {or_mean} vs {ic_true}"
        pass_95 = float(np.mean(test_ics > null_crit_95))
        pass_holm = float(np.mean(test_ics > null_crit_holm))
        grid_a05.append((ic_true, pass_95))
        grid_h3.append((ic_true, pass_holm))
        power_rows.append({
            "model": "A1_RIDGE_WLS_CUDA",
            "signal": "linear_s1",
            "ic_true": ic_true,
            "oracle_ic_mean": round(or_mean, 5),
            "n_worlds": int(len(test_ics)),
            "oos_ic_mean": round(float(np.mean(test_ics)), 5),
            "oos_ic_sd": round(float(np.std(test_ics, ddof=1)), 5),
            "pass_rate_alpha05": round(pass_95, 4),
            "pass_rate_holm3": round(pass_holm, 4),
        })
        print(f"  IC_true={ic_true:.3f} (oracle={or_mean:+.4f}): OOS_IC={np.mean(test_ics):+.4f}±{np.std(test_ics):.4f} | pass@05={pass_95*100:.1f}% | pass@holm3={pass_holm*100:.1f}%", flush=True)

    # Interaction s2 sanity check for linear Ridge
    chunks_s2, or_s2 = [], []
    for ch in range(4):
        Xw, yw, vw, oic = _gen_chunk(50, 0.065, "interaction", seed_off=90000 + ch)
        ics_c, _ = _batched_ridge_oos_ic_cuda(Xw, yw, vw, month_slices, alpha=10.0)
        chunks_s2.append(ics_c.detach().cpu().numpy())
        or_s2.append(oic.detach().cpu().numpy())
    s2_ics = np.concatenate(chunks_s2)
    power_rows.append({
        "model": "A1_RIDGE_WLS_CUDA",
        "signal": "interaction_s2",
        "ic_true": 0.065,
        "oracle_ic_mean": round(float(np.mean(np.concatenate(or_s2))), 5),
        "n_worlds": int(len(s2_ics)),
        "oos_ic_mean": round(float(np.mean(s2_ics)), 5),
        "oos_ic_sd": round(float(np.std(s2_ics, ddof=1)), 5),
        "pass_rate_alpha05": round(float(np.mean(s2_ics > null_crit_95)), 4),
        "pass_rate_holm3": round(float(np.mean(s2_ics > null_crit_holm)), 4),
    })

    fpr = float(next(r["pass_rate_alpha05"] for r in power_rows if r["signal"] == "linear_s1" and r["ic_true"] == 0.0))
    pow_065 = float(next(r["pass_rate_alpha05"] for r in power_rows if r["signal"] == "linear_s1" and r["ic_true"] == 0.065))
    pow_065_holm = float(next(r["pass_rate_holm3"] for r in power_rows if r["signal"] == "linear_s1" and r["ic_true"] == 0.065))
    mdic_a05 = _interp_mdic80(grid_a05)
    mdic_h3 = _interp_mdic80(grid_h3)
    status = "PASS" if (fpr <= 0.055 and pow_065 >= 0.80) else ("PASS_WITH_MDIC_CAP" if fpr <= 0.055 else "FAIL_FPR")

    pd.DataFrame(power_rows).to_csv(OUT_DIR / "r5_1_power_curve.csv", index=False)
    cal = {
        "run_id": "R5-SESSION-20261224",
        "recalibration_attempt": "1/1",
        "blind_status": status,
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
        "mdic_80_alpha05": mdic_a05,
        "mdic_80_holm3": mdic_h3,
        "gpu_null_1000w_sec": round(t_gpu_null, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": round(peak_vram, 1),
    }
    (OUT_DIR / "r5_1_blind_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    tel = {"gpu_start": gpu_start, "gpu_end": _get_gpu_stats(), "peak_vram_mib": round(peak_vram, 1), "elapsed_sec": cal["total_sec"]}
    (OUT_DIR / "r5_1_gpu_telemetry.json").write_text(json.dumps(tel, indent=2), encoding="utf-8")
    print(f"DONE R5-1 WLS calibration: status={status} FPR={fpr:.3f} Power@0.065={pow_065:.3f} MDIC_80(a05)={mdic_a05} MDIC_80(holm3)={mdic_h3}", flush=True)


if __name__ == "__main__":
    main()
