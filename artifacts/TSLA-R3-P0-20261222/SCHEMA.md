# TSLA-R3-P0-20261222 Artifact Schema & Reproducibility

## Files
- `prereg.json`: Immutable pre-registration written before matching and outcome attachment.
- `manifest.json`: Code, input, prereg, and locked `matches_sha256` fingerprints plus timing.
- `opportunities.csv`: Master 3m opportunity universe across 726 scoring days x 3 arms (ex-ante only, no `is_full_session`).
- `events.csv`: Extracted onset events (`B1` session state machine, `PA02`/`PA06` single triggers) with pure clock de-overlap flags.
- `fold_standardizers.csv`: Per-(fold, arm, direction) train-window mean/SD with 1-session embargoes.
- `matches.csv`: Locked C0, C1, C2, and supplementary C2_U matches (hashed before forward label attachment).
- `labels.csv`: Fixed-horizon `h in {15,30,60,120}` directional returns (bps), cost proxies, MFE/MAE, `+-1 prev_cont_atr30` first-hit, trigger impulse.
- `exec_summary_726d.csv`, `event_exec_link.csv`, `early_exit_diagnostics.csv`: Read-only 726-day R2 simulation trace & post-stop 60m path attribution.
- `balance.csv`: Pre- vs post-match weighted SMD overall, by direction, and by fold.
- `funnel.csv`, `unmatched_diagnostics.csv`: Attrition funnel and unmatched sample diagnostics.
- `fold_scores.csv`: Per-fold day-equal summary across all 12 folds (11 complete + 2026Q2p supplement).
- `horizon_summary.csv`: C0/C1/C2/C2_U across horizons (11 complete quarters).
- `supplementary_diagnostics.csv`: Common C0/C1/C2 intersection, common 120m-eligible set, Critique B trigger impulse terciles, caliper/seed/dedup sensitivities.
- `bootstrap_summary.csv`: 10,000-rep within-fold circular block bootstrap with re-matching (`b=5, 3, 10` for C2; `b=5` for C2_U).
- `placebo.csv`: 500-rep within-(fold, slot, direction) label-swap placebo distribution.
- `decisions_summary.csv`: Final sequential E4 status table.
- `scorecards/{B1,PA02,PA06}_SCORECARD.md`: Populated scorecards matching `discussion/SCORECARD_TEMPLATE.md`.
- `tests.txt`: Full pytest regression verification output.

## Re-run Notes
- `research/run_r3_p0.py` executes the full pipeline end-to-end into a brand-new immutable run directory.
- `research/finish_r3_p0_bootstrap.py` completed the vectorized 10,000-rep Efraimidis-Spirakis bootstrap from the locked `matches.csv` after a server restart interrupted the original unvectorized loop.
