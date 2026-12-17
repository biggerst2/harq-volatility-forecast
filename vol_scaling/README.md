# vol_scaling — Stage 1: deseasonalized intraday volatility forecaster (σ̂_fwd)

Stage 1 of the "Volatility-Scaled Sizing on ES/NQ Intraday" spec. It builds and
validates a **leak-free forecast of forward realized volatility** (`σ̂_fwd`) over
a trade's own horizon. It does **not** size positions and does **not** touch the
directional ("tanh") signal — that signal is *frozen* (left untouched); wiring
σ̂_fwd into a sizing map is Stage 2, and CPCV/DSR gating is Stage 3.

## What it produces
Per instrument, per minute bar, walk-forward out-of-sample:
- `fwd_var_hat_<h>` — forecast of average forward RAW variance per minute over (t, t+h]
- `sigma_fwd_<h>`   — forecast **total volatility over the h-minute horizon** (log-price units), `= sqrt(h · fwd_var_hat)`
- `fwd_var_real_<h>` — realised forward-average variance (evaluation target only)

Horizons h ∈ {1, 5, 15, 30, 60} min. The 30s horizon is obtained downstream by
sub-bar scaling of the per-minute forecast (`σ(30s) ≈ sqrt(0.5)·σ_per_min`).

Outputs:
- `output/NQ_sigma_fwd_harlog_full.parquet` (6-month OOS, 2025-09→2026-03)
- `output/ES_sigma_fwd_harlog.parquet` (OOS 2026-01→2026-05)
- `output/NQ_sigma_fwd_meta.json`

## Module layout
| file | role |
|---|---|
| `rv_core.py` | realized-measure estimators: RV, **TSRV** (noise-robust), realized kernel, bipower (jump-robust), semivariance, quarticity; previous-tick grid sampling |
| `build_panel.py` | 1s OHLCV → per-minute realized-measure panel; session segmentation (no return crosses an overnight/maintenance gap); volatility-signature helper |
| `deseasonalize.py` | Andersen–Bollerslev **Flexible Fourier Form** intraday periodicity (+ TOD-bucket alt); fit on train only, divide out |
| `harq.py` | HAR/HARQ/SHAR designs, **segment-aware forward target** (excludes self), daily-refit purged walk-forward |
| `forecast_sigma_fwd.py` | orchestrator: panel → frozen seasonal → features → per-horizon walk-forward → reseasonalise → σ̂_fwd |
| `validate_forecast.py` | QLIKE/MSE vs benchmarks (RW, EWMA, roll-mean, climatology) + anti-leak shuffle test |
| `tests/test_core.py` | regression guards for estimator identities + forward-target no-look-ahead |

## FROZEN Stage-1 specification (pre-registration input for Stage 2)
- **Substrate**: 1-second OHLCV, dominant front-month per UTC date. NQ root files; ES `es_data/ES_ohlcv_1s_*.parquet`.
- **Base bar**: 1 minute. **Workhorse realized measure**: `TSRV` from 1s returns (K=5).
  - *Evidence for TSRV over plain 1s RV*: volatility signature slopes up toward fine Δ (rv_1s/rv_5s=1.13, rv_1s/rv_15s=1.40) → 1s plain RV is microstructure-inflated 13–40%; TSRV sits between 5s and 15s RV (noise-corrected).
- **Deseasonalize**: FFF on log-TSRV, `n_harmonics=6`, `poly_order=2`, **fit on warmup window only, frozen** (deterministic time-of-day → low-leak). Removes ~20× intraday swing (peak/trough 19.3× NQ / 17.7× ES) down to ~2.6× residual.
- **Model**: `har_log` — OLS of `log(forward-avg RV) ~ log RV_short + log RV_med + log RV_long`, lognormal back-transform with Jensen correction. Trailing windows: short=1 bar, **med=30 min, long=390 min** (time-based).
- **Walk-forward**: daily refit, trailing `train_days=30`, **purge = horizon + 390 min** between train and test (no label overlap). `warmup_days=30`.
- **Reseasonalize**: forecast × mean seasonal factor over the forward window's minutes-of-day.

## Validation evidence (OOS, RTH only)
QLIKE (lower=better) — HAR_log beats every meaningful benchmark at every horizon:

| h (min) | NQ HAR | NQ EWMA | NQ clim | ES HAR | ES EWMA | ES clim |
|---|---|---|---|---|---|---|
| 1  | 0.275 | 0.463 | 2.13 | 0.387 | 0.475 | 0.904 |
| 15 | 0.192 | 0.302 | 1.88 | 0.227 | 0.296 | 0.688 |
| 60 | 0.219 | 0.256 | 1.46 | 0.232 | 0.242 | 0.522 |

**Anti-leak (decisive)**: shuffling the realised target in time makes QLIKE_HAR
explode (NQ h=1: 0.275→2.58, 9×; ES h=1: 0.387→1.39, 3.6×), proving the skill is
conditional/timing-based, not look-ahead. QLIKE_HAR(true)≈0.2 is the realistic
single-realization proxy floor, not the ~0 a leak would produce. Structural
guards: forward target excludes bar t & is segment-aware (unit-tested), features
are backward-rolling, walk-forward is purged, seasonal frozen on warmup.

## Researcher degrees of freedom explored (count toward DSR N in Stage 3)
Honesty ledger — every genuinely-tried alternative so Stage 3 does not under-count trials:
1. **Realized measure**: {rv_1s, rv_5s, rv_15s, tsrv_1s, rk_1s} compared via signature → tsrv_1s (chosen by signature, not OOS-tuned).
2. **Model form**: {har_log, harq_lvl, harq_shar} compared **OOS** → har_log (mean QLIKE 0.226 vs 0.237 / 0.230). **3 OOS model trials.**
3. **Deseasonalize**: FFF chosen a priori; TOD-bucket implemented but not OOS-compared.
- **UNSWEPT (fixed, not optimized)**: med=30, long=390, n_harmonics=6, train_days=30, warmup_days=30, TSRV K=5, gap-break=120s. Sweeping any of these later **adds trials** and must be added to N.

Minimum honest N for Stage 3 so far ≈ **3** (model forms actually scored OOS). If the measure/deseason/window choices are later tuned on OOS data, raise N accordingly.

## Run
```
python -m pytest vol_scaling/tests/test_core.py -q          # regression guards
python -c "import vol_scaling.forecast_sigma_fwd as fc, vol_scaling.validate_forecast as vf; \
import vol_scaling.deseasonalize as ds, pandas as pd; \
p=fc.build_panel_for('NQ',['NQ_ohlcv_1s_2026-01.parquet']); \
res,meta=fc.run_forecast(p); print('ok', res.shape)"
```

## NOT done in Stage 1 (deliberately)
- No sizing map, no leverage cap, no EWMA scaler smoothing (**Stage 2**).
- No CPCV / Deflated-Sharpe gating, no cost model (**Stage 3 / Section 4**).
- HARQ/SHAR kept in the codebase as pre-registered alternatives though har_log won.
- 30s horizon delivered via sub-bar scaling, not a native 30s base bar.
