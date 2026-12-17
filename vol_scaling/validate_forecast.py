"""
validate_forecast.py -- Does the sigma_fwd forecaster actually forecast?

A volatility forecaster is only worth wiring into a sizing map if it beats cheap
benchmarks out-of-sample. We score forecasts of forward-average RAW variance with
QLIKE (robust to proxy noise; Patton 2011) and MSE, against:

  * RW          : last bar's RV
  * EWMA        : exp-weighted RV (half-life HL bars)
  * roll_mean   : trailing-window mean RV
  * climatology : pure seasonal time-of-day factor * deseasonalised mean
                  (the benchmark that matters -- HAR must beat seasonality alone)

Plus an ANTI-LEAK self-test: permute the realised target in time and confirm the
HAR forecast's skill over climatology collapses to ~0. Surviving skill on a
shuffled target would prove the target leaked into the forecast.

QLIKE(real, fcast) = real/fcast - log(real/fcast) - 1   (>=0, min at fcast=real)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-18


def qlike(real: np.ndarray, fcast: np.ndarray) -> float:
    r = np.asarray(real, float); f = np.maximum(np.asarray(fcast, float), EPS)
    m = np.isfinite(r) & np.isfinite(f) & (r > 0)
    x = r[m] / f[m]
    return float(np.mean(x - np.log(x) - 1.0))


def mse(real: np.ndarray, fcast: np.ndarray) -> float:
    r, f = np.asarray(real, float), np.asarray(fcast, float)
    m = np.isfinite(r) & np.isfinite(f)
    return float(np.mean((r[m] - f[m]) ** 2))


def benchmarks(panel: pd.DataFrame, rv_measure: str, factor_mean_global: float,
               seasonal_factor: np.ndarray, horizon_min: int,
               hl_bars: int = 60, roll_min: int = 390) -> dict:
    """Per-bar benchmark forecasts of forward-avg RAW variance (per minute)."""
    rv = panel[rv_measure].clip(lower=EPS)
    rw = rv
    ewma = rv.ewm(halflife=hl_bars).mean()
    roll = rv.rolling(f"{roll_min}min", min_periods=10).mean()
    # climatology: deseasonalised global mean * this bar's seasonal factor,
    # averaged over the forward window's seasonal -- approximated by current sf
    clim = pd.Series(factor_mean_global * seasonal_factor, index=panel.index)
    return {"rw": rw, "ewma": ewma, "roll_mean": roll, "climatology": clim}


def evaluate(res: pd.DataFrame, panel: pd.DataFrame, meta: dict,
             rth_only: bool = True) -> pd.DataFrame:
    """Score HAR forecasts vs benchmarks per horizon on OOS RTH bars."""
    rv_measure = meta["rv_measure"]
    warm_cut = pd.Timestamp(meta["warm_cut"])
    # deseasonalised global mean for climatology
    ds_col = f"{rv_measure}_ds"
    fmean = float(panel.loc[panel.index < warm_cut, ds_col].mean())
    sf = panel["seasonal_factor"].to_numpy()

    rows = []
    oos_mask = res.index >= warm_cut
    if rth_only:
        oos_mask &= res["is_rth"].to_numpy()
    for h in meta["horizons"]:
        real = res[f"fwd_var_real_{h}"].to_numpy()
        har = res[f"fwd_var_hat_{h}"].to_numpy()
        bm = benchmarks(panel, rv_measure, fmean, sf, h)
        m = oos_mask & np.isfinite(real) & np.isfinite(har)
        row = {"horizon_min": h, "n": int(m.sum()),
               "QLIKE_HAR": qlike(real[m], har[m]),
               "MSE_HAR": mse(real[m], har[m])}
        for name, series in bm.items():
            fc = series.to_numpy()
            row[f"QLIKE_{name}"] = qlike(real[m], fc[m])
        rows.append(row)
    return pd.DataFrame(rows)


def anti_leak_test(res: pd.DataFrame, panel: pd.DataFrame, meta: dict,
                   horizon_min: int, seed: int = 0) -> dict:
    """Permute the realised target in time; HAR skill over climatology must die.

    skill = QLIKE_climatology - QLIKE_HAR  (positive == HAR better).
    On the true target skill should be > 0; on the permuted target it must be
    ~0 (a leaky forecast would keep 'predicting' the shuffled future)."""
    rv_measure = meta["rv_measure"]
    warm_cut = pd.Timestamp(meta["warm_cut"])
    fmean = float(panel.loc[panel.index < warm_cut, f"{rv_measure}_ds"].mean())
    sf = panel["seasonal_factor"].to_numpy()
    clim = fmean * sf

    m = (res.index >= warm_cut) & res["is_rth"].to_numpy()
    real = res[f"fwd_var_real_{horizon_min}"].to_numpy()
    har = res[f"fwd_var_hat_{horizon_min}"].to_numpy()
    good = m & np.isfinite(real) & np.isfinite(har)
    real_g, har_g, clim_g = real[good], har[good], clim[good]

    skill_true = qlike(real_g, clim_g) - qlike(real_g, har_g)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(real_g))
    skill_perm = qlike(real_g[perm], clim_g) - qlike(real_g[perm], har_g)
    return {"horizon_min": horizon_min, "n": int(good.sum()),
            "skill_true": skill_true, "skill_shuffled": skill_perm,
            "QLIKE_HAR": qlike(real_g, har_g),
            "QLIKE_clim": qlike(real_g, clim_g)}
