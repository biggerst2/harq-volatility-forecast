"""
deseasonalize.py -- Intraday volatility periodicity (Andersen-Bollerslev FFF).

Volatility has a deterministic intraday cycle (open/cash-close humps, midday
lull, regional overnight bumps). Left in, this cycle masquerades as RV
persistence and biases HAR fits. We estimate the periodic factor on a TRAINING
window only and divide it out before fitting HAR/HARQ.

Two estimators:
  * Flexible Fourier Form (FFF): log RV_t = c + poly(n) + sum_j harmonics(n) + u
  * Time-of-day buckets: nonparametric circular-smoothed mean log RV by minute.

Both return a length-1440 `factor[n]` in *variance* units, normalised to unit
geometric mean over active minutes, so RV / factor[n] is deseasonalised RV.

LEAK CONTROL: fit on train rows only; the returned factor is then applied to all
rows (train + out-of-sample). Never fit on the test window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_MIN = 1440  # minutes per day


def _design_fff(n: np.ndarray, n_harmonics: int, poly_order: int) -> np.ndarray:
    """Build the FFF design matrix for minute-of-day indices n in [0, 1440)."""
    x = n / N_MIN  # in [0,1)
    cols = [np.ones_like(x, dtype=float)]
    for p in range(1, poly_order + 1):
        cols.append(x ** p)
    for j in range(1, n_harmonics + 1):
        cols.append(np.cos(2 * np.pi * j * x))
        cols.append(np.sin(2 * np.pi * j * x))
    return np.column_stack(cols)


def fit_fff(panel_train: pd.DataFrame, measure: str = "tsrv_1s",
            n_harmonics: int = 6, poly_order: int = 2,
            floor_frac: float = 1e-3) -> dict:
    """Fit the FFF seasonal in log-variance on the training panel.

    Returns a dict with the 1440-vector `factor` (variance units, unit geo-mean)
    and metadata. `floor_frac` floors RV before logging to avoid log(0)."""
    df = panel_train[[measure, "minute_of_day"]].dropna()
    rv = df[measure].to_numpy()
    floor = floor_frac * np.nanmedian(rv[rv > 0]) if np.any(rv > 0) else 1e-18
    y = np.log(np.maximum(rv, floor))
    n = df["minute_of_day"].to_numpy()

    X = _design_fff(n, n_harmonics, poly_order)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    all_n = np.arange(N_MIN)
    s_hat = _design_fff(all_n, n_harmonics, poly_order) @ beta  # log-var seasonal
    # only minutes that actually occur in training get a trusted factor;
    # absent minutes fall back to the global mean (factor 1).
    present = np.zeros(N_MIN, dtype=bool)
    present[np.unique(n)] = True
    factor = np.exp(s_hat)
    geo = np.exp(np.mean(np.log(factor[present]))) if present.any() else 1.0
    factor = factor / geo
    factor[~present] = 1.0
    return {"method": "fff", "measure": measure, "n_harmonics": n_harmonics,
            "poly_order": poly_order, "beta": beta, "factor": factor,
            "present": present}


def fit_tod(panel_train: pd.DataFrame, measure: str = "tsrv_1s",
            smooth_win: int = 15, floor_frac: float = 1e-3) -> dict:
    """Nonparametric time-of-day seasonal: circular-smoothed mean log RV."""
    df = panel_train[[measure, "minute_of_day"]].dropna()
    rv = df[measure].to_numpy()
    floor = floor_frac * np.nanmedian(rv[rv > 0]) if np.any(rv > 0) else 1e-18
    df = df.assign(logrv=np.log(np.maximum(rv, floor)))
    grp = df.groupby("minute_of_day")["logrv"].mean()
    s = np.full(N_MIN, np.nan)
    s[grp.index.to_numpy()] = grp.to_numpy()
    present = np.isfinite(s)
    # circular moving-average smoothing over minute-of-day
    filled = pd.Series(s).interpolate(limit_direction="both").to_numpy()
    k = smooth_win
    pad = np.concatenate([filled[-k:], filled, filled[:k]])
    sm = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    factor = np.exp(sm)
    geo = np.exp(np.mean(np.log(factor[present]))) if present.any() else 1.0
    factor = factor / geo
    factor[~present] = 1.0
    return {"method": "tod", "measure": measure, "smooth_win": smooth_win,
            "factor": factor, "present": present}


def apply_factor(panel: pd.DataFrame, factor: np.ndarray,
                 measures=("rv_1s", "tsrv_1s", "rk_1s", "bpv_1s",
                           "rs_neg_1s", "rs_pos_1s")) -> pd.DataFrame:
    """Divide variance-unit measures by the periodic factor[minute_of_day].
    Adds `<measure>_ds` columns. RQ (quarticity, var^2 units) is divided by
    factor^2 to stay on the right scale."""
    out = panel.copy()
    f = factor[out["minute_of_day"].to_numpy()]
    for m in measures:
        if m in out.columns:
            out[m + "_ds"] = out[m].to_numpy() / f
    if "rq_1s" in out.columns:
        out["rq_1s_ds"] = out["rq_1s"].to_numpy() / (f * f)
    out["seasonal_factor"] = f
    return out


def seasonal_strength(factor: np.ndarray, present: np.ndarray) -> dict:
    """Summary of how strong the intraday cycle is (peak/trough ratio etc.)."""
    f = factor[present]
    return {"peak": float(f.max()), "trough": float(f.min()),
            "peak_trough_ratio": float(f.max() / f.min()),
            "cv": float(np.std(np.log(f)))}
