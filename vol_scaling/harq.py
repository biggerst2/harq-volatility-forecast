"""
harq.py -- Intraday HAR / HARQ / SHAR volatility forecasting (direct h-step).

Forecasts the average forward realized variance over a trade's own horizon h,
on the DESEASONALISED series, then reseasonalises to raw variance units to
deliver sigma_fwd. Models:

  * HAR-log     : log fwd-avg RV ~ log RV_short + log RV_med + log RV_long
  * HARQ-lvl    : fwd-avg RV ~ (bD + bDQ*sqrt(RQ))*RV_short + bW*RV_med + bM*RV_long  (BPQ 2016)
  * HARQ-SHAR   : as HARQ-lvl but RV_short split into RS-/RS+ (Patton-Sheppard 2015)

Benchmarks (in forecast_sigma_fwd / validate): EWMA, rolling-mean, random-walk,
seasonal climatology.

LEAK CONTROL (the load-bearing invariant):
  * Lag features at bar t use only RV up to and including t (time-based trailing
    windows; pandas rolling is backward-looking).
  * The forward TARGET at bar t spans t+1..t+H and is computed segment-aware so
    it never crosses an overnight/maintenance gap.
  * walk_forward refits on a trailing TRAIN window whose last PURGE bars are
    dropped, so no training label overlaps the test block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RTH_START_MIN = 14 * 60 + 30   # 14:30 UTC  (09:30 ET)
RTH_END_MIN = 21 * 60          # 21:00 UTC  (16:00 ET)
EPS = 1e-18


# --------------------------------------------------------------------------- #
# Feature & target construction
# --------------------------------------------------------------------------- #
def build_features(panel: pd.DataFrame, rv_col: str = "tsrv_1s_ds",
                   med_min: int = 30, long_min: int = 390) -> pd.DataFrame:
    """Backward-looking HAR lag features on the deseasonalised RV.

    Trailing windows are *time-based* (e.g. '30min', '390min') so they behave
    correctly across the irregular intraday grid and down-weight thin overnight.
    """
    df = panel.copy()
    rv = df[rv_col].clip(lower=EPS)
    df["rv_short"] = rv
    df["rv_med"] = rv.rolling(f"{med_min}min", min_periods=3).mean()
    df["rv_long"] = rv.rolling(f"{long_min}min", min_periods=10).mean()
    df["log_rv_short"] = np.log(df["rv_short"])
    df["log_rv_med"] = np.log(df["rv_med"].clip(lower=EPS))
    df["log_rv_long"] = np.log(df["rv_long"].clip(lower=EPS))
    # HARQ imprecision proxy: sqrt(RQ)  (BPQ interact this with RV_short)
    if "rq_1s_ds" in df.columns:
        df["sqrt_rq"] = np.sqrt(df["rq_1s_ds"].clip(lower=0.0))
    # SHAR signed components (deseasonalised)
    if "rs_neg_1s_ds" in df.columns:
        df["rs_neg"] = df["rs_neg_1s_ds"].clip(lower=0.0)
        df["rs_pos"] = df["rs_pos_1s_ds"].clip(lower=0.0)
    return df


def forward_avg_var(panel: pd.DataFrame, rv_col: str, horizon_min: int,
                    segment_col: str = "segment") -> pd.Series:
    """Average RV over the STRICTLY-FUTURE window (t, t+horizon_min].

    Segment-aware and time-based: for bar t the target averages RV of every bar
    u with t < ts_u <= ts_t + H, within the same segment. Returns NaN when the
    window is empty OR would extend past the segment's last bar (i.e. the full
    horizon is not observed) -- so no target peeks across an overnight gap or off
    the end of data. Exact via per-segment searchsorted + cumulative sums.
    """
    rv_all = panel[rv_col].clip(lower=EPS).to_numpy()
    seg_arr = panel[segment_col].to_numpy()
    ts_all = panel.index.asi8                           # int64 ns, sorted
    out = np.full(len(panel), np.nan)
    H_ns = np.int64(horizon_min) * 60 * 1_000_000_000
    for s in np.unique(seg_arr):
        loc = np.flatnonzero(seg_arr == s)              # integer positions
        if loc.size < 2:
            continue
        ts = ts_all[loc]
        rv = rv_all[loc]
        csum = np.concatenate([[0.0], np.cumsum(rv)])   # prefix sums
        last_ts = ts[-1]
        lo = np.searchsorted(ts, ts, side="right")      # first bar strictly > t
        hi = np.searchsorted(ts, ts + H_ns, side="right") - 1  # last bar <= t+H
        cnt = hi - lo + 1
        complete = (ts + H_ns) <= last_ts               # full horizon observed
        valid = complete & (cnt > 0)
        means = np.where(valid, (csum[hi + 1] - csum[lo]) / np.maximum(cnt, 1),
                         np.nan)
        out[loc] = means
    return pd.Series(out, index=panel.index)


def is_rth(panel: pd.DataFrame) -> pd.Series:
    mod = panel["minute_of_day"]
    return (mod >= RTH_START_MIN) & (mod < RTH_END_MIN)


# --------------------------------------------------------------------------- #
# Model fitting (OLS via lstsq) -- design matrices per model
# --------------------------------------------------------------------------- #
def _design(df: pd.DataFrame, model: str, rq_center: float = 0.0) -> np.ndarray:
    n = len(df)
    one = np.ones(n)
    if model == "har_log":
        return np.column_stack([one, df["log_rv_short"], df["log_rv_med"],
                                df["log_rv_long"]])
    if model == "harq_lvl":
        rq = df["sqrt_rq"].to_numpy() - rq_center
        return np.column_stack([one, df["rv_short"], rq * df["rv_short"],
                                df["rv_med"], df["rv_long"]])
    if model == "harq_shar":
        rq = df["sqrt_rq"].to_numpy() - rq_center
        return np.column_stack([one, df["rs_neg"], df["rs_pos"],
                                rq * df["rv_short"], df["rv_med"], df["rv_long"]])
    raise ValueError(model)


def _target(df: pd.DataFrame, model: str) -> np.ndarray:
    return np.log(df["fwd_var"].to_numpy()) if model == "har_log" \
        else df["fwd_var"].to_numpy()


def fit_ols(df_train: pd.DataFrame, model: str) -> dict:
    rq_center = float(df_train["sqrt_rq"].mean()) if "sqrt_rq" in df_train else 0.0
    X = _design(df_train, model, rq_center)
    y = _target(df_train, model)
    good = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[good], y[good]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return {"model": model, "beta": beta, "rq_center": rq_center,
            "resid_var": float(np.var(resid)), "n_train": int(good.sum())}


def predict(df: pd.DataFrame, fit: dict) -> np.ndarray:
    """Predict forward-average variance (deseasonalised, variance units)."""
    X = _design(df, fit["model"], fit["rq_center"])
    yhat = X @ fit["beta"]
    if fit["model"] == "har_log":
        # lognormal back-transform with Jensen correction
        return np.exp(yhat + 0.5 * fit["resid_var"])
    return np.maximum(yhat, EPS)  # levels models: floor at >0


# --------------------------------------------------------------------------- #
# Walk-forward engine (daily refit, purged train boundary)
# --------------------------------------------------------------------------- #
def walk_forward(feat: pd.DataFrame, model: str, horizon_min: int,
                 train_days: int = 30, purge_min: int | None = None,
                 min_train: int = 2000) -> pd.Series:
    """Daily-refit walk-forward forecast of forward-average variance (deseason.).

    For each test day d: fit on the trailing `train_days` calendar days ending
    `purge_min` minutes before d's first bar (purge >= horizon + lag window), then
    predict every bar of day d. Returns a Series aligned to feat.index (NaN where
    not predicted, e.g. the initial burn-in).
    """
    if purge_min is None:
        purge_min = horizon_min + 390  # forward horizon + long lag window
    days = np.array(sorted(feat["date"].unique()))
    preds = pd.Series(np.nan, index=feat.index)
    for d in days:
        test = feat[feat["date"] == d]
        if test.empty:
            continue
        d_start = test.index.min()
        train_hi = d_start - pd.Timedelta(minutes=purge_min)
        train_lo = d_start - pd.Timedelta(days=train_days)
        tr = feat[(feat.index >= train_lo) & (feat.index <= train_hi)]
        tr = tr[np.isfinite(tr["fwd_var"])]
        if len(tr) < min_train:
            continue
        fit = fit_ols(tr, model)
        preds.loc[test.index] = predict(test, fit)
    return preds
