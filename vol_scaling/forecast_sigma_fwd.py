"""
forecast_sigma_fwd.py -- Stage 1 orchestrator: produce sigma_fwd walk-forward.

Pipeline per instrument:
  raw 1s OHLCV --> minute realized-measure panel (build_panel)
              --> fit FFF seasonal on a WARMUP window, freeze (low-leak: the
                  seasonal is deterministic time-of-day, not stochastic state)
              --> deseasonalise
              --> backward HAR lag features
              --> per horizon h: forward-avg-var target + daily-refit walk-forward
                  HAR/HARQ forecast (deseasonalised) --> reseasonalise --> raw
                  forward variance forecast --> sigma_fwd(h)

Only the WARMUP window feeds the frozen seasonal; OOS evaluation uses bars after
warmup, and the HAR coefficients are refit daily on a trailing purged window, so
every OOS forecast at bar t uses only data <= t. The directional ("tanh") signal
is left untouched -- Stage 1 produces sigma_fwd only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import build_panel as bp
from . import deseasonalize as ds
from . import harq as hq

DEFAULT_HORIZONS = (1, 5, 15, 30, 60)  # minutes


def _seasonal_fwd_mean(factor: np.ndarray, minute_of_day: np.ndarray,
                       horizon_min: int) -> np.ndarray:
    """Mean seasonal factor over the forward window's minutes-of-day (n+1..n+h)."""
    out = np.empty(len(minute_of_day))
    base = np.arange(1, horizon_min + 1)
    for i, n in enumerate(minute_of_day):
        out[i] = factor[(n + base) % ds.N_MIN].mean()
    return out


def build_panel_for(instrument: str, paths: list[str]) -> pd.DataFrame:
    df = bp.load_ohlcv(paths)
    return bp.build_minute_panel(df, instrument)


def run_forecast(panel: pd.DataFrame, model: str = "har_log",
                 rv_measure: str = "tsrv_1s", horizons=DEFAULT_HORIZONS,
                 warmup_days: int = 30, train_days: int = 30,
                 n_harmonics: int = 6) -> tuple[pd.DataFrame, dict]:
    """Run the full walk-forward forecast. Returns (result_df, meta).

    result_df has, per bar (RTH rows carry the actionable forecasts), for each h:
      fwd_var_hat_<h>  : forecast forward-avg RAW variance per minute
      sigma_fwd_<h>    : forecast total volatility over the h-minute horizon
      fwd_var_real_<h> : realised forward-avg RAW variance (eval target)
    """
    panel = panel.sort_index().copy()
    days = np.array(sorted(panel["date"].unique()))
    warm_cut = pd.Timestamp(days[0]) + pd.Timedelta(days=warmup_days)

    # --- frozen seasonal from warmup only ---
    warm = panel[panel.index < warm_cut]
    seas = ds.fit_fff(warm, rv_measure, n_harmonics=n_harmonics)
    factor = seas["factor"]
    panel = ds.apply_factor(panel, factor)

    # --- features on deseasonalised series ---
    feat = hq.build_features(panel, rv_col=f"{rv_measure}_ds")
    feat["date"] = panel["date"]
    feat["minute_of_day"] = panel["minute_of_day"]
    feat["segment"] = panel["segment"]

    res = pd.DataFrame(index=panel.index)
    res["minute_of_day"] = panel["minute_of_day"]
    res["date"] = panel["date"]
    res["is_rth"] = hq.is_rth(panel)
    res["seasonal_factor"] = panel["seasonal_factor"]
    mod = panel["minute_of_day"].to_numpy()

    for h in horizons:
        # deseasonalised forward target (for fitting) and RAW forward target (eval)
        feat["fwd_var"] = hq.forward_avg_var(panel, f"{rv_measure}_ds", h)
        raw_fwd = hq.forward_avg_var(panel, rv_measure, h)
        # walk-forward on OOS days only
        oos = feat[feat.index >= warm_cut]
        pred_ds = hq.walk_forward(oos, model, horizon_min=h, train_days=train_days)
        pred_ds = pred_ds.reindex(panel.index)
        # reseasonalise: deseason forecast * mean seasonal over forward window
        sf = _seasonal_fwd_mean(factor, mod, h)
        fwd_var_hat = pred_ds.to_numpy() * sf
        res[f"fwd_var_hat_{h}"] = fwd_var_hat
        res[f"sigma_fwd_{h}"] = np.sqrt(np.maximum(fwd_var_hat, 0.0) * h)
        res[f"fwd_var_real_{h}"] = raw_fwd.to_numpy()

    meta = {"instrument": panel["instrument"].iloc[0], "model": model,
            "rv_measure": rv_measure, "horizons": list(horizons),
            "warmup_days": warmup_days, "train_days": train_days,
            "n_harmonics": n_harmonics, "warm_cut": str(warm_cut),
            "seasonal": ds.seasonal_strength(factor, seas["present"])}
    return res, meta
