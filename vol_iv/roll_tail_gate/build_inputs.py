"""
Build (and cache) the frozen inputs for the roll+tail gate.

Reuses the EXACT realized-variance estimator that cleared the 30d gate
(vol_iv.test_vs_implied.daily_rv_es) so the signal spec is not re-litigated here.

Two HAR variants (see PREREG section 1a):
  har_leakfix : training targets truncated at t-FWD  -> PRIMARY
  har_asis    : training targets to t-1 (as published, ~21d target leak) -> SECONDARY

Writes: inputs.parquet  (date, rv_daily, rv_fwd_ann, har_leakfix, har_asis, vix)
Read-only w.r.t. everything outside this directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vol_iv.test_vs_implied import daily_rv_es, load_vix  # frozen spec

HERE = Path(__file__).resolve().parent
FWD = 21
WARMUP = 504
ANN = 252


def har_wf(rv: pd.Series, fwd: int, leak_fix: bool) -> pd.Series:
    """Expanding walk-forward HAR-RV. Identical to test_vs_implied.har_walk_forward
    except for the training-target truncation when leak_fix=True."""
    logrv = np.log(rv.clip(lower=1e-12)).values
    n = len(logrv)
    rv_d = logrv
    rv_w = pd.Series(logrv).rolling(5).mean().values
    rv_m = pd.Series(logrv).rolling(22).mean().values
    fwd_avgvar = pd.Series(rv.values).rolling(fwd).mean().shift(-fwd).values
    y = np.log(np.clip(fwd_avgvar, 1e-12, None))

    pred = np.full(n, np.nan)
    beta, sig2, last = None, 0.0, -10**9
    for t in range(WARMUP, n - fwd):
        if t - last >= 21:                       # monthly refit
            lo = 22
            hi = (t - fwd) if leak_fix else t    # <-- the only difference
            if hi > lo + 100:
                X = np.column_stack([rv_d[lo:hi], rv_w[lo:hi], rv_m[lo:hi]])
                yy = y[lo:hi]
                ok = np.isfinite(X).all(1) & np.isfinite(yy)
                if ok.sum() > 100:
                    Xc = sm.add_constant(X[ok])
                    beta = np.linalg.lstsq(Xc, yy[ok], rcond=None)[0]
                    sig2 = float((yy[ok] - Xc @ beta).var())
                    last = t
        if beta is None or not np.isfinite([rv_d[t], rv_w[t], rv_m[t]]).all():
            continue
        yhat = beta[0] + beta[1] * rv_d[t] + beta[2] * rv_w[t] + beta[3] * rv_m[t]
        pred[t] = np.sqrt(ANN * np.exp(yhat + 0.5 * sig2)) * 100.0
    return pd.Series(pred, index=rv.index)


def main():
    out = HERE / "inputs.parquet"
    print("building daily RV from ES 1m (frozen estimator) ...", flush=True)
    rv = daily_rv_es()
    print(f"  {len(rv)} trading days {rv.index[0]} .. {rv.index[-1]}", flush=True)

    rv_fwd_ann = np.sqrt(ANN * pd.Series(rv.values, index=rv.index)
                         .rolling(FWD).mean().shift(-FWD)) * 100.0
    print("HAR walk-forward (leak-fixed) ...", flush=True)
    har_lf = har_wf(rv, FWD, leak_fix=True)
    print("HAR walk-forward (as-published) ...", flush=True)
    har_ai = har_wf(rv, FWD, leak_fix=False)

    vix = load_vix(r"vol_iv\data\VIX_History.csv")
    df = pd.DataFrame({
        "rv_daily": rv,
        "rv_fwd_ann": rv_fwd_ann,
        "har_leakfix": har_lf,
        "har_asis": har_ai,
    })
    df["vix"] = pd.Series({k: vix.get(k, np.nan) for k in df.index})
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    df.to_parquet(out, index=False)

    ok = df.dropna(subset=["har_leakfix", "rv_fwd_ann", "vix"])
    print(f"wrote {out}  rows={len(df)}  usable(leakfix)={len(ok)} "
          f"{ok['date'].min().date()} .. {ok['date'].max().date()}")
    print(f"  corr(har_leakfix, har_asis) = "
          f"{df[['har_leakfix','har_asis']].corr().iloc[0,1]:.4f}")


if __name__ == "__main__":
    main()
