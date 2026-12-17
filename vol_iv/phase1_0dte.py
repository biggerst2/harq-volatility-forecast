"""
Phase 1 (pre-reg) — incremental-over-implied adjudication for the 0DTE / same-session expression.

The crux, exactly: does (forecast - implied) predict (realized - implied) OOS, where implied is
SHORT-DATED (VIX1D for ~1-day; VIX9D for ~9-day), matched to the 0DTE same-session thesis?
My earlier test used VIX (30-day) — this runs the PRIMARY horizon.

Leak discipline (pre-reg #1 risk): forecast and implied are BOTH stamped at close t (contemporaneous,
forecasting day t+1..t+FWD); realized is strictly forward (RV over t+1..t+FWD). No future leaks in.

Hard gate: if `forecast` adds no significant incremental info over `implied` OOS -> STOP (per pre-reg).
This is backtest-only, no execution sim, no holdout touched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from ict_features_v1 import bars as B
from vol_iv.test_vs_implied import daily_rv_es, load_vix, nw

OUT = Path(__file__).resolve().parent / "output"
ANN = 252
WARMUP = 504


def har_wf(rv: pd.Series, fwd: int):
    """Walk-forward HAR-RV; pred at index t forecasts annualised vol over (t+1, t+fwd]."""
    import statsmodels.api as sm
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
        if t - last >= 21:
            lo = 22
            X = np.column_stack([rv_d[lo:t], rv_w[lo:t], rv_m[lo:t]])
            ok = np.isfinite(X).all(1) & np.isfinite(y[lo:t])
            if ok.sum() > 100:
                Xc = sm.add_constant(X[ok]); yy = y[lo:t][ok]
                beta = np.linalg.lstsq(Xc, yy, rcond=None)[0]
                sig2 = (yy - Xc @ beta).var(); last = t
        if beta is None or not np.isfinite([rv_d[t], rv_w[t], rv_m[t]]).all():
            continue
        yhat = beta[0] + beta[1]*rv_d[t] + beta[2]*rv_w[t] + beta[3]*rv_m[t]
        pred[t] = np.sqrt(ANN * np.exp(yhat + 0.5*sig2)) * 100.0
    return pd.Series(pred, index=rv.index)


def run_horizon(rv, implied, fwd, label):
    har = har_wf(rv, fwd)
    realized = np.sqrt(ANN * pd.Series(rv.values, index=rv.index)
                       .rolling(fwd).mean().shift(-fwd)) * 100.0
    df = pd.DataFrame({"har": har, "rv_fwd": realized})
    df["imp"] = pd.Series({k: implied.get(k, np.nan) for k in df.index})
    df = df.dropna()
    enc = nw(df.rv_fwd.values, df[["imp", "har"]].values, lag=fwd)
    imponly = nw(df.rv_fwd.values, df[["imp"]].values, lag=fwd)
    tim = nw((df.rv_fwd - df.imp).values, (df.har - df.imp).values, lag=fwd)
    no = df.iloc[::max(fwd, 1)]
    tim_no = nw((no.rv_fwd - no.imp).values, (no.har - no.imp).values, lag=1)
    rep = {
        "label": label, "n_days": int(len(df)), "span": f"{df.index[0]}..{df.index[-1]}",
        "mean_realized": round(float(df.rv_fwd.mean()), 2), "mean_implied": round(float(df.imp.mean()), 2),
        "uncond_VRP": round(float((df.imp - df.rv_fwd).mean()), 2),
        "c_har_t": round(float(enc.tvalues[2]), 2), "c_har_p": round(float(enc.pvalues[2]), 4),
        "R2": round(float(enc.rsquared), 3), "R2_implied_only": round(float(imponly.rsquared), 3),
        "timing_beta": round(float(tim.params[1]), 3), "timing_t": round(float(tim.tvalues[1]), 2),
        "timing_nonoverlap_t": round(float(tim_no.tvalues[1]), 2), "timing_nonoverlap_n": int(len(no)),
        "ic_dev": round(float(st.spearmanr(df.har - df.imp, df.rv_fwd - df.imp).correlation), 4),
    }
    rep["incremental"] = bool(rep["c_har_t"] > 2 and rep["timing_nonoverlap_t"] > 2)
    return rep


def main():
    OUT.mkdir(exist_ok=True)
    print("daily RV from ES 1m ...", flush=True)
    rv = daily_rv_es()
    v1 = load_vix(r"vol_iv\data\VIX1D_History.csv")
    v9 = load_vix(r"vol_iv\data\VIX9D_History.csv")

    out = {}
    for label, implied, fwd in [("0DTE ~1d vs VIX1D", v1, 1), ("~9d vs VIX9D", v9, 9)]:
        print(f"\n--- {label} ---", flush=True)
        r = run_horizon(rv, implied, fwd, label)
        out[label] = r
        print(f"  n={r['n_days']} {r['span']} | realized {r['mean_realized']} implied {r['mean_implied']} "
              f"VRP {r['uncond_VRP']}")
        print(f"  encompassing c(HAR) t={r['c_har_t']} p={r['c_har_p']} | R2 {r['R2']} vs implied-only {r['R2_implied_only']}")
        print(f"  timing beta={r['timing_beta']} t={r['timing_t']} | non-overlap t={r['timing_nonoverlap_t']} "
              f"(n={r['timing_nonoverlap_n']}) | IC {r['ic_dev']}")
        print(f"  INCREMENTAL OVER IMPLIED: {r['incremental']}")

    primary = out["0DTE ~1d vs VIX1D"]["incremental"]
    out["phase1_verdict"] = ("PASS — forecast carries info beyond short-dated implied; proceed to Phase 2 (hedged cost model)"
                             if primary else
                             "FAIL — short-dated implied already spans the forecast; STOP per pre-reg (pivot)")
    print(f"\n  PHASE 1 (primary 0DTE) VERDICT: {out['phase1_verdict']}")
    (OUT / "phase1_0dte.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"  wrote {OUT/'phase1_0dte.json'}")


if __name__ == "__main__":
    main()
