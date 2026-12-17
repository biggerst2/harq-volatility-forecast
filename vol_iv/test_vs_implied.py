"""
The gate test: does the HAR-RV vol forecast beat IMPLIED vol (VIX)?

IC vs *realized* vol (0.40-0.73) doesn't mean money — the market already prices a forecast
(VIX) and the variance risk premium puts IV above RV by default. The only thing that decides
money-or-already-priced is whether the forecast carries info IV doesn't.

Build (ES 2010-2026, daily, walk-forward OOS):
  - daily realized variance RV_d from RTH 1-min returns; 21-trading-day forward realized vol
    (annualised %) as the target VIX is implicitly forecasting.
  - HAR-RV (Corsi): log forward-avg variance ~ log RV_day + log RV_week(5) + log RV_month(22),
    expanding walk-forward, monthly refit, lognormal back-transform -> annualised vol %.
Decisive regressions (OOS, Newey-West HAC, lag=21 for the overlap):
  1. ENCOMPASSING:  RV = a + b*VIX + c*HAR   -> is c (HAR's marginal info) significant?
  2. VRP TIMING:    (RV - VIX) = a + b*(HAR - VIX)  -> does my deviation from IV predict the
     realised deviation? b>0 sig => tradeable (buy vega when HAR>VIX, sell when HAR<VIX).
  3. forecast skill: QLIKE/MSE of HAR vs VIX as forecasts of RV.
Verdict: BEATS IV (real vol edge, then scope instrument) or ALREADY PRICED (bank assets, stop).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ict_features_v1 import bars as B

OUT = Path(__file__).resolve().parent / "output"
RTH_LO, RTH_HI = pd.Timestamp("09:30").time(), pd.Timestamp("16:00").time()
FWD = 21            # trading days ~ VIX 30 calendar days
WARMUP = 504        # 2y before first OOS forecast
ANN = 252


def load_vix(path):
    v = pd.read_csv(path)
    v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y").dt.date
    return v.set_index("DATE")["CLOSE"].astype(float)


def daily_rv_es():
    raw = B.load_ohlcv_1s(r"es_data\ES_ohlcv_1m_2010_2026_c0c1.parquet")
    fm = B.select_front_month(raw)
    ts_et = fm["timestamp"].dt.tz_convert(B.ET)
    tod = ts_et.dt.time
    rth = (tod >= RTH_LO) & (tod < RTH_HI)
    df = pd.DataFrame({"date": fm["date_et"].values, "close": fm["close"].values,
                       "rth": rth.values})
    df = df[df["rth"]]
    out = {}
    for d, g in df.groupby("date", sort=True):
        c = np.log(g["close"].to_numpy("float64"))
        r = np.diff(c)
        if len(r) > 20:
            out[d] = float(np.sum(r * r))     # daily realized variance
    return pd.Series(out).sort_index()


def har_walk_forward(rv: pd.Series):
    """Expanding walk-forward HAR-RV; predict 21d-fwd avg daily variance (annualised vol %)."""
    logrv = np.log(rv.clip(lower=1e-12))
    d = logrv.values
    n = len(d)
    # backward HAR features
    rv_d = d
    rv_w = pd.Series(d).rolling(5).mean().values
    rv_m = pd.Series(d).rolling(22).mean().values
    # forward target: log of average daily variance over (t+1, t+FWD]
    fwd_avgvar = pd.Series(rv.values).rolling(FWD).mean().shift(-FWD).values
    y = np.log(np.clip(fwd_avgvar, 1e-12, None))

    pred_ann = np.full(n, np.nan)
    last_fit = -10**9
    beta = None
    for t in range(WARMUP, n - FWD):
        if t - last_fit >= 21:                 # refit monthly
            lo = 22
            X = np.column_stack([rv_d[lo:t], rv_w[lo:t], rv_m[lo:t]])
            yy = y[lo:t]
            ok = np.isfinite(X).all(1) & np.isfinite(yy)
            if ok.sum() > 100:
                Xc = sm.add_constant(X[ok])
                beta = np.linalg.lstsq(Xc, yy[ok], rcond=None)[0]
                resid = yy[ok] - Xc @ beta
                sig2 = resid.var()
                last_fit = t
        if beta is None or not np.isfinite([rv_d[t], rv_w[t], rv_m[t]]).all():
            continue
        yhat = beta[0] + beta[1]*rv_d[t] + beta[2]*rv_w[t] + beta[3]*rv_m[t]
        var_hat = np.exp(yhat + 0.5*sig2)      # lognormal Jensen correction -> avg daily var
        pred_ann[t] = np.sqrt(ANN * var_hat) * 100.0
    return pd.Series(pred_ann, index=rv.index)


def nw(y, X, lag=FWD):
    Xc = sm.add_constant(X)
    m = sm.OLS(y, Xc, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return m


def main():
    OUT.mkdir(exist_ok=True)
    print("daily RV from ES 1m (2010-2026) ...", flush=True)
    rv = daily_rv_es()
    print(f"  {len(rv)} trading days {rv.index[0]}..{rv.index[-1]}")
    vix = load_vix(r"vol_iv\data\VIX_History.csv")

    har_ann = har_walk_forward(rv)                       # forecast vol % at t
    rv_fwd_ann = np.sqrt(ANN * pd.Series(rv.values, index=rv.index)
                         .rolling(FWD).mean().shift(-FWD)) * 100.0   # realised vol %

    df = pd.DataFrame({"har": har_ann, "rv_fwd": rv_fwd_ann})
    df["vix"] = pd.Series({k: vix.get(k, np.nan) for k in df.index})
    df = df.dropna()
    print(f"  aligned OOS sample: {len(df)} days {df.index[0]}..{df.index[-1]}")

    rep = {"n_days": int(len(df)),
           "mean_realized": round(float(df.rv_fwd.mean()), 2),
           "mean_vix": round(float(df.vix.mean()), 2),
           "mean_har": round(float(df.har.mean()), 2),
           "unconditional_VRP_vix_minus_rv": round(float((df.vix - df.rv_fwd).mean()), 2)}

    # 1) encompassing: does HAR add beyond VIX?
    enc = nw(df.rv_fwd.values, df[["vix", "har"]].values)
    rep["encompassing"] = {"b_vix": round(float(enc.params[1]), 3),
                           "c_har": round(float(enc.params[2]), 3),
                           "c_har_t": round(float(enc.tvalues[2]), 2),
                           "c_har_p": round(float(enc.pvalues[2]), 4),
                           "R2": round(float(enc.rsquared), 3)}
    vixonly = nw(df.rv_fwd.values, df[["vix"]].values)
    rep["encompassing"]["R2_vix_only"] = round(float(vixonly.rsquared), 3)

    # 2) VRP timing: does (HAR - VIX) predict (RV - VIX)?
    tim = nw((df.rv_fwd - df.vix).values, (df.har - df.vix).values)
    rep["vrp_timing"] = {"alpha": round(float(tim.params[0]), 3),
                         "beta": round(float(tim.params[1]), 3),
                         "beta_t": round(float(tim.tvalues[1]), 2),
                         "beta_p": round(float(tim.pvalues[1]), 4),
                         "R2": round(float(tim.rsquared), 3)}
    from scipy import stats as st
    rep["ic_signal_vs_realized_dev"] = round(float(
        st.spearmanr(df.har - df.vix, df.rv_fwd - df.vix).correlation), 4)

    # 3) forecast skill: QLIKE (lower=better), HAR vs VIX as forecasts of RV variance
    def qlike(f, a):   # f,a in vol% -> variance
        fv = (f / 100.0) ** 2; av = (a / 100.0) ** 2
        return float(np.mean(av / fv - np.log(av / fv) - 1))
    rep["qlike_har"] = round(qlike(df.har.values, df.rv_fwd.values), 4)
    rep["qlike_vix"] = round(qlike(df.vix.values, df.rv_fwd.values), 4)

    # ---- robustness: non-overlapping timing (kills 21d autocorrelation inflation) ----
    no = df.iloc[::FWD]
    tim_no = nw((no.rv_fwd - no.vix).values, (no.har - no.vix).values, lag=1)
    rep["vrp_timing_nonoverlap"] = {"n": int(len(no)), "beta": round(float(tim_no.params[1]), 3),
                                    "beta_t": round(float(tim_no.tvalues[1]), 2),
                                    "beta_p": round(float(tim_no.pvalues[1]), 4)}

    # ---- robustness: naive trailing-21d realized-vol forecast as a control ----
    naive_ann = (np.sqrt(ANN * pd.Series(rv.values, index=rv.index)
                         .rolling(FWD).mean()) * 100.0)         # trailing realised vol %
    dn = pd.DataFrame({"naive": naive_ann}).reindex(df.index).join(df[["rv_fwd", "vix"]])
    dn = dn.dropna()
    enc_n = nw(dn.rv_fwd.values, dn[["vix", "naive"]].values)
    rep["naive_control"] = {"c_naive_t": round(float(enc_n.tvalues[2]), 2),
                            "qlike_naive": round(qlike(dn.naive.values, dn.rv_fwd.values), 4),
                            "note": "if naive also beats VIX, edge is generic RV-info not HAR-specific"}

    beats = (rep["encompassing"]["c_har_t"] > 2 and rep["vrp_timing_nonoverlap"]["beta_t"] > 2)
    rep["verdict"] = ("BEATS IV — forecast carries info beyond implied (real vol edge; scope instrument)"
                      if beats else
                      "ALREADY PRICED — predictability is real but in the price (bank assets, stop)")

    print(f"\n========== VOL FORECAST vs IMPLIED (ES/VIX, OOS) ==========")
    print(f"  {rep['n_days']} days | mean realized {rep['mean_realized']} | mean VIX {rep['mean_vix']} "
          f"| unconditional VRP {rep['unconditional_VRP_vix_minus_rv']}")
    e = rep["encompassing"]
    print(f"  ENCOMPASSING RV=a+b*VIX+c*HAR: c(HAR)={e['c_har']} t={e['c_har_t']} p={e['c_har_p']} "
          f"| R2 {e['R2']} vs VIX-only {e['R2_vix_only']}")
    v = rep["vrp_timing"]
    print(f"  VRP TIMING (RV-VIX)=a+b*(HAR-VIX): beta={v['beta']} t={v['beta_t']} p={v['beta_p']} "
          f"| alpha {v['alpha']} | IC {rep['ic_signal_vs_realized_dev']}")
    print(f"  forecast skill QLIKE: HAR {rep['qlike_har']} vs VIX {rep['qlike_vix']} (lower=better)")
    tn = rep["vrp_timing_nonoverlap"]
    print(f"  ROBUSTNESS non-overlap timing (n={tn['n']}): beta={tn['beta']} t={tn['beta_t']} p={tn['beta_p']}")
    nc = rep["naive_control"]
    print(f"  ROBUSTNESS naive-RV control: c_naive t={nc['c_naive_t']} | QLIKE naive {nc['qlike_naive']} "
          f"(HAR {rep['qlike_har']}, VIX {rep['qlike_vix']})")
    print(f"  VERDICT: {rep['verdict']}")
    (OUT / "vol_vs_implied.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"  wrote {OUT/'vol_vs_implied.json'}")


if __name__ == "__main__":
    main()
