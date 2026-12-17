#!/usr/bin/env python3
"""
vol_edge_gate.py
================
Does your realized-vol forecast carry information BEYOND what implied vol already prices?
If yes -> a vega edge is plausible, worth building. If no -> the vol edge is real but
un-monetizable via options, and you bank it. The gate, run as a kill-test.

THREE TESTS (each overlapping[HAC, lag=h] AND native non-overlapping[every h-th obs]):
  [A] Encompassing (Mincer-Zarnowitz):  RV ~ a + b*IV + c*F
        c significant with incremental R2 over IV-only  =>  F has info beyond IV.
        Correct form: b absorbs IV's level bias; c isolates incremental info. A naive
        "F beats IV in R2" race is WRONG (landmine 1).
  [B] VRP-timing (de-confounded):  signal = part of F orthogonal to IV (F_resid).
        Does F_resid predict realized_vrp = IV - RV?  Expect negative beta (F above
        IV-implied -> realized vol high -> short-vol loses). We orthogonalize because
        a raw IV-F vs IV-RV correlation is mechanical (both contain IV) and fires on noise.
  [C] Economic:  short-vol when F_resid says realized will undershoot IV. Beat ALWAYS-short
        net of a vega cost haircut?  Selling vol earns the VRP unconditionally -- the
        forecast only earns its keep by TIMING (sidestepping vol spikes). Reports IR, max
        drawdown, CVaR5. beats_always on a tail-sensitive basis = the phantom check here.

LANDMINES handled: (1) VRP level-bias -> encompassing form. (2) Overlap -> HAC + non-overlap
re-check. (3) IV self-confound in timing -> orthogonalize F to IV.

UNITS CONTRACT: rv, forecast, iv = same quantity over same forward horizon h (e.g.
annualized vol %). VIX/VXN are 30d annualized vol %. Convert log-RV/daily-RV first.
Note: the economic IR is an in-sample upper bound (full-sample orthogonalization); a real
backtest must orthogonalize OOS. This gate is for the go/no-go, not the P&L.

DATA: rv, forecast from you. iv: VIX(ES)/VXN(NQ) FREE from CBOE -- not blocked on the
catalog. h~21d->VIX, ~9d->VIX9D, 1d->short-dated/0DTE IV (tighter later pass).

USAGE:
  python vol_edge_gate.py --selftest
  python vol_edge_gate.py --csv mydata.csv --h 21        # cols: date, rv, forecast, iv
  python vol_edge_gate.py --csv mydata.csv --h 21 --auto-iv vix   # omit iv col
"""
import argparse, numpy as np, pandas as pd, statsmodels.api as sm

def _hac(y, Xdf, maxlags):
    Xc = sm.add_constant(Xdf, has_constant="add")
    m = sm.OLS(np.asarray(y, float), np.asarray(Xc, float)).fit(
        cov_type="HAC", cov_kwds={"maxlags": int(max(1, maxlags))})
    return m, list(Xc.columns)

def _resid_on_iv(s, iv):
    X = sm.add_constant(np.asarray(iv, float))
    b = sm.OLS(np.asarray(s, float), X).fit().params
    return np.asarray(s, float) - X @ b

def _ir(p):
    p = np.asarray(p, float); sd = p.std(ddof=1)
    return float(p.mean()/sd*np.sqrt(252)) if sd > 0 else 0.0

def _maxdd(p):
    c = np.cumsum(p); return float((np.maximum.accumulate(c) - c).max())

def _cvar5(p):
    p = np.sort(np.asarray(p, float)); k = max(1, int(0.05*len(p)))
    return float(p[:k].mean())

def _spear(a, b): return float(pd.Series(a).corr(pd.Series(b), method="spearman"))

def encompassing(df, h):
    y, iv, f = df["rv"].values, df["iv"].values, df["forecast"].values
    m0, _ = _hac(y, pd.DataFrame({"iv": iv}), h)
    m1, cols = _hac(y, pd.DataFrame({"iv": iv, "forecast": f}), h)
    i = cols.index("forecast")
    return dict(c=float(m1.params[i]), t_c=float(m1.tvalues[i]), p_c=float(m1.pvalues[i]),
                r2_iv=float(m0.rsquared), r2_full=float(m1.rsquared),
                inc_r2=float(m1.rsquared - m0.rsquared))

def vrp_timing(df, h):
    iv, f, rv = df["iv"].values, df["forecast"].values, df["rv"].values
    fres = _resid_on_iv(f, iv)            # F beyond IV  (de-confounds the IV self-correlation)
    vrp = iv - rv
    m, cols = _hac(vrp, pd.DataFrame({"fres": fres}), h)
    i = cols.index("fres")
    q = pd.qcut(pd.Series(fres), 5, labels=False, duplicates="drop")
    tbl = pd.Series(vrp).groupby(q).mean()
    return dict(beta=float(m.params[i]), t=float(m.tvalues[i]), p=float(m.pvalues[i]),
                rho=_spear(fres, vrp), vrp_lo_fres=float(tbl.iloc[0]), vrp_hi_fres=float(tbl.iloc[-1]))

def economic(df, cost_vega=0.05):
    iv, f, rv = df["iv"].values, df["forecast"].values, df["rv"].values
    fres = _resid_on_iv(f, iv)
    z = (fres - fres.mean())/(fres.std(ddof=1)+1e-12)
    pos = np.clip(-z, -1, 1)              # short vol (pos>0) when F below IV-implied
    turn = np.abs(np.diff(pos, prepend=0.0))
    vrp = iv - rv
    pnl_t = pos*vrp - cost_vega*turn
    pnl_a = vrp - cost_vega*np.r_[1.0, np.zeros(len(vrp)-1)]   # always short, pay once
    return dict(ir_t=_ir(pnl_t), ir_a=_ir(pnl_a), dd_t=_maxdd(pnl_t), dd_a=_maxdd(pnl_a),
                cvar_t=_cvar5(pnl_t), cvar_a=_cvar5(pnl_a), mean_vrp=float(vrp.mean()),
                beats_always=bool(_ir(pnl_t) > _ir(pnl_a)))

def run_gate(df, h, label=""):
    df = df.dropna(subset=["rv", "forecast", "iv"]).reset_index(drop=True)
    meds = df[["rv", "forecast", "iv"]].median()
    if meds.max()/max(meds.min(), 1e-9) > 2:
        print(f"  [units?] medians rv/F/iv={meds.values.round(2)} differ >2x -- same quantity/horizon?")
    A = encompassing(df, h); B = vrp_timing(df, h); C = economic(df)
    no = df.iloc[::h].reset_index(drop=True)
    A_no = encompassing(no, 1) if len(no) > 20 else None
    print(f"\n=== {label} (n={len(df)}, h={h}) ===")
    print(f" [A] encompass  c={A['c']:+.3f} t={A['t_c']:+.2f} p={A['p_c']:.3f} "
          f"incR2={A['inc_r2']:+.4f}  (R2 {A['r2_iv']:.3f}->{A['r2_full']:.3f})")
    if A_no: print(f"     non-ovlp  c={A_no['c']:+.3f} t={A_no['t_c']:+.2f} p={A_no['p_c']:.3f} (n={len(no)})")
    print(f" [B] timing     beta={B['beta']:+.3f} t={B['t']:+.2f} p={B['p']:.3f}  "
          f"realized_vrp lo->hi F_resid {B['vrp_lo_fres']:+.2f}->{B['vrp_hi_fres']:+.2f} (want decreasing)")
    print(f" [C] economic   IR {C['ir_t']:+.2f} vs always {C['ir_a']:+.2f} | "
          f"maxDD {C['dd_t']:.1f} vs {C['dd_a']:.1f} | CVaR5 {C['cvar_t']:+.2f} vs {C['cvar_a']:+.2f} "
          f"| beats_always={C['beats_always']}")
    incr = (A["p_c"] < 0.05) and (A["c"] > 0) and (A_no is None or A_no["p_c"] < 0.10)
    trade = C["beats_always"] and (B["p"] < 0.10) and (B["beta"] < 0)
    print(f" VERDICT: {'VEGA EDGE PLAUSIBLE -> tighten w/ real option IV + cost model' if (incr and trade) else 'IMPLIED SUBSUMES / NO TRADEABLE TIMING -> un-monetizable -> bank'}")
    return dict(incr=incr, trade=trade)

def _synth(n, h, kind, seed):
    rng = np.random.default_rng(seed)
    mu = 16 + 4*pd.Series(rng.standard_normal(n)).rolling(20, min_periods=1).mean().values + rng.standard_normal(n)*0.5
    spike = (rng.random(n) < 0.05) * rng.uniform(10, 25, n)   # vol spikes IV doesn't price
    iv = mu + 2.0 + rng.standard_normal(n)*1.5                # baseline VRP, no spike foresight
    rv = mu + rng.standard_normal(n)*1.5 + spike
    if kind == "skilled":   f = mu + rng.standard_normal(n)*0.7 + 0.6*spike   # sees mu + most of spike
    elif kind == "subsumed": f = iv + rng.standard_normal(n)*0.01
    elif kind == "noise":    f = float(np.median(mu)) + rng.standard_normal(n)*4
    return pd.DataFrame(dict(rv=rv, iv=iv, forecast=f))

def selftest():
    h = 21
    print("CONTROLS (FIRE on skilled; NULL on subsumed & noise):")
    s = run_gate(_synth(1500, h, "skilled", 1), h, "POS: skilled F")
    u = run_gate(_synth(1500, h, "subsumed", 2), h, "NEG: F=IV")
    z = run_gate(_synth(1500, h, "noise", 3), h, "NEG: F=noise")
    ok = s["incr"] and s["trade"] and not u["incr"] and not z["incr"] and not u["trade"] and not z["trade"]
    print("\n" + ("CONTROLS PASS -- gate sound, feed it real data." if ok else "CONTROLS FAIL."))
    return ok

def auto_fetch_iv(sym):
    import io, urllib.request
    s = {"vix": "%5Evix", "vxn": "%5Evxn"}[sym.lower()]
    raw = urllib.request.urlopen(f"https://stooq.com/q/d/l/?s={s}&i=d", timeout=30).read().decode()
    d = pd.read_csv(io.StringIO(raw))
    return pd.DataFrame({"date": pd.to_datetime(d["Date"]), "iv": d["Close"].astype(float)})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--csv")
    ap.add_argument("--h", type=int, default=21); ap.add_argument("--auto-iv", choices=["vix", "vxn"])
    a = ap.parse_args()
    if a.selftest or not a.csv: selftest(); return
    df = pd.read_csv(a.csv)
    if a.auto_iv:
        df["date"] = pd.to_datetime(df["date"]); df = df.merge(auto_fetch_iv(a.auto_iv), on="date", how="left")
    run_gate(df, a.h, label=a.csv)

if __name__ == "__main__": main()
