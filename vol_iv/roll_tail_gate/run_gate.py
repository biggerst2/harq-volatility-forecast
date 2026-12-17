"""
vol_iv roll+tail gate — executes PREREG_roll_tail.md exactly.

Nothing here was tuned after seeing a P&L. Rules are in PREREG_roll_tail.md sections 1-4.
Writes results_roll_tail.json + trades_primary.csv in this directory only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
FWD = 21
MIN_FIT = 252
UNIT_USD = 1000.0          # $ per 1.0 vol point per unit  (= 1 VX futures contract)
FEE_USD = 5.0              # $ per unit round turn
COST_LADDER = [0.00, 0.05, 0.25, 0.50, 1.00]   # vol points, round turn
HEADLINE_LINEAR = 0.05
HEADLINE_CONVEX = 0.50
RNG = np.random.default_rng(20260729)

EVENTS = {   # (label, start, end) on ENTRY date; for the tail table
    "2015-08 China deval":   ("2015-08-01", "2015-09-30"),
    "2016-06 Brexit":        ("2016-06-01", "2016-07-15"),
    "2018-02 Volmageddon":   ("2018-01-15", "2018-03-15"),
    "2018-10/12 Q4 selloff": ("2018-10-01", "2018-12-31"),
    "2020-02/03 COVID":      ("2020-02-01", "2020-04-15"),
    "2021-01/02 meme/vol":   ("2021-01-01", "2021-03-01"),
    "2022 bear":             ("2022-01-01", "2022-12-31"),
    "2023-03 SVB":           ("2023-02-15", "2023-04-15"),
    "2024-08 yen carry":     ("2024-07-15", "2024-09-15"),
    "2025 events":           ("2025-01-01", "2025-12-31"),
    "2026 events (to Apr)":  ("2026-01-01", "2026-12-31"),
}


# ---------------------------------------------------------------- helpers
def hac(y, X, lag):
    Xc = sm.add_constant(np.asarray(X, float))
    return sm.OLS(np.asarray(y, float), Xc, missing="drop").fit(
        cov_type="HAC", cov_kwds={"maxlags": int(max(1, lag))})


def maxdd(equity):
    e = np.asarray(equity, float)
    return float(np.max(np.maximum.accumulate(e) - e)) if len(e) else 0.0


def cvar5(p):
    p = np.sort(np.asarray(p, float))
    k = max(1, int(0.05 * len(p)))
    return float(p[:k].mean())


def causal_fres_z(har, vix):
    """PREREG 2.1-2.2: expanding OLS of har on vix using days STRICTLY before t,
    then expanding causal z-score of the residual. No full-sample statistic."""
    h, v = np.asarray(har, float), np.asarray(vix, float)
    n = len(h)
    fres = np.full(n, np.nan)
    for t in range(MIN_FIT, n):
        X = np.column_stack([np.ones(t), v[:t]])
        try:
            b = np.linalg.lstsq(X, h[:t], rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        fres[t] = h[t] - (b[0] + b[1] * v[t])
    z = np.full(n, np.nan)
    for t in range(MIN_FIT, n):
        past = fres[:t][np.isfinite(fres[:t])]
        if len(past) >= MIN_FIT:
            sd = past.std(ddof=1)
            if sd > 1e-12 and np.isfinite(fres[t]):
                z[t] = (fres[t] - past.mean()) / sd
    return fres, z


def payoffs(vix, rv):
    """Per-unit, per-$1000-vega gross payoff of a SHORT vol position (pos=+1)."""
    lin = (vix - rv) * UNIT_USD
    conv = (vix ** 2 - rv ** 2) / (2.0 * vix) * UNIT_USD
    return lin, conv


def cohort_trades(df, offset, pos_col="pos"):
    """Non-overlapping cohort: enter every FWD-th row starting at `offset`."""
    return df.iloc[offset::FWD].copy()


def trade_stats(tr, gross_col, cost_rt):
    pos = tr["pos"].to_numpy()
    gross = tr[gross_col].to_numpy() * pos
    cost = (cost_rt * UNIT_USD + FEE_USD) * np.abs(pos)
    net = gross - cost
    eq = np.cumsum(net)
    n = len(net)
    yrs = max((tr["date"].iloc[-1] - tr["date"].iloc[0]).days / 365.25, 1e-9)
    sd = net.std(ddof=1) if n > 1 else 0.0
    return dict(
        n_trades=int(n),
        trades_per_year=round(n / yrs, 2),
        total_net=float(net.sum()),
        usd_per_trade=float(net.mean()),
        t_stat=float(net.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0,
        hit_rate=float((net > 0).mean()),
        worst_trade=float(net.min()),
        best_trade=float(net.max()),
        maxdd=maxdd(eq),
        cvar5=cvar5(net),
        ir_annual=float(net.mean() / sd * np.sqrt(252 / FWD)) if sd > 0 else 0.0,
        tail_ratio=float(net.sum() / abs(net.min())) if net.min() < 0 else float("inf"),
        _net=net,
    )


def offsets_median(df, gross_col, cost_rt, pos_col="pos"):
    """Median across all FWD phase offsets (kills start-date luck)."""
    rows = []
    for off in range(FWD):
        tr = cohort_trades(df, off)
        tr = tr[np.isfinite(tr["pos"])]
        if len(tr) < 20:
            continue
        s = trade_stats(tr.assign(pos=tr[pos_col]), gross_col, cost_rt)
        s.pop("_net")
        rows.append(s)
    R = pd.DataFrame(rows)
    med = {f"{k}_median": float(np.median(R[k])) for k in R.columns}
    med["offsets_n"] = len(R)
    med["total_net_min_offset"] = float(R["total_net"].min())
    med["total_net_max_offset"] = float(R["total_net"].max())
    med["tail_ratio_min_offset"] = float(R["tail_ratio"].min())
    med["worst_trade_min_offset"] = float(R["worst_trade"].min())
    return med, R


# ---------------------------------------------------------------- main
def main():
    df = pd.read_parquet(HERE / "inputs.parquet")
    df = df.dropna(subset=["vix", "rv_fwd_ann", "har_leakfix", "har_asis"]).reset_index(drop=True)
    rep = {"sample": {"n_days": len(df),
                      "first": str(df["date"].iloc[0].date()),
                      "last": str(df["date"].iloc[-1].date())}}

    # ---------- 0. reproduction check against vol_iv/output/vol_vs_implied.json
    enc = hac(df.rv_fwd_ann, df[["vix", "har_asis"]], FWD)
    tim = hac(df.rv_fwd_ann - df.vix, (df.har_asis - df.vix).values, FWD)
    no = df.iloc[::FWD]
    tim_no = hac(no.rv_fwd_ann - no.vix, (no.har_asis - no.vix).values, 1)
    rep["repro_asis"] = {"c_har_t": round(float(enc.tvalues[2]), 2),
                         "timing_beta": round(float(tim.params[1]), 3),
                         "timing_t": round(float(tim.tvalues[1]), 2),
                         "nonoverlap_beta": round(float(tim_no.params[1]), 3),
                         "nonoverlap_t": round(float(tim_no.tvalues[1]), 2),
                         "expected_from_json": "c_har_t 2.28 / beta 0.757 t 6.26 / no beta 0.792 t 7.69"}

    enc2 = hac(df.rv_fwd_ann, df[["vix", "har_leakfix"]], FWD)
    tim2 = hac(df.rv_fwd_ann - df.vix, (df.har_leakfix - df.vix).values, FWD)
    tim_no2 = hac(no.rv_fwd_ann - no.vix, (no.har_leakfix - no.vix).values, 1)
    rep["leakfix_stats"] = {"c_har_t": round(float(enc2.tvalues[2]), 2),
                            "c_har_p": round(float(enc2.pvalues[2]), 4),
                            "timing_beta": round(float(tim2.params[1]), 3),
                            "timing_t": round(float(tim2.tvalues[1]), 2),
                            "nonoverlap_beta": round(float(tim_no2.params[1]), 3),
                            "nonoverlap_t": round(float(tim_no2.tvalues[1]), 2)}

    results = {}
    for tag, harcol in [("PRIMARY_leakfix", "har_leakfix"), ("SECONDARY_asis", "har_asis")]:
        d = df.copy()
        fres, z = causal_fres_z(d[harcol].values, d["vix"].values)
        d["fres"], d["z"] = fres, z
        d["pos"] = np.clip(-d["z"], -1, 1)
        d = d[np.isfinite(d["pos"])].reset_index(drop=True)
        lin, conv = payoffs(d["vix"].values, d["rv_fwd_ann"].values)
        d["gross_lin"], d["gross_conv"] = lin, conv
        d["pos_always"] = 1.0

        blk = {"n_days_traded": len(d),
               "first": str(d["date"].iloc[0].date()), "last": str(d["date"].iloc[-1].date()),
               "pos_mean": float(d["pos"].mean()),
               "pct_short_vol": float((d["pos"] > 0).mean())}

        # ---- cost ladder, both payoffs, median across offsets
        for gross_col, name in [("gross_lin", "LINEAR"), ("gross_conv", "CONVEX")]:
            for c in COST_LADDER:
                med, _ = offsets_median(d, gross_col, c)
                blk[f"{name}_cost{c:.2f}"] = {k: round(v, 2) for k, v in med.items()}
            # always-short benchmark at headline cost
            hc = HEADLINE_LINEAR if name == "LINEAR" else HEADLINE_CONVEX
            med_a, _ = offsets_median(d, gross_col, hc, pos_col="pos_always")
            blk[f"{name}_ALWAYS_cost{hc:.2f}"] = {k: round(v, 2) for k, v in med_a.items()}

        # ---- primary trade list: offset 0, headline costs
        tr0 = cohort_trades(d, 0)
        for gross_col, name, hc in [("gross_lin", "LINEAR", HEADLINE_LINEAR),
                                    ("gross_conv", "CONVEX", HEADLINE_CONVEX)]:
            s = trade_stats(tr0, gross_col, hc)
            net = s.pop("_net")
            tr0[f"net_{name}"] = net
            blk[f"{name}_offset0_cost{hc:.2f}"] = {k: round(v, 3) for k, v in s.items()}

        # ---- event tail table (offset-0 trades, CONVEX headline = the honest tail)
        ev = {}
        for lab, (a, b) in EVENTS.items():
            m = (tr0["date"] >= a) & (tr0["date"] <= b)
            if m.sum() == 0:
                ev[lab] = None
                continue
            ev[lab] = {"n": int(m.sum()),
                       "net_CONVEX": round(float(tr0.loc[m, "net_CONVEX"].sum()), 0),
                       "net_LINEAR": round(float(tr0.loc[m, "net_LINEAR"].sum()), 0),
                       "worst_trade_CONVEX": round(float(tr0.loc[m, "net_CONVEX"].min()), 0),
                       "mean_pos": round(float(tr0.loc[m, "pos"].mean()), 3)}
        blk["event_tail_offset0"] = ev

        # ---- worst calendar month / quarter by exit
        tr0 = tr0.copy()
        tr0["exit_date"] = tr0["date"] + pd.Timedelta(days=int(FWD * 1.45))
        for col in ["net_CONVEX", "net_LINEAR"]:
            m = tr0.groupby(tr0["exit_date"].dt.to_period("M"))[col].sum()
            q = tr0.groupby(tr0["exit_date"].dt.to_period("Q"))[col].sum()
            blk[f"worst_month_{col}"] = {"period": str(m.idxmin()), "usd": round(float(m.min()), 0)}
            blk[f"worst_quarter_{col}"] = {"period": str(q.idxmin()), "usd": round(float(q.min()), 0)}

        # ---- G5 signal shuffle (block=FWD, circular) on the CONVEX headline, offset 0
        base = trade_stats(tr0, "gross_conv", HEADLINE_CONVEX)
        actual = base["total_net"]
        pos_full = d["pos"].to_numpy()
        n = len(pos_full)
        nblk = int(np.ceil(n / FWD))
        sh_tot = np.empty(1000)
        for i in range(1000):
            order = RNG.permutation(nblk)
            padded = np.concatenate([pos_full, np.full(nblk * FWD - n, np.nan)])
            shuffled = padded.reshape(nblk, FWD)[order].reshape(-1)[:n]
            dd = d.assign(pos=shuffled)
            t = cohort_trades(dd, 0)
            t = t[np.isfinite(t["pos"])]
            s = trade_stats(t, "gross_conv", HEADLINE_CONVEX)
            sh_tot[i] = s["total_net"]
        blk["G5_shuffle_CONVEX"] = {
            "actual_total_net": round(actual, 0),
            "shuffle_mean": round(float(sh_tot.mean()), 0),
            "shuffle_p50": round(float(np.percentile(sh_tot, 50)), 0),
            "shuffle_p95": round(float(np.percentile(sh_tot, 95)), 0),
            "pctile_of_actual": round(float((sh_tot < actual).mean() * 100), 1),
            "pass": bool(actual > np.percentile(sh_tot, 95))}

        # ---- G6 crowding: share of P&L from calmest VIX decile at entry
        thr = np.percentile(tr0["vix"], 10)
        calm = tr0["vix"] <= thr
        for col in ["net_CONVEX", "net_LINEAR"]:
            tot = tr0[col].sum()
            blk[f"G6_calm_decile_share_{col}"] = {
                "vix_threshold": round(float(thr), 2),
                "n_trades": int(calm.sum()),
                "pnl_from_calm_decile": round(float(tr0.loc[calm, col].sum()), 0),
                "share_of_total": round(float(tr0.loc[calm, col].sum() / tot), 3) if tot != 0 else None}

        # ---- G7 does the signal predict FORWARD VIX CHANGE (the VX-futures driver)?
        dv = d["vix"].shift(-FWD) - d["vix"]
        g7 = hac(dv.values, d["fres"].values, FWD)
        blk["G7_fres_predicts_dVIX21"] = {
            "beta": round(float(g7.params[1]), 4), "t": round(float(g7.tvalues[1]), 2),
            "p": round(float(g7.pvalues[1]), 4), "R2": round(float(g7.rsquared), 4),
            "note": "b>0 & significant => signal has power over the quantity a short VX future pays"}
        # and the spot-convergence P&L a short VX position would earn ex-basis
        d2 = d.assign(gross_vxspot=(d["vix"] - d["vix"].shift(-FWD)) * UNIT_USD).dropna(subset=["gross_vxspot"])
        s_vx = trade_stats(cohort_trades(d2, 0), "gross_vxspot", HEADLINE_LINEAR)
        s_vx.pop("_net")
        blk["VX_spot_convergence_only_offset0"] = {k: round(v, 2) for k, v in s_vx.items()}

        results[tag] = blk
        if tag == "PRIMARY_leakfix":
            tr0[["date", "vix", "rv_fwd_ann", "har_leakfix", "fres", "z", "pos",
                 "net_LINEAR", "net_CONVEX"]].to_csv(HERE / "trades_primary.csv", index=False)

    rep["results"] = results
    (HERE / "results_roll_tail.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep["repro_asis"], indent=2))
    print(json.dumps(rep["leakfix_stats"], indent=2))
    p = results["PRIMARY_leakfix"]
    for k in [f"LINEAR_cost{HEADLINE_LINEAR:.2f}", f"CONVEX_cost{HEADLINE_CONVEX:.2f}",
              f"LINEAR_ALWAYS_cost{HEADLINE_LINEAR:.2f}", f"CONVEX_ALWAYS_cost{HEADLINE_CONVEX:.2f}",
              f"LINEAR_offset0_cost{HEADLINE_LINEAR:.2f}", f"CONVEX_offset0_cost{HEADLINE_CONVEX:.2f}",
              "G5_shuffle_CONVEX", "G7_fres_predicts_dVIX21", "VX_spot_convergence_only_offset0"]:
        print(f"\n--- PRIMARY {k} ---")
        print(json.dumps(p[k], indent=2))
    print("\n--- PRIMARY event tail (offset 0) ---")
    print(json.dumps(p["event_tail_offset0"], indent=2))
    print(f"\nwrote {HERE/'results_roll_tail.json'}")


if __name__ == "__main__":
    main()
