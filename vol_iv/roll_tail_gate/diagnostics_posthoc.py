"""
POST-HOC DIAGNOSTICS — run AFTER the frozen gate, explicitly NOT part of the verdict.

Purpose: make sure a KILL is not an artifact of the pre-registered position expression
(vol_edge_gate.py:88-89 uses clip(-z,-1,1), which is vega-neutral on average and therefore
discards the unconditional VRP by construction). If a more natural gated-short expression
ALSO fails to beat always-short, the kill is about the signal, not the wrapper.

Decision rule stated before running: these variants matter ONLY if one of them beats
always-short on BOTH annualized IR and tail ratio. Otherwise the KILL stands.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_gate import (FWD, UNIT_USD, FEE_USD, HEADLINE_LINEAR, HEADLINE_CONVEX,
                      causal_fres_z, payoffs, cohort_trades, trade_stats, offsets_median, hac)

HERE = Path(__file__).resolve().parent


def build(harcol):
    df = pd.read_parquet(HERE / "inputs.parquet").dropna(
        subset=["vix", "rv_fwd_ann", "har_leakfix", "har_asis"]).reset_index(drop=True)
    fres, z = causal_fres_z(df[harcol].values, df["vix"].values)
    df["fres"], df["z"] = fres, z
    lin, conv = payoffs(df["vix"].values, df["rv_fwd_ann"].values)
    df["gross_lin"], df["gross_conv"] = lin, conv
    df = df[np.isfinite(df["z"])].reset_index(drop=True)
    return df


def main():
    out = {}
    d = build("har_leakfix")

    # ---- A. does the causal signal actually SORT realized VRP? (direction check)
    d["q"] = pd.qcut(d["fres"], 5, labels=False)
    vrp = d["vix"] - d["rv_fwd_ann"]
    tbl = vrp.groupby(d["q"]).agg(["mean", "std", "count", "min"])
    out["A_vrp_by_fres_quintile"] = {
        f"Q{int(i)+1}": {"mean_vrp_volpts": round(float(r["mean"]), 2),
                         "std": round(float(r["std"]), 2),
                         "worst_vrp_volpts": round(float(r["min"]), 2),
                         "n_days": int(r["count"])}
        for i, r in tbl.iterrows()}
    out["A_note"] = ("Q1 = most negative fres = strongest SHORT-vol signal. "
                     "Timing works iff mean_vrp decreases Q1->Q5.")

    # ---- B. alternative position expressions (all causal, same signal)
    variants = {
        "PREREG_clip(-z,-1,1)":      np.clip(-d["z"], -1, 1),
        "POSTHOC_gated_short_clip(-z,0,1)": np.clip(-d["z"], 0, 1),
        "POSTHOC_binary_short_if_fres<0":   (d["fres"] < 0).astype(float),
        "POSTHOC_binary_short_if_z<-0.5":   (d["z"] < -0.5).astype(float),
        "BENCH_always_short":               np.ones(len(d)),
        "BENCH_never":                      np.zeros(len(d)),
    }
    res = {}
    for name, pos in variants.items():
        dd = d.assign(pos=np.asarray(pos, float))
        row = {}
        for gcol, lab, hc in [("gross_lin", "LINEAR", HEADLINE_LINEAR),
                              ("gross_conv", "CONVEX", HEADLINE_CONVEX)]:
            med, R = offsets_median(dd, gcol, hc)
            row[lab] = {"total_net_med": round(med["total_net_median"], 0),
                        "usd_per_trade_med": round(med["usd_per_trade_median"], 0),
                        "t_med": round(med["t_stat_median"], 2),
                        "hit_med": round(med["hit_rate_median"], 3),
                        "IR_med": round(med["ir_annual_median"], 2),
                        "maxdd_med": round(med["maxdd_median"], 0),
                        "worst_trade_med": round(med["worst_trade_median"], 0),
                        "worst_trade_worst_offset": round(med["worst_trade_min_offset"], 0),
                        "tail_ratio_med": round(med["tail_ratio_median"], 2),
                        "tail_ratio_worst_offset": round(med["tail_ratio_min_offset"], 2),
                        "trades_per_year": round(med["trades_per_year_median"], 2)}
        row["mean_pos"] = round(float(np.mean(pos)), 3)
        res[name] = row
    out["B_position_variants"] = res

    # ---- C. does any variant beat always-short on BOTH IR and tail ratio?
    a = res["BENCH_always_short"]
    beats = {}
    for name, row in res.items():
        if name.startswith("BENCH"):
            continue
        beats[name] = {
            lab: bool(row[lab]["IR_med"] > a[lab]["IR_med"] and
                      row[lab]["tail_ratio_med"] > a[lab]["tail_ratio_med"])
            for lab in ("LINEAR", "CONVEX")}
    out["C_beats_always_short_on_IR_AND_tail"] = beats

    # ---- D. sub-period stability of the PREREG expression (3 equal non-overlap blocks)
    dd = d.assign(pos=np.clip(-d["z"], -1, 1))
    tr = cohort_trades(dd, 0)
    s = trade_stats(tr, "gross_lin", HEADLINE_LINEAR)
    tr = tr.assign(net_lin=s["_net"])
    s2 = trade_stats(tr, "gross_conv", HEADLINE_CONVEX)
    tr = tr.assign(net_conv=s2["_net"])
    thirds = np.array_split(tr, 3)
    out["D_subperiod_PREREG_offset0"] = [
        {"span": f"{t['date'].iloc[0].date()}..{t['date'].iloc[-1].date()}",
         "n": len(t), "net_LINEAR": round(float(t["net_lin"].sum()), 0),
         "net_CONVEX": round(float(t["net_conv"].sum()), 0)} for t in thirds]
    # same for always-short, for contrast
    tra = cohort_trades(d.assign(pos=1.0), 0)
    sa = trade_stats(tra, "gross_lin", HEADLINE_LINEAR)
    tra = tra.assign(net_lin=sa["_net"])
    out["D_subperiod_ALWAYS_offset0_LINEAR"] = [
        {"span": f"{t['date'].iloc[0].date()}..{t['date'].iloc[-1].date()}",
         "net_LINEAR": round(float(t["net_lin"].sum()), 0)}
        for t in np.array_split(tra, 3)]

    # ---- E. worst single trades overall (PREREG + always), with context
    for lab, frame, col in [("PREREG", tr, "net_conv"), ("ALWAYS", tra, "net_lin")]:
        w = frame.nsmallest(5, col)
        out[f"E_worst5_{lab}"] = [
            {"entry": str(r["date"].date()), "vix": round(float(r["vix"]), 2),
             "rv_fwd": round(float(r["rv_fwd_ann"]), 2), "pos": round(float(r["pos"]), 3),
             "usd": round(float(r[col]), 0)} for _, r in w.iterrows()]

    # ---- F. leak sensitivity of the SIGNAL statistics (as-is vs leak-fixed)
    d2 = build("har_asis")
    dd2 = d2.assign(pos=np.clip(-d2["z"], -1, 1))
    med_lf, _ = offsets_median(dd, "gross_lin", HEADLINE_LINEAR)
    med_ai, _ = offsets_median(dd2, "gross_lin", HEADLINE_LINEAR)
    out["F_leak_sensitivity_LINEAR"] = {
        "leakfixed_total_net_med": round(med_lf["total_net_median"], 0),
        "aspublished_total_net_med": round(med_ai["total_net_median"], 0)}

    (HERE / "diagnostics_posthoc.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
