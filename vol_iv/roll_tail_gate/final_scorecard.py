"""
Applies PREREG_roll_tail.md section 4 gates G1-G7 to the computed results and writes
the scorecard. Also computes the intra-trade mark-to-market path (which the settle-only
trade accounting hides) so the always-short BENCHMARK is not misread as a finding.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_gate import (FWD, UNIT_USD, FEE_USD, HEADLINE_LINEAR, HEADLINE_CONVEX,
                      causal_fres_z, payoffs, cohort_trades, trade_stats, offsets_median)

HERE = Path(__file__).resolve().parent


def main():
    R = json.load(open(HERE / "results_roll_tail.json"))
    D = json.load(open(HERE / "diagnostics_posthoc.json"))
    P = R["results"]["PRIMARY_leakfix"]

    lin = P[f"LINEAR_cost{HEADLINE_LINEAR:.2f}"]
    conv = P[f"CONVEX_cost{HEADLINE_CONVEX:.2f}"]
    lin_a = P[f"LINEAR_ALWAYS_cost{HEADLINE_LINEAR:.2f}"]
    conv_a = P[f"CONVEX_ALWAYS_cost{HEADLINE_CONVEX:.2f}"]

    sc = {}
    sc["G1_net_positive"] = {
        "LINEAR": {"value": lin["total_net_median"], "pass": lin["total_net_median"] > 0},
        "CONVEX": {"value": conv["total_net_median"], "pass": conv["total_net_median"] > 0}}
    sc["G2_tail_ratio_ge_3"] = {
        "LINEAR": {"median": lin["tail_ratio_median"], "worst_offset": lin["tail_ratio_min_offset"],
                   "pass": lin["tail_ratio_median"] >= 3.0},
        "CONVEX": {"median": conv["tail_ratio_median"], "worst_offset": conv["tail_ratio_min_offset"],
                   "pass": conv["tail_ratio_median"] >= 3.0}}
    sc["G3_timing_shrinks_tail_vs_always"] = {
        "LINEAR": {"worst_trade": lin["worst_trade_median"], "always": lin_a["worst_trade_median"],
                   "cvar5": lin["cvar5_median"], "always_cvar5": lin_a["cvar5_median"],
                   "pass": bool(lin["worst_trade_median"] > lin_a["worst_trade_median"]
                                and lin["cvar5_median"] > lin_a["cvar5_median"])},
        "CONVEX": {"worst_trade": conv["worst_trade_median"], "always": conv_a["worst_trade_median"],
                   "cvar5": conv["cvar5_median"], "always_cvar5": conv_a["cvar5_median"],
                   "pass": bool(conv["worst_trade_median"] > conv_a["worst_trade_median"]
                                and conv["cvar5_median"] > conv_a["cvar5_median"])},
        "caveat": "passes only because mean position is 0.018 (near-flat), not because spikes are dodged"}
    sc["G4_beats_always_IR"] = {
        "LINEAR": {"timed": lin["ir_annual_median"], "always": lin_a["ir_annual_median"],
                   "pass": lin["ir_annual_median"] > lin_a["ir_annual_median"]},
        "CONVEX": {"timed": conv["ir_annual_median"], "always": conv_a["ir_annual_median"],
                   "pass": conv["ir_annual_median"] > conv_a["ir_annual_median"]}}
    sc["G5_shuffle"] = P["G5_shuffle_CONVEX"]
    sc["G6_crowding"] = {"LINEAR": P["G6_calm_decile_share_net_LINEAR"],
                         "CONVEX": P["G6_calm_decile_share_net_CONVEX"]}
    sc["G7_VX_relevance"] = P["G7_fres_predicts_dVIX21"]

    hard = []
    for g in ["G1_net_positive", "G2_tail_ratio_ge_3", "G3_timing_shrinks_tail_vs_always",
              "G4_beats_always_IR"]:
        hard.append((g, all(sc[g][e]["pass"] for e in ("LINEAR", "CONVEX"))))
    hard.append(("G5_shuffle", bool(sc["G5_shuffle"]["pass"])))
    sc["gate_summary"] = {g: ("PASS" if ok else "FAIL") for g, ok in hard}
    sc["VERDICT"] = "KILL" if any(not ok for _, ok in hard) else "PASS-to-next-stage"

    # ---------- intra-trade mark-to-market (linear vega): what settle-only accounting hides
    df = pd.read_parquet(HERE / "inputs.parquet").dropna(
        subset=["vix", "rv_fwd_ann", "har_leakfix"]).reset_index(drop=True)
    fres, z = causal_fres_z(df["har_leakfix"].values, df["vix"].values)
    df["z"] = z
    df = df[np.isfinite(df["z"])].reset_index(drop=True)
    vix = df["vix"].to_numpy()
    mtm = {}
    for lab, pos in [("PREREG", np.clip(-df["z"], -1, 1).to_numpy()),
                     ("ALWAYS_SHORT", np.ones(len(df)))]:
        worst = []
        for i in range(0, len(df) - FWD, FWD):
            path = (vix[i] - vix[i + 1:i + 1 + FWD]) * pos[i] * UNIT_USD   # short vol MTM
            if len(path):
                worst.append((df["date"].iloc[i], float(path.min())))
        w = pd.DataFrame(worst, columns=["entry", "worst_mtm"])
        eq_worst = w["worst_mtm"].min()
        mtm[lab] = {
            "worst_intratrade_mtm_usd": round(float(eq_worst), 0),
            "worst_intratrade_entry": str(w.loc[w["worst_mtm"].idxmin(), "entry"].date()),
            "settle_only_worst_trade_usd": round(float(
                (lin if lab == "PREREG" else lin_a)["worst_trade_median"]), 0),
            "n_trades_with_mtm_worse_than_-20k": int((w["worst_mtm"] < -20000).sum())}
    sc["intratrade_MTM_linear_vega"] = mtm
    sc["intratrade_note"] = ("Settle-only accounting understates the tail: a real position is "
                             "marked and margined daily. ALWAYS_SHORT is a benchmark/hurdle here, "
                             "NOT a recommended strategy.")

    sc["posthoc_beats_always"] = D["C_beats_always_short_on_IR_AND_tail"]
    sc["vrp_by_signal_quintile"] = D["A_vrp_by_fres_quintile"]

    (HERE / "SCORECARD.json").write_text(json.dumps(sc, indent=2, default=str))
    print(json.dumps(sc, indent=2, default=str))


if __name__ == "__main__":
    main()
