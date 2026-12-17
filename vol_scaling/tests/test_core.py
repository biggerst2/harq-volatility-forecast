"""
Regression guards for the leak-critical and numerically load-bearing parts of
Stage 1. Run: python -m pytest vol_scaling/tests/test_core.py -q
"""
import numpy as np
import pandas as pd

import vol_scaling.rv_core as rc
import vol_scaling.harq as hq


# --------------------------- estimator identities --------------------------- #
def test_semivariance_identity():
    rng = np.random.default_rng(1)
    r = rng.standard_normal(400) * 1e-4
    rv = rc.realized_variance(r)
    neg, pos = rc.realized_semivariance(r)
    assert np.isclose(neg + pos, rv)


def test_bipower_jump_robust():
    rng = np.random.default_rng(2)
    r = rng.standard_normal(400) * 1e-4
    rv0, bpv0 = rc.realized_variance(r), rc.bipower_variation(r)
    r2 = r.copy(); r2[200] = 0.02  # inject a jump
    rv1, bpv1 = rc.realized_variance(r2), rc.bipower_variation(r2)
    # RV must react far more to the jump than bipower
    assert (rv1 / rv0) > 10 * (bpv1 / bpv0)


def test_prevtick_exact_on_dense_grid():
    p = 100 * np.exp(np.cumsum(np.random.default_rng(3).standard_normal(120) * 1e-4))
    ts = (np.arange(120) * 1_000_000_000).astype(np.int64)
    g = rc.prevtick_grid(ts, p, ts[0], ts[-1], 1_000_000_000)
    assert np.allclose(g, p)


# ----------------------- forward target: no look-ahead ---------------------- #
def _toy_panel():
    t0 = pd.Timestamp("2026-01-02 14:00:00", tz="UTC")
    t1 = pd.Timestamp("2026-01-03 14:00:00", tz="UTC")  # next session (big gap)
    idx = pd.DatetimeIndex(
        [t0 + pd.Timedelta(minutes=i) for i in range(6)]
        + [t1 + pd.Timedelta(minutes=i) for i in range(4)])
    return pd.DataFrame(
        {"rv": [1, 2, 3, 4, 5, 6, 10, 20, 30, 40.0], "segment": [0] * 6 + [1] * 4},
        index=idx)


def test_forward_target_excludes_self_and_window():
    fwd = hq.forward_avg_var(_toy_panel(), "rv", horizon_min=3).to_numpy()
    exp = [3.0, 4.0, 5.0, np.nan, np.nan, np.nan, 30.0, np.nan, np.nan, np.nan]
    assert all((np.isnan(a) and np.isnan(b)) or np.isclose(a, b)
               for a, b in zip(exp, fwd))


def test_forward_target_never_crosses_segment():
    fwd = hq.forward_avg_var(_toy_panel(), "rv", horizon_min=10).to_numpy()
    # every bar of segment 0 must be NaN: full 10-min horizon never observed
    assert np.all(np.isnan(fwd[:6]))


def test_forward_target_reads_only_future():
    panel = _toy_panel()
    base = hq.forward_avg_var(panel, "rv", 3).to_numpy()
    # perturb the LAST bar of segment 0; early-bar targets (window excludes it)
    # must be unchanged, proving the target reads only its forward window.
    p2 = panel.copy(); p2.iloc[5, p2.columns.get_loc("rv")] = 999.0
    pert = hq.forward_avg_var(p2, "rv", 3).to_numpy()
    assert np.isclose(base[0], pert[0]) and np.isclose(base[1], pert[1])
