"""
rv_core.py -- Intraday realized-measure estimators.

All estimators operate on a single measurement bar at a time: given the raw
(timestamp_ns, price) ticks that fall inside one bar, they previous-tick sample
onto a regular grid of step `grid_ns`, take within-bar log returns, and reduce
to a scalar realized measure.

Design rules (load-bearing for leak-freedom):
  * Returns are computed STRICTLY within the bar. The price level at the bar
    start may be carried (previous tick) from before the bar, but no return ever
    spans a session/overnight gap -- the caller segments ticks per session so the
    previous tick at a session's first bar is the session's own first tick.
  * No future information: every measure for bar t uses only ticks with
    timestamp in [t_start, t_end].

References
----------
RV / quarticity        : Andersen & Bollerslev (1998); BPQ (2016) for RQ.
TSRV                   : Zhang, Mykland & Ait-Sahalia (2005, JASA).
Realized kernel (Parzen): Barndorff-Nielsen, Hansen, Lunde & Shephard (2008).
Bipower variation      : Barndorff-Nielsen & Shephard (2004).
Realized semivariance  : Barndorff-Nielsen, Kinnebrock & Shephard (2010).
"""
from __future__ import annotations

import numpy as np

# mu1 = E|Z| for Z~N(0,1) = sqrt(2/pi);  bipower scale = mu1^-2 = pi/2
_MU1 = np.sqrt(2.0 / np.pi)
_BIPOWER_SCALE = 1.0 / (_MU1 * _MU1)  # = pi/2


def prevtick_grid(ts_ns: np.ndarray, price: np.ndarray,
                  start_ns: int, end_ns: int, grid_ns: int) -> np.ndarray:
    """Previous-tick sample `price` onto a regular grid covering [start, end].

    Grid points are start, start+grid_ns, ..., end (inclusive). Each grid price
    is the last observed price at or before that grid time. If no tick exists at
    or before a grid point, that point is NaN (only possible at the very first
    grid point of a session with no prior tick).

    Parameters
    ----------
    ts_ns, price : 1-D arrays, ts_ns strictly increasing (int64 nanoseconds).
    start_ns, end_ns, grid_ns : int64 nanoseconds.

    Returns
    -------
    grid_price : float64 array of length (end-start)//grid_ns + 1.
    """
    n_pts = (end_ns - start_ns) // grid_ns + 1
    grid_ts = start_ns + grid_ns * np.arange(n_pts, dtype=np.int64)
    # index of last tick with ts <= grid_ts: searchsorted 'right' gives count of
    # ts <= grid_ts; minus 1 is the previous-tick index.
    idx = np.searchsorted(ts_ns, grid_ts, side="right") - 1
    out = np.empty(n_pts, dtype=np.float64)
    valid = idx >= 0
    out[valid] = price[idx[valid]]
    out[~valid] = np.nan
    return out


def _log_returns(grid_price: np.ndarray) -> np.ndarray:
    """Within-bar log returns from a previous-tick grid, NaNs dropped pairwise.

    A return is kept only when both endpoints are finite and positive. Carried
    (flat) prices produce legitimate zero returns -- they are NOT dropped, since
    a quiet second genuinely contributes zero variation.
    """
    p = grid_price
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.diff(np.log(p))
    return r[np.isfinite(r)]


def realized_variance(r: np.ndarray) -> float:
    """RV = sum r_i^2."""
    if r.size == 0:
        return np.nan
    return float(np.sum(r * r))


def bipower_variation(r: np.ndarray) -> float:
    """BPV = (pi/2) * sum_{i>=1} |r_{i-1}| |r_i|  (jump-robust estimate of IV)."""
    if r.size < 2:
        return np.nan
    a = np.abs(r)
    return float(_BIPOWER_SCALE * np.sum(a[:-1] * a[1:]))


def realized_semivariance(r: np.ndarray) -> tuple[float, float]:
    """(RS_neg, RS_pos) = (sum r^2 1{r<0}, sum r^2 1{r>0}); RS_neg+RS_pos = RV."""
    if r.size == 0:
        return np.nan, np.nan
    r2 = r * r
    neg = float(np.sum(r2[r < 0.0]))
    pos = float(np.sum(r2[r > 0.0]))
    return neg, pos


def realized_quarticity(r: np.ndarray) -> float:
    """RQ = (M/3) * sum r_i^4   (consistent for integrated quarticity)."""
    M = r.size
    if M == 0:
        return np.nan
    return float((M / 3.0) * np.sum(r ** 4))


def jump_component(rv: float, bpv: float) -> float:
    """J = max(RV - BPV, 0)  (BNS continuous/jump decomposition)."""
    if not np.isfinite(rv) or not np.isfinite(bpv):
        return np.nan
    return max(rv - bpv, 0.0)


def two_scale_rv(grid_price: np.ndarray, K: int) -> float:
    """Two-Scale Realized Volatility (TSRV) on a single bar's fine grid.

    [Y,Y]_avg = (1/K) sum_{k=1..K} RV using every K-th return starting at offset k
    [Y,Y]_all = RV using all fine returns
    n         = number of fine returns
    nbar      = (n - K + 1) / K
    TSRV      = (1 - nbar/n)^{-1} * ( [Y,Y]_avg - (nbar/n) [Y,Y]_all )

    The (1 - nbar/n)^{-1} factor is the ZMA small-sample bias correction.
    Falls back to plain RV if there are too few points for K subgrids.
    """
    logp = np.log(grid_price)
    logp = logp[np.isfinite(logp)]
    n = logp.size - 1
    if n < 2 * K:
        r = np.diff(logp)
        return realized_variance(r[np.isfinite(r)])

    r_all = np.diff(logp)
    rv_all = float(np.sum(r_all * r_all))

    rv_avg_sum = 0.0
    for k in range(K):
        sub = logp[k::K]
        if sub.size >= 2:
            rk = np.diff(sub)
            rv_avg_sum += float(np.sum(rk * rk))
    rv_avg = rv_avg_sum / K

    nbar = (n - K + 1) / K
    corr = 1.0 - nbar / n
    if corr <= 0:
        return rv_all
    return float((rv_avg - (nbar / n) * rv_all) / corr)


def _parzen_weight(x: np.ndarray) -> np.ndarray:
    """Parzen kernel weights for x in [0,1]."""
    w = np.zeros_like(x)
    lo = x <= 0.5
    hi = (x > 0.5) & (x <= 1.0)
    w[lo] = 1.0 - 6.0 * x[lo] ** 2 + 6.0 * x[lo] ** 3
    w[hi] = 2.0 * (1.0 - x[hi]) ** 3
    return w


def realized_kernel(r: np.ndarray, H: int | None = None) -> float:
    """Parzen realized kernel: RK = sum_{h=-H}^{H} k(h/(H+1)) * gamma_h.

    gamma_h = sum_t r_t r_{t-h} is the h-th realized autocovariance. H defaults
    to a Barndorff-Nielsen-style bandwidth ~ c * n^{3/5}, clamped to [1, n-1].
    Noise-robust consistent estimator of integrated variance.
    """
    n = r.size
    if n < 2:
        return np.nan
    if H is None:
        H = int(np.ceil(n ** 0.6))
    H = max(1, min(H, n - 1))

    gamma0 = float(np.sum(r * r))
    rk = gamma0
    for h in range(1, H + 1):
        gamma_h = float(np.sum(r[h:] * r[:-h]))
        w = _parzen_weight(np.array([h / (H + 1.0)]))[0]
        rk += 2.0 * w * gamma_h  # symmetric: +h and -h
    return rk
