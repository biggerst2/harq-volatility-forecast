"""
build_panel.py -- Turn 1s OHLCV into a per-minute realized-measure panel.

For each 1-minute bar we previous-tick sample the 1s closes onto regular grids
(1s / 5s / 15s), take within-minute log returns, and reduce to realized
measures (RV at several sampling frequencies, TSRV, bipower, semivariances,
quarticity). Ticks are segmented on large gaps so NO return spans the overnight
or daily-maintenance break.

Output: a tidy parquet with one row per (instrument, minute), UTC-indexed.

The base bar is 1 minute; horizons of 30s and finer are handled downstream by
sub-bar scaling (see harq.py). Front-month contamination is removed by keeping,
per UTC date, only the dominant (highest-volume) symbol.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rv_core as rc

SEC = 1_000_000_000  # ns per second
MIN_NS = 60 * SEC
GAP_BREAK_NS = 120 * SEC  # >2 min gap starts a new intraday segment
TSRV_K = 5


def load_ohlcv(paths: list[str]) -> pd.DataFrame:
    """Load + concat 1s OHLCV parquet(s), keep the dominant symbol per UTC date."""
    frames = [pd.read_parquet(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # keep the highest-volume symbol on each UTC date (front-month continuity)
    df["date"] = df["timestamp"].dt.date
    dom = (df.groupby(["date", "symbol"])["volume"].sum()
             .reset_index().sort_values("volume")
             .drop_duplicates("date", keep="last")[["date", "symbol"]])
    dom = dom.rename(columns={"symbol": "dom_symbol"})
    df = df.merge(dom, on="date", how="left")
    df = df[df["symbol"] == df["dom_symbol"]].reset_index(drop=True)
    return df[["timestamp", "open", "high", "low", "close", "volume", "symbol"]]


def _segment_ids(ts_ns: np.ndarray) -> np.ndarray:
    """Assign a segment id, incrementing whenever the inter-tick gap exceeds
    GAP_BREAK_NS (session boundaries / maintenance break / weekends)."""
    if ts_ns.size == 0:
        return np.empty(0, dtype=np.int64)
    gaps = np.empty(ts_ns.size, dtype=np.int64)
    gaps[0] = 0
    gaps[1:] = np.diff(ts_ns)
    return np.cumsum(gaps > GAP_BREAK_NS).astype(np.int64)


def _bar_measures(seg_ts: np.ndarray, seg_px: np.ndarray,
                  m0: int) -> dict | None:
    """Compute realized measures for the 1-minute bar starting at m0 (ns),
    using previous-tick sampling against the *segment's* ticks only."""
    # grids span [m0, m0+60) exclusive of next minute's open -> no inter-bar ret
    def grid(step_ns: int) -> np.ndarray:
        n = MIN_NS // step_ns
        end = m0 + step_ns * (n - 1)
        return rc.prevtick_grid(seg_ts, seg_px, m0, end, step_ns)

    g1 = grid(SEC)
    r1 = rc._log_returns(g1)
    if r1.size < 2:
        return None

    g5 = grid(5 * SEC)
    g15 = grid(15 * SEC)
    r5 = rc._log_returns(g5)
    r15 = rc._log_returns(g15)

    rs_neg, rs_pos = rc.realized_semivariance(r1)
    # minute log return from first to last finite grid price (diagnostic)
    fin = g1[np.isfinite(g1)]
    ret_1m = float(np.log(fin[-1]) - np.log(fin[0])) if fin.size >= 2 else np.nan

    return {
        "minute": m0,
        "rv_1s": rc.realized_variance(r1),
        "rv_5s": rc.realized_variance(r5),
        "rv_15s": rc.realized_variance(r15),
        "tsrv_1s": rc.two_scale_rv(g1, TSRV_K),
        "rk_1s": rc.realized_kernel(r1),
        "bpv_1s": rc.bipower_variation(r1),
        "rs_neg_1s": rs_neg,
        "rs_pos_1s": rs_pos,
        "rq_1s": rc.realized_quarticity(r1),
        "ret_1m": ret_1m,
        "n_1s": int(r1.size),
    }


def build_minute_panel(df: pd.DataFrame, instrument: str) -> pd.DataFrame:
    """Build the per-minute realized-measure panel from a 1s OHLCV frame."""
    ts_ns = df["timestamp"].astype("int64").to_numpy()
    px = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy()
    seg = _segment_ids(ts_ns)

    rows = []
    for s in np.unique(seg):
        mask = seg == s
        seg_ts, seg_px, seg_vol = ts_ns[mask], px[mask], vol[mask]
        minute_floor = (seg_ts // MIN_NS) * MIN_NS
        for m0 in np.unique(minute_floor):
            rec = _bar_measures(seg_ts, seg_px, int(m0))
            if rec is None:
                continue
            rec["segment"] = int(s)
            rec["volume"] = int(seg_vol[minute_floor == m0].sum())
            rows.append(rec)

    panel = pd.DataFrame(rows)
    panel["timestamp"] = pd.to_datetime(panel["minute"], utc=True)
    panel = panel.drop(columns="minute").set_index("timestamp").sort_index()
    panel["instrument"] = instrument
    # minute-of-day index (0..1439) for periodicity modelling
    panel["minute_of_day"] = (panel.index.hour * 60 + panel.index.minute).astype(int)
    panel["date"] = panel.index.normalize()
    return panel


def volatility_signature(panel: pd.DataFrame,
                         cols=("rv_1s", "rv_5s", "rv_15s", "tsrv_1s", "rk_1s")
                         ) -> pd.Series:
    """Mean realized measure by sampling frequency -- the signature plot. A flat
    profile across Delta means microstructure noise is not inflating RV; an
    upward slope toward fine Delta is the classic noise signature."""
    return panel[list(cols)].mean()
