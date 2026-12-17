# harq-volatility-forecast

## What it is

Forecasting of realised volatility for CME equity-index futures (Nasdaq-100 and S&P 500), in two parts:

1. `vol_scaling/`: an intraday forecaster of forward realised volatility over the next 1 to 60 minutes, built from one-second prices with noise-robust realised measures, removal of the time-of-day pattern and a HAR-type regression, refitted daily in a purged walk-forward.
2. `vol_iv/`: daily HAR-RV forecasts of 1-day, 9-day and 30-day forward volatility compared with implied volatility (the VIX1D, VIX9D and VIX indices), to see whether the forecast knows anything the options market does not.

Across my futures research, volatility was the one thing that was consistently predictable; direction was not. This repository holds that part. The intraday forecaster beat its benchmarks out of sample. Against implied volatility it did not hold: after I fixed a look-ahead in the daily HAR fit, it added no significant information over the VIX, and a trading test built on it was killed.

## Architecture

There is no neural network here; these are statistical models.

**Intraday (`vol_scaling/`)**

- `rv_core.py`: realised variance, two-scale realised variance (TSRV), realised kernel (Parzen weights), bipower variation, realised semivariance and quarticity, jump component, previous-tick sampling on a regular grid.
- `build_panel.py`: one-second prices to a per-minute panel of realised measures; returns never cross an overnight or maintenance gap; a volatility-signature helper.
- `deseasonalize.py`: Andersen-Bollerslev flexible Fourier form for the intraday pattern (6 harmonics, quadratic term), fitted on a warm-up window only and then frozen. A time-of-day bucket alternative is included.
- `harq.py`: HAR, HARQ and SHAR designs. The model used is `har_log`: OLS of the log forward-average variance on log variance over 1 minute, 30 minutes and 390 minutes (one trading session), with a lognormal back-transform. The forward target excludes the current bar and does not cross segments. Walk-forward: daily refit on the trailing 30 days, with a purge of horizon plus 390 minutes between training and test rows.
- `forecast_sigma_fwd.py`: the whole chain per horizon (1, 5, 15, 30, 60 minutes); `validate_forecast.py`: QLIKE and MSE against random walk, EWMA, rolling mean and climatology, plus a test that shuffles the realised target in time.
- `tests/test_core.py`: estimator identities and a check that the forward target does not look ahead.
- `vol_scaling/README.md` is the frozen specification I wrote for this stage, with the full list of choices tried.

**Daily versus implied (`vol_iv/`)**

- `test_vs_implied.py`: daily realised variance from S&P 500 futures one-minute returns (2010 to 2026), HAR-RV forecast of 21-day forward volatility (expanding walk-forward, monthly refit), then (1) an encompassing regression of realised on VIX and HAR, (2) a timing regression of (realised minus VIX) on (HAR minus VIX), (3) QLIKE of both as forecasts. Newey-West standard errors for the overlapping windows.
- `phase1_0dte.py`: the same at the horizons that matter for short-dated options, 1 day against VIX1D and 9 days against VIX9D.
- `vol_edge_gate.py`: a reusable gate for "does my forecast add information over implied" with a synthetic self-test.
- `roll_tail_gate/`: a pre-registered trading test of short or long volatility timed by the HAR-minus-VIX residual, with costs, tail and shuffle gates, run with a corrected HAR.

## What I ran and what happened

**Intraday forecaster.** From the stage-1 specification (`vol_scaling/README.md`; the forecast files themselves are data and not included): out-of-sample QLIKE (lower is better) of the HAR model against EWMA, regular trading hours. Nasdaq-100 futures: 0.275 against 0.463 at 1 minute, 0.192 against 0.302 at 15 minutes, 0.219 against 0.256 at 60 minutes. S&P 500 futures: 0.387 against 0.475, 0.227 against 0.296, 0.232 against 0.242. Shuffling the realised target in time made QLIKE rise from 0.275 to 2.58 (NQ, 1 minute), which is what genuine timing skill rather than a leak should do. The removed intraday pattern had a peak-to-trough ratio of about 23 on NQ (`results/NQ_sigma_fwd_meta.json`). Three model forms were compared out of sample; the others were fixed, not tuned.

A caution I found later (it is recorded in the multi-timeframe repository): at the 5-minute horizon, a simple null of time of day plus trailing volatility reaches a daily rank correlation of 0.48 with realised volatility, against 0.51 for this forecaster. Most of what any intraday volatility forecast "knows" is the clock and volatility clustering.

**Against implied volatility.**

- 30-day horizon, first run (`results/vol_vs_implied.json`): HAR appeared to add information over the VIX (t 2.28) and the file says "beats IV".
- 1-day and 9-day horizons (`results/phase1_0dte.json`): no significant incremental information over VIX1D (t 1.14) or VIX9D (t 1.93). Verdict in the file: fail, short-dated implied volatility already contains the forecast. This was the horizon the idea depended on, so I stopped there.
- Look-ahead found afterwards: in `test_vs_implied.py` (line 82) and `phase1_0dte.py` (lines 47 and 49) the HAR fit at day t uses targets `y[lo:t]`, but each target is the average variance over the next 21 days, so the last 21 training targets were not yet known at day t. With the fit truncated to fully realised targets, the 30-day result falls to t 1.72 (p 0.085), no longer significant (`results/roll_tail_results_roll_tail.json`, key `leakfix_stats`). The first-run "beats IV" verdict should be read with that correction; the 1-day and 9-day results were already negative and the leak could only have flattered them.
- Pre-registered trading test with the corrected HAR (`results/roll_tail_SCORECARD.json`): all five gates failed (net result after costs, tail ratio, tail reduction against always being short, information ratio against always short, shuffle test). Verdict in the file: KILL.

## Repository layout

```
vol_scaling/        intraday realised-volatility forecaster and its tests
vol_iv/             daily HAR against implied volatility; roll_tail_gate/ trading test
ict_features_v1/    bars.py only: the one-second bar loader both parts use
results/            metrics files
```

## How to run

```
pip install -r requirements.txt
python -m pytest vol_scaling/tests -q
python vol_iv/vol_edge_gate.py --selftest
```

Run from the repository root. Data needed and not included: one-second and one-minute OHLCV bars for the futures (I used Databento; licensed market data that must be obtained from the vendor) and the daily history files of the VIX, VIX1D and VIX9D indices as published by Cboe, placed under `vol_iv/data/`. Some paths in the scripts use Windows separators.

## Limitations

- The intraday forecaster is good at what volatility forecasters are generally good at; I make no claim that it beats published HAR variants, and most of its skill is shared with a clock-plus-trailing-volatility null.
- The daily comparison with implied volatility is negative once the look-ahead is fixed. `test_vs_implied.py` and `phase1_0dte.py` are kept as they were run, with the defect, so the published numbers can be reproduced; the corrected fit is in `roll_tail_gate/build_inputs.py`.
- The QLIKE table comes from the specification document written at the time; the forecast output it was computed from is not included.
