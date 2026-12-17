#!/usr/bin/env python
"""13_basin_covariates.py - Phase 1 baseline covariates per basin-season.

From tests/results/basin_daily_series.parquet and basin_event_dates:

  spei1_mar / spei3_mar : SPEI for March of the season year at 1- and
    3-month accumulation, from the basin monthly water balance
    D = P - ET0 (gridMET basin means).  Standardisation per basin and
    calendar month over 2000-2023: 3-parameter log-logistic (Fisk)
    fit by maximum likelihood (the distribution of the standard SPEI
    construction); where the fit is degenerate, empirical normal
    scores are used and the substitution is counted
    (n_spei_fallbacks in the summary).
  p_season_mm     : Apr-Oct precipitation total (basin mean depth).
  event_rain_mm   : basin precipitation summed over the union of
    [mid_date, mid_date+4d] windows around the basin's scored D2W
    transition midpoints that season.
  event_peak_mm   : max basin daily precipitation inside those windows.
  sm_march        : basin-mean CCI soil moisture over March.
  sm_swing        : Apr-Oct max-min of basin-mean daily soil moisture.

Output: tests/results/basin_season_covariates.parquet
"""
import os, json
import numpy as np
import pandas as pd
from scipy import stats

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(TESTS, "results")
SEED = 20261216


def spei_series(D, scale):
    """SPEI for one basin's monthly D series (DatetimeIndex monthly).
    Returns a Series of SPEI values aligned to D's index (NaN where the
    accumulation window is incomplete), plus the fallback count."""
    acc = D.rolling(scale).sum()
    out = pd.Series(np.nan, index=D.index)
    fallbacks = 0
    for m in range(1, 13):
        vals = acc[acc.index.month == m].dropna()
        if len(vals) < 15:
            continue
        x = vals.values
        # 3-parameter log-logistic (Fisk) fit by maximum likelihood
        # (the distribution of the standard SPEI construction), then
        # the probability integral transform to standard normal.
        try:
            cshape, loc, scale = stats.fisk.fit(x)
            if not (0.05 < cshape < 50) or not np.isfinite(scale) \
                    or scale <= 0:
                raise ValueError("fisk fit out of range")
            F = stats.fisk.cdf(x, cshape, loc=loc, scale=scale)
            F = np.clip(F, 1e-6, 1 - 1e-6)
            spei = stats.norm.ppf(F)
            if not np.all(np.isfinite(spei)):
                raise ValueError("nonfinite spei")
        except Exception:
            fallbacks += 1
            ranks = stats.rankdata(x)
            F = (ranks - 0.44) / (len(x) + 0.12)
            spei = stats.norm.ppf(np.clip(F, 1e-6, 1 - 1e-6))
        out.loc[vals.index] = spei
    return out, fallbacks


def main():
    daily = pd.read_parquet(os.path.join(RES, "basin_daily_series.parquet"))
    daily["date"] = pd.to_datetime(daily["date"])
    ev = pd.read_parquet(os.path.join(RES, "basin_event_dates.parquet"))
    ev["mid_date"] = pd.to_datetime(ev["mid_date"])

    rows = []
    n_fb_total = 0
    for g, gd in daily.groupby("gage_id"):
        gd = gd.sort_values("date").set_index("date")
        mon = gd.resample("ME").agg(pr=("pr_mm", "sum"),
                                     eto=("eto_mm", "sum"))
        D = mon["pr"] - mon["eto"]
        D.index = mon.index
        sp = {}
        for scale in (1, 3):
            s, fb = spei_series(D, scale)
            sp[scale] = s
            n_fb_total += fb
        gev = ev[ev.gage_id == g]
        for y in range(2000, 2024):
            mar = pd.Timestamp(year=y, month=3, day=1) \
                + pd.offsets.MonthEnd(0)
            r = {"gage_id": g, "year": y,
                 "spei1_mar": float(sp[1].get(mar, np.nan)),
                 "spei3_mar": float(sp[3].get(mar, np.nan))}
            seas = gd[(gd.index.year == y) & (gd.index.month >= 4)
                      & (gd.index.month <= 10)]
            r["p_season_mm"] = float(seas["pr_mm"].sum())
            march = gd[(gd.index.year == y) & (gd.index.month == 3)]
            r["sm_march"] = float(march["sm_mean"].mean())
            sm = seas["sm_mean"].dropna()
            r["sm_swing"] = float(sm.max() - sm.min()) if len(sm) else np.nan
            wins = []
            for d in gev.loc[gev.year == y, "mid_date"]:
                wins.extend(pd.date_range(d, periods=5).tolist())
            if wins:
                wset = sorted(set(wins))
                wpr = gd["pr_mm"].reindex(wset)
                r["event_rain_mm"] = float(wpr.sum())
                r["event_peak_mm"] = float(wpr.max())
                r["event_window_days"] = int(len(wset))
            else:
                r["event_rain_mm"] = 0.0
                r["event_peak_mm"] = 0.0
                r["event_window_days"] = 0
            rows.append(r)
    cov = pd.DataFrame(rows)
    cov.to_parquet(os.path.join(RES, "basin_season_covariates.parquet"))
    summ = {"n_basin_seasons": int(len(cov)),
            "n_spei_fallbacks": int(n_fb_total),
            "spei1_missing": int(cov.spei1_mar.isna().sum()),
            "spei3_missing": int(cov.spei3_mar.isna().sum())}
    with open(os.path.join(RES, "covariates_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))
    print(cov.head())


if __name__ == "__main__":
    main()
