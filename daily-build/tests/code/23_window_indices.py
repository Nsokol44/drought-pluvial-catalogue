#!/usr/bin/env python
"""23_window_indices.py - window-restricted county coupling indices
for the Phase 2 stage-specificity and October-placebo checks, built
exactly as the combined county index is built (pixel score
1 - prod(1 - s_i) over scored transitions; county = CCI-weighted
mean over all county pixels, unscored pixels counting as 0) but with
the transition set restricted by midpoint date:

  idx_jul : midpoints in July            (corn silking window)
  idx_early: midpoints April 15 - June 30 (early window)
  idx_oct : midpoints in October         (late-window placebo)

Source: the saved v1 transition tiles (../results/transitions_*.parquet).
Output: results/county_window_indices.parquet (geoid, year, ...)
"""
import glob, os, sys
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
RES = os.path.join(TESTS, "results")
NLAT, NLON = 108, 240
WINDOWS = ["idx_jul", "idx_early", "idx_oct"]


def window_of(md):
    md = pd.to_datetime(md)
    month, day = md.month, md.day
    if month == 7:
        return "idx_jul"
    if month == 10:
        return "idx_oct"
    if (month == 4 and day >= 15) or month in (5, 6):
        return "idx_early"
    return None


def main():
    files = sorted(glob.glob(os.path.join(BUILD, "results",
                                          "transitions_*.parquet")))
    tr = pd.concat([pd.read_parquet(f) for f in files],
                   ignore_index=True)
    print("transitions:", len(tr))
    tr["win"] = [window_of(d) for d in tr["mid_date"]]
    tr = tr[tr.win.notna()].copy()
    tr["log1ms"] = np.log1p(-tr["score"].clip(upper=0.999999))
    g = tr.groupby(["row", "col", "year", "win"])["log1ms"].sum()
    pix = g.rename("logsum").reset_index()
    pix["pscore"] = 1.0 - np.exp(pix["logsum"])
    w = pd.read_parquet(os.path.join(PROJ, "data", "weights_cci.parquet"))
    wtot = w.groupby("geoid")["w"].sum().rename("wtot")
    frames = []
    for win in WINDOWS:
        p = pix[pix.win == win][["row", "col", "year", "pscore"]]
        m = w.merge(p, on=["row", "col"], how="inner")
        m["ws"] = m["w"] * m["pscore"]
        c = m.groupby(["geoid", "year"])["ws"].sum().rename(win)
        frames.append(c)
    out = pd.concat(frames, axis=1).reset_index()
    # zero-fill: county-years with no window transitions score 0
    allcy = pd.MultiIndex.from_product(
        [sorted(w.geoid.unique()), range(2000, 2024)],
        names=["geoid", "year"]).to_frame(index=False)
    out = allcy.merge(out, on=["geoid", "year"], how="left").fillna(
        {c: 0.0 for c in WINDOWS})
    out = out.merge(wtot.reset_index(), on="geoid", how="left")
    # note: groupby sums above already divide by nothing; convert the
    # weighted sums to weighted means
    for c in WINDOWS:
        out[c] = out[c] / out["wtot"]
    out = out.drop(columns=["wtot"])
    out.to_parquet(os.path.join(RES, "county_window_indices.parquet"))
    print(out.shape)
    print(out[WINDOWS].describe().loc[["mean", "max"]])


if __name__ == "__main__":
    main()
