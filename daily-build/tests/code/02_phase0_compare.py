#!/usr/bin/env python
"""02_phase0_compare.py - Phase 0 comparison.

Aggregates the thinned pixel-seasons to counties with the same weights
and the same zero-fill rule as aggregate_counties.py, then compares era
means of the county index (and the pixel-level quantities) between the
original record and the thinned record:

  county index = detection_score of county_seasons_daily (area-weighted
  mean of pixel season scores, unscored pixels contributing 0).

Outputs tests/results/phase0_comparison.json and prints the headline:
how much of the 2000-2008 -> 2015-2023 county-mean drift survives
thinning.
"""
import os, sys, glob, re, json
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
RES_ORIG = os.path.join(BUILD, "results")
RES_THIN = os.path.join(TESTS, "results_thinned")

ERAS = {"2000-2008": (2000, 2008), "2009-2014": (2009, 2014),
        "2015-2023": (2015, 2023)}


def load_tiles(resdir, tag):
    pat = f"pixel_seasons_{tag}_r*.parquet" if tag else "pixel_seasons_r*.parquet"
    fs = sorted(f for f in glob.glob(os.path.join(resdir, pat))
                if re.fullmatch(r"pixel_seasons(_\w+)?_r\d+_c\d+\.parquet",
                                os.path.basename(f)))
    if tag == "":
        fs = [f for f in fs if "_thin_" not in f and "_rob_" not in f
              and "nulls" not in f]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def county_agg(ps, w):
    ps = ps.merge(w, on=["row", "col"], how="inner")
    ps["w_score"] = ps["w"] * ps["score"].fillna(0)
    ps["w_d2w"] = ps["w"] * ps["score_d2w"].fillna(0)
    ps["w_w2d"] = ps["w"] * ps["score_w2d"].fillna(0)
    g = ps.groupby(["geoid", "year"])
    cs = g.agg(w_sum=("w", "sum"), detection_score=("w_score", "sum"),
               score_d2w=("w_d2w", "sum"),
               score_w2d=("w_w2d", "sum")).reset_index()
    for c in ["detection_score", "score_d2w", "score_w2d"]:
        cs[c] = cs[c] / cs["w_sum"]
    return cs


def era_means(cs, col="detection_score"):
    out = {}
    for era, (y0, y1) in ERAS.items():
        s = cs[(cs.year >= y0) & (cs.year <= y1)][col]
        out[era] = float(s.mean())
    return out


def pixel_stats(ps):
    out = {}
    for era, (y0, y1) in ERAS.items():
        s = ps[(ps.year >= y0) & (ps.year <= y1)]["score"]
        fin = s[np.isfinite(s)]
        out[era] = {"finite_share": float(np.isfinite(s).mean()),
                    "finite_mean": float(fin.mean()) if len(fin) else None,
                    "mean_zero_filled": float(s.fillna(0).mean())}
    return out


def main():
    w = pd.read_parquet(os.path.join(PROJ, "data", "weights_cci.parquet"))
    w = w[["row", "col", "geoid", "w"]].copy()

    orig = pd.read_parquet(os.path.join(RES_ORIG, "county_seasons_daily.parquet"))
    thin_ps = load_tiles(RES_THIN, "thin")
    thin_cs = county_agg(thin_ps, w)
    thin_cs.to_parquet(os.path.join(TESTS, "results",
                                    "phase0_county_seasons_thinned.parquet"))

    om = era_means(orig)
    tm = era_means(thin_cs)
    om_d2w = era_means(orig, "score_d2w")
    tm_d2w = era_means(thin_cs, "score_d2w")

    drift_orig = om["2015-2023"] / om["2000-2008"]
    drift_thin = tm["2015-2023"] / tm["2000-2008"]
    excess_orig = om["2015-2023"] - om["2000-2008"]
    excess_thin = tm["2015-2023"] - tm["2000-2008"]
    share_surviving = excess_thin / excess_orig if excess_orig else np.nan

    orig_ps = load_tiles(RES_ORIG, "")
    out = {
        "county_index_means_original": om,
        "county_index_means_thinned": tm,
        "county_d2w_means_original": om_d2w,
        "county_d2w_means_thinned": tm_d2w,
        "drift_ratio_original_late_over_early": drift_orig,
        "drift_ratio_thinned_late_over_early": drift_thin,
        "excess_drift_original": excess_orig,
        "excess_drift_thinned": excess_thin,
        "share_of_excess_drift_surviving_thinning": float(share_surviving),
        "pixel_stats_original": pixel_stats(orig_ps),
        "pixel_stats_thinned": pixel_stats(thin_ps),
        "n_counties_thinned": int(thin_cs.geoid.nunique()),
        "n_counties_original": int(orig.geoid.nunique()),
    }
    with open(os.path.join(TESTS, "results", "phase0_comparison.json"),
              "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
