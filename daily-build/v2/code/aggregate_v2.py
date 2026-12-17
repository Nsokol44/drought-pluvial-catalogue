#!/usr/bin/env python
"""aggregate_v2.py - county aggregation of the v2 CONUS run.

Reads results/pixel_seasons_v2_r*.parquet (final two-pass output) and
the catalogue's pixel->county weights (../../data/weights_cci.parquet)
and writes results/county_seasons_v2.parquet, one row per
county-season:

  frac_d2w / frac_w2d : share of county pixel area whose pixel carries
    >= 1 v2 transition of that direction in the season;
  detected_d2w / detected_w2d : frac >= 0.25 (the frozen county rule);
  detected_any; n_transitions (final, both directions);
  mean_cross_valid (mean crossing duration in valid days over the
    county's final transitions that season);
  med_A / med_rho (area-weighted medians are not defined; these are
    pixel-medians over the county's detected pixels, characterization
    only);
  coverage (area-weighted mean season valid fraction);
  county_area_covered (share of the county's pixel area present in
    the run); coherence_d2w / coherence_w2d (largest 4-connected
    cluster share among detected pixels, as v1).

Pixel-seasons missing from the run are reported as coverage counts,
never silently treated as zero.
"""
import os, glob, re
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
PROJ = os.path.dirname(V1)
RESULTS = os.path.join(V2, "results")


def main():
    ps_files = sorted([f for f in glob.glob(
        os.path.join(RESULTS, "pixel_seasons_v2_r*.parquet"))
        if re.fullmatch(r"pixel_seasons_v2_r\d+_c\d+\.parquet",
                        os.path.basename(f))])
    tr_files = sorted([f for f in glob.glob(
        os.path.join(RESULTS, "transitions_v2_r*.parquet"))
        if re.fullmatch(r"transitions_v2_r\d+_c\d+\.parquet",
                        os.path.basename(f))])
    if not ps_files:
        raise SystemExit("no v2 pixel-season tiles found")
    ps = pd.concat([pd.read_parquet(f) for f in ps_files],
                   ignore_index=True)
    tr = pd.concat([pd.read_parquet(f) for f in tr_files],
                   ignore_index=True) if tr_files else pd.DataFrame()
    print(f"tiles: {len(ps_files)}; pixel-seasons: {len(ps)}; "
          f"transitions: {len(tr)}")
    w = pd.read_parquet(os.path.join(PROJ, "..", "data", "weights_cci.parquet"))
    w = w[["row", "col", "geoid", "w"]].copy()
    wtot = w.groupby("geoid")["w"].sum().rename("w_total")
    ps = ps.merge(w, on=["row", "col"], how="inner")
    print(f"pixel-seasons matched to counties: {len(ps)}")
    ps["w_det_d2w"] = ps["w"] * ps["det_d2w"]
    ps["w_det_w2d"] = ps["w"] * ps["det_w2d"]
    ps["w_cov"] = ps["w"] * ps["season_valid_frac"].fillna(0)
    ps["n_tr"] = ps["n_tr_d2w"] + ps["n_tr_w2d"]
    g = ps.groupby(["geoid", "year"])
    cs = g.agg(w_sum=("w", "sum"), frac_d2w=("w_det_d2w", "sum"),
               frac_w2d=("w_det_w2d", "sum"), coverage=("w_cov", "sum"),
               n_transitions=("n_tr", "sum"),
               med_A=("med_A", "median"),
               med_rho=("med_rho", "median")).reset_index()
    for c in ["frac_d2w", "frac_w2d", "coverage"]:
        cs[c] = cs[c] / cs["w_sum"]
    cs = cs.merge(wtot, on="geoid", how="left")
    cs["county_area_covered"] = cs["w_sum"] / cs["w_total"]
    cs["detected_d2w"] = cs["frac_d2w"] >= 0.25
    cs["detected_w2d"] = cs["frac_w2d"] >= 0.25
    cs["detected_any"] = cs["detected_d2w"] | cs["detected_w2d"]

    if not tr.empty:
        trw = tr.merge(w, on=["row", "col"], how="inner")
        mc = trw.groupby(["geoid", "year"])["cross_valid_days"].mean() \
            .rename("mean_cross_valid")
        cs = cs.merge(mc, on=["geoid", "year"], how="left")

    coh = {}
    det = ps[ps["det_d2w"] | ps["det_w2d"]]
    for (geoid, year), grp in det.groupby(["geoid", "year"]):
        for kind, colname in [("d2w", "det_d2w"), ("w2d", "det_w2d")]:
            sub = grp[grp[colname]]
            if sub.empty:
                continue
            grid = np.zeros((108, 240), dtype=bool)
            for (r, c) in zip(sub["row"], sub["col"]):
                grid[r, c] = True
            lab, n = ndimage.label(grid)
            if n == 0:
                continue
            sizes = np.bincount(lab.ravel())[1:]
            coh[(geoid, year, kind)] = float(sizes.max() / sizes.sum())
    cs["coherence_d2w"] = [coh.get((g_, y_, "d2w"), np.nan)
                           for g_, y_ in zip(cs["geoid"], cs["year"])]
    cs["coherence_w2d"] = [coh.get((g_, y_, "w2d"), np.nan)
                           for g_, y_ in zip(cs["geoid"], cs["year"])]
    cs.to_parquet(os.path.join(RESULTS, "county_seasons_v2.parquet"))
    print(f"county-seasons written: {len(cs)}")


if __name__ == "__main__":
    main()
