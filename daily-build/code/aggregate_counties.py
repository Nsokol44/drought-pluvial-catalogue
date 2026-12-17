#!/usr/bin/env python
"""aggregate_counties.py - Phase 4 county aggregation of the CONUS run.

Reads results/pixel_seasons_r*.parquet and results/transitions_r*.parquet
(the default-tag CONUS tiles) and the catalogue's pixel->county weights
(../../data/weights_cci.parquet: row, col, geoid, w), and writes:

  results/county_seasons_daily.parquet — one row per county-season:
    detection_score (area-weighted mean pixel season score),
    score_d2w / score_w2d (area-weighted means of the pixel directional
    scores), frac_d2w / frac_w2d (share of county pixel area whose
    directional season score >= 0.5), detected_d2w / detected_w2d
    (frac >= 0.25, the pre-set county detection rule), coherence_d2w /
    coherence_w2d (largest 4-connected cluster share among the county's
    detected pixels for that direction), coverage (area-weighted mean
    season valid fraction), n_transitions.
  results/county_transitions_daily.parquet — one row per
    (county, kind, mid_date): area_share = share of county pixel area
    carrying a transition of that kind with midpoint on that date and
    transition score >= 0.5 (used by the pre-registered event check).

Only pixels present in weights_cci contribute; pixel-seasons missing
from the run (tiles not yet complete) are reported as a coverage count,
never silently treated as zero.
"""
import os, sys, glob, re
import numpy as np
import pandas as pd
from scipy import ndimage

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.dirname(BUILD))
RESULTS = os.path.join(BUILD, "results")


def main():
    ps_files = sorted([f for f in glob.glob(os.path.join(RESULTS, "pixel_seasons_r*.parquet")) if re.fullmatch(r"pixel_seasons_r\d+_c\d+\.parquet", os.path.basename(f))])
    tr_files = sorted([f for f in glob.glob(os.path.join(RESULTS, "transitions_r*.parquet")) if re.fullmatch(r"transitions_r\d+_c\d+\.parquet", os.path.basename(f))])
    if not ps_files:
        raise SystemExit("no CONUS pixel-season tiles found")
    ps = pd.concat([pd.read_parquet(f) for f in ps_files], ignore_index=True)
    tr = pd.concat([pd.read_parquet(f) for f in tr_files], ignore_index=True) \
        if tr_files else pd.DataFrame()
    print(f"tiles: {len(ps_files)}; pixel-seasons: {len(ps)}; "
          f"transitions: {len(tr)}")
    w = pd.read_parquet(os.path.join(PROJ, "data", "weights_cci.parquet"))
    w = w[["row", "col", "geoid", "w"]].copy()
    wtot = w.groupby("geoid")["w"].sum().rename("w_total")
    ps = ps.merge(w, on=["row", "col"], how="inner")
    print(f"pixel-seasons matched to counties: {len(ps)}")
    ps["w_score"] = ps["w"] * ps["score"].fillna(0)
    ps["w_d2w"] = ps["w"] * ps["score_d2w"].fillna(0)
    ps["w_w2d"] = ps["w"] * ps["score_w2d"].fillna(0)
    ps["w_det_d2w"] = ps["w"] * (ps["score_d2w"] >= 0.5)
    ps["w_det_w2d"] = ps["w"] * (ps["score_w2d"] >= 0.5)
    ps["w_cov"] = ps["w"] * ps["season_valid_frac"].fillna(0)
    g = ps.groupby(["geoid", "year"])
    cs = g.agg(w_sum=("w", "sum"),
               detection_score=("w_score", "sum"),
               score_d2w=("w_d2w", "sum"), score_w2d=("w_w2d", "sum"),
               frac_d2w=("w_det_d2w", "sum"), frac_w2d=("w_det_w2d", "sum"),
               coverage=("w_cov", "sum"),
               n_transitions=("n_transitions", "sum")).reset_index()
    for c in ["detection_score", "score_d2w", "score_w2d", "frac_d2w",
              "frac_w2d", "coverage"]:
        cs[c] = cs[c] / cs["w_sum"]
    cs = cs.merge(wtot, on="geoid", how="left")
    cs["county_area_covered"] = cs["w_sum"] / cs["w_total"]
    cs["detected_d2w"] = cs["frac_d2w"] >= 0.25
    cs["detected_w2d"] = cs["frac_w2d"] >= 0.25

    # spatial coherence per county-season-direction: largest connected
    # cluster share among detected pixels (grid adjacency)
    coh = {}
    det = ps[(ps["score_d2w"] >= 0.5) | (ps["score_w2d"] >= 0.5)]
    base = w.set_index(["row", "col"])["geoid"].to_dict()
    for (geoid, year), grp in det.groupby(["geoid", "year"]):
        for kind, colname in [("d2w", "score_d2w"), ("w2d", "score_w2d")]:
            sub = grp[grp[colname] >= 0.5]
            if sub.empty:
                continue
            cells = set(zip(sub["row"], sub["col"]))
            grid = np.zeros((108, 240), dtype=bool)
            for (r, c) in cells:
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
    cs.to_parquet(os.path.join(RESULTS, "county_seasons_daily.parquet"))
    print(f"county-seasons written: {len(cs)}")

    if not tr.empty:
        tr = tr.merge(w, on=["row", "col"], how="inner")
        tr_sc = tr[np.isfinite(tr["score"]) & (tr["score"] >= 0.5)]
        ct = tr_sc.groupby(["geoid", "year", "kind", "mid_date"])["w"].sum() \
            .reset_index().rename(columns={"w": "w_det"})
        ct = ct.merge(wtot, on="geoid", how="left")
        ct["area_share"] = ct["w_det"] / ct["w_total"]
        ct.to_parquet(os.path.join(RESULTS, "county_transitions_daily.parquet"))
        print(f"county-transition rows written: {len(ct)}")


if __name__ == "__main__":
    main()
