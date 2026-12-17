#!/usr/bin/env python
"""16_placebo.py - Phase 1 placebo: IAAFT surrogate signed anomaly.

For every pixel overlapping a qualifying basin, 5 IAAFT surrogate
soil-moisture series are generated with the v1 null machinery
(nulls.iaaft_surrogate, unmodified; real precipitation and ET kept),
the unmodified detector is run on each surrogate, and the
pixel-season mean ln A over scored D2W transitions is averaged over
replicates with a finite value.  Basin aggregation repeats
12_basin_predictors exactly (same weights, same inclusion rule).

Seeds: SeedSequence([20261216, row, col, rep]) per pixel-replicate.
Tile-checkpointed under tests/results/placebo_tiles/ (resumable).

Output: tests/results/basin_season_predictors_placebo.parquet
"""
import os, sys, glob
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
sys.path.insert(0, os.path.join(BUILD, "code"))
import detector_daily as dd
import run_detector as rd
import nulls as nl

RES = os.path.join(TESTS, "results")
CKPT = os.path.join(RES, "placebo_tiles")
os.makedirs(CKPT, exist_ok=True)
SEED = 20261216
REPS = 5


def pixel_placebo(r, c, sm, pr, eto, dates):
    """Returns dict year -> (mean lnA over reps, mean score_d2w over
    reps) using surrogate soil moisture only."""
    epct_full = dd.doy_percentile_matrix(eto.reshape(1, -1), dates)
    acc = {}
    for rep in range(REPS):
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, r, c, rep]))
        surr, _info = nl.iaaft_surrogate(sm.astype(np.float64), dates, rng)
        pct = dd.doy_percentile_matrix(surr.reshape(1, -1), dates)
        diag = dd.pixel_diagnostics(surr, pr)
        trs, _ = dd.run_state_machine(pct[0], surr, pr, epct_full[0],
                                      diag, dates)
        ss = dd.season_scores(trs)
        lnA = {}
        for t in trs:
            if t["kind"] == "D2W" and np.isfinite(t.get("A", np.nan)):
                lnA.setdefault(t["year"], []).append(np.log(t["A"]))
        for y in range(2000, 2024):
            a = acc.setdefault(y, {"lnA": [], "d2w": []})
            if y in lnA:
                a["lnA"].append(float(np.mean(lnA[y])))
            s = ss.get(y, (np.nan, np.nan, np.nan, 0))
            if np.isfinite(s[1]):
                a["d2w"].append(float(s[1]))
    return {y: (float(np.mean(v["lnA"])) if v["lnA"] else np.nan,
                float(np.mean(v["d2w"])) if v["d2w"] else np.nan)
            for y, v in acc.items()}


def main():
    w = pd.read_parquet(os.path.join(RES, "basin_pixel_weights.parquet"))
    areas = pd.read_parquet(os.path.join(RES, "basin_areas.parquet"))
    qual = set(areas.loc[areas.qualifies, "gage_id"])
    w = w[w.gage_id.isin(qual)]
    pixels = sorted(set(zip(w.row, w.col)))
    print(f"basin pixels: {len(pixels)}")
    tiles = sorted(set((r // 12 * 12, c // 12 * 12) for r, c in pixels))
    for (r0, c0) in tiles:
        ck = os.path.join(CKPT, f"placebo_r{r0:03d}_c{c0:03d}.parquet")
        if os.path.exists(ck):
            print(f"tile r{r0} c{c0}: exists, skip", flush=True)
            continue
        tpix = [(r, c) for (r, c) in pixels
                if r0 <= r < r0 + 12 and c0 <= c < c0 + 12]
        dates, sm, pr, eto = rd.load_tile(r0, r0 + 12, c0, c0 + 12)
        rows = []
        for (r, c) in tpix:
            i, j = r - r0, c - c0
            res = pixel_placebo(r, c, sm[:, i, j], pr[:, i, j],
                                eto[:, i, j], dates)
            for y, (mlnA, d2w) in res.items():
                rows.append({"row": r, "col": c, "year": y,
                             "mean_lnA_placebo": mlnA,
                             "score_d2w_placebo": d2w})
        pd.DataFrame(rows).to_parquet(ck)
        print(f"tile r{r0} c{c0}: {len(tpix)} pixels done", flush=True)

    parts = [pd.read_parquet(f) for f in sorted(glob.glob(
        os.path.join(CKPT, "placebo_*.parquet")))]
    pp = pd.concat(parts, ignore_index=True)
    m = pp.merge(w, on=["row", "col"], how="inner")
    rows = []
    for (g, y), grp in m.groupby(["gage_id", "year"]):
        wt = grp["w_km2"].values
        tot = wt.sum()
        contrib = grp[np.isfinite(grp["mean_lnA_placebo"])]
        cw = contrib["w_km2"].values
        rows.append({
            "gage_id": g, "year": int(y),
            "signed_anom_placebo": float(
                (cw * contrib["mean_lnA_placebo"].values).sum()
                / cw.sum()) if len(contrib) else np.nan,
            "contrib_share_placebo": float(cw.sum() / tot)
            if len(contrib) else 0.0,
            "contrib_pixels_placebo": int(len(contrib)),
            "idx_d2w_placebo": float(
                (wt * grp["score_d2w_placebo"].fillna(0).values).sum()
                / tot)})
    bp = pd.DataFrame(rows)
    bp.to_parquet(os.path.join(RES, "basin_season_predictors_placebo.parquet"))
    print(bp.shape)


if __name__ == "__main__":
    main()
