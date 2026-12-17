#!/usr/bin/env python
"""12_basin_predictors.py - basin-season index predictors (Phase 1).

From the saved v1 CONUS transition tiles and pixel-season tiles:

  pixel-season mean ln A over scored D2W transitions (A finite), and
  the pixel season scores (score, score_d2w, score_w2d).

Basin aggregation with the pixel-overlap weights:
  signed_anom  : overlap-weighted mean of pixel mean-lnA over pixels
                 with a finite value (weights renormalised over
                 contributors); contributing share and pixel count
                 recorded for the registered inclusion rule
                 (>=20% of basin overlap area, >=2 pixels).
  idx_all/d2w/w2d : overlap-weighted mean of pixel scores with
                 unscored pixels contributing 0, weights NOT
                 renormalised (the county aggregation rule).
  event dates  : every scored D2W transition midpoint date among the
                 basin's pixels (for the event-rain windows).

Outputs:
  tests/results/basin_season_predictors.parquet
  tests/results/basin_event_dates.parquet (gage_id, year, mid_date)
"""
import os, glob, re
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
RES = os.path.join(TESTS, "results")
RES_V1 = os.path.join(BUILD, "results")


def load_tiles(kind):
    fs = sorted(f for f in glob.glob(os.path.join(RES_V1, f"{kind}_r*.parquet"))
                if re.fullmatch(rf"{kind}_r\d+_c\d+\.parquet",
                                os.path.basename(f)))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def main():
    w = pd.read_parquet(os.path.join(RES, "basin_pixel_weights.parquet"))
    areas = pd.read_parquet(os.path.join(RES, "basin_areas.parquet"))
    qual = set(areas.loc[areas.qualifies, "gage_id"])
    w = w[w.gage_id.isin(qual)]
    wtot = w.groupby("gage_id")["w_km2"].sum().rename("basin_wtot")

    tr = load_tiles("transitions")
    ps = load_tiles("pixel_seasons")
    print(f"transitions: {len(tr)}; pixel-seasons: {len(ps)}")

    d2w = tr[(tr.kind == "D2W") & np.isfinite(tr["A"])].copy()
    d2w["lnA"] = np.log(d2w["A"])
    pix_lnA = d2w.groupby(["row", "col", "year"]).agg(
        mean_lnA=("lnA", "mean"), n_d2w=("lnA", "size")).reset_index()

    ps = ps.merge(pix_lnA, on=["row", "col", "year"], how="left")
    ps = ps.merge(w, on=["row", "col"], how="inner")
    print(f"pixel-seasons in qualifying basins: {len(ps)}")

    rows = []
    for (g, y), grp in ps.groupby(["gage_id", "year"]):
        wt = grp["w_km2"].values
        tot = wt.sum()
        out = {"gage_id": g, "year": int(y)}
        for col, name in [("score", "idx_all"), ("score_d2w", "idx_d2w"),
                          ("score_w2d", "idx_w2d")]:
            out[name] = float((wt * grp[col].fillna(0).values).sum() / tot)
        contrib = grp[np.isfinite(grp["mean_lnA"])]
        cw = contrib["w_km2"].values
        out["contrib_share"] = float(cw.sum() / tot) if len(contrib) else 0.0
        out["contrib_pixels"] = int(len(contrib))
        out["n_d2w_transitions"] = int(contrib["n_d2w"].sum()) \
            if len(contrib) else 0
        out["signed_anom"] = float(
            (cw * contrib["mean_lnA"].values).sum() / cw.sum()) \
            if len(contrib) else np.nan
        rows.append(out)
    bp = pd.DataFrame(rows)
    bp = bp.merge(wtot, on="gage_id", how="left")
    bp.to_parquet(os.path.join(RES, "basin_season_predictors.parquet"))
    print(bp.shape)
    inc = bp[(bp.contrib_share >= 0.20) & (bp.contrib_pixels >= 2)
             & np.isfinite(bp.signed_anom)]
    for era, (y0, y1) in {"2002-2008": (2002, 2008),
                          "2015-2023": (2015, 2023)}.items():
        s = inc[(inc.year >= y0) & (inc.year <= y1)]
        print(f"era {era}: {len(s)} basin-seasons pass the inclusion "
              f"rule, {s.gage_id.nunique()} basins")

    ev = d2w.merge(w[["row", "col", "gage_id"]].drop_duplicates(),
                   on=["row", "col"], how="inner")
    ev = ev[["gage_id", "year", "mid_date"]].drop_duplicates()
    ev.to_parquet(os.path.join(RES, "basin_event_dates.parquet"))
    print(f"basin event dates: {len(ev)}")


if __name__ == "__main__":
    main()
