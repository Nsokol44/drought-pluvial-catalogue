#!/usr/bin/env python
"""run_v2.py - two-pass v2 detector over CCI grid tiles.

Per tile (default 12x12 window cells):
  * load the tile once (v1 run_detector.load_tile, imported unchanged:
    same quality mask as v1);
  * compute day-of-year percentile matrices for soil moisture and
    reference ET once and cache them under v2/cache/ (the v1 build
    recomputed these inside every analysis; v2 pays the cost once);
  * pass 1 (screening): detector_v2.detect(smooth=True) for every
    pixel; pixels with >= 1 in-season pass-1 transition are candidates;
  * pass 2 (refinement): detector_v2.detect(smooth=False) for
    candidate pixels, plus a frozen-seed 5% sample of non-candidate
    pixels (screening false-negative diagnostic; written separately,
    never part of the headline output);
  * checkpointed per-tile parquets under v2/results/ (existing tiles
    skipped unless --force), resumable like the v1 run.

Outputs per tile (suffix _{tag} when --tag given):
  transitions_v2pass1_r{RR}_c{CC}.parquet  pass-1 transitions, all px
  transitions_v2_r{RR}_c{CC}.parquet       final (pass-2) transitions
  transitions_v2screen_r{RR}_c{CC}.parquet pass-2 on the FN sample
  pixel_seasons_v2_r{RR}_c{CC}.parquet     per pixel-season detection

Usage:
  python run_v2.py [--tile 12] [--box lat0 lat1 lon0 lon1] [--tag X]
                   [--force] [--bridge 3] [--shard i/n]
"""
import os, sys, glob, json, argparse, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1CODE = os.path.join(os.path.dirname(V2), "code")
sys.path.insert(0, V1CODE)
sys.path.insert(0, HERE)
import detector_daily as dd
import run_detector as rd
import detector_v2 as dv2

RESULTS = os.path.join(V2, "results")
CACHE = os.path.join(V2, "cache")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
WLAT, WLON = rd.WLAT, rd.WLON
NLAT, NLON = len(WLAT), len(WLON)
SCREEN_SEED = 20261216
SCREEN_FRAC = 0.05


def tile_percentiles(r0, r1, c0, c1, dates, sm, eto):
    """Load or compute the (pct, epct) matrices for a loaded tile."""
    cf = os.path.join(CACHE, f"pct_r{r0:03d}_c{c0:03d}.npz")
    nd, h, w = sm.shape
    if os.path.exists(cf):
        z = np.load(cf)
        if z["pct"].shape == (h * w, nd):
            return z["pct"], z["epct"]
    sm_f = sm.reshape(nd, -1).T
    eto_f = eto.reshape(nd, -1).T
    pct = dd.doy_percentile_matrix(sm_f, dates)
    epct = dd.doy_percentile_matrix(eto_f, dates)
    np.savez_compressed(cf, pct=pct, epct=epct)
    return pct, epct


def tr_rows(trs, r, c):
    rows = []
    for tr in trs:
        rows.append({
            "row": r, "col": c, "year": tr["year"], "kind": tr["kind"],
            "mid_date": tr["mid_date"],
            "cross_start_date": tr["cross_start_date"],
            "cross_valid_days": tr["cross_valid_days"],
            "cap_days": tr["cap_days"],
            "lag_cal_days": tr["lag_cal_days"],
            "arr_confirm_offset": int(tr["arr_confirm"] - tr["arr_start"]),
            "char_score": tr.get("char_score", np.nan),
            "char_A": tr.get("char_A", np.nan),
            "char_rho": tr.get("char_rho", np.nan),
            "char_gate": tr.get("char_gate", np.nan),
            "char_demand_pct": tr.get("char_demand_pct", np.nan),
            "char_w2d_method": tr.get("char_w2d_method")})
    return rows


def run_tile(r0, r1, c0, c1, tag="", bridge=dv2.BRIDGE):
    h, w = r1 - r0, c1 - c0
    dates, sm, pr, eto = rd.load_tile(r0, r1, c0, c1)
    nd = len(dates)
    sm_f = sm.reshape(nd, -1).T
    pr_f = pr.reshape(nd, -1).T
    pct, epct = tile_percentiles(r0, r1, c0, c1, dates, sm, eto)
    season_mask = (dates.month >= 4) & (dates.month <= 10)
    yrs = dates.year.values[season_mask]
    uniq_yrs, cnt_yrs = np.unique(yrs, return_counts=True)
    days_in_season = dict(zip(uniq_yrs.tolist(), cnt_yrs.tolist()))

    # ---- pass 1: screening on the smoothed series, every pixel ----
    diags, pass1 = [], []
    for p in range(sm_f.shape[0]):
        diag = dd.pixel_diagnostics(sm_f[p], pr_f[p])
        diags.append(diag)
        pass1.append(dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p],
                                diag, dates, smooth=True,
                                bridge=bridge))
    cand = [p for p in range(len(pass1)) if len(pass1[p]) > 0]
    noncand = [p for p in range(len(pass1)) if len(pass1[p]) == 0]
    rng = np.random.default_rng(SCREEN_SEED + r0 * 100000 + c0)
    n_screen = int(np.ceil(SCREEN_FRAC * len(noncand))) if noncand else 0
    screen = sorted(rng.choice(noncand, size=n_screen,
                               replace=False).tolist()) if n_screen else []

    # ---- pass 2: refinement on the raw series ----
    final, screened = {}, {}
    for p in cand:
        final[p] = dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p],
                              diags[p], dates, smooth=False,
                              bridge=bridge)
    for p in screen:
        screened[p] = dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p],
                                 diags[p], dates, smooth=False,
                                 bridge=bridge)

    suf = f"_{tag}" if tag else ""
    rows1, rowsF, rowsS, rowsPS = [], [], [], []
    for p in range(sm_f.shape[0]):
        r, c = r0 + p // w, c0 + p % w
        rows1.extend(tr_rows(pass1[p], r, c))
        if p in final:
            rowsF.extend(tr_rows(final[p], r, c))
        if p in screened:
            rowsS.extend(tr_rows(screened[p], r, c))
        fin = final.get(p, [])
        by_year = {}
        for tr in fin:
            by_year.setdefault(tr["year"], []).append(tr)
        p1_year = {}
        for tr in pass1[p]:
            p1_year[tr["year"]] = p1_year.get(tr["year"], 0) + 1
        valid_season = np.isfinite(sm_f[p][season_mask])
        for y in range(2000, 2024):
            ys = by_year.get(y, [])
            d2w = [t for t in ys if t["kind"] == "D2W"]
            w2d = [t for t in ys if t["kind"] == "W2D"]
            svf = float(valid_season[yrs == y].mean()) \
                if (yrs == y).any() else np.nan
            rowsPS.append({
                "row": r, "col": c, "year": y,
                "det_d2w": len(d2w) > 0, "det_w2d": len(w2d) > 0,
                "n_tr_d2w": len(d2w), "n_tr_w2d": len(w2d),
                "n_tr_pass1": p1_year.get(y, 0),
                "pass2_run": 1 if p in final else (2 if p in screened
                                                   else 0),
                "med_A": float(np.nanmedian([t["char_A"] for t in d2w]))
                if d2w and np.isfinite([t["char_A"] for t in d2w]).any()
                else np.nan,
                "med_rho": float(np.nanmedian([t["char_rho"] for t in w2d]))
                if w2d and np.isfinite([t["char_rho"] for t in w2d]).any()
                else np.nan,
                "tau": diags[p]["tau"],
                "season_valid_frac": svf})
    pd.DataFrame(rows1).to_parquet(os.path.join(
        RESULTS, f"transitions_v2pass1{suf}_r{r0:03d}_c{c0:03d}.parquet"))
    pd.DataFrame(rowsF).to_parquet(os.path.join(
        RESULTS, f"transitions_v2{suf}_r{r0:03d}_c{c0:03d}.parquet"))
    pd.DataFrame(rowsS).to_parquet(os.path.join(
        RESULTS, f"transitions_v2screen{suf}_r{r0:03d}_c{c0:03d}.parquet"))
    pd.DataFrame(rowsPS).to_parquet(os.path.join(
        RESULTS, f"pixel_seasons_v2{suf}_r{r0:03d}_c{c0:03d}.parquet"))
    return len(rowsPS), len(rowsF), len(cand), len(screen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=12)
    ap.add_argument("--box", nargs=4, type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bridge", type=int, default=dv2.BRIDGE)
    ap.add_argument("--shard", default=None, help="i/n")
    a = ap.parse_args()
    if a.box:
        lat0, lat1, lon0, lon1 = a.box
        rows = np.where((WLAT >= lat0) & (WLAT <= lat1))[0]
        cols = np.where((WLON >= lon0) & (WLON <= lon1))[0]
        r_lo, r_hi = rows.min(), rows.max() + 1
        c_lo, c_hi = cols.min(), cols.max() + 1
    else:
        r_lo, r_hi, c_lo, c_hi = 0, NLAT, 0, NLON
    tiles = []
    for r0 in range(r_lo, r_hi, a.tile):
        for c0 in range(c_lo, c_hi, a.tile):
            tiles.append((r0, min(r0 + a.tile, r_hi),
                          c0, min(c0 + a.tile, c_hi)))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        tiles = [t for k, t in enumerate(tiles) if k % n == i]
    print(f"{len(tiles)} tiles", flush=True)
    suf = f"_{a.tag}" if a.tag else ""
    for (r0, r1, c0, c1) in tiles:
        done = os.path.join(
            RESULTS, f"pixel_seasons_v2{suf}_r{r0:03d}_c{c0:03d}.parquet")
        if os.path.exists(done) and not a.force:
            print(f"tile r{r0} c{c0}: exists, skip", flush=True)
            continue
        t0 = time.time()
        nps, ntr, ncand, nscr = run_tile(r0, r1, c0, c1, tag=a.tag,
                                         bridge=a.bridge)
        print(f"tile r{r0} c{c0}: {nps} pixel-seasons, {ntr} final "
              f"transitions, {ncand} candidates, {nscr} screened, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
