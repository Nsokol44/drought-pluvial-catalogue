#!/usr/bin/env python
"""run_detector.py - run the daily coupling detector over CCI grid tiles.

Reads per-tile hyperslabs from the monthly NetCDF stacks (Phase 1 pulls),
computes per-pixel diagnostics + state machine + season scores, and
writes checkpointed per-tile parquets:

  results/pixel_seasons_r{RR}_c{CC}.parquet  one row per pixel-season
  results/transitions_r{RR}_c{CC}.parquet    one row per transition

Tiles already on disk are skipped, so the run is resumable at tile grain.
Usage:
  python run_detector.py [--tile 12] [--box lat0 lat1 lon0 lon1]
                         [--tag pilot] [--force]
"""
import os, sys, glob, json, argparse, time
import numpy as np
import pandas as pd
import netCDF4

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector_daily as dd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.dirname(BUILD))
CCI_DIR = os.path.join(BUILD, "data", "cci_daily")
FORCING_DIR = os.path.join(BUILD, "data", "forcing")
RESULTS = os.path.join(BUILD, "results")
os.makedirs(RESULTS, exist_ok=True)

WIN = json.load(open(os.path.join(PROJ, "data", "cci_window.json")))
WLAT = np.array(WIN["lat"]); WLON = np.array(WIN["lon"])
NLAT, NLON = len(WLAT), len(WLON)


def _file_grid_perm(ds):
    """Permutation mapping file rows/cols to cci_window row/col order."""
    flat = np.asarray(ds["lat"][:], dtype=float)
    flon = np.asarray(ds["lon"][:], dtype=float)
    rperm = np.array([int(np.argmin(np.abs(WLAT - v))) for v in flat])
    cperm = np.array([int(np.argmin(np.abs(WLON - v))) for v in flon])
    if np.max(np.abs(WLAT[rperm] - flat)) > 1e-4 \
            or np.max(np.abs(WLON[cperm] - flon)) > 1e-4:
        raise ValueError("file grid does not match cci_window grid")
    return rperm, cperm


def load_tile(r0, r1, c0, c1):
    """Load (days, h, w) slabs for window rows r0:r1, cols c0:c1."""
    sm_parts, pr_parts, eto_parts, times = [], [], [], []
    cci_files = sorted(glob.glob(os.path.join(CCI_DIR, "cci_daily_*.nc")))
    forc_files = sorted(glob.glob(os.path.join(FORCING_DIR, "forcing_*.nc")))
    if len(cci_files) != len(forc_files):
        raise RuntimeError(f"stack mismatch: {len(cci_files)} CCI vs "
                           f"{len(forc_files)} forcing monthly files")
    def slab_for(ds, var, perm):
        rperm, cperm = perm
        rows = np.where((rperm >= r0) & (rperm < r1))[0]
        cols = np.where((cperm >= c0) & (cperm < c1))[0]
        slab = np.asarray(ds[var][:, rows][:, :, cols], dtype=np.float32)
        ordr = np.argsort(rperm[rows]); ordc = np.argsort(cperm[cols])
        return slab[:, ordr][:, :, ordc]

    perm_c = perm_f = None
    for cf, ff in zip(cci_files, forc_files):
        ds = netCDF4.Dataset(cf)
        if perm_c is None:
            perm_c = _file_grid_perm(ds)
        sm_slab = slab_for(ds, "sm", perm_c)
        # Quality/uncertainty masking (BUILD_LOG Phase 2 note): the
        # product's own flag bit meanings (from the NCSS dataset.xml)
        # are 1 snow/frozen, 2 dense vegetation, 4 no convergence,
        # 8 exceeds physical boundary, 16 weight below threshold,
        # 32 all datasets unreliable, 64 barren advisory. Primary mask:
        # bits 1|4|8|32 set, OR sm_uncertainty > 0.05, OR sm outside
        # [0, 0.65]. Masked retrievals become NaN: they cannot trigger
        # state changes anywhere downstream.
        flag_slab = slab_for(ds, "flag", perm_c)
        unc_slab = slab_for(ds, "sm_uncertainty", perm_c)
        bad = ((flag_slab.astype(np.int32) & 45) != 0) \
            | (unc_slab > 0.05) | (sm_slab < 0.0) | (sm_slab > 0.65)
        sm_slab = np.where(bad, np.nan, sm_slab).astype(np.float32)
        sm_parts.append(sm_slab)
        t = netCDF4.num2date(ds["time"][:], ds["time"].units,
                             only_use_cftime_datetimes=False)
        times.extend(pd.to_datetime(list(t)))
        ds.close()
        df = netCDF4.Dataset(ff)
        if perm_f is None:
            perm_f = _file_grid_perm(df)
        pr_parts.append(slab_for(df, "pr", perm_f))
        eto_parts.append(slab_for(df, "eto", perm_f))
        df.close()
    dates = pd.DatetimeIndex(times)
    order = np.argsort(dates.values)
    return (dates[order],
            np.concatenate(sm_parts)[order],
            np.concatenate(pr_parts)[order],
            np.concatenate(eto_parts)[order])


def run_tile(r0, r1, c0, c1, tag=""):
    h, w = r1 - r0, c1 - c0
    dates, sm, pr, eto = load_tile(r0, r1, c0, c1)
    nd = len(dates)
    sm_f = sm.reshape(nd, -1).T          # (npix, ndays)
    pr_f = pr.reshape(nd, -1).T
    eto_f = eto.reshape(nd, -1).T
    pct = dd.doy_percentile_matrix(sm_f, dates)
    epct = dd.doy_percentile_matrix(eto_f, dates)
    season_mask = (dates.month >= 4) & (dates.month <= 10)
    rows_ps, rows_tr = [], []
    for p in range(sm_f.shape[0]):
        r, c = r0 + p // w, c0 + p % w
        diag = dd.pixel_diagnostics(sm_f[p], pr_f[p])
        trs, _ = dd.run_state_machine(pct[p], sm_f[p], pr_f[p], epct[p],
                                      diag, dates)
        ss = dd.season_scores(trs)
        cov = {}
        valid_season = np.isfinite(sm_f[p][season_mask])
        yrs = dates.year.values[season_mask]
        for y in np.unique(yrs):
            cov[y] = float(valid_season[yrs == y].mean())
        for y in range(2000, 2024):
            s = ss.get(y, (np.nan, np.nan, np.nan, 0))
            rows_ps.append({
                "row": r, "col": c, "year": y,
                "score": s[0], "score_d2w": s[1], "score_w2d": s[2],
                "n_transitions": s[3], "tau": diag["tau"],
                "theta_star": diag["theta_star"],
                "n_segments": diag["n_segments"],
                "n_events": diag["n_events"],
                "season_valid_frac": cov.get(y, np.nan)})
        for tr in trs:
            rows_tr.append({
                "row": r, "col": c, "year": tr["year"], "kind": tr["kind"],
                "mid_date": str(dates[tr["mid_ix"]].date()),
                "score": tr.get("score", np.nan),
                "lag_days": tr.get("lag_days", np.nan),
                "gate": tr.get("gate", np.nan),
                "A": tr.get("A", np.nan), "rho": tr.get("rho", np.nan),
                "demand_pct": tr.get("demand_pct", np.nan)})
    suf = f"_{tag}" if tag else ""
    pd.DataFrame(rows_ps).to_parquet(os.path.join(
        RESULTS, f"pixel_seasons{suf}_r{r0:03d}_c{c0:03d}.parquet"))
    pd.DataFrame(rows_tr).to_parquet(os.path.join(
        RESULTS, f"transitions{suf}_r{r0:03d}_c{c0:03d}.parquet"))
    return len(rows_ps), len(rows_tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=12)
    ap.add_argument("--box", nargs=4, type=float, default=None,
                    help="lat0 lat1 lon0 lon1 (window selection)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true")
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
    print(f"{len(tiles)} tiles", flush=True)
    for (r0, r1, c0, c1) in tiles:
        suf = f"_{a.tag}" if a.tag else ""
        done = os.path.join(RESULTS,
                            f"pixel_seasons{suf}_r{r0:03d}_c{c0:03d}.parquet")
        if os.path.exists(done) and not a.force:
            print(f"tile r{r0} c{c0}: exists, skip", flush=True)
            continue
        t0 = time.time()
        nps, ntr = run_tile(r0, r1, c0, c1, tag=a.tag)
        print(f"tile r{r0} c{c0}: {nps} pixel-seasons, {ntr} transitions, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
