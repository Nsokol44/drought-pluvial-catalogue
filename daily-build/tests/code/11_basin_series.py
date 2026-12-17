#!/usr/bin/env python
"""11_basin_series.py - daily basin-mean series for qualifying basins.

Aggregates the CCI daily stack (sm with the v1 quality mask applied
exactly as run_detector.load_tile) and the gridMET forcing stack (pr,
eto) to the qualifying CAMELS basins using the pixel-overlap weights.
Month-by-month, file-grid permutation handled as in run_detector.

Output: tests/results/basin_daily_series.parquet
  (date, gage_id, sm_mean, sm_valid_frac, pr_mm, eto_mm)
sm_mean is the overlap-weighted mean over VALID retrievals that day
(weights renormalised over valid pixels); sm_valid_frac is the share
of the basin's overlap weight with a valid retrieval.
"""
import os, sys, glob, json
import numpy as np
import pandas as pd
import netCDF4

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
sys.path.insert(0, os.path.join(BUILD, "code"))
import run_detector as rd

RES = os.path.join(TESTS, "results")
NLAT, NLON = rd.NLAT, rd.NLON


def main():
    w = pd.read_parquet(os.path.join(RES, "basin_pixel_weights.parquet"))
    areas = pd.read_parquet(os.path.join(RES, "basin_areas.parquet"))
    qual = areas.loc[areas.qualifies, "gage_id"].tolist()
    w = w[w.gage_id.isin(qual)].copy()
    print(f"qualifying basins: {len(qual)}; weight rows: {len(w)}")
    basins = sorted(qual)
    bix = {g: i for i, g in enumerate(basins)}
    # sparse weight matrix (nbasins x npix), window order
    W = np.zeros((len(basins), NLAT * NLON), dtype=np.float64)
    for g, r, c, wkm2 in w[["gage_id", "row", "col", "w_km2"]].itertuples(
            index=False):
        W[bix[g], r * NLON + c] += wkm2
    Wtot = W.sum(axis=1)

    cci_files = sorted(glob.glob(os.path.join(rd.CCI_DIR, "cci_daily_*.nc")))
    forc_files = sorted(glob.glob(os.path.join(rd.FORCING_DIR,
                                                "forcing_*.nc")))
    # file grid order == cci_window order (verified 2026-12-16:
    # run_detector._file_grid_perm is the identity for these files)
    out = []
    for cf, ff in zip(cci_files, forc_files):
        ds = netCDF4.Dataset(cf)
        sm = np.asarray(ds["sm"][:], dtype=np.float32)
        flag = np.asarray(ds["flag"][:], dtype=np.int32)
        unc = np.asarray(ds["sm_uncertainty"][:], dtype=np.float32)
        bad = ((flag & 45) != 0) | (unc > 0.05) | (sm < 0.0) | (sm > 0.65)
        sm = np.where(bad, np.nan, sm)
        t = netCDF4.num2date(ds["time"][:], ds["time"].units,
                             only_use_cftime_datetimes=False)
        dates = pd.to_datetime(list(t))
        ds.close()
        df = netCDF4.Dataset(ff)
        pr = np.asarray(df["pr"][:], dtype=np.float32)
        eto = np.asarray(df["eto"][:], dtype=np.float32)
        df.close()
        nd = len(dates)
        sm_f = sm.reshape(nd, -1).astype(np.float64)
        valid = np.isfinite(sm_f)
        sm0 = np.where(valid, sm_f, 0.0)
        wv = valid @ W.T                     # (nd, nbasins) valid weight
        sm_mean = (sm0 @ W.T) / np.maximum(wv, 1e-12)
        sm_mean = np.where(wv > 0, sm_mean, np.nan)
        vf = wv / Wtot[None, :]
        # pr / eto: the forcing grid is NaN outside its land mask, so
        # the weighted mean must renormalise over finite pixels just
        # like soil moisture (a plain matmul poisons every basin:
        # NaN x 0-weight = NaN).
        pr_f = pr.reshape(nd, -1).astype(np.float64)
        eto_f = eto.reshape(nd, -1).astype(np.float64)
        pfin = np.isfinite(pr_f)
        pw = pfin @ W.T
        pr_m = (np.where(pfin, pr_f, 0.0) @ W.T) / np.maximum(pw, 1e-12)
        pr_m = np.where(pw > 0, pr_m, np.nan)
        eto_m = (np.where(pfin, eto_f, 0.0) @ W.T) / np.maximum(pw, 1e-12)
        eto_m = np.where(pw > 0, eto_m, np.nan)
        pf = pw / Wtot[None, :]
        for j, g in enumerate(basins):
            out.append(pd.DataFrame({
                "date": dates, "gage_id": g,
                "sm_mean": sm_mean[:, j], "sm_valid_frac": vf[:, j],
                "pr_mm": pr_m[:, j], "eto_mm": eto_m[:, j],
                "pr_valid_frac": pf[:, j]}))
    res = pd.concat(out, ignore_index=True)
    res = res.sort_values(["gage_id", "date"]).reset_index(drop=True)
    res.to_parquet(os.path.join(RES, "basin_daily_series.parquet"))
    print(res.shape)
    print(res.groupby("gage_id")["sm_valid_frac"].mean().describe())


if __name__ == "__main__":
    main()
