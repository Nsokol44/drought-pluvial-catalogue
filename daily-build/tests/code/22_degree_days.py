#!/usr/bin/env python
"""22_degree_days.py - county-season GDD / EDD from the CCI-grid
tmmx stack (script 21), Schlenker-Roberts convention as registered:
per pixel-day, GDD = max(min(Tmax, 29) - 8, 0), EDD = max(Tmax - 29,
0); summed over April-October per pixel, then averaged to counties
with the CCI county weights (weights renormalised over pixels with
finite season sums).

Output: results/county_degree_days.parquet (geoid, year, gdd, edd)
"""
import glob, os, sys
import numpy as np
import pandas as pd
import netCDF4

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
RES = os.path.join(TESTS, "results")
NLAT, NLON = 108, 240


def main():
    w = pd.read_parquet(os.path.join(PROJ, "data", "weights_cci.parquet"))
    counties = sorted(w.geoid.unique())
    cix = {g: i for i, g in enumerate(counties)}
    W = np.zeros((len(counties), NLAT * NLON))
    for g, r, c, wkm2 in w[["geoid", "row", "col", "w"]].itertuples(
            index=False):
        W[cix[g], r * NLON + c] += wkm2
    Wtot = W.sum(axis=1)
    rows = []
    for y in range(2000, 2024):
        gdd = np.zeros(NLAT * NLON)
        edd = np.zeros(NLAT * NLON)
        cnt = np.zeros(NLAT * NLON)
        for m in range(4, 11):
            path = os.path.join(TESTS, "data", "forcing_tmmx",
                                f"tmmx_{y:04d}_{m:02d}.nc")
            ds = netCDF4.Dataset(path)
            t = np.asarray(ds["tmmx"][:], dtype=np.float64)
            ds.close()
            t = t.reshape(t.shape[0], -1)
            fin = np.isfinite(t)
            g = np.where(fin, np.clip(np.minimum(t, 29.0) - 8.0, 0, None), 0.0)
            e = np.where(fin, np.clip(t - 29.0, 0, None), 0.0)
            gdd += g.sum(axis=0); edd += e.sum(axis=0); cnt += fin.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cg = (np.where(cnt > 0, gdd, 0.0) @ W.T) / np.maximum(
                (cnt > 0) @ W.T, 1e-12)
            ce = (np.where(cnt > 0, edd, 0.0) @ W.T) / np.maximum(
                (cnt > 0) @ W.T, 1e-12)
        ok = (cnt > 0) @ W.T > 0
        rows.append(pd.DataFrame({"geoid": counties, "year": y,
                                  "gdd": np.where(ok, cg, np.nan),
                                  "edd": np.where(ok, ce, np.nan)}))
        print(y, "done", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(os.path.join(RES, "county_degree_days.parquet"))
    print(out.shape)
    print(out.groupby("year")[["gdd", "edd"]].mean().head(3))


if __name__ == "__main__":
    main()
