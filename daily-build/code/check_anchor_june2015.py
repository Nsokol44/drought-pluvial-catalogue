#!/usr/bin/env python
"""check_anchor_june2015.py - sanity anchor for Phase 1a.

Aggregates the retained daily pixels for June 2015 to county monthly
means with the catalogue's exact rules (weights_cci.parquet; county-day
needs >=30% of cell weight valid, valid = finite & 0<=sm<=1; month =
mean of county-days, needs >=10 valid days) and compares against
data/county_month/cci_sm_2015.parquet columns sm_06 / sm_n_06.
"""
import os, json
import numpy as np
import pandas as pd
import netCDF4

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BUILD = os.path.join(ROOT, "method-detector", "daily-build")

frame = pd.read_parquet(os.path.join(ROOT, "data", "frame_counties.parquet"))
geoids = frame["geoid"].tolist()
gidx = {g: i for i, g in enumerate(geoids)}
ncty = len(geoids)
w = pd.read_parquet(os.path.join(ROOT, "data", "weights_cci.parquet"))
wr = w["row"].to_numpy(); wc = w["col"].to_numpy()
wg = w["geoid"].map(gidx).to_numpy(); wv = w["w"].to_numpy()
wtot = np.bincount(wg, weights=wv, minlength=ncty)

ds = netCDF4.Dataset(os.path.join(BUILD, "data", "cci_daily", "cci_daily_2015_06.nc"))
sm = np.asarray(ds.variables["sm"][:], dtype=np.float64)  # (30, 108, 240), masked at NaN
sm = np.where(np.ma.isMaskedArray(sm) & np.ma.getmaskarray(sm), np.nan, np.asarray(sm))
ds.close()
ndays = sm.shape[0]
msum = np.zeros(ncty); mcnt = np.zeros(ncty, dtype=int)
for t in range(ndays):
    V = sm[t][wr, wc]
    valid = np.isfinite(V) & (V >= 0) & (V <= 1)
    wmask = valid * wv
    num = np.bincount(wg, weights=wmask * np.where(valid, V, 0.0), minlength=ncty)
    den = np.bincount(wg, weights=wmask, minlength=ncty)
    with np.errstate(invalid="ignore", divide="ignore"):
        cday = np.where(den >= 0.3 * wtot, num / np.where(den == 0, 1, den), np.nan)
    ok = np.isfinite(cday)
    msum[ok] += cday[ok]; mcnt[ok] += 1
with np.errstate(invalid="ignore", divide="ignore"):
    mmean = np.where(mcnt >= 10, msum / np.where(mcnt == 0, 1, mcnt), np.nan)

ref = pd.read_parquet(os.path.join(ROOT, "data", "county_month", "cci_sm_2015.parquet"))
ref = ref.set_index("geoid").loc[geoids]
refv = ref["sm_06"].to_numpy(dtype=np.float64)
refn = ref["sm_n_06"].to_numpy(dtype=int)

both = np.isfinite(mmean) & np.isfinite(refv)
diff = np.abs(mmean[both] - refv[both])
print(f"counties compared (both finite): {both.sum()} of {ncty}")
print(f"value max abs diff: {diff.max():.3e}")
print(f"value mean abs diff: {diff.mean():.3e}")
print(f"counties finite only in new: {(np.isfinite(mmean) & ~np.isfinite(refv)).sum()}")
print(f"counties finite only in catalogue: {(~np.isfinite(mmean) & np.isfinite(refv)).sum()}")
print(f"day-count mismatches: {(mcnt != refn).sum()} (max count diff {np.abs(mcnt - refn).max()})")
