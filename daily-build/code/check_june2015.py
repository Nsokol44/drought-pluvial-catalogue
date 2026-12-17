#!/usr/bin/env python
"""June 2015 cross-product check: gridMET pr (this build, CCI grid) summed to
monthly totals, aggregated to counties with data/weights_cci.parquet, vs
CHIRPS June 2015 county monthly totals (data/county_month/chirps_2015.parquet,
column precip_06). Different products: agreement should be strong, not exact.
Red flags: correlation < 0.8 or mean ratio outside 0.7-1.4."""
import os
import numpy as np
import pandas as pd
import xarray as xr

BASE = os.path.expanduser("~/workspace/drought-pluvial")
f = os.path.join(BASE, "method-detector/daily-build/data/forcing/forcing_2015_06.nc")
with xr.open_dataset(f) as ds:
    monthly = ds["pr"].sum("time").values  # (108, 240) mm/month
    cov = ds["coverage"].values
print(f"CCI-grid June 2015 pr monthly total: min {np.nanmin(monthly):.1f} max {np.nanmax(monthly):.1f} "
      f"mean {np.nanmean(monthly):.1f} mm; coverage>0 cells {(cov > 0).sum()}/{cov.size}, "
      f"full-coverage cells {(cov > 0.99).sum()}")

w = pd.read_parquet(os.path.join(BASE, "data/weights_cci.parquet"))
# weights_cci: row = CCI lat index (0..107), col = CCI lon index (0..239), w = weight
gm = {}
for geoid, g in w.groupby("geoid"):
    vals = monthly[g["row"].values, g["col"].values]
    ww = g["w"].values.astype(float)
    ok = ~np.isnan(vals)
    if ok.sum() and ww[ok].sum() > 0:
        gm[geoid] = float(np.sum(vals[ok] * ww[ok]) / np.sum(ww[ok]))
gm = pd.Series(gm, name="gridmet_jun2015_mm")

ch = pd.read_parquet(os.path.join(BASE, "data/county_month/chirps_2015.parquet"))
ch = ch.set_index("geoid")["precip_06"].rename("chirps_jun2015_mm")
df = pd.concat([gm, ch], axis=1).dropna()
r = df["gridmet_jun2015_mm"].corr(df["chirps_jun2015_mm"])
ratio_mean = (df["gridmet_jun2015_mm"] / df["chirps_jun2015_mm"]).mean()
ratio_tot = df["gridmet_jun2015_mm"].mean() / df["chirps_jun2015_mm"].mean()
print(f"counties compared: {len(df)}")
print(f"Pearson correlation (county June 2015 monthly totals, gridMET vs CHIRPS): {r:.4f}")
print(f"mean of county ratios gridMET/CHIRPS: {ratio_mean:.4f}")
print(f"ratio of county means gridMET/CHIRPS: {ratio_tot:.4f}")
print(f"gridMET county mean {df['gridmet_jun2015_mm'].mean():.1f} mm; CHIRPS county mean {df['chirps_jun2015_mm'].mean():.1f} mm")
flag = (r < 0.8) or not (0.7 <= ratio_mean <= 1.4)
print("RED FLAG" if flag else "PASS: within expected cross-product agreement bounds")
