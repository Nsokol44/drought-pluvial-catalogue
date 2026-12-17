#!/usr/bin/env python
"""spotcheck_month.py YYYY MM - integrity spot-check of one pulled month:
day count, grid match vs cci_window.json, sm physical sanity, NaN
fraction overall and north (lat>=45) vs south (lat<35)."""
import os, sys, json, calendar
import numpy as np
import netCDF4

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BUILD = os.path.join(ROOT, "method-detector", "daily-build")
y, m = int(sys.argv[1]), int(sys.argv[2])
win = json.load(open(os.path.join(ROOT, "data", "cci_window.json")))
path = os.path.join(BUILD, "data", "cci_daily", f"cci_daily_{y}_{m:02d}.nc")
ds = netCDF4.Dataset(path)
nd = calendar.monthrange(y, m)[1]
lat = np.asarray(ds.variables["lat"][:]); lon = np.asarray(ds.variables["lon"][:])
print(f"{os.path.basename(path)}: vars={sorted(ds.variables.keys())}")
print(f"  time steps: {ds.dimensions['time'].size} (expected {nd})")
print(f"  grid match: lat {np.allclose(lat, win['lat'], atol=1e-4)} ({len(lat)}), "
      f"lon {np.allclose(lon, win['lon'], atol=1e-4)} ({len(lon)})")
sm = np.ma.filled(ds.variables["sm"][:].astype(np.float64), np.nan)
fin = np.isfinite(sm)
print(f"  sm finite fraction: {fin.mean():.3f}; finite range: "
      f"{np.nanmin(sm):.3f}..{np.nanmax(sm):.3f}; "
      f"outside [0,0.6]: {np.sum(fin & ((sm < 0) | (sm > 0.6)))} cells")
latv = np.array(win["lat"])
north = latv >= 45; south = latv < 35
print(f"  NaN fraction north (lat>=45): {1 - fin[:, north, :].mean():.3f}; "
      f"south (lat<35): {1 - fin[:, south, :].mean():.3f}")
ds.close()
