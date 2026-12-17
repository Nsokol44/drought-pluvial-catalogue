#!/usr/bin/env python
"""daily_io.py - loaders for the daily-build data stacks.

Data contracts (written by the Phase 1 pulls):
- data/cci_daily/cci_daily_YYYY_MM.nc : sm[time, lat, lon] float32 on the
  cci_window.json grid (240 lon x 108 lat), plus quality variables if the
  product exposes them (flag/mode/sensor/...). NaN = no valid retrieval.
- data/forcing/forcing_YYYY_MM.nc     : pr[time, lat, lon], eto[time, lat, lon]
  in mm/day on the same grid.

All series are returned as float32 numpy arrays shaped (ndays, nlat, nlon)
with a pandas DatetimeIndex. Lat order in the files is whatever the pull
wrote; grid_lat()/grid_lon() read the coordinate variables so callers never
assume ordering.
"""
import os, glob, json
import numpy as np
import pandas as pd
import netCDF4

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.dirname(BUILD))
CCI_DIR = os.path.join(BUILD, "data", "cci_daily")
FORCING_DIR = os.path.join(BUILD, "data", "forcing")


def grid():
    win = json.load(open(os.path.join(PROJ, "data", "cci_window.json")))
    return np.array(win["lat"]), np.array(win["lon"])


def _stack(dirpath, pattern, varnames, y0, y1):
    """Load monthly files for years y0..y1 into (days, lat, lon) arrays."""
    files = sorted(glob.glob(os.path.join(dirpath, pattern)))
    files = [f for f in files
             if y0 <= int(os.path.basename(f).split("_")[-2]) <= y1]
    if not files:
        raise FileNotFoundError(f"no files matching {pattern} in {dirpath}")
    out = {v: [] for v in varnames}
    times = []
    for f in files:
        ds = netCDF4.Dataset(f)
        t = netCDF4.num2date(ds["time"][:], ds["time"].units,
                             only_use_cftime_datetimes=False)
        times.extend(pd.to_datetime(list(t)))
        for v in varnames:
            out[v].append(np.asarray(ds[v][:], dtype=np.float32))
        ds.close()
    idx = pd.DatetimeIndex(times)
    res = {v: np.concatenate(ch, axis=0) for v, ch in out.items()}
    order = np.argsort(idx.values)
    return idx[order], {v: a[order] for v, a in res.items()}


def load_cci(y0=2000, y1=2023, extra_vars=()):
    idx, d = _stack(CCI_DIR, "cci_daily_*.nc", ["sm", *extra_vars], y0, y1)
    return idx, d


def load_forcing(y0=2000, y1=2023):
    idx, d = _stack(FORCING_DIR, "forcing_*.nc", ["pr", "eto"], y0, y1)
    return idx, d
