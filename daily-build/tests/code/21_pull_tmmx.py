#!/usr/bin/env python
"""21_pull_tmmx.py - gridMET daily maximum temperature -> CCI grid.

Phase 2 baseline input (Schlenker-Roberts degree days).  Reuses
pull_forcing's OPeNDAP fetch and analytic overlap weights unchanged;
the tmmx aggregate's variable is daily_maximum_temperature (Kelvin),
converted to Celsius after aggregation (a linear shift, so it
commutes with the weighted mean).  Monthly files, resumable:
tests/data/forcing_tmmx/tmmx_YYYY_MM.nc with variable tmmx (deg C)
and coverage, in the same layout as the pr/eto forcing stack.
"""
import calendar, os, sys, time
import numpy as np
import netCDF4

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
sys.path.insert(0, os.path.join(BUILD, "code"))
import pull_forcing as pf

OUT = os.path.join(TESTS, "data", "forcing_tmmx")
URL = f"{pf.DODS}/agg_met_tmmx_1979_CurrentYear_CONUS.nc"
VAR = "daily_maximum_temperature"


def write_month(path, arr_c, cov, y, m):
    nd = arr_c.shape[0]
    dates = [f"{y:04d}-{m:02d}-{d:02d}" for d in range(1, nd + 1)]
    epoch = np.datetime64("2000-01-01")
    tvals = np.array([(np.datetime64(d) - epoch).astype(int)
                      for d in dates], dtype=np.float64)
    ds = netCDF4.Dataset(path, "w")
    ds.createDimension("time", nd)
    ds.createDimension("lat", arr_c.shape[1])
    ds.createDimension("lon", arr_c.shape[2])
    tv = ds.createVariable("time", "f8", ("time",))
    tv.units = "days since 2000-01-01"
    tv[:] = tvals
    lat = ds.createVariable("lat", "f4", ("lat",))
    lon = ds.createVariable("lon", "f4", ("lon",))
    import json
    win = json.load(open(pf.CCI_JSON))
    lat[:] = win["lat"]; lon[:] = win["lon"]
    v = ds.createVariable("tmmx", "f4", ("time", "lat", "lon"),
                          fill_value=np.float32(np.nan))
    v.units = "degC"
    v[:] = arr_c
    cv = ds.createVariable("coverage", "f4", ("lat", "lon"))
    cv[:] = cov
    ds.source = ("gridMET daily_maximum_temperature via NKN THREDDS "
                 "OPeNDAP, aggregated with pull_forcing weights; "
                 "Kelvin converted to Celsius")
    ds.close()


def valid_existing(path, ndays):
    """A file is valid only if it is free of the OPeNDAP fill leak:
    corrupted day-slices carry the 220 K fill (-53.1 C) as data over
    most of the grid, which shows up as an impossible minimum and an
    inflated finite fraction (clean months sit near 0.54-0.62)."""
    try:
        ds = netCDF4.Dataset(path)
        a = np.asarray(ds["tmmx"][:], dtype=np.float64)
        ds.close()
        ff = np.isfinite(a).mean()
        ok = (a.shape[0] == ndays and 0.30 < ff < 0.72
              and np.nanmin(a) > -50 and np.nanmax(a) < 58)
        return ok
    except Exception:
        return False


def fetch_month_clean(y, m, nd):
    """pf.fetch_month plus sanitising.  The leaked fill is exactly
    220.0 K (-53.15 C): on the NATIVE grid each cell is either real
    data or fill, so masking everything at or below 225 K before
    aggregation removes the fill exactly (no real CONUS daily
    maximum approaches -48 C) while mixed cells never form.  Values
    above 330 K are packet corruption / the netCDF default fill."""
    arr = pf.fetch_month(URL, VAR, y, m, nd)
    arr = np.where((arr <= 225.0) | (arr > 330.0), np.nan, arr)
    return arr.astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    W, full_area, _, _ = pf.load_weights()
    # optional year range: python 21_pull_tmmx.py 2012 2015
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2023
    # April-October only: the registered degree-day definition covers
    # the growing season; off-season months are not pulled.
    for y in range(y0, y1 + 1):
        for m in range(4, 11):
            nd = calendar.monthrange(y, m)[1]
            path = os.path.join(OUT, f"tmmx_{y:04d}_{m:02d}.nc")
            if valid_existing(path, nd):
                continue
            for attempt in range(3):
                arr = fetch_month_clean(y, m, nd)
                agg, cov = pf.aggregate(arr, W, full_area)
                write_month(path, agg - 273.15, cov, y, m)
                if valid_existing(path, nd):
                    break
                os.remove(path)
                print(f"{y}-{m:02d} invalid after write, retry "
                      f"{attempt + 1}", flush=True)
            print(f"{y}-{m:02d} done", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
