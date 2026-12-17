#!/usr/bin/env python
"""pull_cci_daily.py - ESA CCI Soil Moisture COMBINED v09.2, DAILY pixel-level
pull, CONUS window, 2000-2023, RETAINING pixel values (Phase 1a).

Route: CEDA THREDDS NCSS on the canonical archive files (same route as
code/01_pull_cci.py; direct download ~21 KB/s through the proxy, NCSS
subsets return in ~2 s). Concurrency capped at 4 (a high-concurrency run
was throttled in 2022). Retries with backoff. No data substitution: a day
that fails after retries is recorded as missing in the manifest.

Variables (from dataset.xml for the 2015-06-15 file, queried 2026-12-15):
the v09.2 COMBINED daily files expose dnflag, flag, freqbandID, mode,
sensor, sm, sm_uncertainty, t0 (plus lat/lon/time axes). All are pulled
EXCEPT t0: NCSS returns HTTP 500 "unknown DataType == long" for t0
(verified 2026-12-15, both alone with sm and in the full list), so t0
cannot be served by this route. The other seven variables pull cleanly
in one request per day.

Storage: one compressed NetCDF per month at
data/cci_daily/cci_daily_YYYY_MM.nc, dims time x lat x lon on the exact
data/cci_window.json grid (108 lat x 240 lon). sm float32, NaN where the
product carries fill (-9999.0) / no retrieval; quality variables in
native dtype. Months written atomically (temp + rename). A month file
that exists, opens, and has the right day count is skipped.

Pull order: 2015-2023, then 2009-2014, then 2000-2008 (validation first).

Usage: python pull_cci_daily.py
"""
import os, sys, json, hashlib, time, calendar
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import netCDF4
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BUILD = os.path.join(ROOT, "method-detector", "daily-build")
OUT = os.path.join(BUILD, "data", "cci_daily")
os.makedirs(OUT, exist_ok=True)
MANIFEST = os.path.join(OUT, "manifest_cci_daily.csv")
ACCESS_DATE = "2026-12-15"
PRODUCT = "ESA CCI Soil Moisture COMBINED"
VERSION = "v09.2"

VARS = "sm,sm_uncertainty,flag,dnflag,mode,sensor,freqbandID"
NCSS_URL = ("https://dap.ceda.ac.uk/thredds/ncss/neodc/esacci/soil_moisture/data/"
            "daily_files/COMBINED/v09.2/{y}/ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-"
            "{d}000000-fv09.2.nc?var=" + VARS +
            "&north=50.5&west=-125.5&east=-65.5&south=23.5&disableLLSubset=on")
URL_PATTERN = ("https://dap.ceda.ac.uk/thredds/ncss/neodc/esacci/soil_moisture/data/"
               "daily_files/COMBINED/v09.2/{y}/ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-"
               "{d}000000-fv09.2.nc?var=" + VARS +
               "&north=50.5&west=-125.5&east=-65.5&south=23.5&disableLLSubset=on")

WIN = json.load(open(os.path.join(ROOT, "data", "cci_window.json")))
LAT = np.array(WIN["lat"], dtype=np.float64)   # 108, 50.375 .. 23.625
LON = np.array(WIN["lon"], dtype=np.float64)   # 240, -125.375 .. -65.625
NLAT, NLON = len(LAT), len(LON)
LAT_IX = {round(float(v), 4): i for i, v in enumerate(LAT)}
LON_IX = {round(float(v), 4): i for i, v in enumerate(LON)}

# variable -> (dtype, fill value for storage)
FLOAT_VARS = {"sm": np.float32, "sm_uncertainty": np.float32}
INT_VARS = {"flag": (np.int16, -9999), "dnflag": (np.int8, -1),
            "mode": (np.int8, -1), "sensor": (np.int32, -1),
            "freqbandID": (np.int16, -1)}
EPOCH = pd.Timestamp("1970-01-01")


def fetch_day(args):
    dstr, year = args
    url = NCSS_URL.format(y=year, d=dstr)
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=(15, 60))
            if r.status_code == 200 and len(r.content) > 10_000:
                return dstr, r.content, None
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    return dstr, None, dstr


def month_valid(path, ndays):
    try:
        ds = netCDF4.Dataset(path)
        ok = (ds.dimensions["time"].size == ndays and
              np.allclose(np.asarray(ds.variables["lat"][:]), LAT, atol=1e-4) and
              np.allclose(np.asarray(ds.variables["lon"][:]), LON, atol=1e-4))
        ds.close()
        return ok
    except Exception:
        return False


def load_manifest():
    if os.path.exists(MANIFEST):
        return pd.read_csv(MANIFEST, dtype=str).to_dict("records")
    return []


def save_manifest(rows):
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)


def main():
    man = {r["file"]: r for r in load_manifest()}
    # month order: 2015-2023, 2009-2014, 2000-2008
    months = []
    for y in list(range(2015, 2024)) + list(range(2009, 2015)) + list(range(2000, 2009)):
        for m in range(1, 13):
            months.append((y, m))
    for (y, m) in months:
        ndays = calendar.monthrange(y, m)[1]
        fname = f"cci_daily_{y}_{m:02d}.nc"
        fpath = os.path.join(OUT, fname)
        if os.path.exists(fpath) and month_valid(fpath, ndays):
            print(f"{fname}: exists and valid, skip", flush=True)
            if fname not in man:
                b = open(fpath, "rb").read()
                man[fname] = {"file": fname, "days_expected": ndays, "days_present": ndays,
                              "bytes": len(b), "md5": hashlib.md5(b).hexdigest(),
                              "access_date": ACCESS_DATE, "source_url_pattern": URL_PATTERN,
                              "product": PRODUCT, "version": VERSION, "missing_days": ""}
                save_manifest(list(man.values()))
            continue
        days = pd.date_range(f"{y}-{m:02d}-01", periods=ndays, freq="D")
        jobs = [(f"{d:%Y%m%d}", y) for d in days]
        print(f"{fname}: fetching {ndays} days ...", flush=True)
        sm = np.full((ndays, NLAT, NLON), np.nan, dtype=np.float32)
        smu = np.full((ndays, NLAT, NLON), np.nan, dtype=np.float32)
        iarr = {k: np.full((ndays, NLAT, NLON), fv, dtype=dt)
                for k, (dt, fv) in INT_VARS.items()}
        tvals = np.array([ (d - EPOCH).days for d in days ], dtype=np.int32)
        present = np.zeros(ndays, dtype=bool)
        missing = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(fetch_day, jobs))
        for t, (dstr, content, err) in enumerate(results):
            if err:
                missing.append(dstr); continue
            ds = netCDF4.Dataset("inmemory.nc", memory=content)
            slat = np.asarray(ds.variables["lat"][:]); slon = np.asarray(ds.variables["lon"][:])
            rows = np.array([LAT_IX.get(round(float(v), 4), -1) for v in slat])
            cols = np.array([LON_IX.get(round(float(v), 4), -1) for v in slon])
            rk = rows >= 0; ck = cols >= 0
            ri = np.ix_(np.where(rk)[0], np.where(ck)[0])
            dest_r = rows[rk]; dest_c = cols[ck]
            dest = np.ix_(dest_r, dest_c)
            for name, arr in (("sm", sm), ("sm_uncertainty", smu)):
                a = np.asarray(ds.variables[name][0], dtype=np.float32)
                a = np.where(a <= -9990.0, np.nan, a)
                arr[t][dest] = a[ri]
            for name, (dt, fv) in INT_VARS.items():
                a = ds.variables[name][0]
                if np.ma.isMaskedArray(a):
                    a = np.ma.filled(a, fv)
                a = np.asarray(a, dtype=dt)
                iarr[name][t][dest] = a[ri]
            ds.close()
            present[t] = True
        tmp = fpath + ".tmp"
        ds = netCDF4.Dataset(tmp, "w", format="NETCDF4")
        ds.title = "ESA CCI Soil Moisture COMBINED v09.2 daily, CONUS window, pixel values retained"
        ds.product = PRODUCT; ds.version = VERSION
        ds.source_url_pattern = URL_PATTERN
        ds.access_date = ACCESS_DATE
        ds.variables_pulled = VARS
        ds.variables_not_pulled = "t0 (NCSS returns HTTP 500 'unknown DataType == long' for t0)"
        ds.missing_days = ",".join(missing)
        ds.createDimension("time", ndays)
        ds.createDimension("lat", NLAT)
        ds.createDimension("lon", NLON)
        tv = ds.createVariable("time", "i4", ("time",))
        tv.units = "days since 1970-01-01 00:00:00 UTC"; tv.calendar = "standard"
        tv[:] = tvals
        lav = ds.createVariable("lat", "f4", ("lat",)); lav.units = "degrees_north"; lav[:] = LAT.astype(np.float32)
        lov = ds.createVariable("lon", "f4", ("lon",)); lov.units = "degrees_east"; lov[:] = LON.astype(np.float32)
        comp = dict(zlib=True, complevel=4, shuffle=True)
        sv = ds.createVariable("sm", "f4", ("time", "lat", "lon"), fill_value=np.float32(np.nan), **comp)
        sv.units = "m3 m-3"; sv.long_name = "Volumetric Soil Moisture"; sv[:] = sm
        uv = ds.createVariable("sm_uncertainty", "f4", ("time", "lat", "lon"), fill_value=np.float32(np.nan), **comp)
        uv.units = "m3 m-3"; uv.long_name = "Volumetric Soil Moisture Uncertainty"; uv[:] = smu
        for name, (dt, fv) in INT_VARS.items():
            dtc = {np.int16: "i2", np.int8: "i1", np.int32: "i4"}[dt]
            v = ds.createVariable(name, dtc, ("time", "lat", "lon"), fill_value=dt(fv), **comp)
            v[:] = iarr[name]
        ds.close()
        os.replace(tmp, fpath)
        b = open(fpath, "rb").read()
        man[fname] = {"file": fname, "days_expected": ndays, "days_present": int(present.sum()),
                      "bytes": len(b), "md5": hashlib.md5(b).hexdigest(),
                      "access_date": ACCESS_DATE, "source_url_pattern": URL_PATTERN,
                      "product": PRODUCT, "version": VERSION,
                      "missing_days": ",".join(missing)}
        save_manifest(list(man.values()))
        print(f"{fname}: done, {int(present.sum())}/{ndays} days, {len(b)} bytes, "
              f"missing={missing if missing else 'none'}", flush=True)
    print("CCI daily pull complete.", flush=True)


if __name__ == "__main__":
    main()
