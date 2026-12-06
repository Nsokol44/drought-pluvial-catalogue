#!/usr/bin/env python
"""02_pull_chirps.py - CHIRPS v2 monthly precipitation, 2000-2023.

Downloads the global monthly GeoTIFFs from the Climate Hazards Center
(data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/tifs/), records
md5/size in data/manifest_chirps.csv, aggregates the CONUS window to county
monthly precipitation (mm/month, area-weighted), writes
data/county_month/chirps_YYYY.parquet per year, then deletes the raw files.

Usage: python 02_pull_chirps.py [start_year] [end_year]  (default 2000 2023)
"""
import os, sys, json, hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw", "chirps")
OUT = os.path.join(DATA, "county_month")
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)
URL = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/tifs/chirps-v2.0.{y}.{m:02d}.tif.gz"
MANIFEST = os.path.join(DATA, "manifest_chirps.csv")
ACCESS_DATE = "2026-12-04"


def _ok_gzip(path):
    return (os.path.exists(path) and os.path.getsize(path) > 1_000_000
            and subprocess.run(["gzip", "-t", path], capture_output=True).returncode == 0)


def download_one(args):
    url, path = args
    if _ok_gzip(path):
        return path, None
    import time
    for attempt in range(5):
        if os.path.exists(path):
            os.remove(path)
        r = subprocess.run(["curl", "-sfL", "--retry", "2", "--max-time", "600", "-o", path, url],
                           capture_output=True)
        if r.returncode == 0 and _ok_gzip(path):
            return path, None
        time.sleep(5 * (attempt + 1))
    return path, f"FAILED {url}"


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2023
    frame = pd.read_parquet(os.path.join(DATA, "frame_counties.parquet"))
    geoids = frame["geoid"].tolist()
    gidx = {g: i for i, g in enumerate(geoids)}
    ncty = len(geoids)
    w = pd.read_parquet(os.path.join(DATA, "weights_chirps.parquet"))
    wr = w["row"].to_numpy(); wc = w["col"].to_numpy()
    wg = w["geoid"].map(gidx).to_numpy(); wv = w["w"].to_numpy()
    wtot = np.bincount(wg, weights=wv, minlength=ncty)

    man_rows = []
    if os.path.exists(MANIFEST):
        man_rows = pd.read_csv(MANIFEST, dtype=str).to_dict("records")
    man_files = {r["file"] for r in man_rows}

    for year in range(y0, y1 + 1):
        outp = os.path.join(OUT, f"chirps_{year}.parquet")
        if os.path.exists(outp):
            print(f"{year}: already processed, skip"); continue
        jobs = []
        for m in range(1, 13):
            fn = f"chirps-v2.0.{year}.{m:02d}.tif.gz"
            jobs.append((URL.format(y=year, m=m), os.path.join(RAW, fn)))
        errs = []
        with ThreadPoolExecutor(max_workers=2) as ex:
            for path, err in ex.map(download_one, jobs):
                if err: errs.append(err)
        if errs:
            print(f"{year}: {len(errs)} failed downloads, year skipped: {errs}", flush=True)
            continue
        rec = {"geoid": geoids}
        for m in range(1, 13):
            fn = f"chirps-v2.0.{year}.{m:02d}.tif.gz"
            path = os.path.join(RAW, fn)
            if fn not in man_files:
                man_rows.append({"product": "CHIRPS", "version": "v2.0 (monthly)",
                                 "file": fn, "url": URL.format(y=year, m=m),
                                 "bytes": str(os.path.getsize(path)), "md5": md5_of(path),
                                 "accessed": ACCESS_DATE})
                man_files.add(fn)
            def read_window(path, url):
                for attempt in range(3):
                    try:
                        with rasterio.open(f"/vsigzip/{path}") as ds:
                            win = from_bounds(-125.5, 23.5, -65.5, 50.5, ds.transform)
                            return ds.read(1, window=win)
                    except Exception:
                        if attempt == 2:
                            raise
                        p2, err = download_one((url, path))
                        if err:
                            raise SystemExit(err)
            arr = read_window(path, URL.format(y=year, m=m))
            assert arr.shape == (530, 1200), f"unexpected window shape {arr.shape}"
            valid = np.isfinite(arr) & (arr >= 0)
            V = np.where(valid, arr, 0.0)[wr, wc]
            wmask = valid[wr, wc] * wv
            num = np.bincount(wg, weights=wmask * V, minlength=ncty)
            den = np.bincount(wg, weights=wmask, minlength=ncty)
            with np.errstate(invalid="ignore", divide="ignore"):
                cval = np.where(den >= 0.5 * wtot, num / np.where(den == 0, 1, den), np.nan)
            rec[f"precip_{m:02d}"] = cval
        pd.DataFrame(rec).to_parquet(outp, index=False)
        pd.DataFrame(man_rows).to_csv(MANIFEST, index=False)
        for _, p in jobs:
            os.remove(p)
        print(f"{year}: processed and checkpointed", flush=True)
    print("CHIRPS pull complete.")


if __name__ == "__main__":
    main()
