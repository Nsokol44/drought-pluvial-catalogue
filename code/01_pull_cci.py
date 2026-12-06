#!/usr/bin/env python
"""01_pull_cci.py - ESA CCI Soil Moisture COMBINED v09.2, daily, 2000-2023.

Route: CEDA THREDDS NetCDF Subset Service (NCSS) on the archive files at
dap.ceda.ac.uk. Direct full-file download from the same host was measured at
~21 KB/s through this machine's proxy (a 2.6 MB daily file did not finish in
120 s), while the server-side subset of the CONUS window returns in ~2 s.
Same product, same version, same archive files; only the transfer route
differs. The manifest records the canonical file URL, the subset URL, the
bytes received, and the md5 of the received subset.

Aggregates daily county means -> county-month means (a county-day counts
when >=30% of its cell weight is valid; a county-month needs >=10 valid
days, DESIGN_DECISIONS #10). Checkpoints one parquet per year in
data/county_month/; years already done are skipped.

Usage: python 01_pull_cci.py [start_year] [end_year]   (default 2000 2023)
"""
import os, sys, json, hashlib, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import netCDF4
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "county_month")
os.makedirs(OUT, exist_ok=True)
FILE_URL = ("https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/"
            "COMBINED/v09.2/{y}/ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{d}000000-fv09.2.nc")
NCSS_URL = ("https://dap.ceda.ac.uk/thredds/ncss/neodc/esacci/soil_moisture/data/"
            "daily_files/COMBINED/v09.2/{y}/ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-"
            "{d}000000-fv09.2.nc?var=sm&north=50.5&west=-125.5&east=-65.5&south=23.5"
            "&disableLLSubset=on")
MANIFEST = os.path.join(DATA, "manifest_cci.csv")
ACCESS_DATE = "2026-12-04"


def fetch_day(args):
    dstr, year = args
    url = NCSS_URL.format(y=year, d=dstr)
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=(15, 45))
            if r.status_code == 200 and len(r.content) > 10_000:
                return dstr, r.content, None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return dstr, None, f"FAILED {url}"


def main():
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2023
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    frame = pd.read_parquet(os.path.join(DATA, "frame_counties.parquet"))
    geoids = frame["geoid"].tolist()
    gidx = {g: i for i, g in enumerate(geoids)}
    ncty = len(geoids)
    w = pd.read_parquet(os.path.join(DATA, "weights_cci.parquet"))
    wr = w["row"].to_numpy(); wc = w["col"].to_numpy()
    wg = w["geoid"].map(gidx).to_numpy(); wv = w["w"].to_numpy()
    wtot = np.bincount(wg, weights=wv, minlength=ncty)
    win = json.load(open(os.path.join(DATA, "cci_window.json")))
    lat_c = np.array(win["lat"]); lon_c = np.array(win["lon"])
    lat_ix = {round(float(v), 4): i for i, v in enumerate(lat_c)}
    lon_ix = {round(float(v), 4): i for i, v in enumerate(lon_c)}

    man_rows = []
    if os.path.exists(MANIFEST):
        man_rows = pd.read_csv(MANIFEST, dtype=str).to_dict("records")
    man_files = {r["file"] for r in man_rows}

    for year in range(y0, y1 + 1):
        outp = os.path.join(OUT, f"cci_sm_{year}.parquet")
        if os.path.exists(outp):
            print(f"{year}: already processed, skip"); continue
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        jobs = [(f"{d:%Y%m%d}", year) for d in days]
        print(f"{year}: fetching {len(jobs)} daily subsets ...", flush=True)
        msum = np.zeros((ncty, 12)); mcnt = np.zeros((ncty, 12), dtype=int)
        fails = []
        mapping = {"ii": None, "jj": None}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for ndone, (dstr, content, err) in enumerate(ex.map(fetch_day, jobs), 1):
                if ndone % 50 == 0:
                    print(f"{year}: {ndone}/{len(jobs)} days", flush=True)
                if err:
                    fails.append(err); continue
                fn = f"ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{dstr}000000-fv09.2.nc"
                if fn not in man_files:
                    man_rows.append({"product": "ESA CCI Soil Moisture COMBINED",
                                     "version": "v09.2", "file": fn,
                                     "url": FILE_URL.format(y=year, d=dstr),
                                     "subset_url": NCSS_URL.format(y=year, d=dstr),
                                     "bytes": str(len(content)),
                                     "md5_subset": hashlib.md5(content).hexdigest(),
                                     "accessed": ACCESS_DATE})
                    man_files.add(fn)
                ds = netCDF4.Dataset("inmemory.nc", memory=content)
                slat = np.asarray(ds.variables["lat"][:]); slon = np.asarray(ds.variables["lon"][:])
                sm = np.asarray(ds.variables["sm"][0], dtype=np.float64)
                ds.close()
                if mapping["ii"] is None:
                    rows = np.array([lat_ix.get(round(float(v), 4), -1) for v in slat])
                    cols = np.array([lon_ix.get(round(float(v), 4), -1) for v in slon])
                    rkeep = rows >= 0; ckeep = cols >= 0
                    rmap = rows[rkeep]; cmap = cols[ckeep]
                    pos = {}
                    for i, rv in enumerate(rmap):
                        for j, cv in enumerate(cmap):
                            pos[(rv, cv)] = (i, j)
                    mapping["ii"] = np.array([pos[(r, c)][0] for r, c in zip(wr, wc)])
                    mapping["jj"] = np.array([pos[(r, c)][1] for r, c in zip(wr, wc)])
                    mapping["rkeep"] = rkeep; mapping["ckeep"] = ckeep
                smw = sm[np.ix_(mapping["rkeep"], mapping["ckeep"])]
                ii = mapping["ii"]; jj = mapping["jj"]
                V = smw[ii, jj]
                valid = np.isfinite(V) & (V >= 0) & (V <= 1)
                wmask = valid * wv
                num = np.bincount(wg, weights=wmask * np.where(valid, V, 0.0), minlength=ncty)
                den = np.bincount(wg, weights=wmask, minlength=ncty)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cday = np.where(den >= 0.3 * wtot, num / np.where(den == 0, 1, den), np.nan)
                m = int(dstr[4:6]) - 1
                ok = np.isfinite(cday)
                msum[ok, m] += cday[ok]; mcnt[ok, m] += 1
        if fails:
            print("\n".join(fails[:5])); raise SystemExit(f"{year}: {len(fails)} fetch failures, aborting year")
        with np.errstate(invalid="ignore", divide="ignore"):
            mmean = np.where(mcnt >= 10, msum / np.where(mcnt == 0, 1, mcnt), np.nan)
        rec = {"geoid": geoids}
        for m in range(12):
            rec[f"sm_{m+1:02d}"] = mmean[:, m]
            rec[f"sm_n_{m+1:02d}"] = mcnt[:, m]
        pd.DataFrame(rec).to_parquet(outp, index=False)
        pd.DataFrame(man_rows).to_csv(MANIFEST, index=False)
        print(f"{year}: processed and checkpointed", flush=True)
    print("CCI pull complete.")


if __name__ == "__main__":
    main()
