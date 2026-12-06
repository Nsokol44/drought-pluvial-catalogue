#!/usr/bin/env python
"""03d_manifest_urls.py - complete the GSW manifest by URL.

The main pull deduplicated manifest entries by filename. That is safe for
2000-2020 (dated filenames are unique per month) but not for 2021, whose
bare-offset filenames repeat every month - 231 downloaded 2021 tile-months
never got a manifest row. This step enumerates every tile URL the pull
downloaded (all months checkpointed at 21/21 tiles after the repair pass),
finds those whose URL is missing from data/manifest_gsw.csv, downloads
them (static archive objects), verifies bounds, and appends rows keyed by
URL. It changes no data.
"""
import os, re, subprocess, time, hashlib
import pandas as pd
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MANIFEST = os.path.join(DATA, "manifest_gsw.csv")
TMP = "/tmp/gsw_reconcile"
os.makedirs(TMP, exist_ok=True)
ACCESS_DATE = "2026-12-05"
PX = 0.00025
XS = [200000, 240000, 280000, 320000, 360000, 400000, 440000]
YS = [120000, 160000, 200000]
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/MonthlyHistory/LATEST/tiles"


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path):
    for attempt in range(10):
        r = subprocess.run(["curl", "-sL", "-C", "-", "--max-time", "600",
                            "-o", path, "-w", "%{http_code}", url],
                           capture_output=True, text=True)
        code = (r.stdout or "").strip()[-3:]
        if code in ("200", "206") and os.path.exists(path) and os.path.getsize(path) > 100_000:
            try:
                with rasterio.open(path) as ds:
                    _ = ds.bounds
                return True
            except Exception:
                os.remove(path)
        if code == "404":
            return False
        time.sleep(3)
    return False


def main():
    man = pd.read_csv(MANIFEST, dtype=str)
    have_urls = set(man["url"])
    rows = man.to_dict("records")
    todo = []
    for year in range(2000, 2022):
        for m in range(1, 13):
            for x in XS:
                for y in YS:
                    if year <= 2020:
                        url = f"{BASE}/{year}/{year}_{m:02d}/{year}_{m:02d}-{y:010d}-{x:010d}.tif"
                    else:
                        url = f"{BASE}/{year}/{year}_{m:02d}/{y:010d}-{x:010d}.tif"
                    if url not in have_urls:
                        todo.append((url, x, y))
    print(f"URLs missing from manifest: {len(todo)}")
    added, failed = 0, 0
    for url, x, y in todo:
        path = os.path.join(TMP, f"u_{abs(hash(url)) % 10**8}.tif")
        if not fetch(url, path):
            print(f"FAILED: {url}"); failed += 1; continue
        with rasterio.open(path) as ds:
            bnd = ds.bounds
        west = -180 + x * PX; north = 80 - y * PX
        assert abs(bnd.left - west) < 1e-6 and abs(bnd.top - north) < 1e-6, f"bounds mismatch {url}"
        rows.append({"product": "JRC Global Surface Water", "version": "v1.4 monthly history",
                     "file": os.path.basename(url), "url": url,
                     "bytes": str(os.path.getsize(path)), "md5": md5_of(path),
                     "accessed": ACCESS_DATE})
        os.remove(path)
        added += 1
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)
    print(f"done: {added} entries added, {failed} failed")


if __name__ == "__main__":
    main()
