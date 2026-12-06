#!/usr/bin/env python
"""03c_manifest_reconcile.py - record checksums for repair-applied tiles.

The first repair run (03b) applied 34 tile-months to the year files but
was killed before it saved the manifest, so those tiles' md5/bytes never
reached data/manifest_gsw.csv. This step re-downloads each of them (the
archive objects are static), verifies the file opens with the expected
bounds, and appends the manifest entry. It changes no data - the counts
were already aggregated by 03b; this only completes the checksum record.
The tile list is the original deferred list
(data/gsw_deferred_original42.txt) minus the entries the crash-safe 03b
run already manifested (detected by filename).
"""
import os, subprocess, time, hashlib
import pandas as pd
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MANIFEST = os.path.join(DATA, "manifest_gsw.csv")
TMP = "/tmp/gsw_reconcile"
os.makedirs(TMP, exist_ok=True)
ACCESS_DATE = "2026-12-05"
PX = 0.00025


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
    have = set(man["file"])
    rows = man.to_dict("records")
    todo = []
    for line in open(os.path.join(DATA, "gsw_deferred_original42.txt")):
        line = line.strip()
        if not line:
            continue
        ym, url = line.split("\t")
        year, month = ym[:4], ym[5:7]
        import re
        m = re.search(r"-(\d{10})-(\d{10})\.tif$", url) or re.search(r"/(\d{10})-(\d{10})\.tif$", url)
        yoff, xoff = int(m.group(1)), int(m.group(2))
        base = (f"https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/MonthlyHistory/"
                f"LATEST/tiles/{year}/{year}_{month}")
        cands = [f"{base}/{year}_{month}-{yoff:010d}-{xoff:010d}.tif",
                 f"{base}/{yoff:010d}-{xoff:010d}.tif"]
        for cand in cands:
            if os.path.basename(cand) not in have:
                todo.append((ym, cand, yoff, xoff))
                break
    print(f"tiles needing manifest entries: {len(todo)}")
    added = 0
    for ym, url, yoff, xoff in todo:
        path = os.path.join(TMP, f"{ym}_{os.path.basename(url)}")
        if not fetch(url, path):
            print(f"FAILED (left unrecorded): {url}")
            continue
        with rasterio.open(path) as ds:
            bnd = ds.bounds
        west = -180 + xoff * PX; north = 80 - yoff * PX
        assert abs(bnd.left - west) < 1e-6 and abs(bnd.top - north) < 1e-6, f"bounds mismatch {url}"
        rows.append({"product": "JRC Global Surface Water", "version": "v1.4 monthly history",
                     "file": os.path.basename(url), "url": url,
                     "bytes": str(os.path.getsize(path)), "md5": md5_of(path),
                     "accessed": ACCESS_DATE})
        os.remove(path)
        added += 1
        print(f"recorded {os.path.basename(url)}")
    pd.DataFrame(rows).to_csv(MANIFEST, index=False)
    print(f"manifest reconciliation done: {added} entries added")


if __name__ == "__main__":
    main()
