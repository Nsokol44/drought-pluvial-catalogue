#!/usr/bin/env python
"""Phase 1c: download USCRN/USRCRN daily01 station-year files, 2000-2023, CONUS.

Sources (NCEI, public):
  stations: https://www.ncei.noaa.gov/pub/data/uscrn/products/stations.tsv
  data:     https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/<YYYY>/CRND0103-YYYY-<slug>.txt

Raw files -> data/insitu/uscrn_raw/<filename>
Manifest  -> data/insitu/uscrn_manifest.csv  (one row per attempted file)
Checkpoint: files already on disk (size>0) are skipped and recorded as 'exists'.
Polite rate: <=3 concurrent workers, retries with exponential backoff.
"""
import csv, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "insitu" / "uscrn_raw"
RAW.mkdir(parents=True, exist_ok=True)
MANIFEST = BASE / "data" / "insitu" / "uscrn_manifest.csv"
STATIONS_URL = "https://www.ncei.noaa.gov/pub/data/uscrn/products/stations.tsv"
DAILY = "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01"
YEARS = range(2000, 2024)
EXCLUDE_STATES = {"AK", "HI", "PR"}
HEADERS = {"User-Agent": "drought-pluvial-research/1.0 (academic data pull)"}


def slug(state, location, vector):
    s = f"{state}_{location}_{vector}".replace(" ", "_")
    return s


def get(url, tries=4):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code == 404:
                return None
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"GET failed {url}: {last}")


def main():
    # ---- station list -------------------------------------------------
    r = get(STATIONS_URL)
    stations_path = BASE / "data" / "insitu" / "stations.tsv"
    stations_path.write_bytes(r.content)
    rows = list(csv.DictReader(r.text.splitlines(), delimiter="\t"))
    conus = {}
    for row in rows:
        if row["COUNTRY"] != "US" or row["STATE"] in EXCLUDE_STATES:
            continue
        conus[slug(row["STATE"], row["LOCATION"], row["VECTOR"])] = row
    print(f"stations.tsv rows={len(rows)}  CONUS stations={len(conus)}", flush=True)

    # ---- per-year listings -> target file list ------------------------
    targets = []          # (year, filename, wban or '')
    unmatched = []        # CONUS-state files with no station match
    for yr in YEARS:
        r = get(f"{DAILY}/{yr}/")
        names = sorted(set(re.findall(r"CRND0103-\d{4}-[^\"<> ]+?\.txt", r.text)))
        n_match = 0
        for fn in names:
            st = fn.split("-", 2)[2][:-4]  # strip CRND0103-YYYY- and .txt
            state = st.split("_", 1)[0]
            if state in EXCLUDE_STATES or state == "ON":
                continue
            if st in conus:
                targets.append((yr, fn, conus[st]["WBAN"]))
                n_match += 1
            else:
                unmatched.append((yr, fn))
        print(f"{yr}: {len(names)} files listed, {n_match} matched CONUS stations", flush=True)
    if unmatched:
        print(f"UNMATCHED CONUS files (no stations.tsv slug match): {len(unmatched)}", flush=True)
        for u in unmatched[:40]:
            print("  unmatched:", u, flush=True)
        (BASE / "logs" / "uscrn_unmatched_files.txt").write_text(
            "\n".join(f"{y}\t{f}" for y, f in unmatched))

    # ---- download ------------------------------------------------------
    def fetch(t):
        yr, fn, wban = t
        dest = RAW / fn
        if dest.exists() and dest.stat().st_size > 0:
            return (yr, fn, wban, "exists", dest.stat().st_size)
        try:
            r = get(f"{DAILY}/{yr}/{fn}")
            if r is None:
                return (yr, fn, wban, "http404", 0)
            dest.write_bytes(r.content)
            return (yr, fn, wban, "downloaded", len(r.content))
        except Exception as e:  # noqa: BLE001
            return (yr, fn, wban, f"error:{e}", 0)

    results = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(fetch, t): t for t in targets}
        done = 0
        for f in as_completed(futs):
            results.append(f.result())
            done += 1
            if done % 250 == 0:
                print(f"  {done}/{len(targets)} processed", flush=True)

    results.sort()
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["year", "filename", "wban", "status", "bytes"])
        w.writerows(results)
    from collections import Counter
    print("status counts:", Counter(r[3].split(":")[0] for r in results), flush=True)
    print(f"manifest -> {MANIFEST}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
