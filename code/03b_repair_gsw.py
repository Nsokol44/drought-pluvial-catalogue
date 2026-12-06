#!/usr/bin/env python
"""03b_repair_gsw.py - repair pass for deferred GSW tiles.

During the main pull (03_pull_gsw.py), tile-months whose downloads failed
after all repair rounds were deferred and their months checkpointed without
them (data/gsw_deferred.txt). Those tiles contributed zero counts, so the
repair is additive and exact:

  1. reconstruct the month's per-county water/obs counts from the stored
     year file (water_frac = water/obs, obs_frac = obs/total_pixels, with
     total_pixels recomputed from the cached county rasters) - verified by
     re-deriving the stored fractions before any change;
  2. download each deferred tile (same status-code-precise fetch as the
     main pull), check its bounds, aggregate its counts, and add them;
  3. write the year file back with recomputed fractions, append the tiles
     to the manifest, log the repair, and drop repaired entries from
     gsw_deferred.txt.

Tiles that still fail stay in gsw_deferred.txt and are reported.
"""
import os, sys, re, hashlib, subprocess, time
import numpy as np
import pandas as pd
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "county_month")
RAST = os.path.join(DATA, "gsw_county_rasters")
TMP = "/tmp/gsw_repair"
os.makedirs(TMP, exist_ok=True)
MANIFEST = os.path.join(DATA, "manifest_gsw.csv")
DEFERRED = os.path.join(DATA, "gsw_deferred.txt")
REPAIR_LOG = os.path.join(DATA, "gsw_repair_log.txt")
ACCESS_DATE = "2026-12-05"
PX = 0.00025


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path):
    """Download with resume; success requires the file to open as a TIFF
    with the expected bounds (validated by the caller afterwards too -
    here we at least require a readable TIFF header)."""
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
                os.remove(path)  # corrupt splice/poisoned copy: start fresh
        if code == "404":
            if os.path.exists(path):
                os.remove(path)
            return False
        if r.returncode in (33, 416) and os.path.exists(path):
            os.remove(path)
        time.sleep(3)
    return False


def parse_offsets(url):
    m = re.search(r"-(\d{10})-(\d{10})\.tif$", url)
    if m:
        return int(m.group(1)), int(m.group(2))  # row (y), column (x)
    m = re.search(r"/(\d{10})-(\d{10})\.tif$", url)
    return int(m.group(1)), int(m.group(2))


def main():
    frame = pd.read_parquet(os.path.join(DATA, "frame_counties.parquet"))
    geoids = frame["geoid"].tolist()
    gidx = {g: i for i, g in enumerate(geoids)}
    ncty = len(geoids)

    entries = []
    seen = set()
    for line in open(DEFERRED):
        line = line.strip()
        if not line:
            continue
        ym, url = line.split("\t")
        if (ym, url) not in seen:
            seen.add((ym, url)); entries.append((ym, url))
    by_month = {}
    for ym, url in entries:
        by_month.setdefault(ym, []).append(url)
    print(f"deferred tile-months to repair: {len(entries)} across {len(by_month)} months")

    # total sampled pixels per county (same construction as the main pull)
    XS = [200000, 240000, 280000, 320000, 360000, 400000, 440000]
    YS = [120000, 160000, 200000]
    tot_px = np.zeros(ncty, dtype=np.int64)
    for x in XS:
        for y in YS:
            cr = np.load(os.path.join(RAST, f"cr_{x}_{y}.npy"))
            tot_px += np.bincount(cr.ravel(), minlength=ncty + 1)[1:]
            del cr

    man_rows = pd.read_csv(MANIFEST, dtype=str).to_dict("records") if os.path.exists(MANIFEST) else []
    man_keys = {(r["file"],) for r in man_rows}
    repaired, still = [], []
    remaining = set(entries)

    def persist():
        with open(DEFERRED, "w") as f:
            for ym2, url2 in sorted(remaining):
                f.write(f"{ym2}\t{url2}\n")
        pd.DataFrame(man_rows).to_csv(MANIFEST, index=False)

    for ym, urls in sorted(by_month.items()):
        year, month = int(ym[:4]), int(ym[5:7])
        yf = os.path.join(OUT, f"gsw_{year}.parquet")
        d = pd.read_parquet(yf).sort_values("geoid").reset_index(drop=True)
        assert (d["geoid"] == pd.Series(geoids)).all()
        wf_col, of_col = f"water_frac_{month:02d}", f"obs_frac_{month:02d}"
        obs_rec = np.rint(d[of_col].to_numpy() * tot_px).astype(np.int64)
        wf_vals = d[wf_col].to_numpy()
        wat_rec = np.where(obs_rec > 0,
                           np.rint(np.nan_to_num(wf_vals) * obs_rec), 0).astype(np.int64)
        assert (wat_rec >= 0).all() and (wat_rec <= obs_rec).all() and (obs_rec <= tot_px).all(), \
            f"{ym}: reconstructed counts out of bounds"
        # verify reconstruction reproduces the stored fractions
        with np.errstate(invalid="ignore", divide="ignore"):
            chk_w = np.where(obs_rec > 0, wat_rec / np.where(obs_rec == 0, 1, obs_rec), np.nan)
            chk_o = obs_rec / np.where(tot_px == 0, 1, tot_px)
        assert np.nanmax(np.abs(chk_w - d[wf_col].to_numpy())) < 1e-9, f"{ym}: water fraction reconstruction mismatch"
        assert np.nanmax(np.abs(chk_o - d[of_col].to_numpy())) < 1e-9, f"{ym}: obs fraction reconstruction mismatch"
        add_w = np.zeros(ncty, dtype=np.int64); add_o = np.zeros(ncty, dtype=np.int64)
        month_ok = True
        for url in urls:
            yoff, xoff = parse_offsets(url)
            # the deferred record holds whichever candidate URL was tried
            # last; always offer both namings (dated through 2020, bare in
            # 2021) to the fetch
            base = (f"https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/"
                    f"MonthlyHistory/LATEST/tiles/{year}/{ym.replace('-', '_')}")
            cands = [f"{base}/{ym.replace('-', '_')}-{yoff:010d}-{xoff:010d}.tif",
                     f"{base}/{yoff:010d}-{xoff:010d}.tif"]
            path = os.path.join(TMP, f"{ym}_{os.path.basename(url)}")
            ok_fetch = False
            for cand in cands:
                if fetch(cand, path):
                    url = cand; ok_fetch = True; break
            if not ok_fetch:
                print(f"{ym}: STILL FAILING {url}")
                still.append((ym, url)); month_ok = False; continue
            with rasterio.open(path) as ds:
                bnd = ds.bounds
                band = ds.read(1, out_shape=(4000, 4000))
            west = -180 + xoff * PX; north = 80 - yoff * PX
            assert abs(bnd.left - west) < 1e-6 and abs(bnd.top - north) < 1e-6, f"bounds mismatch {url}"
            cr = np.load(os.path.join(RAST, f"cr_{xoff}_{yoff}.npy")).ravel()
            b = band.ravel()
            add_w += np.bincount(cr[b == 2], minlength=ncty + 1)[1:]
            add_o += np.bincount(cr[b > 0], minlength=ncty + 1)[1:]
            fn = os.path.basename(url)
            if (fn,) not in man_keys:
                man_rows.append({"product": "JRC Global Surface Water", "version": "v1.4 monthly history",
                                 "file": fn, "url": url, "bytes": str(os.path.getsize(path)),
                                 "md5": md5_of(path), "accessed": ACCESS_DATE})
                man_keys.add((fn,))
            os.remove(path)
            repaired.append((ym, url))
            print(f"{ym}: repaired {fn}")
        if month_ok:
            obs_new = obs_rec + add_o; wat_new = wat_rec + add_w
            with np.errstate(invalid="ignore", divide="ignore"):
                d[wf_col] = np.where(obs_new > 0, wat_new / np.where(obs_new == 0, 1, obs_new), np.nan)
                d[of_col] = obs_new / np.where(tot_px == 0, 1, tot_px)
            d.to_parquet(yf, index=False)
            with open(REPAIR_LOG, "a") as f:
                f.write(f"{ym}: added {len(urls)} tiles, +{int(add_o.sum())} observed px, "
                        f"+{int(add_w.sum())} water px\n")
            remaining -= {(ym, u) for u in urls}
            persist()
            print(f"{ym}: year file updated")
        else:
            # partial repairs for this month are NOT applied (counts stay as
            # checkpointed); the month's successful tiles will be retried
            # with the rest on the next pass.
            repaired = [(a, b) for (a, b) in repaired if a != ym]
            still.extend([(ym, u) for u in urls if (ym, u) not in still])
            print(f"{ym}: partial repair rolled back; month left as checkpointed")

    persist()
    print(f"repair pass done: {len(entries) - len(remaining)} tiles repaired, "
          f"{len(remaining)} still deferred")


if __name__ == "__main__":
    main()
