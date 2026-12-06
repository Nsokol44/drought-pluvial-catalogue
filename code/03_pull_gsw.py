#!/usr/bin/env python
"""03_pull_gsw.py - JRC Global Surface Water v1.4, monthly history, 2000-2021.

Tiles are downloaded from the JRC open-data archive
(jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/MonthlyHistory/LATEST/tiles/),
recorded in data/manifest_gsw.csv (md5/size per tile-month; 404 = tile not
published for that month, logged in the run output), and aggregated to
county monthly standing-water fractions.

WORKING RESOLUTION: 300 m. Each 30 m tile (40000x40000) is read with a
factor-10 decimation (systematic sample of 1 in 100 pixels; values 0 = no
observation, 1 = not water, 2 = water). A county-month's water fraction is
water / (water + not-water) over sampled pixels - an unbiased estimator of
the full-resolution fraction. Full-resolution processing of 264 months x
21 tiles x 1.6 Gpx is not feasible on this machine; the deviation and its
reason are recorded in DESIGN_DECISIONS_2026-12-04.md (#6) and
PULL_REPORT.md.

Output: data/county_month/gsw_YYYY.parquet per year with water_frac_MM and
obs_frac_MM (observed share of the county's sampled pixels). Raw tiles are
deleted after each month is aggregated.

Usage: python 03_pull_gsw.py [start_year] [end_year]  (default 2000 2021)
"""
import os, sys, hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.transform import from_origin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "county_month")
RAST = os.path.join(DATA, "gsw_county_rasters")
TMP = "/tmp/gsw_tiles"
os.makedirs(OUT, exist_ok=True); os.makedirs(RAST, exist_ok=True); os.makedirs(TMP, exist_ok=True)
URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/MonthlyHistory/"
       "LATEST/tiles/{y}/{y}_{m:02d}/{y}_{m:02d}-{yy:010d}-{x:010d}.tif")
# NOTE: the archive's filename suffix is {row offset}-{column offset}
# (y first, then x), verified against the tiles' internal georeferencing
# on 2026-12-04 after an initial false start downloaded wrong (ocean)
# tiles; every downloaded tile's bounds are asserted against its intended
# extent before aggregation.
MANIFEST = os.path.join(DATA, "manifest_gsw.csv")
ACCESS_DATE = "2026-12-04"
XS = [200000, 240000, 280000, 320000, 360000, 400000, 440000]
YS = [120000, 160000, 200000]
PX = 0.00025          # native pixel size (deg)
DEC = 10              # decimation factor -> 0.0025 deg ~ 300 m


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def county_raster(x, y, conus, gidx):
    """4000x4000 int32 county-index raster (0 = none, else county idx+1) for a tile."""
    path = os.path.join(RAST, f"cr_{x}_{y}.npy")
    if os.path.exists(path):
        return np.load(path)
    west = -180 + x * PX; north = 80 - y * PX
    res = PX * DEC
    transform = from_origin(west, north, res, res)
    shapes = []
    subset = conus.cx[west:west + 10, north - 10:north]
    for geom, gid in zip(subset.geometry, subset["geoid"]):
        shapes.append((geom, gidx[gid] + 1))
    img = features.rasterize(shapes, out_shape=(4000, 4000), transform=transform,
                             fill=0, dtype="int32")
    np.save(path, img)
    return img


def fetch_tile(args):
    """args: (urls, path) - urls is a list of candidate URLs for the same tile
    (the archive uses dated filenames through 2020 and bare-offset filenames
    in 2021). Returns (path, url_used, size or None, status) where status is
    'ok', 'absent' (HTTP 404 on every candidate), or 'failed' (any other
    error after retries). Downloads are resumable (curl -C -): the archive
    connection resets mid-transfer often, and a resume turns a reset into a
    few lost seconds instead of a lost file. The HTTP status is read
    explicitly - only a true 404 counts as absent; 403/429/5xx are failures
    (an earlier version treated every HTTP error as absent and silently
    dropped tiles for 2020-03/04/05; those months were re-pulled)."""
    urls, path = args
    import time
    for url in urls:
        for attempt in range(10):
            r = subprocess.run(["curl", "-sL", "-C", "-", "--max-time", "600",
                                "-o", path, "-w", "%{http_code}", url],
                               capture_output=True, text=True)
            code = (r.stdout or "").strip()[-3:]
            if code in ("200", "206") and os.path.exists(path) and os.path.getsize(path) > 100_000:
                return path, url, os.path.getsize(path), "ok"
            if code == "404":
                if os.path.exists(path):
                    os.remove(path)
                break  # try the next candidate URL
            if r.returncode in (33, 416):  # range not satisfiable: start over
                if os.path.exists(path):
                    os.remove(path)
            time.sleep(3)
        else:
            return path, url, None, "failed"
    return path, urls[-1], None, "absent"


def read_band_blockwise(path):
    """Fallback for tiles whose LZW stream GDAL's libtiff cannot decode whole
    (observed in the archive for empty early-archive tile-months: every
    readable block is 0 = no observation). Reads 256x256 blocks; blocks that
    fail to decode are treated as no-observation, never as land or water.
    Returns (band, n_failed_blocks, n_nonzero_pixels_read)."""
    from rasterio.windows import Window
    out = np.zeros((4000, 4000), dtype=np.uint8)
    failed = 0; nonzero = 0
    with rasterio.open(path) as ds:
        bs = ds.block_shapes[0]
        for ri in range(0, ds.height, bs[0]):
            for ci in range(0, ds.width, bs[1]):
                h = min(bs[0], ds.height - ri); w = min(bs[1], ds.width - ci)
                try:
                    a = ds.read(1, window=Window(ci, ri, w, h))
                except Exception:
                    failed += 1
                    continue
                nonzero += int((a > 0).sum())
                rows = np.arange(ri, ri + h); rsel = (rows % DEC) == 0
                cols = np.arange(ci, ci + w); csel = (cols % DEC) == 0
                out[np.ix_(rows[rsel] // DEC, cols[csel] // DEC)] = a[np.ix_(rsel, csel)]
    return out, failed, nonzero


def read_band(path, urls):
    """Decimated band read; a corrupt tile is deleted, refetched, and retried.
    If it still fails, fall back to block-wise reading (failed blocks become
    no-observation) and log the fallback."""
    for attempt in range(2):
        try:
            with rasterio.open(path) as ds:
                return ds.read(1, out_shape=(4000, 4000))
        except Exception:
            if attempt == 0:
                if os.path.exists(path):
                    os.remove(path)
                p, u, sz, st = fetch_tile((urls, path))
                if not sz:
                    raise RuntimeError(f"refetch failed: {urls}")
    band, failed, nonzero = read_band_blockwise(path)
    with open(os.path.join(DATA, "gsw_fallback_log.txt"), "a") as f:
        f.write(f"{os.path.basename(path)}: blockwise fallback, {failed} undecodable blocks, "
                f"{nonzero} nonzero pixels in readable blocks\n")
    print(f"WARNING blockwise fallback for {os.path.basename(path)}: {failed} bad blocks, "
          f"{nonzero} nonzero readable pixels", flush=True)
    return band


def main():
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2021
    frame = pd.read_parquet(os.path.join(DATA, "frame_counties.parquet"))
    geoids = frame["geoid"].tolist()
    gidx = {g: i for i, g in enumerate(geoids)}
    ncty = len(geoids)
    conus = gpd.read_file(os.path.expanduser(
        "~/workspace/compound-triggers/data/raw/geo_counties.geojson"))
    conus["geoid"] = conus["GEOID"].astype(str).str.zfill(5)
    conus = conus[conus["geoid"].isin(set(geoids))]
    if conus.crs is not None and conus.crs.to_epsg() != 4326:
        conus = conus.to_crs(4326)

    man_rows = []
    if os.path.exists(MANIFEST):
        man_rows = pd.read_csv(MANIFEST, dtype=str).to_dict("records")
    man_keys = {(r["file"],) for r in man_rows}

    # total sampled pixels per county across all tiles (rasters streamed one at
    # a time; each is 64 MB and this machine is memory-tight)
    tot_px = np.zeros(ncty, dtype=np.int64)
    for x in XS:
        for y in YS:
            cr = county_raster(x, y, conus, gidx)
            tot_px += np.bincount(cr.ravel(), minlength=ncty + 1)[1:]
            del cr

    PARTS = os.path.join(OUT, "gsw_parts")
    os.makedirs(PARTS, exist_ok=True)
    for year in range(y0, y1 + 1):
        outp = os.path.join(OUT, f"gsw_{year}.parquet")
        if os.path.exists(outp):
            print(f"{year}: already processed, skip"); continue
        for m in range(1, 13):
            partp = os.path.join(PARTS, f"gsw_{year}_{m:02d}.parquet")
            if os.path.exists(partp):
                print(f"{year}-{m:02d}: part checkpoint exists, skip", flush=True)
                continue
            jobs = []
            for x in XS:
                for y in YS:
                    fn = f"{year}_{m:02d}-{y:010d}-{x:010d}.tif"
                    bare = f"{y:010d}-{x:010d}.tif"
                    urls = [URL.format(y=year, m=m, x=x, yy=y),
                            URL.replace("/{y}_{m:02d}-{yy:010d}-{x:010d}.tif",
                                        "/{yy:010d}-{x:010d}.tif").format(y=year, m=m, x=x, yy=y)]
                    jobs.append((urls, os.path.join(TMP, fn), fn, x, y))
            # Download with month-level repair rounds: tiles that fail on the
            # network are retried (after a pause) until every tile is either
            # downloaded or genuinely absent (404). A month is never
            # checkpointed with network-failed tiles silently missing.
            import time
            status = {}
            used = {}
            for rnd in range(12):
                todo = [(urls, p) for urls, p, _, _, _ in jobs
                        if status.get(p) not in ("ok", "absent")]
                if not todo:
                    break
                with ThreadPoolExecutor(max_workers=3) as ex:
                    for (p, u, sz, st) in ex.map(fetch_tile, todo):
                        status[p] = st
                        if st == "ok":
                            used[p] = (u, sz)
                n_failed = sum(1 for v in status.values() if v == "failed")
                if n_failed == 0:
                    break
                pause = 30 if rnd < 5 else 120
                print(f"{year}-{m:02d}: round {rnd+1}: {n_failed} tiles still failing, "
                      f"pausing {pause}s", flush=True)
                time.sleep(pause)
            results = []
            for urls, p, fn, x, y in jobs:
                st = status.get(p, "failed")
                if st == "ok":
                    u_used, sz = used[p]
                else:
                    u_used, sz = urls[-1], None
                results.append((p, u_used, sz, st))
            url_of = {(x, y): urls for urls, _, _, x, y in jobs}
            got = {(x, y): p for (p, u, sz, st), (_, _, _, x, y) in zip(results, jobs) if sz}
            n_absent = sum(1 for r in results if r[3] == "absent")
            n_failed = sum(1 for r in results if r[3] == "failed")
            for (p, u, sz, st), (_, _, fn, x, y) in zip(results, jobs):
                if sz and (os.path.basename(u),) not in man_keys:
                    man_rows.append({"product": "JRC Global Surface Water", "version": "v1.4 monthly history",
                                     "file": os.path.basename(u), "url": u, "bytes": str(sz),
                                     "md5": md5_of(p), "accessed": ACCESS_DATE})
                    man_keys.add((os.path.basename(u),))
            if n_failed > 0:
                # Defer stubborn tiles (a per-URL transfer block was observed
                # on this archive after repeated resumes): checkpoint the
                # month with the tiles in hand and record the deferred URLs
                # for a later repair pass (delete the month part and rerun;
                # see BUILD_REPORT). Never silently dropped.
                with open(os.path.join(DATA, "gsw_deferred.txt"), "a") as f:
                    for (p, u, sz, st) in results:
                        if st == "failed":
                            f.write(f"{year}-{m:02d}\t{u}\n")
                print(f"{year}-{m:02d}: DEFERRING {n_failed} tiles, checkpointing month "
                      f"without them (repair pass owed)", flush=True)
            water_m = np.zeros(ncty, dtype=np.int64)
            obs_m = np.zeros(ncty, dtype=np.int64)
            for (x, y), p in got.items():
                with rasterio.open(p) as ds:
                    bnd = ds.bounds
                west = -180 + x * PX; north = 80 - y * PX
                assert abs(bnd.left - west) < 1e-6 and abs(bnd.top - north) < 1e-6, \
                    f"tile bounds mismatch for {p}: {bnd} vs west={west} north={north}"
                band = read_band(p, url_of[(x, y)])
                cr = county_raster(x, y, conus, gidx).ravel()
                b = band.ravel()
                water_m += np.bincount(cr[b == 2], minlength=ncty + 1)[1:]
                obs_m += np.bincount(cr[b > 0], minlength=ncty + 1)[1:]
                os.remove(p)
            pd.DataFrame({"geoid": geoids, "water": water_m, "obs": obs_m}).to_parquet(partp, index=False)
            pd.DataFrame(man_rows).to_csv(MANIFEST, index=False)
            print(f"{year}-{m:02d}: {len(got)}/21 tiles ({n_absent} absent, {n_failed} failed), "
                  f"month checkpointed", flush=True)
        parts = [os.path.join(PARTS, f"gsw_{year}_{m:02d}.parquet") for m in range(1, 13)]
        if not all(os.path.exists(p) for p in parts):
            print(f"{year}: not all months checkpointed yet", flush=True); continue
        water = np.zeros((ncty, 12), dtype=np.int64); obs = np.zeros((ncty, 12), dtype=np.int64)
        for m, p in enumerate(parts):
            d = pd.read_parquet(p).sort_values("geoid").reset_index(drop=True)
            assert (d["geoid"] == pd.Series(geoids)).all()
            water[:, m] = d["water"].to_numpy(); obs[:, m] = d["obs"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            wf = np.where(obs > 0, water / np.where(obs == 0, 1, obs), np.nan)
            of = obs / np.where(tot_px == 0, 1, tot_px)[:, None]
        rec = {"geoid": geoids}
        for m in range(12):
            rec[f"water_frac_{m+1:02d}"] = wf[:, m]
            rec[f"obs_frac_{m+1:02d}"] = of[:, m]
        pd.DataFrame(rec).to_parquet(outp, index=False)
        for p in parts:
            os.remove(p)
        print(f"{year}: processed and checkpointed", flush=True)
    print("GSW pull complete.")


if __name__ == "__main__":
    main()
