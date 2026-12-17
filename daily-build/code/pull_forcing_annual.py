#!/usr/bin/env python
"""Phase 1b, fallback (a): gridMET annual NetCDF direct files.

Why this route (recorded 2026-12-15, see BUILD_LOG Phase 1b):
- THREDDS NCSS on the aggregated datasets fails server-side
  ("-101: NetCDF: HDF error").
- THREDDS OPeNDAP monthly subsets work single-stream (~54 s/month) but
  SILENTLY CORRUPT data under concurrent load: 9 of 21 files from a
  3-stream run carried grass reference ET maxima of 38-78 mm/day
  (physical max ~17) alongside libnetcdf "DAP DATADDS packet is
  apparently too short" errors, and the remaining 12 could not be
  trusted. All 21 were deleted.
- Fallback (a) per the task order: annual files pr_YYYY.nc / pet_YYYY.nc
  from https://www.northwestknowledge.net/metdata/data/ .
  Equivalence verified 2026-12-15: January 2001 aggregated from the
  annual files is BIT-IDENTICAL (max |diff| = 0.0, NaN masks equal,
  432,884 cell-days per variable) to a fresh single-stream OPeNDAP
  fetch of the same month. pet_YYYY.nc variable
  potential_evapotranspiration has description "Daily reference
  evapotranspiration (short grass)" — the same grass reference ET as
  the OPeNDAP aggregate's daily_mean_reference_evapotranspiration_grass.

Downloads are sequential, md5-logged, range-checked per year before
aggregation; monthly outputs use the same analytic area weights and
atomic writes as pull_forcing.py. Annual downloads are deleted after
their year is processed (md5 + bytes recorded in the log).
"""
import calendar, hashlib, os, subprocess, sys, time
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pull_forcing as pf  # weights, aggregate, OUTDIR, CCI grid

DL = "/tmp/gm_annual"
BASE_URL = "https://www.northwestknowledge.net/metdata/data"
SOURCE = ("gridMET (Abatzoglou 2013) annual NetCDF direct files, "
          "northwestknowledge.net/metdata/data (fallback a; see BUILD_LOG Phase 1b)")
VAR_PR = "precipitation_amount"
VAR_ETO = "potential_evapotranspiration"  # "Daily reference evapotranspiration (short grass)"


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def download(name):
    path = os.path.join(DL, name)
    if os.path.exists(path) and os.path.getsize(path) > 10_000_000:
        return path
    url = f"{BASE_URL}/{name}"
    for attempt in range(4):
        r = subprocess.run(["curl", "-s", "-f", "-m", "900", "-o", path + ".tmp", url],
                           capture_output=True, text=True)
        if r.returncode == 0 and os.path.getsize(path + ".tmp") > 10_000_000:
            os.rename(path + ".tmp", path)
            return path
        log(f"  download retry {attempt+1} {name}: rc={r.returncode} {r.stderr.strip()[:200]}")
        time.sleep(20 * (2 ** attempt))
    raise RuntimeError(f"download failed {name}")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    years = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(2000, 2024))
    os.makedirs(DL, exist_ok=True)
    os.makedirs(pf.OUTDIR, exist_ok=True)
    W, full_area, clat, clon = pf.load_weights()
    manifest_rows = []
    for y in years:
        t0 = time.time()
        ppath = download(f"pr_{y}.nc")
        epath = download(f"pet_{y}.nc")
        for p in (ppath, epath):
            log(f"year {y}: {os.path.basename(p)} bytes={os.path.getsize(p)} md5={md5_of(p)}")
        ndays_year = 366 if calendar.isleap(y) else 365
        # Month-at-a-time reads: decoding a full year at once (float64,
        # ~2.4 GB per variable) OOM-killed the first attempt.
        dsp = xr.open_dataset(ppath)
        dse = xr.open_dataset(epath)
        total_days = 0
        for m in range(1, 13):
            nd = calendar.monthrange(y, m)[1]
            total_days += nd
            pr_m = dsp[VAR_PR].sel(day=slice(f"{y:04d}-{m:02d}-01",
                                             f"{y:04d}-{m:02d}-{nd:02d}")).values.astype(np.float32)
            eto_m = dse[VAR_ETO].sel(day=slice(f"{y:04d}-{m:02d}-01",
                                               f"{y:04d}-{m:02d}-{nd:02d}")).values.astype(np.float32)
            assert pr_m.shape[0] == nd and eto_m.shape[0] == nd, (y, m, pr_m.shape, eto_m.shape)
            # Native gridMET pr has a known extreme of 690.4 mm/day (Jan 2005;
            # matches the Earth Engine catalog's stated pr max 690.44). The
            # task's <600 mm/day sanity bound is applied to the AGGREGATED
            # CCI-grid values (asserted below), not the native 4-km cells.
            assert np.nanmin(pr_m) >= 0 and np.nanmax(pr_m) < 1000, (y, m, np.nanmax(pr_m))
            if np.nanmax(pr_m) >= 600:
                log(f"  NOTE {y}-{m:02d}: native pr max {float(np.nanmax(pr_m)):.1f} mm/day (>=600 native extreme, in-product)")
            assert np.nanmin(eto_m) >= 0 and np.nanmax(eto_m) < 25, (y, m, np.nanmax(eto_m))
            out = os.path.join(pf.OUTDIR, f"forcing_{y:04d}_{m:02d}.nc")
            if os.path.exists(out) and pf.valid_existing(out, nd):
                log(f"skip {y}-{m:02d} (valid existing)")
            else:
                pr_agg, cov_pr = pf.aggregate(pr_m, W, full_area)
                eto_agg, cov_eto = pf.aggregate(eto_m, W, full_area)
                coverage = np.nanmean(np.stack([cov_pr, cov_eto]), axis=0)
                pmin, pmax = float(np.nanmin(pr_agg)), float(np.nanmax(pr_agg))
                emin, emax = float(np.nanmin(eto_agg)), float(np.nanmax(eto_agg))
                assert pmin >= 0 and pmax < 600 and emin >= 0 and emax < 20, (y, m, pmin, pmax, emin, emax)
                ds = xr.Dataset(
                    {"pr": (("time", "lat", "lon"), pr_agg,
                            {"units": "mm/day", "long_name": "daily precipitation amount (gridMET precipitation_amount), area-weighted to CCI 0.25 deg grid"}),
                     "eto": (("time", "lat", "lon"), eto_agg,
                             {"units": "mm/day", "long_name": "daily reference evapotranspiration, GRASS (gridMET pet file variable potential_evapotranspiration, 'Daily reference evapotranspiration (short grass)'), area-weighted to CCI 0.25 deg grid"}),
                     "coverage": (("lat", "lon"), coverage,
                                  {"units": "1", "long_name": "mean fraction of CCI cell spherical area covered by valid gridMET cells this month"})},
                    coords={"time": pd.date_range(f"{y:04d}-{m:02d}-01", periods=nd, freq="D"),
                            "lat": clat, "lon": clon},
                    attrs={"source": SOURCE,
                           "pr_source_variable": "precipitation_amount (pr_YYYY.nc)",
                           "eto_source_variable": "potential_evapotranspiration (pet_YYYY.nc) = daily reference evapotranspiration, short grass",
                           "aggregation": "exact area-weighted (spherical cell-overlap) averaging; weights in gridmet_to_cci_weights.npz; per-day renormalisation over valid gridMET cells",
                           "access_date": time.strftime("%Y-%m-%d"),
                           "conventions": "CF-1.6"})
                tmp = out + ".tmp"
                ds.to_netcdf(tmp, encoding={"pr": {"zlib": True, "complevel": 4},
                                            "eto": {"zlib": True, "complevel": 4},
                                            "coverage": {"zlib": True, "complevel": 4}})
                os.rename(tmp, out)
                log(f"done {y}-{m:02d}: pr [{pmin:.1f},{pmax:.1f}] eto [{emin:.2f},{emax:.2f}] bytes {os.path.getsize(out)}")
            manifest_rows.append({"file": os.path.basename(out), "days": nd,
                                  "bytes": os.path.getsize(out), "md5": md5_of(out),
                                  "source": SOURCE,
                                  "variables": "pr=precipitation_amount; eto=potential_evapotranspiration (grass reference ET)",
                                  "access_date": time.strftime("%Y-%m-%d")})
            pd.DataFrame(manifest_rows).to_csv(
                os.path.join(pf.OUTDIR, "manifest_part_annual.csv"), index=False)
        dsp.close(); dse.close()
        assert total_days == ndays_year, (y, total_days)
        os.remove(ppath); os.remove(epath)
        log(f"year {y} complete in {time.time()-t0:.0f}s; annual downloads removed")
    log(f"ALL DONE: {len(manifest_rows)} months")


if __name__ == "__main__":
    main()
