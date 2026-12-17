#!/usr/bin/env python
"""Phase 1b: gridMET daily forcing -> ESA CCI 0.25 deg grid, monthly NetCDF.

Source (primary route, THREDDS OPeNDAP aggregated datasets):
  http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_pr_1979_CurrentYear_CONUS.nc
      variable precipitation_amount (mm/day)
  http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_pet_1979_CurrentYear_CONUS.nc
      variable daily_mean_reference_evapotranspiration_grass (mm/day) -> saved as eto (GRASS reference)
NCSS on the same aggregates was tested 2026-12-15 and fails server-side
("-101: NetCDF: HDF error"); OPeNDAP subsetting works (~15 s per variable-month).

Aggregation: exact area-weighted averaging. Both grids are regular lat/lon;
cell-overlap weights are computed analytically from cell edges using spherical
cell areas (dlon * (sin(lat_hi) - sin(lat_lo))). gridMET coordinate values are
treated as cell centres (CF convention); cell size 1/24 deg. The CCI and
gridMET grids are offset (gridMET lon centres at -124.7667 + k/24), so no
alignment is assumed. Weights are saved as a sparse CSR matrix (npz).
gridMET has a static land mask (~40% fill over ocean / outside CONUS):
each day's weighted mean renormalises by the weights of the valid cells only,
and a per-month `coverage` variable records the mean valid-area fraction of
each CCI cell.
"""
import argparse, calendar, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

BASE = os.path.expanduser("~/workspace/drought-pluvial")
BUILD = os.path.join(BASE, "method-detector/daily-build")
OUTDIR = os.path.join(BUILD, "data/forcing")
WFILE = os.path.join(OUTDIR, "gridmet_to_cci_weights.npz")
CCI_JSON = os.path.join(BASE, "data/cci_window.json")
DODS = "http://thredds.northwestknowledge.net:8080/thredds/dodsC"
VARS = {
    "pr": (f"{DODS}/agg_met_pr_1979_CurrentYear_CONUS.nc", "precipitation_amount"),
    "eto": (f"{DODS}/agg_met_pet_1979_CurrentYear_CONUS.nc",
            "daily_mean_reference_evapotranspiration_grass"),
}
SOURCE = "gridMET (Abatzoglou 2013) via NKN THREDDS OPeNDAP aggregated datasets"
GM_DLAT = 1.0 / 24.0
GM_DLON = 1.0 / 24.0


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def build_weights():
    """Analytic spherical-overlap weights: rows = CCI cells (lat-major, as in
    cci_window.json order: lat descending, lon ascending), cols = gridMET
    cells (lat descending 49.4..25.0667, lon ascending -124.7667..-67.0583)."""
    win = json.load(open(CCI_JSON))
    clat = np.asarray(win["lat"]); clon = np.asarray(win["lon"])
    nlat, nlon = len(clat), len(clon)
    # CCI edges
    clat_e = np.concatenate([[clat[0] + 0.125], (clat[:-1] + clat[1:]) / 2, [clat[-1] - 0.125]])
    clon_e = np.concatenate([[clon[0] - 0.125], (clon[:-1] + clon[1:]) / 2, [clon[-1] + 0.125]])
    # gridMET centres (from the OPeNDAP DDS/DAS, verified 2026-12-15)
    glat = 49.4 - np.arange(585) * GM_DLAT
    glon = -124.76666666666667 + np.arange(1386) * GM_DLON
    glat_e = np.concatenate([[glat[0] + GM_DLAT / 2], (glat[:-1] + glat[1:]) / 2, [glat[-1] - GM_DLAT / 2]])
    glon_e = np.concatenate([[glon[0] - GM_DLON / 2], (glon[:-1] + glon[1:]) / 2, [glon[-1] + GM_DLON / 2]])

    # Generic interval overlap via broadcasting per axis is 240x1386 and 108x585: cheap.
    def axis_weights(t_e, s_e, lat_axis=False):
        # t_e, s_e: edge arrays (any monotonic direction). Return sparse (nt x ns)
        # of overlap measures: for lat, sin-based; for lon, plain degrees.
        nt, ns = len(t_e) - 1, len(s_e) - 1
        t_lo = np.minimum(t_e[:-1], t_e[1:]); t_hi = np.maximum(t_e[:-1], t_e[1:])
        s_lo = np.minimum(s_e[:-1], s_e[1:]); s_hi = np.maximum(s_e[:-1], s_e[1:])
        lo = np.maximum(t_lo[:, None], s_lo[None, :])
        hi = np.minimum(t_hi[:, None], s_hi[None, :])
        if lat_axis:
            ov = np.sin(np.radians(hi)) - np.sin(np.radians(lo))
        else:
            ov = hi - lo
        ov = np.where(ov > 0, ov, 0.0)
        return sparse.csr_matrix(ov)

    Wlat = axis_weights(clat_e, glat_e, lat_axis=True)   # 108 x 585
    Wlon = axis_weights(clon_e, glon_e, lat_axis=False)  # 240 x 1386
    # Full 2D weights = kron over flattened (lat, lon) with lat-major ordering.
    W = sparse.kron(Wlat, Wlon, format="csr")  # (108*240) x (585*1386)
    # Full spherical area of each CCI cell (for coverage fraction)
    cell_area = (np.sin(np.radians(np.maximum(clat_e[:-1], clat_e[1:])))
                 - np.sin(np.radians(np.minimum(clat_e[:-1], clat_e[1:])))) * 0.25
    full_area = np.repeat(cell_area, nlon)
    os.makedirs(OUTDIR, exist_ok=True)
    sparse.save_npz(WFILE, W)
    np.savez(os.path.join(OUTDIR, "gridmet_to_cci_weights_meta.npz"),
             cci_lat=clat, cci_lon=clon, gm_lat=glat, gm_lon=glon, full_area=full_area)
    log(f"weights built: shape {W.shape}, nnz {W.nnz}, saved {WFILE}")
    return W, full_area


def load_weights():
    W = sparse.load_npz(WFILE)
    meta = np.load(os.path.join(OUTDIR, "gridmet_to_cci_weights_meta.npz"))
    return W, meta["full_area"], meta["cci_lat"], meta["cci_lon"]


def fetch_month(url, var, y, m, ndays):
    """Fetch one variable-month via OPeNDAP with retries/backoff."""
    start = f"{y:04d}-{m:02d}-01"
    end = f"{y:04d}-{m:02d}-{ndays:02d}"
    last = None
    for attempt in range(4):
        try:
            with xr.open_dataset(url) as ds:
                arr = ds[var].sel(day=slice(start, end)).values
            if arr.shape[0] != ndays:
                raise ValueError(f"expected {ndays} days, got {arr.shape[0]}")
            return arr.astype(np.float32)
        except Exception as e:  # noqa: BLE001
            last = e
            wait = 15 * (2 ** attempt)
            log(f"  fetch retry {attempt+1} for {var} {y}-{m:02d}: {e!r}; sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"fetch failed {var} {y}-{m:02d}: {last!r}")


def aggregate(arr, W, full_area):
    """arr: (days, 585, 1386) float32 with NaN. Returns (days,108,240) float32
    and coverage (108,240) mean valid-area fraction."""
    days = arr.shape[0]
    flat = arr.reshape(days, -1)
    out = np.full((days, W.shape[0]), np.nan, dtype=np.float64)
    cov = np.zeros(W.shape[0], dtype=np.float64)
    for s in range(0, days, 8):
        blk = flat[s:s + 8]
        valid = ~np.isnan(blk)
        # (W @ X.T): W (cci x native), X.T (native x d)
        num = np.asarray(W @ np.where(valid, blk, 0.0).astype(np.float64).T)  # cci x d
        den = np.asarray(W @ valid.astype(np.float64).T)
        with np.errstate(invalid="ignore", divide="ignore"):
            res = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        out[s:s + blk.shape[0]] = res.T
        cov += (den / full_area[:, None]).sum(axis=1)
    cov /= days
    win = json.load(open(CCI_JSON))
    return (out.reshape(days, len(win["lat"]), len(win["lon"])).astype(np.float32),
            cov.reshape(len(win["lat"]), len(win["lon"])).astype(np.float32))


def valid_existing(path, ndays):
    try:
        with xr.open_dataset(path) as ds:
            return (ds.sizes.get("time") == ndays and "pr" in ds and "eto" in ds
                    and float(ds["pr"].max()) >= 0)
    except Exception:
        return False


def process_month(y, m, W, full_area, clat, clon):
    ndays = calendar.monthrange(y, m)[1]
    path = os.path.join(OUTDIR, f"forcing_{y:04d}_{m:02d}.nc")
    if os.path.exists(path) and valid_existing(path, ndays):
        log(f"skip {y}-{m:02d} (valid existing)")
        return "skip"
    t0 = time.time()
    pr = fetch_month(*VARS["pr"], y, m, ndays)
    eto = fetch_month(*VARS["eto"], y, m, ndays)
    pr_agg, cov_pr = aggregate(pr, W, full_area)
    eto_agg, cov_eto = aggregate(eto, W, full_area)
    coverage = np.nanmean(np.stack([cov_pr, cov_eto]), axis=0)
    # integrity on the fly
    pmin, pmax = float(np.nanmin(pr_agg)), float(np.nanmax(pr_agg))
    emin, emax = float(np.nanmin(eto_agg)), float(np.nanmax(eto_agg))
    assert pmin >= 0.0, f"negative pr {pmin}"
    assert pmax < 600.0, f"pr max {pmax} >= 600"
    assert emin >= 0.0, f"negative eto {emin}"
    times = pd.date_range(f"{y:04d}-{m:02d}-01", periods=ndays, freq="D")
    ds = xr.Dataset(
        {"pr": (("time", "lat", "lon"), pr_agg,
                {"units": "mm/day", "long_name": "daily precipitation amount (gridMET precipitation_amount), area-weighted to CCI 0.25 deg grid"}),
         "eto": (("time", "lat", "lon"), eto_agg,
                 {"units": "mm/day", "long_name": "daily reference evapotranspiration, GRASS (gridMET daily_mean_reference_evapotranspiration_grass), area-weighted to CCI 0.25 deg grid"}),
         "coverage": (("lat", "lon"), coverage,
                      {"units": "1", "long_name": "mean fraction of CCI cell spherical area covered by valid gridMET cells this month"})},
        coords={"time": times, "lat": clat, "lon": clon},
        attrs={"source": SOURCE,
               "pr_source_variable": "precipitation_amount",
               "eto_source_variable": "daily_mean_reference_evapotranspiration_grass (grass reference ET)",
               "aggregation": "exact area-weighted (spherical cell-overlap) averaging; weights in gridmet_to_cci_weights.npz; per-day renormalisation over valid gridMET cells",
               "access_date": time.strftime("%Y-%m-%d"),
               "conventions": "CF-1.6"})
    tmp = path + ".tmp"
    ds.to_netcdf(tmp, encoding={"pr": {"zlib": True, "complevel": 4},
                                "eto": {"zlib": True, "complevel": 4},
                                "coverage": {"zlib": True, "complevel": 4}})
    os.rename(tmp, path)
    log(f"done {y}-{m:02d}: pr [{pmin:.1f},{pmax:.1f}] eto [{emin:.2f},{emax:.2f}] "
        f"bytes {os.path.getsize(path)} in {time.time()-t0:.0f}s")
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", required=True,
                    help="comma list of YYYY-MM, processed in given order")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    if not os.path.exists(WFILE):
        build_weights()
    W, full_area, clat, clon = load_weights()
    part = os.path.join(OUTDIR, f"manifest_part_{args.tag}.csv")
    done_months = []
    for token in args.months.split(","):
        y, m = int(token[:4]), int(token[5:7])
        r = process_month(y, m, W, full_area, clat, clon)
        if r in ("done", "skip"):
            done_months.append(token)
            # append/refresh this instance's manifest part from files on disk
            rows = []
            for tok in done_months:
                yy, mm = int(tok[:4]), int(tok[5:7])
                p = os.path.join(OUTDIR, f"forcing_{yy:04d}_{mm:02d}.nc")
                if not os.path.exists(p):
                    continue
                h = hashlib.md5(open(p, "rb").read()).hexdigest()
                rows.append({"file": os.path.basename(p),
                             "days": calendar.monthrange(yy, mm)[1],
                             "bytes": os.path.getsize(p), "md5": h,
                             "source": SOURCE,
                             "variables": "pr=precipitation_amount; eto=daily_mean_reference_evapotranspiration_grass (grass)",
                             "access_date": time.strftime("%Y-%m-%d")})
            pd.DataFrame(rows).to_csv(part, index=False)
    log(f"instance {args.tag} finished: {len(done_months)} months")


if __name__ == "__main__":
    main()
