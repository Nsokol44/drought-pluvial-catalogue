#!/usr/bin/env python
"""00_thin.py - Phase 0: build the revisit-thinned CCI stack.

THINNING RULE (exact, as registered in BUILD_LOG.md Phase 0):
  For each pixel, let p_early = fraction of days in 2000-2008 whose
  retrieval is VALID under the v1 quality mask (the load_tile mask of
  run_detector.py: flag bits 1|4|8|32 set, OR sm_uncertainty > 0.05,
  OR sm outside [0, 0.65], OR sm not finite), and p_late the same
  fraction over 2015-2023.  If p_late > p_early, valid days in
  2015-2023 are discarded (sm set to NaN in a copied file) uniformly
  at random without replacement until the retained valid count equals
  round(p_early * N_late_days) (capped at the available valid count).
  Pixels with p_late <= p_early are left unchanged.  Forcing is not
  thinned (it is a complete reanalysis-style grid, not a satellite
  revisit record).  RNG: numpy default_rng with SeedSequence
  [SEED, pixel_linear_index] per pixel, so the draw is reproducible
  and independent of processing order.

Outputs:
  tests/data/cci_thinned/cci_daily_YYYY_MM.nc  (2015-2023 real files;
      2000-2014 are symlinks to the originals)
  tests/results/phase0_thinning_report.json
"""
import os, sys, glob, json
import numpy as np
import pandas as pd
import netCDF4

SEED = 20261216
BUILD = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CCI_DIR = os.path.join(BUILD, "data", "cci_daily")
OUT_DIR = os.path.join(TESTS, "data", "cci_thinned")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(TESTS, "results"), exist_ok=True)


def month_files(y0, y1):
    fs = sorted(glob.glob(os.path.join(CCI_DIR, "cci_daily_*.nc")))
    return [f for f in fs
            if y0 <= int(os.path.basename(f).split("_")[-2]) <= y1]


def valid_mask(ds):
    sm = np.asarray(ds["sm"][:], dtype=np.float32)
    flag = np.asarray(ds["flag"][:], dtype=np.int32)
    unc = np.asarray(ds["sm_uncertainty"][:], dtype=np.float32)
    bad = ((flag & 45) != 0) | (unc > 0.05) | (sm < 0.0) | (sm > 0.65)
    return np.isfinite(sm) & ~bad


def main():
    # ---- pass A: era densities + late-era valid positions
    nlat = nlon = None
    cnt_e = cnt_l = None
    days_e = days_l = 0
    valid_late = []          # per-month boolean arrays (file grid)
    for f in month_files(2000, 2023):
        y = int(os.path.basename(f).split("_")[-2])
        ds = netCDF4.Dataset(f)
        vm = valid_mask(ds)
        ds.close()
        if nlat is None:
            _, nlat, nlon = vm.shape
            cnt_e = np.zeros((nlat, nlon), dtype=np.int64)
            cnt_l = np.zeros((nlat, nlon), dtype=np.int64)
        if 2000 <= y <= 2008:
            cnt_e += vm.sum(axis=0)
            days_e += vm.shape[0]
        elif y >= 2015:
            cnt_l += vm.sum(axis=0)
            days_l += vm.shape[0]
            valid_late.append(vm)
    valid_late = np.concatenate(valid_late, axis=0)   # (days_l, lat, lon)
    assert valid_late.shape[0] == days_l
    p_e = cnt_e / days_e
    p_l = cnt_l / days_l
    print(f"era days: early {days_e}, late {days_l}")
    print(f"p_early: mean {p_e.mean():.4f} median {np.median(p_e):.4f}")
    print(f"p_late : mean {p_l.mean():.4f} median {np.median(p_l):.4f}")

    # ---- drop sets per pixel
    target = np.round(p_e * days_l).astype(np.int64)
    n_drop = np.maximum(cnt_l - np.minimum(target, cnt_l), 0)
    drop = np.zeros_like(valid_late)                  # bool, True = discard
    flat_valid = valid_late.reshape(days_l, -1)       # (days, npix)
    flat_drop = drop.reshape(days_l, -1)
    npix = flat_valid.shape[1]
    n_thinned = 0
    for p in range(npix):
        nd = int(n_drop.ravel()[p])
        if nd <= 0:
            continue
        pos = np.flatnonzero(flat_valid[:, p])
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, p]))
        sel = rng.choice(pos, size=nd, replace=False)
        flat_drop[sel, p] = True
        n_thinned += 1
    print(f"pixels thinned: {n_thinned} of {npix}; "
          f"valid days dropped: {int(flat_drop.sum())} of "
          f"{int(flat_valid.sum())}")
    retained = cnt_l - n_drop
    p_l_after = retained / days_l

    # ---- pass B: write thinned monthly files for 2015-2023
    day0 = 0
    for f in month_files(2015, 2023):
        ds = netCDF4.Dataset(f)
        nd = len(ds["time"])
        out_path = os.path.join(OUT_DIR, os.path.basename(f))
        out = netCDF4.Dataset(out_path, "w")
        for dname, dim in ds.dimensions.items():
            out.createDimension(dname, len(dim) if not dim.isunlimited()
                                else None)
        for vname, var in ds.variables.items():
            ov = out.createVariable(vname, var.dtype, var.dimensions)
            ov.setncatts({a: var.getncattr(a) for a in var.ncattrs()})
            data = np.asarray(var[:])
            if vname == "sm":
                d = drop[day0:day0 + nd]
                data = np.where(d, np.nan, data).astype(np.float32)
            ov[:] = data
        out.close()
        ds.close()
        day0 += nd
    assert day0 == days_l
    # symlinks for 2000-2014
    for f in month_files(2000, 2014):
        link = os.path.join(OUT_DIR, os.path.basename(f))
        if not os.path.exists(link):
            os.symlink(os.path.abspath(f), link)

    rep = {
        "seed": SEED,
        "days_early_2000_2008": int(days_e),
        "days_late_2015_2023": int(days_l),
        "p_early_mean": float(p_e.mean()),
        "p_early_median": float(np.median(p_e)),
        "p_late_mean_before": float(p_l.mean()),
        "p_late_median_before": float(np.median(p_l)),
        "p_late_mean_after": float(p_l_after.mean()),
        "p_late_median_after": float(np.median(p_l_after)),
        "pixels_thinned": int(n_thinned),
        "pixels_total": int(npix),
        "valid_days_dropped": int(flat_drop.sum()),
        "valid_days_late_before": int(flat_valid.sum()),
        "share_pixels_p_late_gt_p_early": float((p_l > p_e).mean()),
    }
    with open(os.path.join(TESTS, "results",
                           "phase0_thinning_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
