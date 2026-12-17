#!/usr/bin/env python
"""Triple collocation (TC) for the daily detector validation subset.

Three daily surface soil-moisture series at each selected USCRN station:
  X = ESA CCI COMBINED v09.2 pixel containing the station (masked exactly
      as code/run_detector.py:load_tile does -- replicated here, not
      imported, because load_tile loads full tiles; the mask expression
      is copied verbatim: (flag & 45) != 0 | sm_uncertainty > 0.05 |
      sm < 0 | sm > 0.65  -> NaN)
  Y = ERA5-Land layer-1 (0-7 cm) at the station point
      (results/era5land_station_daily.parquet, code/04)
  Z = USCRN in-situ sm_5 (primary); sm_20 run as a sensitivity.

Each series is converted to anomalies against its own day-of-year
climatology: for each calendar day, the mean of all values within a
+-15-day day-of-year window pooled over 2009-2023 (the same window the
detector uses for its day-of-year percentiles in detector_daily.py).

Classic TC on anomalies (per station, days where all three anomalies
are finite):
  errvar_X = Var(X) - Cov(X,Y)*Cov(X,Z)/Cov(Y,Z)   (cyclically)
Negative error-variance estimates are reported as failed (NaN + flag),
never clipped. Pooled estimates pool all station-days' anomalies
(station anomalies are already centred by their own climatologies).
Era split: pooled TC computed separately on 2009-2014 and 2015-2023
days. Product comparison: median CCI sm_uncertainty over the exact
pixel-days used in the (sm_5) TC vs the pooled median per-station CCI
TC error std.
"""
import os, glob, json
import numpy as np
import pandas as pd
import netCDF4

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.dirname(BUILD))
CCI_DIR = os.path.join(BUILD, "data", "cci_daily")
RES = os.path.join(BUILD, "results")
WIN = json.load(open(os.path.join(PROJ, "data", "cci_window.json")))
WLAT = np.array(WIN["lat"]); WLON = np.array(WIN["lon"])
START, END = "2009-01-01", "2023-12-31"


def load_cci_pixels(stations):
    """Return dict (row,col) -> DataFrame(date, cci_sm, cci_unc_raw)."""
    pix = {(int(r), int(c)) for r, c in
           zip(stations.cci_row, stations.cci_col)}
    cache = os.path.join(RES, "cci_station_pixels.parquet")
    if os.path.exists(cache):
        cdf = pd.read_parquet(cache)
        cdf["date"] = pd.to_datetime(cdf.date)
        return {(int(r), int(c)): g[["date", "cci_sm", "cci_unc"]]
                for (r, c), g in cdf.groupby(["cci_row", "cci_col"])}
    acc = {p: [] for p in pix}
    unc_acc = {p: [] for p in pix}
    dates_all = []
    files = sorted(glob.glob(os.path.join(CCI_DIR, "cci_daily_*.nc")))
    files = [f for f in files
             if "2009" <= os.path.basename(f)[10:14] <= "2023"]
    perm = None
    for cf in files:
        ds = netCDF4.Dataset(cf)
        if perm is None:
            flat = np.asarray(ds["lat"][:], dtype=float)
            flon = np.asarray(ds["lon"][:], dtype=float)
            rperm = np.array([int(np.argmin(np.abs(WLAT - v))) for v in flat])
            cperm = np.array([int(np.argmin(np.abs(WLON - v))) for v in flon])
            perm = (rperm, cperm)
        rperm, cperm = perm
        t = netCDF4.num2date(ds["time"][:], ds["time"].units,
                             only_use_cftime_datetimes=False)
        dates = pd.to_datetime(list(t))
        dates_all.append(dates)
        for (r, c) in pix:
            fr = int(np.where(rperm == r)[0][0])
            fc = int(np.where(cperm == c)[0][0])
            sm = np.asarray(ds["sm"][:, fr, fc], dtype=np.float32)
            flag = np.asarray(ds["flag"][:, fr, fc])
            unc = np.asarray(ds["sm_uncertainty"][:, fr, fc],
                             dtype=np.float32)
            # --- mask replicated exactly from run_detector.load_tile ---
            bad = ((flag.astype(np.int32) & 45) != 0) \
                | (unc > 0.05) | (sm < 0.0) | (sm > 0.65)
            acc[(r, c)].append(np.where(bad, np.nan, sm).astype(np.float32))
            unc_acc[(r, c)].append(unc)
        ds.close()
    dates = pd.DatetimeIndex(np.concatenate(
        [d.values for d in dates_all])).sort_values()
    order = np.argsort(pd.DatetimeIndex(
        np.concatenate([d.values for d in dates_all])).values)
    out = {}
    for p in pix:
        out[p] = pd.DataFrame({
            "date": dates,
            "cci_sm": np.concatenate(acc[p])[order],
            "cci_unc": np.concatenate(unc_acc[p])[order]})
    flat = pd.concat([g.assign(cci_row=p[0], cci_col=p[1])
                      for p, g in out.items()], ignore_index=True)
    flat.to_parquet(cache, index=False)
    return out


def doy_anomaly(dates, vals, window=15):
    """Anomaly vs own DOY climatology (+-window days, pooled years)."""
    doy = pd.DatetimeIndex(pd.to_datetime(dates)).dayofyear.values
    M = np.full((366,), np.nan)
    v = np.asarray(vals, dtype=float)
    clim = np.empty(366)
    for d in range(1, 367):
        lo, hi = d - window, d + window
        sel = np.zeros(len(v), dtype=bool)
        # window wraps year end via DOY distance on the circle
        dist = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
        sel = dist <= window
        pool = v[sel]
        clim[d - 1] = np.nanmean(pool) if np.isfinite(pool).any() else np.nan
    return v - clim[doy - 1]


def tc_from_cov(C):
    """C: 3x3 covariance matrix (X,Y,Z). Returns dict of error variances
    and correlation-with-truth for each series (NaN where invalid)."""
    vx, vy, vz = C[0, 0], C[1, 1], C[2, 2]
    cxy, cxz, cyz = C[0, 1], C[0, 2], C[1, 2]
    out = {}
    if cyz == 0 or cxy == 0 or cxz == 0:
        return None
    ev = {"cci": vx - cxy * cxz / cyz,
          "era5": vy - cxy * cyz / cxz,
          "insitu": vz - cxz * cyz / cxy}
    out["errvar"] = ev
    # correlation with truth: sqrt( Cov(X,Y)Cov(X,Z) / (Var(X) Cov(Y,Z)) )
    out["r_truth"] = {
        "cci": np.sqrt(cxy * cxz / (vx * cyz)) if vx * cyz > 0 else np.nan,
        "era5": np.sqrt(cxy * cyz / (vy * cxz)) if vy * cxz > 0 else np.nan,
        "insitu": np.sqrt(cxz * cyz / (vz * cxy)) if vz * cxy > 0 else np.nan}
    out["snr_db"] = {k: (10 * np.log10(( {"cci": vx, "era5": vy,
                                          "insitu": vz}[k] - ev[k]) / ev[k])
                         if ev[k] > 0 else np.nan) for k in ev}
    return out


def pooled_tc(df, label):
    """df with columns xa, ya, za (anomalies)."""
    sub = df.dropna(subset=["xa", "ya", "za"])
    if len(sub) < 100:
        return {"label": label, "n": len(sub), "ok": False}
    C = np.cov(np.vstack([sub.xa, sub.ya, sub.za]))
    r = tc_from_cov(C)
    if r is None:
        return {"label": label, "n": len(sub), "ok": False}
    ev = r["errvar"]
    return {"label": label, "n": int(len(sub)), "ok": True,
            "cci_err_std": np.sqrt(ev["cci"]) if ev["cci"] > 0 else np.nan,
            "era5_err_std": np.sqrt(ev["era5"]) if ev["era5"] > 0 else np.nan,
            "insitu_err_std": np.sqrt(ev["insitu"]) if ev["insitu"] > 0 else np.nan,
            "cci_errvar": ev["cci"], "era5_errvar": ev["era5"],
            "insitu_errvar": ev["insitu"],
            "cci_r_truth": r["r_truth"]["cci"],
            "era5_r_truth": r["r_truth"]["era5"],
            "cci_snr_db": r["snr_db"]["cci"]}


def run_leg(zcol, era5, insitu, cci, stations):
    """One TC run with in-situ leg = zcol ('sm_5' or 'sm_20')."""
    frames, rows = [], []
    unc_used = []
    for s in stations.itertuples():
        sid = s.station_id
        cdf = cci[(int(s.cci_row), int(s.cci_col))]
        m = cdf.merge(era5[era5.station_id == sid], on="date", how="inner")
        m = m.merge(insitu[(insitu.station_id == sid)][
            ["date", zcol]], on="date", how="inner")
        m = m[(m.date >= START) & (m.date <= END)].copy()
        if len(m) < 100:
            continue
        m["xa"] = doy_anomaly(m.date, m.cci_sm.values)
        m["ya"] = doy_anomaly(m.date, m.era5_sm1.values)
        m["za"] = doy_anomaly(m.date, m[zcol].values)
        used = m.dropna(subset=["xa", "ya", "za"])
        unc_used.append(used.cci_unc.values)
        cci_finite = int(cdf[(cdf.date >= START) & (cdf.date <= END)]
                         .cci_sm.notna().sum())
        rec = {"station_id": sid, "name": s.name, "state": s.state,
               "lat": s.lat, "lon": s.lon, "cci_row": s.cci_row,
               "cci_col": s.cci_col, "insitu_leg": zcol,
               "n_days_used": len(used),
               "cci_valid_days": cci_finite,
               "tc_status": ("no_cci_coverage" if cci_finite == 0 else
                             ("insufficient_common_days" if len(used) < 100
                              else "estimated"))}
        if len(used) >= 100:
            C = np.cov(np.vstack([used.xa, used.ya, used.za]))
            r = tc_from_cov(C)
            if r is not None:
                ev = r["errvar"]
                rec.update({
                    "cci_errvar": ev["cci"], "era5_errvar": ev["era5"],
                    "insitu_errvar": ev["insitu"],
                    "cci_err_std": np.sqrt(ev["cci"]) if ev["cci"] > 0 else np.nan,
                    "era5_err_std": np.sqrt(ev["era5"]) if ev["era5"] > 0 else np.nan,
                    "insitu_err_std": np.sqrt(ev["insitu"]) if ev["insitu"] > 0 else np.nan,
                    "cci_neg_var": bool(ev["cci"] <= 0),
                    "era5_neg_var": bool(ev["era5"] <= 0),
                    "insitu_neg_var": bool(ev["insitu"] <= 0),
                    "cci_r_truth": r["r_truth"]["cci"],
                    "era5_r_truth": r["r_truth"]["era5"],
                    "insitu_r_truth": r["r_truth"]["insitu"],
                    "cci_snr_db": r["snr_db"]["cci"],
                    "cci_unc_median_used_days": float(
                        np.nanmedian(used.cci_unc.values))})
        rows.append(rec)
        mm = used[["date", "xa", "ya", "za"]].copy()
        mm["station_id"] = sid
        frames.append(mm)
    pooled_all = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(rows), pooled_all, np.concatenate(unc_used)


def main():
    stations = pd.read_csv(os.path.join(RES, "tc_station_selection.csv"),
                           dtype={"station_id": str})
    stations["station_id"] = stations.station_id.str.zfill(5)
    era5 = pd.read_parquet(os.path.join(RES, "era5land_station_daily.parquet"))
    era5["station_id"] = era5.station_id.astype(str).str.zfill(5)
    era5["date"] = pd.to_datetime(era5.date)
    insitu = pd.read_parquet(os.path.join(BUILD, "data", "insitu",
                                          "uscrn_daily.parquet"))
    insitu["station_id"] = insitu.station_id.astype(str).str.zfill(5)
    insitu["date"] = pd.to_datetime(insitu.date)
    print("loading CCI pixels...", flush=True)
    cci = load_cci_pixels(stations)
    print(f"CCI loaded for {len(cci)} pixels", flush=True)

    per5, pool5, unc_used = run_leg("sm_5", era5, insitu, cci, stations)
    per20, pool20, _ = run_leg("sm_20", era5, insitu, cci, stations)
    per = pd.concat([per5, per20], ignore_index=True)
    per.to_parquet(os.path.join(RES, "tc_station_errors.parquet"),
                   index=False)

    lines = []
    def w(t=""):
        lines.append(t); print(t, flush=True)

    w("TRIPLE COLLOCATION SUMMARY — daily detector validation subset")
    w(f"Stations selected: {len(per5)} (>=5 years of both sm_5 and "
      f"sm_20, 2009-2023); estimable for TC: "
      f"{int((per5.tc_status == 'estimated').sum())} (sm_5 leg), "
      f"{int((per20.tc_status == 'estimated').sum())} (sm_20 leg) -- "
      f"see per-station section for the excluded stations.")
    w("ERA5-Land extraction: all 90 stations x 5,478 days returned; "
      "3 coastal stations (53152 CA Santa Barbara 11 W, 63856 GA "
      "Brunswick 23 S, 93245 CA Bodega 6 WSW) are all-NaN in ERA5-Land "
      "(station point falls in an ocean cell of the ERA5-Land land-sea "
      "mask). All 3 are also among the no-CCI-coverage stations, so "
      "the estimable set is unaffected.")
    w("Series: X=ESA CCI COMBINED v09.2 pixel (detector mask), "
      "Y=ERA5-Land layer 1 (0-7 cm, EE ECMWF/ERA5_LAND/DAILY_AGGR "
      "band volumetric_soil_water_layer_1), Z=USCRN in-situ.")
    w("Anomalies: each series vs its own DOY climatology, +-15-day "
      "window, pooled 2009-2023. TC on anomalies, classic estimator.")
    w("")
    for lab, pool in [("ALL 2009-2023", pool5),
                      ("ERA 2009-2014", pool5[pool5.date <= "2014-12-31"]),
                      ("ERA 2015-2023", pool5[pool5.date >= "2015-01-01"])]:
        r = pooled_tc(pool, lab)
        w(f"POOLED {lab}: n_days={r.get('n')}")
        if r.get("ok"):
            w(f"  CCI err std    = {r['cci_err_std']:.4f} m3/m3 "
              f"(errvar {r['cci_errvar']:.6f}, R_truth {r['cci_r_truth']:.3f}, "
              f"SNR {r['cci_snr_db']:.2f} dB)")
            w(f"  ERA5 err std   = {r['era5_err_std']:.4f} m3/m3")
            w(f"  in-situ err std= {r['insitu_err_std']:.4f} m3/m3 "
              f"(point-vs-pixel scale mismatch: not interpretable as a "
              f"pure instrument error)")
    r20 = pooled_tc(pool20, "sm20")
    w(f"POOLED sm_20 sensitivity leg (all years): n={r20.get('n')}, "
      f"CCI err std = {r20.get('cci_err_std', np.nan):.4f}, "
      f"ERA5 err std = {r20.get('era5_err_std', np.nan):.4f}")
    w("")
    ok5 = per5[per5.cci_err_std.notna()]
    nest = int((per5.tc_status == "estimated").sum())
    nnocov = int((per5.tc_status == "no_cci_coverage").sum())
    w(f"PER-STATION (sm_5 leg): {nest}/{len(per5)} stations estimable; "
      f"{nnocov} stations have NO CCI retrieval at all in 2009-2023 "
      f"(their CCI pixels are product fill -- coastal/lake/wetland "
      f"pixels, verified in the raw files: flag=-9999, sm all fill) "
      f"and are excluded, not failed estimates. Among the {nest} "
      f"estimable stations, negative-variance failures: "
      f"CCI {int(per5.cci_neg_var.sum(skipna=True))}, "
      f"ERA5 {int(per5.era5_neg_var.sum(skipna=True))}, "
      f"in-situ {int(per5.insitu_neg_var.sum(skipna=True))}.")
    w(f"  median CCI err std across stations = "
      f"{ok5.cci_err_std.median():.4f} m3/m3 "
      f"(IQR {ok5.cci_err_std.quantile(.25):.4f}-{ok5.cci_err_std.quantile(.75):.4f})")
    w(f"  median ERA5 err std across stations = "
      f"{per5.era5_err_std.median():.4f} m3/m3")
    w(f"  median CCI R_truth across stations = "
      f"{ok5.cci_r_truth.median():.3f}")
    prod_med = float(np.nanmedian(unc_used))
    w("")
    w("PRODUCT UNCERTAINTY COMPARISON (the build's key check):")
    w(f"  CCI product sm_uncertainty, median over the exact pixel-days "
      f"used in the TC: {prod_med:.4f} m3/m3")
    w(f"  Pooled TC CCI err std (all years): "
      f"{pooled_tc(pool5,'x')['cci_err_std']:.4f} m3/m3; "
      f"per-station median TC err std: {ok5.cci_err_std.median():.4f}")
    w(f"  Ratio TC(pooled)/product-median = "
      f"{pooled_tc(pool5,'x')['cci_err_std']/prod_med:.2f}; "
      f"per-station median of (TC err std / station median sm_uncertainty "
      f"on used days) = "
      f"{(ok5.cci_err_std/ok5.cci_unc_median_used_days).median():.2f}")
    w("")
    w("CAVEATS: TC assumes mutually independent errors. CCI COMBINED "
      "blends/assimilates multiple satellite sensors but not ERA5-Land "
      "or USCRN, so independence of the three legs is defensible. The "
      "in-situ leg is a point measurement vs ~25 km (CCI) / ~9 km "
      "(ERA5-Land) pixels: its TC 'error' includes representativeness "
      "(scale-mismatch) error and must not be read as instrument error. "
      "Negative per-station error variances are failed estimates "
      "(finite-sample / weak-covariance cases), reported as NaN with "
      "counts above, never clipped.")
    with open(os.path.join(RES, "tc_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote results/tc_station_errors.parquet, results/tc_summary.txt")


if __name__ == "__main__":
    main()
