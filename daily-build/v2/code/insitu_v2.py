#!/usr/bin/env python
"""insitu_v2.py - the v2 detector on USCRN station series.

Builds the in-situ REFERENCE transition set with the identical v2
pipeline used on satellite pixels: same diagnostics (v1
pixel_diagnostics on the station's own record), same two-pass rule
(pass 1 smoothed; pass 2 raw runs only if pass 1 nominated the series;
a series with no pass-1 transition contributes no reference
transitions — the same screening rule the satellite path lives
under), same bridging, same state machine. Reference ET percentiles
are not available at stations, so the W2D demand discount is inactive
here (eto_pct = NaN -> discount 1.0), exactly as in v1; the asymmetry
is recorded in the build report.

Station inclusion matches v1: stations with >= 3 years of sm_20 on the
2009-2023 daily grid. Output:
  results/insitu_v2_station_transitions.parquet
  results/insitu_v2_station_seasons.parquet
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
sys.path.insert(0, os.path.join(V1, "code"))
sys.path.insert(0, HERE)
import detector_daily as dd
import detector_v2 as dv2

INSITU = os.path.join(V1, "data", "insitu")
RESULTS = os.path.join(V2, "results")
os.makedirs(RESULTS, exist_ok=True)


def series_pipeline(sm, pr, dates):
    """Two-pass v2 detection for one series. Returns (final, pass1)."""
    pct = dd.doy_percentile_matrix(sm[None, :], dates)[0]
    diag = dd.pixel_diagnostics(sm, pr)
    eto_nan = np.full(len(dates), np.nan, dtype=np.float32)
    p1 = dv2.detect(pct, sm, pr, eto_nan, diag, dates, smooth=True)
    fin = dv2.detect(pct, sm, pr, eto_nan, diag, dates, smooth=False) \
        if len(p1) else []
    return fin, p1, diag


def main():
    daily = pd.read_parquet(os.path.join(INSITU, "uscrn_daily.parquet"))
    stations = pd.read_parquet(os.path.join(INSITU,
                                             "uscrn_stations.parquet"))
    daily["date"] = pd.to_datetime(daily["date"])
    full = pd.date_range("2009-01-01", "2023-12-31", freq="D")
    tr_rows, ss_rows = [], []
    used = 0
    for _, st in stations.iterrows():
        sid = st["station_id"]
        if not isinstance(sid, str) or not sid:
            continue
        d = daily[daily["station_id"] == sid].set_index("date") \
            .reindex(full)
        if d["sm_20"].notna().sum() < 365 * 3:
            continue
        sm = d["sm_20"].to_numpy(dtype=np.float32)
        prm = d["precip_mm"].to_numpy(dtype=np.float32)
        pr = np.where(np.isfinite(prm), prm, 0.0)
        used += 1
        fin, p1, diag = series_pipeline(sm, pr, full)
        for tr in fin:
            tr_rows.append({
                "station_id": sid, "station_name": st["name"],
                "state": st["state"], "geoid": st["geoid"],
                "cci_row": st["cci_row"], "cci_col": st["cci_col"],
                "year": tr["year"], "kind": tr["kind"],
                "mid_date": tr["mid_date"],
                "cross_valid_days": tr["cross_valid_days"],
                "lag_cal_days": tr["lag_cal_days"],
                "char_score": tr.get("char_score", np.nan),
                "char_A": tr.get("char_A", np.nan),
                "char_rho": tr.get("char_rho", np.nan)})
        by_year = {}
        for tr in fin:
            by_year.setdefault(tr["year"], []).append(tr)
        for y in range(2009, 2024):
            ys = by_year.get(y, [])
            ss_rows.append({
                "station_id": sid, "geoid": st["geoid"], "year": y,
                "n_tr_d2w": sum(1 for t in ys if t["kind"] == "D2W"),
                "n_tr_w2d": sum(1 for t in ys if t["kind"] == "W2D"),
                "n_tr_pass1": sum(1 for t in p1 if t["year"] == y),
                "tau": diag["tau"]})
    pd.DataFrame(tr_rows).to_parquet(os.path.join(
        RESULTS, "insitu_v2_station_transitions.parquet"))
    pd.DataFrame(ss_rows).to_parquet(os.path.join(
        RESULTS, "insitu_v2_station_seasons.parquet"))
    print(f"stations used: {used}; reference transitions: {len(tr_rows)} "
          f"(D2W {sum(1 for r in tr_rows if r['kind'] == 'D2W')}, "
          f"W2D {sum(1 for r in tr_rows if r['kind'] == 'W2D')})")


if __name__ == "__main__":
    main()
