#!/usr/bin/env python
"""validate_insitu_ref.py - run the SAME detector logic on USCRN station
series (sm_20 + station precipitation) to build the in-situ reference
transition set for Phase 3 validation.

Station series are treated as single 'pixels': day-of-year percentiles
from the station's own history, drydown/response diagnostics from the
station's own record, the same hysteretic state machine. Reference ET
percentiles are not available at stations, so the W2D demand discount
is inactive here (demand_pct = NaN -> discount 1.0); that asymmetry is
recorded in the build report.

Output: results/insitu_station_transitions.parquet (one row per
station transition) and results/insitu_station_seasons.parquet.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector_daily as dd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSITU = os.path.join(BUILD, "data", "insitu")
RESULTS = os.path.join(BUILD, "results")
os.makedirs(RESULTS, exist_ok=True)


def main():
    daily = pd.read_parquet(os.path.join(INSITU, "uscrn_daily.parquet"))
    stations = pd.read_parquet(os.path.join(INSITU, "uscrn_stations.parquet"))
    daily["date"] = pd.to_datetime(daily["date"])
    full = pd.date_range("2009-01-01", "2023-12-31", freq="D")
    tr_rows, ss_rows = [], []
    used = 0
    for _, st in stations.iterrows():
        sid = st["station_id"]
        if not isinstance(sid, str) or not sid:
            continue
        d = daily[daily["station_id"] == sid].set_index("date").reindex(full)
        if d["sm_20"].notna().sum() < 365 * 3:
            continue
        sm = d["sm_20"].to_numpy(dtype=np.float32)
        pr = np.where(np.isfinite(d["precip_mm"].to_numpy(dtype=np.float32)),
                      d["precip_mm"].to_numpy(dtype=np.float32), 0.0)
        used += 1
        pct = dd.doy_percentile_matrix(sm[None, :], full)[0]
        diag = dd.pixel_diagnostics(sm, pr)
        eto_nan = np.full(len(full), np.nan, dtype=np.float32)
        trs, _ = dd.run_state_machine(pct, sm, pr, eto_nan, diag, full)
        ss = dd.season_scores(trs)
        for tr in trs:
            tr_rows.append({
                "station_id": sid, "station_name": st["name"],
                "state": st["state"], "geoid": st["geoid"],
                "cci_row": st["cci_row"], "cci_col": st["cci_col"],
                "year": tr["year"], "kind": tr["kind"],
                "mid_date": str(full[tr["mid_ix"]].date()),
                "score": tr.get("score", np.nan),
                "lag_days": tr.get("lag_days", np.nan),
                "A": tr.get("A", np.nan), "rho": tr.get("rho", np.nan)})
        for y, s in ss.items():
            ss_rows.append({
                "station_id": sid, "geoid": st["geoid"], "year": y,
                "score": s[0], "score_d2w": s[1], "score_w2d": s[2],
                "n_transitions": s[3], "tau": diag["tau"]})
    pd.DataFrame(tr_rows).to_parquet(os.path.join(
        RESULTS, "insitu_station_transitions.parquet"))
    pd.DataFrame(ss_rows).to_parquet(os.path.join(
        RESULTS, "insitu_station_seasons.parquet"))
    print(f"stations used: {used}; transitions: {len(tr_rows)}; "
          f"station-seasons: {len(ss_rows)}")


if __name__ == "__main__":
    main()
