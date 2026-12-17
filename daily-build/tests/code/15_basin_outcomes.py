#!/usr/bin/env python
"""15_basin_outcomes.py - Phase 1 outcomes per basin-season.

From NWIS daily discharge (tests/results/nwis_daily_flow.parquet):
discharge -> depth (mm/day) over the basin polygon area (EPSG:5070
area from basin_areas.parquet); Lyne-Hollick baseflow separation
(alpha = 0.925, three passes forward-backward-forward) applied to
each Jan 1 - Oct 31 segment, with missing days (absent or negative
values) linearly interpolated FOR THE FILTER ONLY.

Outcomes (Apr-Oct season), computed for basin-seasons passing the
registered >=90% valid-day rule:
  quickflow_ratio : sum quickflow depth / sum basin precipitation
                    (precipitation from basin_daily_series.parquet)
  qp_ratio        : sum Q depth / sum P; qp_anom = qp_ratio minus the
                    basin's era median qp_ratio (secondary outcome i)
  rb_flashiness   : sum |q_t - q_{t-1}| / sum q_t over observed
                    consecutive season days (secondary outcome ii)

Output: tests/results/basin_season_outcomes.parquet
"""
import os
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(TESTS, "results")
CFS_TO_MM_DAY = 2.4466   # per km^2 of basin area


def lyne_hollick(q, alpha=0.925):
    """Quickflow series via the Lyne-Hollick filter, 3 passes."""
    q = np.asarray(q, dtype=float)
    f = q.copy()
    for p in range(3):
        x = f if p == 0 else base
        if p == 1:
            x = x[::-1]
        qf = np.zeros_like(x)
        prev = x[0]
        fq = 0.0
        for t in range(len(x)):
            fq = alpha * fq + (1 + alpha) / 2.0 * (x[t] - prev)
            prev = x[t]
            fq = min(max(fq, 0.0), x[t])
            qf[t] = fq
        base = x - qf
        if p == 1:
            base = base[::-1]
    return q - base


def main():
    flow = pd.read_parquet(os.path.join(RES, "nwis_daily_flow.parquet"))
    areas = pd.read_parquet(os.path.join(RES, "basin_areas.parquet"))
    area = areas.set_index("gage_id")["area_km2"]
    daily = pd.read_parquet(os.path.join(RES, "basin_daily_series.parquet"))
    daily["date"] = pd.to_datetime(daily["date"])
    p_seas = daily[(daily.date.dt.month >= 4) & (daily.date.dt.month <= 10)]
    p_seas = p_seas.assign(year=p_seas.date.dt.year).groupby(
        ["gage_id", "year"])["pr_mm"].sum().rename("p_mm")

    rows = []
    for g, gf in flow.groupby("gage_id"):
        A = float(area[g])
        gf = gf.sort_values("date")
        q = gf.set_index("date")["q_cfs"]
        q = q.where(q >= 0)
        for y in range(2002, 2024):
            if y in range(2009, 2015):
                continue
            seg_idx = pd.date_range(f"{y}-01-01", f"{y}-10-31")
            seg = q.reindex(seg_idx)
            seas_idx = pd.date_range(f"{y}-04-01", f"{y}-10-31")
            seas = seg.reindex(seas_idx)
            frac_valid = float(seas.notna().mean())
            if frac_valid < 0.90:
                rows.append({"gage_id": g, "year": y,
                             "frac_valid": frac_valid, "included": False})
                continue
            seg_mm = (seg * CFS_TO_MM_DAY / A)
            filled = seg_mm.interpolate(limit_direction="both").values
            qf = lyne_hollick(filled)
            qf_s = pd.Series(qf, index=seg_idx).reindex(seas_idx)
            q_mm = seg_mm.reindex(seas_idx)
            p = float(p_seas.get((g, y), np.nan))
            qobs = q_mm.dropna()
            rb = float(np.abs(np.diff(qobs.values)).sum()
                       / qobs.sum()) if len(qobs) > 30 else np.nan
            rows.append({
                "gage_id": g, "year": y, "frac_valid": frac_valid,
                "included": True,
                "quickflow_ratio": float(qf_s.sum() / p) if p > 0 else np.nan,
                "qp_ratio": float(q_mm.sum() / p) if p > 0 else np.nan,
                "rb_flashiness": rb})
    out = pd.DataFrame(rows)
    out["era"] = np.where(out.year <= 2008, "2002-2008", "2015-2023")
    med = out[out.included].groupby(["gage_id", "era"])["qp_ratio"] \
        .median().rename("qp_era_median")
    out = out.merge(med, on=["gage_id", "era"], how="left")
    out["qp_anom"] = out["qp_ratio"] - out["qp_era_median"]
    out.to_parquet(os.path.join(RES, "basin_season_outcomes.parquet"))
    inc = out[out.included]
    print(inc.groupby("era")[["quickflow_ratio", "qp_ratio",
                              "rb_flashiness"]].describe().T)
    print("included basin-seasons:", len(inc),
          "basins:", inc.gage_id.nunique())


if __name__ == "__main__":
    main()
