#!/usr/bin/env python
"""validate_insitu_skill.py - satellite-vs-station transition skill.

Reference events: station transitions from the SAME detector run on
USCRN sm_20 series (results/insitu_station_transitions.parquet).
Satellite events: transitions at each station's CCI pixel from the
CONUS run (results/transitions_r*.parquet joined on the station's
cci_row/cci_col from data/insitu/uscrn_stations.parquet).

A satellite transition HITS a reference transition when kind matches
and |mid_date difference| <= 15 days (each reference matched at most
once, greedily by smallest |dt|). Reports, overall and by kind and era
(2009-2014 / 2015-2023):
  POD = hits / reference transitions (finite-score reference only, and
        also all-reference as a sensitivity),
  FAR = unmatched satellite transitions / all satellite transitions at
        station pixels (satellite transitions with finite scores),
  timing error = satellite mid_date - station mid_date over hits
        (median, IQR, mean).
Also the season-level contingency: station-seasons with >= 1 reference
transition vs the satellite pixel-season score >= 0.5 (and the county
detection at the station's county from county_seasons_daily.parquet
when present).
Writes results/insitu_skill_summary.txt and
results/insitu_skill_matches.parquet.
"""
import os, glob, re
import numpy as np
import pandas as pd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BUILD, "results")
INSITU = os.path.join(BUILD, "data", "insitu")
WINDOW = 15


def main():
    ref = pd.read_parquet(os.path.join(RESULTS,
                                       "insitu_station_transitions.parquet"))
    stations = pd.read_parquet(os.path.join(INSITU, "uscrn_stations.parquet"))
    st = stations.set_index("station_id")[["cci_row", "cci_col", "geoid"]]
    # ref already carries cci_row/cci_col/geoid from validate_insitu_ref.py
    ref["mid_date"] = pd.to_datetime(ref["mid_date"])
    tr_files = sorted([f for f in glob.glob(os.path.join(RESULTS, "transitions_r*.parquet")) if re.fullmatch(r"transitions_r\d+_c\d+\.parquet", os.path.basename(f))])
    sat = pd.concat([pd.read_parquet(f) for f in tr_files], ignore_index=True)
    sat["mid_date"] = pd.to_datetime(sat["mid_date"])
    keys = set(zip(ref["cci_row"], ref["cci_col"]))
    sat_st = sat[[(r, c) in keys for r, c in zip(sat["row"], sat["col"])]]
    pix2station = {(r, c): sid for sid, (r, c)
                   in st[["cci_row", "cci_col"]].iterrows()
                   if isinstance(sid, str)}
    sat_st = sat_st.assign(station_id=[pix2station.get((r, c))
                                       for r, c in zip(sat_st["row"],
                                                       sat_st["col"])])
    sat_st = sat_st[sat_st["station_id"].notna()]

    matches = []
    used_sat = set()
    ref = ref.sort_values("mid_date")
    sat_by = {(sid, k): g.sort_values("mid_date")
              for (sid, k), g in sat_st.groupby(["station_id", "kind"])}
    for _, r in ref.iterrows():
        g = sat_by.get((r["station_id"], r["kind"]))
        hit, dt = None, None
        if g is not None:
            cand = g[(g["mid_date"] - r["mid_date"]).abs()
                     <= pd.Timedelta(days=WINDOW)]
            cand = cand[[i not in used_sat for i in cand.index]]
            if len(cand):
                j = (cand["mid_date"] - r["mid_date"]).abs().idxmin()
                hit = j
                dt = (cand.loc[j, "mid_date"] - r["mid_date"]).days
                used_sat.add(j)
        matches.append({"station_id": r["station_id"], "kind": r["kind"],
                        "year": r["year"], "ref_date": r["mid_date"],
                        "ref_score": r["score"], "hit": hit is not None,
                        "dt_days": dt,
                        "sat_score": (sat_st.loc[hit, "score"]
                                      if hit is not None else np.nan)})
    m = pd.DataFrame(matches)
    m.to_parquet(os.path.join(RESULTS, "insitu_skill_matches.parquet"))

    lines = []
    def block(df_ref, df_sat, label):
        pod = df_ref["hit"].mean() if len(df_ref) else np.nan
        far = 1 - (df_sat["matched"].mean() if len(df_sat) else np.nan)
        dt = df_ref.loc[df_ref["hit"], "dt_days"]
        lines.append(f"{label}: ref n={len(df_ref)}, POD={pod:.3f}; "
                     f"sat n={len(df_sat)}, FAR={far:.3f}; "
                     f"timing err days: median {dt.median() if len(dt) else float('nan'):.1f}, "
                     f"IQR [{dt.quantile(.25) if len(dt) else float('nan'):.0f}, "
                     f"{dt.quantile(.75) if len(dt) else float('nan'):.0f}], "
                     f"mean {dt.mean() if len(dt) else float('nan'):.1f}")
    sat_st = sat_st.assign(matched=[i in used_sat for i in sat_st.index])
    sat_fin = sat_st[np.isfinite(sat_st["score"])]
    ref_fin = m[np.isfinite(m["ref_score"])]
    block(ref_fin, sat_fin, "ALL (finite-score ref)")
    block(m, sat_fin, "ALL (any ref)")
    for kind in ["D2W", "W2D"]:
        block(ref_fin[ref_fin["kind"] == kind],
              sat_fin[sat_fin["kind"] == kind], kind)
    for era, (a, b) in [("2009-2014", (2009, 2014)),
                        ("2015-2023", (2015, 2023))]:
        block(ref_fin[(ref_fin["year"] >= a) & (ref_fin["year"] <= b)],
              sat_fin[(sat_fin["year"] >= a) & (sat_fin["year"] <= b)], era)
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "insitu_skill_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
