#!/usr/bin/env python
"""skill_v2.py - satellite-vs-station transition skill for v2.

Reference: v2 transitions on USCRN sm_20 series
(results/insitu_v2_station_transitions.parquet). Satellite: v2 final
transitions at each station's CCI pixel from the CONUS run
(results/transitions_v2_r*.parquet).

A satellite transition HITS a reference transition when kind matches
and |mid_date difference| <= TOL days (each reference matched at most
once, greedily by smallest |dt|; each satellite transition used at
most once). Reported at TOL in {7, 15, 30} days (15 = the v1 headline
tolerance): POD, FAR, timing-error distribution, overall / by kind /
by era (2009-2014, 2015-2023). v2 detection is binary, so the primary
reference set is ALL reference transitions; the subset with finite v1
characterization score is reported as a sensitivity, mirroring v1's
primary (finite-score) framing.

Writes results/insitu_v2_skill_summary.txt and
results/insitu_v2_skill_matches.parquet (the TOL=15 matching).
"""
import os, glob, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
RESULTS = os.path.join(V2, "results")
INSITU = os.path.join(V1, "data", "insitu")
TOLS = (7, 15, 30)


def match(ref, sat_st, tol):
    """Greedy one-to-one matching within tol days. Returns the match
    frame (one row per reference transition) and the set of used
    satellite indices."""
    used = set()
    sat_by = {(sid, k): g.sort_values("mid_date")
              for (sid, k), g in sat_st.groupby(["station_id", "kind"])}
    rows = []
    ref = ref.sort_values("mid_date")
    for _, r in ref.iterrows():
        g = sat_by.get((r["station_id"], r["kind"]))
        hit, dt = None, None
        if g is not None:
            cand = g[(g["mid_date"] - r["mid_date"]).abs()
                     <= pd.Timedelta(days=tol)]
            cand = cand[[i not in used for i in cand.index]]
            if len(cand):
                j = (cand["mid_date"] - r["mid_date"]).abs().idxmin()
                hit = j
                dt = (cand.loc[j, "mid_date"] - r["mid_date"]).days
                used.add(j)
        rows.append({"station_id": r["station_id"], "kind": r["kind"],
                     "year": r["year"], "ref_date": r["mid_date"],
                     "ref_char_score": r.get("char_score", np.nan),
                     "hit": hit is not None, "dt_days": dt})
    return pd.DataFrame(rows), used


def block(lines, m, sat_n, sat_matched, label):
    pod = m["hit"].mean() if len(m) else np.nan
    far = 1 - (sat_matched / sat_n) if sat_n else np.nan
    dt = m.loc[m["hit"], "dt_days"]
    lines.append(
        f"{label}: ref n={len(m)}, POD={pod:.3f}; sat n={sat_n}, "
        f"FAR={far:.3f}; timing err days: median "
        f"{dt.median() if len(dt) else float('nan'):.1f}, IQR "
        f"[{dt.quantile(.25) if len(dt) else float('nan'):.0f}, "
        f"{dt.quantile(.75) if len(dt) else float('nan'):.0f}], "
        f"mean {dt.mean() if len(dt) else float('nan'):.1f}")


def main():
    ref = pd.read_parquet(os.path.join(
        RESULTS, "insitu_v2_station_transitions.parquet"))
    stations = pd.read_parquet(os.path.join(INSITU,
                                            "uscrn_stations.parquet"))
    st = stations.set_index("station_id")[["cci_row", "cci_col"]]
    ref["mid_date"] = pd.to_datetime(ref["mid_date"])
    tr_files = sorted([f for f in glob.glob(
        os.path.join(RESULTS, "transitions_v2_r*.parquet"))
        if re.fullmatch(r"transitions_v2_r\d+_c\d+\.parquet",
                        os.path.basename(f))])
    if not tr_files:
        raise SystemExit("no v2 CONUS transition tiles found")
    sat = pd.concat([pd.read_parquet(f) for f in tr_files],
                    ignore_index=True)
    sat["mid_date"] = pd.to_datetime(sat["mid_date"])
    keys = set(zip(ref["cci_row"], ref["cci_col"]))
    sat_st = sat[[(r, c) in keys
                  for r, c in zip(sat["row"], sat["col"])]].copy()
    pix2station = {(r, c): sid for sid, (r, c)
                   in st[["cci_row", "cci_col"]].iterrows()
                   if isinstance(sid, str)}
    sat_st["station_id"] = [pix2station.get((r, c))
                            for r, c in zip(sat_st["row"], sat_st["col"])]
    sat_st = sat_st[sat_st["station_id"].notna()]

    lines = []
    ref_fin = ref[np.isfinite(ref["char_score"])]
    for tol in TOLS:
        lines.append(f"--- tolerance +/-{tol} days ---")
        m, used = match(ref, sat_st, tol)
        if tol == 15:
            m.to_parquet(os.path.join(
                RESULTS, "insitu_v2_skill_matches.parquet"))
        sat_sub = sat_st[sat_st["year"].between(2009, 2023)]
        block(lines, m, len(sat_sub),
              sum(1 for i in sat_sub.index if i in used),
              "ALL (any ref)")
        mf, usedf = match(ref_fin, sat_st, tol)
        block(lines, mf, len(sat_sub),
              sum(1 for i in sat_sub.index if i in usedf),
              "ALL (finite-char ref, v1-comparable)")
        for kind in ["D2W", "W2D"]:
            mk = m[m["kind"] == kind]
            sk = sat_sub[sat_sub["kind"] == kind]
            block(lines, mk, len(sk),
                  sum(1 for i in sk.index if i in used), kind)
        for era, (a, b) in [("2009-2014", (2009, 2014)),
                            ("2015-2023", (2015, 2023))]:
            me = m[(m["year"] >= a) & (m["year"] <= b)]
            se = sat_sub[(sat_sub["year"] >= a) & (sat_sub["year"] <= b)]
            block(lines, me, len(se),
                  sum(1 for i in se.index if i in used), era)
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "insitu_v2_skill_summary.txt"),
              "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
