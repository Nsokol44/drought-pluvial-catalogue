#!/usr/bin/env python
"""events_v2.py - the pre-registered known-event check for v2.

Event list, regions, windows: identical to v1's
PREREGISTRATION_TRANSITION_EVENTS.md (reused verbatim). Criteria: the
v2 criteria frozen in PREREGISTRATION_V2.md — a county detects
direction dir in window W when >= 25% of its pixel area carries >= 1
v2 transition of that direction with midpoint inside W (v2 detection
is the transition itself; there is no score threshold). Region
counties: the listed states' counties in the study frame with
adequate coverage (county pixel area >= 90% present in the run and
area-weighted season valid fraction >= 0.70, as v1). Pass for a
transition event: detecting share >= 50% AND >= baseline + 20 points
(baseline = mean detecting share over all other years 2000-2023, same
window). Pass for a negative control: detecting share <= 20%.

Writes results/event_check_v2.csv and event_check_v2_summary.txt.
"""
import os, glob, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
PROJ = os.path.dirname(V1)
RESULTS = os.path.join(V2, "results")

FIPS = {"TX": "48", "OK": "40", "LA": "22", "VT": "50", "IA": "19",
        "IL": "17", "IN": "18", "MO": "29", "KS": "20", "NE": "31",
        "MT": "30", "ND": "38", "SD": "46", "WA": "53", "OR": "41",
        "GA": "13", "AL": "01"}

EVENTS = [
    ("T1", ["TX", "OK"], 2015, (4, 15), (6, 30), "D2W"),
    ("T2", ["TX"], 2017, (8, 1), (9, 30), "D2W"),
    ("T3", ["LA"], 2016, (7, 15), (9, 15), "D2W"),
    ("T4", ["VT"], 2023, (6, 15), (8, 15), "D2W"),
    ("T5", ["IA", "IL", "IN", "MO", "KS", "NE"], 2012, (5, 15), (8, 15), "W2D"),
    ("T6", ["MT", "ND", "SD"], 2017, (5, 15), (8, 15), "W2D"),
    ("T7", ["WA", "OR"], 2021, (5, 15), (8, 15), "W2D"),
    ("C1", ["TX"], 2011, (6, 1), (9, 30), "CTRL"),
    ("C2", ["GA", "AL"], 2007, (6, 1), (9, 30), "CTRL"),
    ("C3", ["NE", "IA", "MO"], 2019, (4, 1), (6, 30), "CTRL"),
]


def main():
    files = sorted([f for f in glob.glob(
        os.path.join(RESULTS, "transitions_v2_r*.parquet"))
        if re.fullmatch(r"transitions_v2_r\d+_c\d+\.parquet",
                        os.path.basename(f))])
    tr = pd.concat([pd.read_parquet(f) for f in files],
                   ignore_index=True)
    tr["mid_date"] = pd.to_datetime(tr["mid_date"])
    w = pd.read_parquet(os.path.join(PROJ, "..", "data", "weights_cci.parquet"))[
        ["row", "col", "geoid", "w"]]
    wtot = w.groupby("geoid")["w"].sum().rename("w_total")
    tr = tr.merge(w, on=["row", "col"], how="inner")
    cs = pd.read_parquet(os.path.join(RESULTS, "county_seasons_v2.parquet"))
    frame = pd.read_parquet(os.path.join(PROJ, "..", "data",
                                         "frame_counties.parquet"))
    state_of = dict(zip(frame["geoid"], frame["statefp"].astype(str)
                        .str.zfill(2)))

    def share(states, year, w0, w1, kinds):
        fips = {FIPS[s] for s in states}
        counties = [g for g, sf in state_of.items() if sf in fips]
        cov = cs[(cs["geoid"].isin(counties)) & (cs["year"] == year)]
        ok = cov[(cov["county_area_covered"] >= 0.9)
                 & (cov["coverage"] >= 0.70)]["geoid"]
        if len(ok) == 0:
            return np.nan, 0
        d0 = pd.Timestamp(year, *w0)
        d1 = pd.Timestamp(year, *w1)
        sub = tr[(tr["geoid"].isin(ok)) & (tr["kind"].isin(kinds))
                 & (tr["mid_date"] >= d0) & (tr["mid_date"] <= d1)]
        det = sub.groupby("geoid")["w"].sum()
        det_share = (det / wtot).reindex(ok).fillna(0)
        return float((det_share >= 0.25).mean()), len(ok)

    rows = []
    for eid, states, year, w0, w1, kind in EVENTS:
        kinds = ["D2W", "W2D"] if kind == "CTRL" else [kind]
        s, n = share(states, year, w0, w1, kinds)
        if kind == "CTRL":
            passed = s <= 0.20
            base = np.nan
        else:
            others = [share(states, y, w0, w1, kinds)[0]
                      for y in range(2000, 2024) if y != year]
            base = float(np.nanmean(others))
            passed = (s >= 0.50) and (s - base >= 0.20)
        rows.append({"event": eid, "states": "+".join(states),
                     "year": year, "direction": kind, "share": s,
                     "baseline_share": base, "n_counties": n,
                     "pass": bool(passed)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "event_check_v2.csv"), index=False)
    txt = out.to_string(index=False)
    print(txt)
    with open(os.path.join(RESULTS, "event_check_v2_summary.txt"),
              "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
