#!/usr/bin/env python
"""check_events.py - the pre-registered known-event check for the daily
detector. Criteria and event list are copied verbatim from
PREREGISTRATION_TRANSITION_EVENTS.md (written 2026-12-15 before any
daily-detector run); they are NOT adjusted here.

A county detects direction dir in window W when >= 25% of its pixel
area carries >= 1 transition of that direction with transition
score >= 0.5 and midpoint date inside W (the build's pre-set county
detection rule applied at window level). Region counties are the
listed states' counties in the study frame with adequate coverage:
county pixel area >= 90% present in the run and area-weighted season
valid fraction >= 0.70 (operationalizing the BUILD_LOG coverage rule).
Baseline share for a region/window/direction = mean over all OTHER
years 2000-2023 of the detecting share.

Writes results/event_check.csv and results/event_check_summary.txt.
"""
import os, glob, re
import numpy as np
import pandas as pd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.dirname(BUILD))
RESULTS = os.path.join(BUILD, "results")

FIPS = {"TX": "48", "OK": "40", "LA": "22", "VT": "50", "IA": "19",
        "IL": "17", "IN": "18", "MO": "29", "KS": "20", "NE": "31",
        "MT": "30", "ND": "38", "SD": "46", "WA": "53", "OR": "41",
        "GA": "13", "AL": "01"}

# id, states, year, window (start, end) as (month, day), direction or CTRL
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
    tr = pd.concat([pd.read_parquet(f) for f in sorted([f for f in glob.glob(os.path.join(RESULTS, "transitions_r*.parquet")) if re.fullmatch(r"transitions_r\d+_c\d+\.parquet", os.path.basename(f))])], ignore_index=True)
    tr["mid_date"] = pd.to_datetime(tr["mid_date"])
    w = pd.read_parquet(os.path.join(PROJ, "data", "weights_cci.parquet"))[
        ["row", "col", "geoid", "w"]]
    wtot = w.groupby("geoid")["w"].sum().rename("w_total")
    tr = tr.merge(w, on=["row", "col"], how="inner")
    trq = tr[np.isfinite(tr["score"]) & (tr["score"] >= 0.5)]
    cs = pd.read_parquet(os.path.join(RESULTS, "county_seasons_daily.parquet"))
    frame = pd.read_parquet(os.path.join(PROJ, "data", "frame_counties.parquet"))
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
        d0 = pd.Timestamp(year, *w0); d1 = pd.Timestamp(year, *w1)
        sub = trq[(trq["geoid"].isin(ok)) & (trq["kind"].isin(kinds))
                  & (trq["mid_date"] >= d0) & (trq["mid_date"] <= d1)]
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
    out.to_csv(os.path.join(RESULTS, "event_check.csv"), index=False)
    txt = out.to_string(index=False)
    print(txt)
    with open(os.path.join(RESULTS, "event_check_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
