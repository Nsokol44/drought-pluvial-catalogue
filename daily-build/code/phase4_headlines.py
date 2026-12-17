#!/usr/bin/env python
"""phase4_headlines.py - Phase 4 headline tables for the daily build.

1. Coupled share: among the catalogue's 17,540 concurrent county-seasons,
   how many carry a daily-detector detection (either direction), and the
   detection-score distribution.
2. SPEI comparison on ALL county-seasons, stratified by the daily
   detection score (never conditioned on the coupled subset): within
   each stratum, the share of county-seasons SPEI classes concurrent
   (SPEI-3 +/-1.0 baseline and percentile-matched SPEI-1/SPEI-3 +/-0.84),
   split by the catalogue class.
3. Event-region continuous diagnostic: mean county detection score in
   each pre-registered event's region/year/window-season vs the same
   region's other years (context for the event check; the check itself
   stands as run by check_events.py under the frozen criteria).
4. Season-level in-situ contingency (fixed column handling).
Writes results/phase4_headlines.txt and the stratum table as
results/phase4_spei_strata.csv.
"""
import os, glob, re
import numpy as np
import pandas as pd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(os.path.dirname(BUILD))
RESULTS = os.path.join(BUILD, "results")
L = []


def main():
    cs = pd.read_parquet(os.path.join(RESULTS, "county_seasons_daily.parquet"))
    bt = pd.read_parquet(os.path.join(RESULTS, "benchmark_table.parquet"))
    df = bt.merge(cs, on=["geoid", "year"], how="left")
    L.append(f"county-seasons: benchmark {len(bt)}, daily-joined "
             f"{df['detection_score'].notna().sum()}")
    missing = bt[~bt["geoid"].isin(cs["geoid"])]["geoid"].unique()
    L.append(f"counties absent from daily aggregation: {list(missing)}")

    # 1. coupled share of the catalogue-concurrent seasons
    conc = df[df["catalogue_sat_class"] == "concurrent"].copy()
    det_any = conc["detected_d2w"] | conc["detected_w2d"]
    L.append(f"\nCATALOGUE-CONCURRENT county-seasons: {len(conc)}")
    L.append(f"  with a daily detection (either direction): "
             f"{det_any.sum()} ({det_any.mean():.3f})")
    L.append(f"  detected D2W: {conc['detected_d2w'].sum()}, "
             f"W2D: {conc['detected_w2d'].sum()}, "
             f"both: {(conc['detected_d2w'] & conc['detected_w2d']).sum()}")
    q = np.nanquantile(conc["detection_score"], [0, .25, .5, .75, .9, .99, 1])
    L.append(f"  detection_score quantiles: {np.round(q, 3)}")
    for cls in ["drought_only", "pluvial_only", "neither"]:
        sub = df[df["catalogue_sat_class"] == cls]
        d = sub["detected_d2w"] | sub["detected_w2d"]
        L.append(f"  catalogue {cls}: n={len(sub)}, daily-detected "
                 f"{d.sum()} ({d.mean():.3f})")

    # 2. SPEI stratified by daily detection score (all county-seasons)
    df["stratum"] = pd.cut(df["detection_score"],
                           [-0.001, 0.0, 0.05, 0.15, 0.30, 1.0],
                           labels=["0", "(0,.05]", "(.05,.15]",
                                   "(.15,.30]", ">.30"])
    spei_cols = [c for c in df.columns if c.startswith("spei_")]
    L.append(f"\nSPEI columns used: {spei_cols}")
    rows = []
    for stratum, g in df.groupby("stratum", observed=True):
        row = {"stratum": str(stratum), "n": len(g)}
        for c in spei_cols:
            row[c + "_conc_share"] = float((g[c] == "concurrent").mean())
        rows.append(row)
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(RESULTS, "phase4_spei_strata.csv"), index=False)
    L.append(st.to_string(index=False))
    # within catalogue-concurrent only: does SPEI confirm more where the
    # daily score is low (index sees the slow cases) or high?
    rows = []
    for stratum, g in conc.assign(
            stratum=pd.cut(conc["detection_score"],
                           [-0.001, 0.0, 0.05, 0.15, 0.30, 1.0],
                           labels=["0", "(0,.05]", "(.05,.15]",
                                   "(.15,.30]", ">.30"])).groupby(
                                       "stratum", observed=True):
        row = {"stratum": str(stratum), "n": len(g)}
        for c in spei_cols:
            row[c + "_conc_share"] = float((g[c] == "concurrent").mean())
        rows.append(row)
    L.append("\ncatalogue-concurrent only:")
    L.append(pd.DataFrame(rows).to_string(index=False))

    # 3. event-region continuous diagnostic
    frame = pd.read_parquet(os.path.join(PROJ, "data",
                                         "frame_counties.parquet"))
    sof = dict(zip(frame["geoid"], frame["statefp"].astype(str).str.zfill(2)))
    FIPS = {"TX": "48", "OK": "40", "LA": "22", "VT": "50", "IA": "19",
            "IL": "17", "IN": "18", "MO": "29", "KS": "20", "NE": "31",
            "MT": "30", "ND": "38", "SD": "46", "WA": "53", "OR": "41",
            "GA": "13", "AL": "01"}
    EV = [("T1", ["TX", "OK"], 2015), ("T2", ["TX"], 2017),
          ("T3", ["LA"], 2016), ("T4", ["VT"], 2023),
          ("T5", ["IA", "IL", "IN", "MO", "KS", "NE"], 2012),
          ("T6", ["MT", "ND", "SD"], 2017), ("T7", ["WA", "OR"], 2021)]
    L.append("\nevent-region mean county detection_score (event year vs "
             "mean of other years):")
    for eid, states, yr in EV:
        fips = {FIPS[s] for s in states}
        counties = [g for g, sf in sof.items() if sf in fips]
        sub = df[df["geoid"].isin(counties)]
        ev = sub[sub["year"] == yr]["detection_score"].mean()
        ot = sub[sub["year"] != yr]["detection_score"].mean()
        L.append(f"  {eid} {yr}: {ev:.4f} vs {ot:.4f} "
                 f"(ratio {ev / ot if ot > 0 else float('nan'):.2f})")

    # 4. season-level in-situ contingency
    ref = pd.read_parquet(os.path.join(RESULTS,
                                       "insitu_station_transitions.parquet"))
    ss = pd.read_parquet(os.path.join(RESULTS,
                                      "insitu_station_seasons.parquet"))
    keys = ref[["station_id", "cci_row", "cci_col"]].drop_duplicates()
    ps = pd.concat([pd.read_parquet(f) for f in glob.glob(
        os.path.join(RESULTS, "pixel_seasons_r*.parquet"))
        if re.fullmatch(r"pixel_seasons_r\d+_c\d+\.parquet",
                        os.path.basename(f))], ignore_index=True)
    m = ss.merge(keys, on="station_id").merge(
        ps, left_on=["cci_row", "cci_col", "year"],
        right_on=["row", "col", "year"], how="left",
        suffixes=("_ref", "_sat"))
    L.append(f"\nstation-seasons with >=1 reference transition: {len(m)}")
    L.append(f"  satellite pixel-season score: median "
             f"{m['score_sat'].median():.3f}; share >= 0.5: "
             f"{(m['score_sat'] >= 0.5).mean():.3f}; share > 0: "
             f"{(m['score_sat'] > 0).mean():.3f}")
    allm = ps.merge(keys.assign(_k=1), left_on=["row", "col"],
                    right_on=["cci_row", "cci_col"], how="inner") \
        .drop_duplicates(["station_id", "year"])
    L.append(f"  all station-pixel seasons: {len(allm)}; share >= 0.5: "
             f"{(allm['score'] >= 0.5).mean():.4f}")

    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(RESULTS, "phase4_headlines.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
