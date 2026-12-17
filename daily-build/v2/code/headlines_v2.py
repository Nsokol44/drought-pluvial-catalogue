#!/usr/bin/env python
"""headlines_v2.py - v2 headline tables.

1. Coupled share: among the catalogue's 17,540 concurrent
   county-seasons, how many carry a v2 county detection (either
   direction), and the same rate for the other catalogue classes.
2. SPEI comparison on ALL county-seasons, stratified by the v2
   detection (class: none / D2W only / W2D only / both; and by
   detected-area fraction bands) — never conditioned on the coupled
   subset.
3. Benchmark cross-tabs: v2 county detection vs the catalogue class,
   vs matched-scale SPEI classes, vs the LDFAI calls (v1 benchmark
   table, read-only).
4. Era split: pixel-season v2 detection rates by sensor era
   (2000-2008 / 2009-2014 / 2015-2023) from the pixel-season output.
5. Refinement effect: pass-1 vs final transition counts and the
   screening false-negative diagnostic (pass 2 on the frozen 5%
   sample of non-candidate pixels).
6. Characterization distributions (response anomaly A, drydown
   acceleration rho) by direction / era / broad region — reported as
   characterizations of detected transitions, never as criteria.
7. Event-region detection-share diagnostic (context for the event
   check; the check itself stands as run by events_v2.py).

Writes results/headlines_v2.txt and results/spei_strata_v2.csv.
"""
import os, glob, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
PROJ = os.path.dirname(V1)
RESULTS = os.path.join(V2, "results")
V1RESULTS = os.path.join(V1, "results")
L = []


def era_of(y):
    return "2000-2008" if y <= 2008 else ("2009-2014" if y <= 2014
                                          else "2015-2023")


def main():
    cs = pd.read_parquet(os.path.join(RESULTS, "county_seasons_v2.parquet"))
    bt = pd.read_parquet(os.path.join(V1RESULTS, "benchmark_table.parquet"))
    df = bt.merge(cs, on=["geoid", "year"], how="left")
    L.append(f"county-seasons: benchmark {len(bt)}, v2-joined "
             f"{df['detected_any'].notna().sum()}")
    # left-join misses = county-seasons with no v2 row = no detection
    for c in ["detected_any", "detected_d2w", "detected_w2d"]:
        df[c] = df[c].fillna(False).astype(bool)
    missing = bt[~bt["geoid"].isin(cs["geoid"])]["geoid"].unique()
    L.append(f"counties absent from v2 aggregation: {list(missing)}")

    # 1. coupled share
    conc = df[df["catalogue_sat_class"] == "concurrent"]
    L.append(f"\nCATALOGUE-CONCURRENT county-seasons: {len(conc)}")
    L.append(f"  with a v2 detection (either direction): "
             f"{conc['detected_any'].sum()} "
             f"({conc['detected_any'].mean():.3f})")
    L.append(f"  detected D2W: {conc['detected_d2w'].sum()}, "
             f"W2D: {conc['detected_w2d'].sum()}, "
             f"both: {(conc['detected_d2w'] & conc['detected_w2d']).sum()}")
    for cls in ["drought_only", "pluvial_only", "neither",
                "insufficient_data"]:
        sub = df[df["catalogue_sat_class"] == cls]
        if len(sub):
            L.append(f"  catalogue {cls}: n={len(sub)}, v2-detected "
                     f"{sub['detected_any'].sum()} "
                     f"({sub['detected_any'].mean():.3f})")

    # 2. SPEI stratified by v2 detection
    def v2class(r):
        if r["detected_d2w"] and r["detected_w2d"]:
            return "both"
        if r["detected_d2w"]:
            return "D2W only"
        if r["detected_w2d"]:
            return "W2D only"
        return "none"
    df["v2_class"] = df.apply(v2class, axis=1)
    spei_cols = [c for c in df.columns if c.startswith("spei_")]
    rows = []
    for cls, g in df.groupby("v2_class"):
        row = {"v2_class": cls, "n": len(g)}
        for c in spei_cols:
            row[c + "_conc_share"] = float((g[c] == "concurrent").mean())
        rows.append(row)
    st = pd.DataFrame(rows)
    L.append("\nSPEI concurrence share by v2 detection class "
             "(all county-seasons):")
    L.append(st.to_string(index=False))
    df["frac_any"] = np.maximum(df["frac_d2w"].fillna(0),
                                 df["frac_w2d"].fillna(0))
    df["frac_band"] = pd.cut(df["frac_any"],
                             [-0.001, 0.0, 0.10, 0.25, 0.50, 1.0],
                             labels=["0", "(0,.10]", "(.10,.25]",
                                     "(.25,.50]", ">.50"])
    rows = []
    for band, g in df.groupby("frac_band", observed=True):
        row = {"frac_band": str(band), "n": len(g)}
        for c in spei_cols:
            row[c + "_conc_share"] = float((g[c] == "concurrent").mean())
        rows.append(row)
    stb = pd.DataFrame(rows)
    stb.to_csv(os.path.join(RESULTS, "spei_strata_v2.csv"), index=False)
    L.append("\nSPEI concurrence share by v2 detected-area fraction "
             "band (all county-seasons):")
    L.append(stb.to_string(index=False))
    rows = []
    conc2 = conc.copy()
    conc2["v2_class"] = conc2.apply(v2class, axis=1)
    for cls, g in conc2.groupby("v2_class"):
        row = {"v2_class": cls, "n": len(g)}
        for c in spei_cols:
            row[c + "_conc_share"] = float((g[c] == "concurrent").mean())
        rows.append(row)
    L.append("\ncatalogue-concurrent only, by v2 class:")
    L.append(pd.DataFrame(rows).to_string(index=False))

    # 3. benchmark cross-tabs
    L.append("\nBENCHMARKS (county-season level):")
    L.append(f"  catalogue concurrent & v2 detected: "
             f"{((df['catalogue_sat_class'] == 'concurrent') & df['detected_any']).sum()}"
             f" / catalogue concurrent {len(conc)}")
    for c in spei_cols:
        both = ((df[c] == "concurrent") & df["detected_any"]).sum()
        only = ((df[c] == "concurrent") & ~df["detected_any"]).sum()
        L.append(f"  {c} concurrent: {both + only}; also v2-detected "
                 f"{both} ({both / (both + only):.3f})")
    if "dfaa_call" in df:
        for call in ["DTF", "FTD"]:
            sub = df[df["dfaa_call"] == call]
            if len(sub):
                want = "detected_d2w" if call == "DTF" else "detected_w2d"
                L.append(f"  LDFAI {call}: n={len(sub)}; v2 same-direction"
                         f" county detection {(sub[want]).sum()} "
                         f"({(sub[want]).mean():.3f})")

    # 4. era split (pixel seasons)
    ps = pd.concat([pd.read_parquet(f) for f in glob.glob(
        os.path.join(RESULTS, "pixel_seasons_v2_r*.parquet"))
        if re.fullmatch(r"pixel_seasons_v2_r\d+_c\d+\.parquet",
                        os.path.basename(f))], ignore_index=True)
    ps["era"] = ps["year"].map(era_of)
    L.append("\nERA SPLIT (pixel-seasons):")
    for era, g in ps.groupby("era"):
        det = g["det_d2w"] | g["det_w2d"]
        L.append(f"  {era}: n={len(g)}, detected either direction "
                 f"{det.mean():.4f} (D2W {g['det_d2w'].mean():.4f}, "
                 f"W2D {g['det_w2d'].mean():.4f}); mean transitions "
                 f"{(g['n_tr_d2w'] + g['n_tr_w2d']).mean():.3f}")

    # 5. refinement effect
    t1 = pd.concat([pd.read_parquet(f) for f in glob.glob(
        os.path.join(RESULTS, "transitions_v2pass1_r*.parquet"))],
        ignore_index=True)
    t2 = pd.concat([pd.read_parquet(f) for f in glob.glob(
        os.path.join(RESULTS, "transitions_v2_r*.parquet"))
        if re.fullmatch(r"transitions_v2_r\d+_c\d+\.parquet",
                        os.path.basename(f))], ignore_index=True)
    L.append("\nREFINEMENT (pass 1 -> pass 2):")
    L.append(f"  pass-1 transitions: {len(t1)}; final transitions: "
             f"{len(t2)}")
    shifts = []
    matched = 0
    for (r, c, k), g1 in t1.groupby(["row", "col", "kind"]):
        cand = t2[(t2["row"] == r) & (t2["col"] == c)
                  & (t2["kind"] == k)]
        if not len(cand):
            continue
        b = pd.to_datetime(cand["mid_date"]).values
        for x in pd.to_datetime(g1["mid_date"]).values:
            d = np.min(np.abs((b - x).astype("timedelta64[D]")
                              .astype(int)))
            if d <= 45:  # matched within a season-scale window only
                shifts.append(d)
                matched += 1
    shifts = np.array(shifts) if shifts else np.array([np.nan])
    L.append(f"  pass-1 transitions matched by a pass-2 transition "
             f"within +/-45 days: {matched} "
             f"({matched / max(len(t1), 1):.3f}); |timing shift| days: "
             f"median {np.nanmedian(shifts):.0f}, "
             f"p90 {np.nanquantile(shifts, .9):.0f}")
    scr_files = glob.glob(os.path.join(
        RESULTS, "transitions_v2screen_r*.parquet"))
    if scr_files:
        ts = pd.concat([pd.read_parquet(f) for f in scr_files],
                       ignore_index=True)
        n_screen_px = ps[ps["pass2_run"] == 2][["row", "col"]] \
            .drop_duplicates().shape[0]
        n_with = ts[["row", "col"]].drop_duplicates().shape[0] \
            if len(ts) else 0
        L.append(f"  screening FN diagnostic: {n_screen_px} sampled "
                 f"non-candidate pixels; {n_with} of them yielded a "
                 f"pass-2 transition ({len(ts)} transitions) — the "
                 f"screening rule's measured miss rate on the sample")

    # 6. characterization distributions
    if len(t2):
        t2["era"] = t2["year"].map(era_of)
        L.append("\nCHARACTERIZATION (detected transitions only):")
        for k, col in [("D2W", "char_A"), ("W2D", "char_rho")]:
            sub = t2[t2["kind"] == k][col]
            sub = sub[np.isfinite(sub)]
            if len(sub):
                q = np.quantile(sub, [.1, .25, .5, .75, .9])
                L.append(f"  {k} {col}: n={len(sub)}, quantiles "
                         f"10/25/50/75/90 = {np.round(q, 3)}")
        for era, g in t2.groupby("era"):
            L.append(f"  era {era}: transitions {len(g)} "
                     f"(D2W {(g['kind'] == 'D2W').sum()}, "
                     f"W2D {(g['kind'] == 'W2D').sum()})")

    # 7. event-region detection-share diagnostic
    frame = pd.read_parquet(os.path.join(PROJ, "..", "data",
                                         "frame_counties.parquet"))
    sof = dict(zip(frame["geoid"], frame["statefp"].astype(str)
                   .str.zfill(2)))
    FIPS = {"TX": "48", "OK": "40", "LA": "22", "VT": "50", "IA": "19",
            "IL": "17", "IN": "18", "MO": "29", "KS": "20", "NE": "31",
            "MT": "30", "ND": "38", "SD": "46", "WA": "53", "OR": "41"}
    EV = [("T1", ["TX", "OK"], 2015, "detected_d2w"),
          ("T2", ["TX"], 2017, "detected_d2w"),
          ("T3", ["LA"], 2016, "detected_d2w"),
          ("T4", ["VT"], 2023, "detected_d2w"),
          ("T5", ["IA", "IL", "IN", "MO", "KS", "NE"], 2012,
           "detected_w2d"),
          ("T6", ["MT", "ND", "SD"], 2017, "detected_w2d"),
          ("T7", ["WA", "OR"], 2021, "detected_w2d")]
    L.append("\nevent-region county detection share (event year vs "
             "mean of other years; diagnostic, not the check):")
    for eid, states, yr, col in EV:
        fips = {FIPS[s] for s in states}
        counties = [g for g, sf in sof.items() if sf in fips]
        sub = df[df["geoid"].isin(counties)]
        ev = sub[sub["year"] == yr][col].mean()
        ot = sub[sub["year"] != yr][col].mean()
        L.append(f"  {eid} {yr}: {ev:.3f} vs {ot:.3f} "
                 f"(ratio {ev / ot if ot > 0 else float('nan'):.2f})")

    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(RESULTS, "headlines_v2.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
