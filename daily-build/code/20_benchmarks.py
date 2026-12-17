#!/usr/bin/env python
"""20_benchmarks.py - Phase 3 benchmark comparison inputs (2026-12-15).

Builds, for all 74,616 county-seasons (3,109 counties x 2000-2023, Apr-Oct):
  1. DFAA index (Wu/Shan family) from CHIRPS county monthly precipitation
     already on disk in data/county_month_states.parquet (column `precip`,
     the same series aggregated in data/county_month/chirps_*.parquet).
     LDFAI (Wu et al. 2006, as restated in Bai et al. 2023, Front. Earth Sci.
     10.3389/feart.2023.1203603, and Shan et al. 2018 lineage sources):
       LDFAI = (R78 - R56) * (|R56| + |R78|) * 1.8^(-|R56 + R78|)
       R56 = standardized May+June precipitation, R78 = standardized
       July+August precipitation (2-month totals, standardized per county
       over 2000-2023 as (P - mean)/sd, the standardized-precipitation form
       in the published restatements). LDFAI > 1 = drought-to-flood (DTF);
       LDFAI < -1 = flood-to-drought (FTD); otherwise none.
     Also SDFAI for consecutive month pairs within Apr-Oct, SPI-1-style
     monthly standardized precipitation:
       SDFAI = (Rj - Ri) * (|Ri| + |Rj|) * 3.2^(-|Ri + Rj|), j = i+1
     reported as the within-season pair of maximum |SDFAI| (extra columns).
  2. Matched-scale SPEI season classes, replicating code/12_spei_sensitivity.py
     season_frame() exactly for the SPEI leg: months Apr-Oct, a month is
     drought if SPEI <= -thr, pluvial if SPEI >= +thr; a season is
     insufficient_data when fewer than 5 of its months are observed;
     concurrent when both a drought month and a pluvial month occur.
     Settings: SPEI-1 +/-0.84, SPEI-3 +/-0.84, SPEI-3 +/-1.0, SPEI-6 +/-0.84.
  3. Alignment with the catalogue sat_class from
     data/county_season_classes.parquet.

Outputs: results/benchmark_dfaa.parquet, results/benchmark_spei_classes.parquet,
         results/benchmark_table.parquet; prints verification counts.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # drought-pluvial/
BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(BUILD, "results")
os.makedirs(RES, exist_ok=True)
CATS = ["concurrent", "drought_only", "pluvial_only", "neither"]

def spei_classes(ms, col, thr):
    s = ms[ms["month"].isin(range(4, 11))]
    obs = s[col].notna()
    d = np.where(obs, s[col] <= -thr, np.nan)
    p = np.where(obs, s[col] >= thr, np.nan)
    t = pd.DataFrame({"geoid": s["geoid"].to_numpy(), "year": s["year"].to_numpy(),
                      "d": d, "p": p, "o": obs.astype(float).to_numpy()})
    g = t.groupby(["geoid", "year"]).agg(nd=("d", "sum"), np_=("p", "sum"), no=("o", "sum")).reset_index()
    out = np.full(len(g), "insufficient_data", dtype=object)
    ok = g["no"].to_numpy() >= 5
    nd, npl = g["nd"].to_numpy(), g["np_"].to_numpy()
    out[ok & (nd > 0) & (npl > 0)] = "concurrent"
    out[ok & (nd > 0) & (npl == 0)] = "drought_only"
    out[ok & (nd == 0) & (npl > 0)] = "pluvial_only"
    out[ok & (nd == 0) & (npl == 0)] = "neither"
    g["cls"] = out
    return g[["geoid", "year", "cls"]]

def main():
    ms = pd.read_parquet(os.path.join(DATA, "county_month_states.parquet"))
    csc = pd.read_parquet(os.path.join(DATA, "county_season_classes.parquet"),
                          columns=["geoid", "year", "sat_class", "spei_class"])
    assert len(csc) == 74616, len(csc)
    frame = csc[["geoid", "year"]].copy()

    # ---- SPEI classes ----
    settings = {"spei1_thr0p84": ("spei1", 0.84), "spei3_thr0p84": ("spei3", 0.84),
                "spei3_thr1p0": ("spei3", 1.0), "spei6_thr0p84": ("spei6", 0.84)}
    spei_out = frame.copy()
    for name, (col, thr) in settings.items():
        c = spei_classes(ms, col, thr).rename(columns={"cls": f"spei_class_{name}"})
        spei_out = spei_out.merge(c, on=["geoid", "year"], how="left", validate="one_to_one")
    assert len(spei_out) == 74616
    spei_out.to_parquet(os.path.join(RES, "benchmark_spei_classes.parquet"), index=False)

    # verification vs on-disk catalogue SPEI-3 +/-1.0 class
    chk = spei_out.merge(csc, on=["geoid", "year"], validate="one_to_one")
    agree_class = int((chk["spei_class_spei3_thr1p0"] == chk["spei_class"]).sum())
    print(f"SPEI-3 +/-1.0 class matches county_season_classes.spei_class: {agree_class}/74616")
    joint = chk[(chk["sat_class"] != "insufficient_data") & (chk["spei_class_spei3_thr1p0"] != "insufficient_data")]
    sat_c = joint["sat_class"] == "concurrent"; sp_c = joint["spei_class_spei3_thr1p0"] == "concurrent"
    print(f"joint classifiable: {len(joint)}")
    print(f"both concurrent: {int((sat_c & sp_c).sum())} (expect 4406)")
    print(f"satellite only: {int((sat_c & ~sp_c).sum())} (expect 13134)")
    print(f"SPEI only: {int((~sat_c & sp_c).sum())} (expect 6187)")
    print(f"neither concurrent: {int((~sat_c & ~sp_c).sum())} (expect 46223)")

    # ---- DFAA from CHIRPS monthly precipitation (county_month_states.precip) ----
    piv = ms.pivot_table(index=["geoid", "year"], columns="month", values="precip")
    piv.columns = [f"p{m:02d}" for m in piv.columns]
    piv = piv.reset_index()
    # monthly standardized precipitation per county-calendar-month (2000-2023)
    long = ms[["geoid", "year", "month", "precip"]].copy()
    stats = long.groupby(["geoid", "month"])["precip"].agg(["mean", "std"]).reset_index()
    long = long.merge(stats, on=["geoid", "month"])
    long["R"] = (long["precip"] - long["mean"]) / long["std"]
    Rp = long.pivot_table(index=["geoid", "year"], columns="month", values="R")
    # 2-month block totals standardized per county over years
    piv["tot56"] = piv["p05"] + piv["p06"]; piv["tot78"] = piv["p07"] + piv["p08"]
    for tot, out in [("tot56", "R56"), ("tot78", "R78")]:
        st = piv.groupby("geoid")[tot].agg(["mean", "std"]).rename(columns={"mean": "m", "std": "s"})
        piv = piv.merge(st, on="geoid")
        piv[out] = (piv[tot] - piv["m"]) / piv["s"]
        piv = piv.drop(columns=["m", "s"])
    piv["dfaa_value"] = ((piv["R78"] - piv["R56"]) * (piv["R56"].abs() + piv["R78"].abs())
                         * np.power(1.8, -(piv["R56"] + piv["R78"]).abs()))
    # SDFAI month pairs Apr->May ... Sep->Oct on monthly R (SPI-1 form)
    sdf_cols = []
    for i in range(4, 10):
        ri, rj = Rp[i].to_numpy(), Rp[i + 1].to_numpy()
        v = (rj - ri) * (np.abs(ri) + np.abs(rj)) * np.power(3.2, -np.abs(ri + rj))
        sdf_cols.append(v)
    S = np.column_stack(sdf_cols)  # aligned to Rp index order
    sdf = pd.DataFrame({"geoid": Rp.index.get_level_values(0), "year": Rp.index.get_level_values(1)})
    sdf["sdfai_max_abs"] = np.nanmax(np.abs(S), axis=1)
    k = np.nanargmax(np.abs(S), axis=1)
    sdf["sdfai_value_at_max"] = S[np.arange(len(S)), k]
    sdf["sdfai_pair"] = [f"{m}->{m+1}" for m in (np.array(range(4, 10)))[k]]

    dfaa = piv[["geoid", "year", "dfaa_value", "R56", "R78"]].merge(sdf, on=["geoid", "year"], how="left")
    dfaa = dfaa.rename(columns={"R56": "dfaa_R56", "R78": "dfaa_R78"})
    dfaa["dfaa_call"] = np.where(dfaa["dfaa_value"] > 1, "drought_to_flood",
                          np.where(dfaa["dfaa_value"] < -1, "flood_to_drought", "none"))
    dfaa["direction"] = np.where(dfaa["dfaa_value"] > 1, "D2F",
                          np.where(dfaa["dfaa_value"] < -1, "F2D", "none"))
    dfaa = frame.merge(dfaa, on=["geoid", "year"], how="left", validate="one_to_one")
    assert len(dfaa) == 74616
    dfaa.to_parquet(os.path.join(RES, "benchmark_dfaa.parquet"), index=False)
    print("DFAA call counts:", dfaa["dfaa_call"].value_counts().to_dict())
    print("DFAA NaN values:", int(dfaa["dfaa_value"].isna().sum()))

    # ---- aligned table ----
    tab = csc[["geoid", "year", "sat_class"]].rename(columns={"sat_class": "catalogue_sat_class"})
    tab = tab.merge(spei_out.drop(columns=[]), on=["geoid", "year"], validate="one_to_one")
    tab = tab.merge(dfaa[["geoid", "year", "dfaa_value", "dfaa_call", "direction"]],
                    on=["geoid", "year"], validate="one_to_one")
    assert len(tab) == 74616, len(tab)
    tab.to_parquet(os.path.join(RES, "benchmark_table.parquet"), index=False)
    print("benchmark_table rows:", len(tab))
    for c in [x for x in tab.columns if x.startswith("spei_class_")]:
        print(c, (tab[c] == "concurrent").sum(), "concurrent;", tab[c].value_counts().to_dict())

if __name__ == "__main__":
    main()
