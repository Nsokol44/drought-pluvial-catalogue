#!/usr/bin/env python
"""06_damage.py - Stage 4: the pre-declared damage comparison.

Joins every satellite-catalogue county-season to crop-insurance
cause-of-loss records and flood-insurance claims, and runs exactly the
comparison declared in DESIGN_MEMO.md / DESIGN_DECISIONS #9:

  Outcomes (per county-season, crop year = season year):
    - loss cost, all causes   = total indemnity / total liability
    - loss cost, drought-cause bucket (drought, heat, failure of irrigation
      supply, drought deviation)
    - loss cost, moisture-cause bucket (excess moisture/precipitation/rain,
      flood, cold wet weather)
    - NFIP paid claims (2019 dollars) and claim counts, where the on-disk
      NFIP county record covers the county-year (Aid project frame:
      802 counties, 2001-2019) - coverage reported, not assumed.
  Liability denominators come from the Summary of Business coverage file,
  not from the cause-of-loss file (whose liability is indemnified policies
  only). County-seasons with no liability on the books have no loss cost and
  drop out of the loss-cost outcomes (counted and reported).

  Estimators, exactly as declared: raw group summaries (n, mean, median) and
  a county fixed-effects contrast (within-county demeaning, 'neither' as the
  reference class), standard errors from the demeaned regression. No other
  outcome cuts.

Inputs : data/county_season_classes.parquet,
         ~/workspace/compound-triggers/data/processed/colsom_records.parquet,
         ~/workspace/compound-triggers/data/processed/sobcov_records.parquet,
         ~/workspace/compound-triggers/results/cause_bucket_map.csv,
         ~/workspace/papers-finish/severe-weather-economic-disruption/data/processed/nfip_county_quarter.parquet
Outputs: data/county_year_damage.parquet, data/damage_comparison.txt,
         data/damage_comparison_groups.csv
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CT = os.path.expanduser("~/workspace/compound-triggers")
AID = os.path.expanduser("~/workspace/papers-finish/severe-weather-economic-disruption")


def fe_contrast(df, outcome, class_col="sat_class"):
    """County fixed-effects (within) OLS of outcome on class dummies,
    'neither' reference. Returns coefficients and SEs."""
    d = df[[ "geoid", class_col, outcome]].dropna().copy()
    d = d[d[class_col].isin(["concurrent", "drought_only", "pluvial_only", "neither"])]
    for c in ["concurrent", "drought_only", "pluvial_only"]:
        d[c] = (d[class_col] == c).astype(float)
    cols = ["concurrent", "drought_only", "pluvial_only", outcome]
    dm = d.groupby("geoid")[cols].transform(lambda s: s - s.mean())
    X = dm[["concurrent", "drought_only", "pluvial_only"]].to_numpy()
    y = dm[outcome].to_numpy()
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    dof = max(n - k - d["geoid"].nunique(), 1)
    s2 = (resid @ resid) / dof
    se = np.sqrt(np.diag(XtX_inv) * s2)
    return {c: (float(b), float(s)) for c, b, s in zip(["concurrent", "drought_only", "pluvial_only"], beta, se)}, len(d)


def main():
    classes = pd.read_parquet(os.path.join(DATA, "county_season_classes.parquet"))
    classes = classes[["geoid", "year", "sat_class"]]

    bmap = pd.read_csv(os.path.join(CT, "results", "cause_bucket_map.csv"))
    code2bucket = dict(zip(bmap["cause_code"], bmap["bucket"]))

    col = pd.read_parquet(os.path.join(CT, "data", "processed", "colsom_records.parquet"),
                          columns=["year", "fips", "cause_code", "indemnity"])
    col = col[(col["year"] >= 2000) & (col["year"] <= 2023)].copy()
    col["geoid"] = col["fips"].astype(str).str.zfill(5)
    col["bucket"] = col["cause_code"].map(code2bucket).fillna("other")
    ind = (col.groupby(["geoid", "year", "bucket"])["indemnity"].sum().unstack(fill_value=0)
              .rename(columns={"drought_heat": "ind_drought", "moisture": "ind_moisture",
                               "other": "ind_other"}))
    ind["ind_total"] = ind.sum(axis=1)
    ind = ind.reset_index()

    sob = pd.read_parquet(os.path.join(CT, "data", "processed", "sobcov_records.parquet"),
                          columns=["year", "fips", "liability"])
    sob = sob[(sob["year"] >= 2000) & (sob["year"] <= 2023)].copy()
    sob["geoid"] = sob["fips"].astype(str).str.zfill(5)
    liab = sob.groupby(["geoid", "year"])["liability"].sum().rename("liability_total").reset_index()

    dmg = liab.merge(ind, on=["geoid", "year"], how="left")
    for c in ["ind_drought", "ind_moisture", "ind_other", "ind_total"]:
        dmg[c] = dmg[c].fillna(0.0)
    ok = dmg["liability_total"] > 0
    dmg.loc[ok, "lc_total"] = dmg.loc[ok, "ind_total"] / dmg.loc[ok, "liability_total"]
    dmg.loc[ok, "lc_drought"] = dmg.loc[ok, "ind_drought"] / dmg.loc[ok, "liability_total"]
    dmg.loc[ok, "lc_moisture"] = dmg.loc[ok, "ind_moisture"] / dmg.loc[ok, "liability_total"]

    nfip = pd.read_parquet(os.path.join(AID, "data", "processed", "nfip_county_quarter.parquet"))
    nfip_y = (nfip.groupby(["GEOID", "year"])[["nfip19", "nfip_n"]].sum()
                  .rename(columns={"nfip19": "nfip_paid19", "nfip_n": "nfip_claims"})
                  .reset_index().rename(columns={"GEOID": "geoid"}))
    dmg = dmg.merge(nfip_y, on=["geoid", "year"], how="left")
    dmg.to_parquet(os.path.join(DATA, "county_year_damage.parquet"), index=False)

    panel = classes.merge(dmg, on=["geoid", "year"], how="left")
    panel = panel[panel["sat_class"] != "insufficient_data"]
    n_seasons = len(panel)
    n_with_book = int(panel["lc_total"].notna().sum())
    n_with_nfip = int(panel["nfip_paid19"].notna().sum())
    lines = [f"county-seasons classed (satellite): {n_seasons}",
             f"with a crop-insurance book (loss costs defined): {n_with_book}",
             f"with NFIP county-year coverage on disk: {n_with_nfip}", ""]

    outcomes = [("lc_total", "Loss cost, all causes"),
                ("lc_drought", "Loss cost, drought-cause bucket"),
                ("lc_moisture", "Loss cost, moisture-cause bucket"),
                ("nfip_paid19", "NFIP paid claims (2019 $)"),
                ("nfip_claims", "NFIP claim count")]
    grows = []
    for col_name, label in outcomes:
        lines.append(f"== {label} ==")
        g = panel.groupby("sat_class")[col_name].agg(["count", "mean", "median"])
        lines.append(g.to_string())
        for cls in ["concurrent", "drought_only", "pluvial_only", "neither"]:
            if cls in g.index:
                grows.append({"outcome": col_name, "class": cls,
                              "n": int(g.loc[cls, "count"]),
                              "mean": float(g.loc[cls, "mean"]),
                              "median": float(g.loc[cls, "median"])})
        fe, n = fe_contrast(panel, col_name)
        lines.append(f"county fixed-effects contrasts vs 'neither' (n={n} county-seasons):")
        for c, (b, s) in fe.items():
            lines.append(f"  {c}: {b:+.5f} (SE {s:.5f})")
        lines.append("")
    pd.DataFrame(grows).to_csv(os.path.join(DATA, "damage_comparison_groups.csv"), index=False)
    txt = "\n".join(lines)
    with open(os.path.join(DATA, "damage_comparison.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
