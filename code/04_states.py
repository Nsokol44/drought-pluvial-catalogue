#!/usr/bin/env python
"""04_states.py - Stage 1: county monthly states.

Assembles the county-month signal table from the three pulled products plus
the on-disk SPEI series, computes each signal's percentile within the
county's own history for the same calendar month, and classes each month
under the satellite rule and the SPEI rule (DESIGN_DECISIONS #5, #8).

Inputs : data/county_month/cci_sm_YYYY.parquet, chirps_YYYY.parquet,
         gsw_YYYY.parquet (2000-2021),
         ~/workspace/compound-triggers/data/processed/county_spei_monthly.parquet
Output : data/county_month_states.parquet
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CM = os.path.join(DATA, "county_month")
YEARS = range(2000, 2024)


def wide_to_long(pattern, prefix, years, value_name, extra=None):
    frames = []
    for y in years:
        p = os.path.join(CM, pattern.format(y=y))
        if not os.path.exists(p):
            print(f"missing {p}"); continue
        d = pd.read_parquet(p)
        cols = {f"{prefix}_{m:02d}": m for m in range(1, 13) if f"{prefix}_{m:02d}" in d.columns}
        part = d[["geoid"] + list(cols)].melt(id_vars="geoid", var_name="mc", value_name=value_name)
        part["month"] = part["mc"].map(cols); part["year"] = y
        part = part.drop(columns="mc")
        if extra:
            for eprefix, ename in extra:
                ecols = {f"{eprefix}_{m:02d}": m for m in range(1, 13) if f"{eprefix}_{m:02d}" in d.columns}
                ep = d[["geoid"] + list(ecols)].melt(id_vars="geoid", var_name="mc", value_name=ename)
                ep["month"] = ep["mc"].map(ecols); ep["year"] = y
                part = part.merge(ep.drop(columns="mc"), on=["geoid", "year", "month"], how="left")
        frames.append(part)
    if not frames:
        cols = ["geoid", "year", "month", value_name] + ([e for _, e in extra] if extra else [])
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


def own_history_pct(df, col, out):
    """Percentile of each value within (geoid, calendar month) history:
    (n below + 0.5 * n equal) / n valid."""
    def pct_of(s):
        v = s.to_numpy(dtype=float)
        valid = np.isfinite(v)
        res = np.full(len(v), np.nan)
        if valid.sum() == 0:
            return pd.Series(res, index=s.index)
        hv = v[valid]
        below = (hv[None, :] < v[:, None]).sum(axis=1)
        equal = (hv[None, :] == v[:, None]).sum(axis=1)
        res = (below + 0.5 * equal) / len(hv)
        res[~valid] = np.nan
        return pd.Series(res, index=s.index)
    df[out] = df.groupby(["geoid", "month"], group_keys=False)[col].apply(pct_of)
    return df


def main():
    sm = wide_to_long("cci_sm_{y}.parquet", "sm", YEARS, "sm")
    pr = wide_to_long("chirps_{y}.parquet", "precip", YEARS, "precip")
    gw = wide_to_long("gsw_{y}.parquet", "water_frac", range(2000, 2022), "water_frac",
                      extra=[("obs_frac", "obs_frac")])
    df = sm.merge(pr, on=["geoid", "year", "month"], how="outer")
    df = df.merge(gw, on=["geoid", "year", "month"], how="left")

    spei = pd.read_parquet(os.path.expanduser(
        "~/workspace/compound-triggers/data/processed/county_spei_monthly.parquet"))
    spei = spei[(spei["year"] >= 2000) & (spei["year"] <= 2023)].copy()
    spei["geoid"] = spei["fips"].astype(str).str.zfill(5)
    spei = spei.rename(columns={"spei03_v210": "spei3", "spei01_v210": "spei1",
                                "spei06_v210": "spei6"})
    keep = ["geoid", "year", "month", "spei1", "spei3", "spei6"]
    have = [c for c in keep if c in spei.columns]
    df = df.merge(spei[have], on=["geoid", "year", "month"], how="left")
    df = df.sort_values(["geoid", "year", "month"]).reset_index(drop=True)

    # standing water: value counts only where at least half the county observed
    df.loc[df["obs_frac"] < 0.5, "water_frac"] = np.nan

    # water usability per county (DESIGN_DECISIONS #5): water present in >=60
    # of the 154 season months 2000-2021 with adequate observation
    season = df[(df["month"] >= 4) & (df["month"] <= 10) & (df["year"] <= 2021)]
    present = season.assign(p=(season["water_frac"] > 0)).groupby("geoid")["p"].sum()
    usable = set(present[present >= 60].index)
    df["water_usable"] = df["geoid"].isin(usable)
    print(f"counties with usable water history: {len(usable)} / {df['geoid'].nunique()}")

    df = own_history_pct(df, "sm", "sm_pct")
    df = own_history_pct(df, "precip", "precip_pct")
    df = own_history_pct(df, "water_frac", "water_pct")

    # satellite monthly states (DESIGN_DECISIONS #5)
    wet_leg = (df["precip_pct"] >= 0.60) | ((df["water_usable"]) & (df["water_pct"] >= 0.80))
    df["sat_drought"] = (df["sm_pct"] <= 0.20) & (df["precip_pct"] <= 0.40)
    df["sat_pluvial"] = (df["sm_pct"] >= 0.80) & wet_leg
    # SPEI monthly states (DESIGN_DECISIONS #8)
    df["spei_drought"] = df["spei3"] <= -1.0
    df["spei_pluvial"] = df["spei3"] >= 1.0

    out = os.path.join(DATA, "county_month_states.parquet")
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {df.shape}")
    print("satellite drought months:", int(df["sat_drought"].sum()),
          "| pluvial months:", int(df["sat_pluvial"].sum()))
    print("spei drought months:", int(df["spei_drought"].sum()),
          "| pluvial months:", int(df["spei_pluvial"].sum()))


if __name__ == "__main__":
    main()
