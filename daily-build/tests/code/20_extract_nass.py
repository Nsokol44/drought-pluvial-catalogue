#!/usr/bin/env python
"""20_extract_nass.py - extract Phase 2 outcomes + irrigation from
the NASS QuickStats bulk files (downloaded AFTER the yields
pre-registration was sealed, 2026-12-16 17:38 UTC).

From qs.crops.txt.gz: county-level CORN, GRAIN and SOYBEANS yield
rows (BU / ACRE), 2000-2023 -> results/nass_yields.parquet.
From qs.census2017.txt.gz: county harvested cropland acres and
irrigated harvested cropland acres -> results/census_irrigation_2017
.parquet with the irrigation fraction.  The exact census short_desc
strings chosen are printed and logged (covariate construction detail,
fixed here before any yield model is fit).
"""
import gzip, io, os, re, sys
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(TESTS, "results")
DATA = os.path.join(TESTS, "data", "nass")

YIELD_DESCS = {
    "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE": "corn",
    "SOYBEANS - YIELD, MEASURED IN BU / ACRE": "soy",
}


def stream_filter(path, keep):
    """keep: function of a row dict -> bool.  Streams the TSV."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ix = {c: i for i, c in enumerate(header)}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(header):
                continue
            row = {c: parts[i] for c, i in ix.items()}
            if keep(row):
                rows.append(row)
    return pd.DataFrame(rows), ix


def main():
    # ---- yields ----
    def keep_yield(r):
        return (r["SHORT_DESC"] in YIELD_DESCS
                and r["AGG_LEVEL_DESC"] == "COUNTY"
                and r["YEAR"].isdigit()
                and 2000 <= int(r["YEAR"]) <= 2023)
    y, _ = stream_filter(os.path.join(DATA, "qs.crops.txt.gz"), keep_yield)
    print("yield rows raw:", len(y))
    y["crop"] = y["SHORT_DESC"].map(YIELD_DESCS)
    y["YEAR"] = y["YEAR"].astype(int)
    y["geoid"] = (y["STATE_FIPS_CODE"].str.zfill(2)
                  + y["COUNTY_CODE"].str.zfill(3))
    y["value_num"] = pd.to_numeric(
        y["VALUE"].str.replace(",", "", regex=False), errors="coerce")
    y = y.dropna(subset=["value_num"])
    y = y[(y.value_num > 0)]
    # one row per county-crop-year (survey only; drop any duplicates
    # by keeping the first - bulk files carry one published value)
    y = y.rename(columns={"YEAR": "year"})
    y = y.drop_duplicates(subset=["geoid", "crop", "year"], keep="first")
    out = y[["geoid", "crop", "year", "value_num"]].rename(
        columns={"value_num": "yield_bu_acre"})
    out.to_parquet(os.path.join(RES, "nass_yields.parquet"))
    print(out.groupby("crop")["year"].agg(["count", "min", "max"]))
    print("counties:", out.geoid.nunique())

    # ---- irrigation (2017 census) ----
    # Registered definition: irrigated harvested cropland acres /
    # harvested cropland acres, county, TOTAL domain.  Exact Census
    # items (verified in the file 2026-12-16):
    #   AG LAND, CROPLAND, HARVESTED, IRRIGATED - ACRES
    #   AG LAND, CROPLAND, HARVESTED - ACRES
    IRR = {"AG LAND, CROPLAND, HARVESTED, IRRIGATED - ACRES": "irr_acres",
           "AG LAND, CROPLAND, HARVESTED - ACRES": "harv_acres"}

    def keep_census(r):
        return (r["AGG_LEVEL_DESC"] == "COUNTY"
                and r["SHORT_DESC"] in IRR
                and r["DOMAIN_DESC"] == "TOTAL")
    c, _ = stream_filter(os.path.join(DATA, "qs.census2017.txt.gz"),
                         keep_census)
    c["kind"] = c["SHORT_DESC"].map(IRR)
    c["geoid"] = (c["STATE_FIPS_CODE"].str.zfill(2)
                  + c["COUNTY_CODE"].str.zfill(3))
    c["value_num"] = pd.to_numeric(
        c["VALUE"].str.replace(",", "", regex=False), errors="coerce")
    piv = c.pivot_table(index="geoid", columns="kind",
                        values="value_num", aggfunc="first")
    piv["irr_frac"] = piv["irr_acres"] / piv["harv_acres"]
    piv = piv.reset_index()
    piv.to_parquet(os.path.join(RES, "census_irrigation_2017.parquet"))
    print("irrigation counties:", len(piv),
          "| finite fraction:", piv.irr_frac.notna().sum())
    print(piv.irr_frac.describe().loc[["min", "50%", "max"]])


if __name__ == "__main__":
    main()
