#!/usr/bin/env python
"""05_catalogue.py - Stages 2 and 3: event catalogues and their agreement.

Stage 2: a county growing season (April-October) is a concurrent
drought-pluvial event when at least one month crosses the drought threshold
and at least one month crosses the pluvial threshold in the same season, in
either order (DESIGN_MEMO.md; DESIGN_DECISIONS #7). Every county-season is
classed concurrent / drought_only / pluvial_only / neither /
insufficient_data (fewer than 5 of 7 season months observed in that system).

Stage 3: the same catalogue is built from the on-disk SPEI series
(SPEI-3 <= -1 drought, >= +1 pluvial; DESIGN_DECISIONS #8) and agreement is
tabulated: overall class agreement, Cohen's kappa, concurrent-specific
agreement, by year and by Census division, plus county-level map data and
the agreement figure.

Outputs: data/county_season_classes.parquet,
         data/event_catalogue_satellite.parquet,
         data/event_catalogue_spei.parquet,
         data/agreement_tables.csv, data/agreement_map_counties.parquet,
         figures/agreement_map.png / .pdf
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
SEASON = list(range(4, 11))  # April-October

DIV = {}  # state FIPS -> Census division
for states, name in [
    ("09 23 25 33 44 50", "New England"), ("34 36 42", "Middle Atlantic"),
    ("17 18 26 39 55", "East North Central"), ("19 20 27 29 31 38 46", "West North Central"),
    ("10 11 12 13 24 37 45 51 54", "South Atlantic"), ("01 21 28 47", "East South Central"),
    ("05 22 40 48", "West South Central"), ("04 08 16 30 32 35 49 56", "Mountain"),
    ("02 06 15 41 53", "Pacific")]:
    for s in states.split():
        DIV[s] = name


def season_classes(df, dcol, pcol, prefix):
    """df: county-month states. Returns one row per county-season."""
    s = df[df["month"].isin(SEASON)].copy()
    g = s.groupby(["geoid", "year"])
    rows = []
    for (geoid, year), x in g:
        dmonths = sorted(x.loc[x[dcol] == True, "month"].tolist())
        pmonths = sorted(x.loc[x[pcol] == True, "month"].tolist())
        n_obs = int(x[dcol].notna().sum())  # flag columns are NaN where unobserved
        if n_obs < 5:
            cls = "insufficient_data"
        elif dmonths and pmonths:
            cls = "concurrent"
        elif dmonths:
            cls = "drought_only"
        elif pmonths:
            cls = "pluvial_only"
        else:
            cls = "neither"
        rec = {"geoid": geoid, "year": int(year), f"{prefix}_class": cls,
               f"{prefix}_n_drought_months": len(dmonths),
               f"{prefix}_n_pluvial_months": len(pmonths),
               f"{prefix}_drought_months": ",".join(map(str, dmonths)),
               f"{prefix}_pluvial_months": ",".join(map(str, pmonths)),
               f"{prefix}_n_obs_months": n_obs}
        if cls == "concurrent":
            fd, fp = dmonths[0], pmonths[0]
            rec[f"{prefix}_first_drought_month"] = fd
            rec[f"{prefix}_first_pluvial_month"] = fp
            rec[f"{prefix}_order"] = ("drought_first" if fd < fp else
                                      "pluvial_first" if fp < fd else "same_month")
            rec[f"{prefix}_gap_months"] = abs(fp - fd)
            rec[f"{prefix}_whiplash"] = bool(abs(fp - fd) <= 1)
        rows.append(rec)
    return pd.DataFrame(rows)


def kappa(tab):
    tab = tab.to_numpy(dtype=float)
    n = tab.sum()
    po = np.trace(tab) / n
    pe = (tab.sum(axis=1) * tab.sum(axis=0)).sum() / n**2
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def main():
    df = pd.read_parquet(os.path.join(DATA, "county_month_states.parquet"))
    # monthly boolean columns with NaN where the signal is missing: drought and
    # pluvial flags are only meaningful where both legs are observed.
    df["sat_d"] = np.where(df["sm_pct"].notna() & df["precip_pct"].notna(),
                           df["sat_drought"], np.nan)
    df["sat_p"] = np.where(df["sm_pct"].notna() & df["precip_pct"].notna(),
                           df["sat_pluvial"], np.nan)
    df["spei_d"] = np.where(df["spei3"].notna(), df["spei_drought"], np.nan)
    df["spei_p"] = np.where(df["spei3"].notna(), df["spei_pluvial"], np.nan)

    sat = season_classes(df, "sat_d", "sat_p", "sat")
    spei = season_classes(df, "spei_d", "spei_p", "spei")
    # n_obs for satellite: months with both legs observed - recompute properly
    s = df[df["month"].isin(SEASON)]
    nobs_sat = (s.assign(o=(s["sm_pct"].notna() & s["precip_pct"].notna()))
                  .groupby(["geoid", "year"])["o"].sum().rename("sat_n_obs_months2").reset_index())
    sat = sat.merge(nobs_sat, on=["geoid", "year"])
    bad = sat["sat_n_obs_months2"] < 5
    sat.loc[bad, "sat_class"] = "insufficient_data"
    sat = sat.drop(columns=["sat_n_obs_months2"])

    classes = sat.merge(spei, on=["geoid", "year"], how="outer")
    classes["state_fips"] = classes["geoid"].str[:2]
    classes["division"] = classes["state_fips"].map(DIV)
    classes.to_parquet(os.path.join(DATA, "county_season_classes.parquet"), index=False)

    for prefix, src in [("sat", classes), ("spei", classes)]:
        ev = src[src[f"{prefix}_class"] == "concurrent"].copy()
        ev.to_parquet(os.path.join(DATA, f"event_catalogue_{'satellite' if prefix=='sat' else 'spei'}.parquet"),
                      index=False)
        print(f"{prefix} catalogue: {len(ev)} concurrent county-seasons")

    # ---- agreement ----
    both = classes[(classes["sat_class"] != "insufficient_data") &
                   (classes["spei_class"] != "insufficient_data")].copy()
    cats = ["concurrent", "drought_only", "pluvial_only", "neither"]
    tab = pd.crosstab(both["sat_class"], both["spei_class"]).reindex(index=cats, columns=cats).fillna(0)
    po, kap = kappa(tab)
    lines = []
    lines.append("OVERALL (4-class, county-seasons where both systems classifiable)")
    lines.append(f"n = {len(both)}; agreement = {po:.3f}; Cohen's kappa = {kap:.3f}")
    lines.append(tab.to_string())
    sat_c = both["sat_class"] == "concurrent"; spei_c = both["spei_class"] == "concurrent"
    lines.append("\nCONCURRENT-SPECIFIC")
    lines.append(f"both concurrent: {int((sat_c & spei_c).sum())}; satellite only: {int((sat_c & ~spei_c).sum())}; "
                 f"SPEI only: {int((~sat_c & spei_c).sum())}; neither concurrent: {int((~sat_c & ~spei_c).sum())}")
    lines.append(f"share of satellite-concurrent seasons also SPEI-concurrent: {(sat_c & spei_c).sum()/sat_c.sum():.3f}")
    lines.append(f"share of SPEI-concurrent seasons also satellite-concurrent: {(sat_c & spei_c).sum()/spei_c.sum():.3f}")
    by_year = both.assign(agree=both["sat_class"] == both["spei_class"]).groupby("year")["agree"].agg(["mean", "count"])
    lines.append("\nAGREEMENT BY YEAR\n" + by_year.to_string())
    by_div = both.assign(agree=both["sat_class"] == both["spei_class"]).groupby("division")["agree"].agg(["mean", "count"])
    lines.append("\nAGREEMENT BY CENSUS DIVISION\n" + by_div.to_string())
    txt = "\n".join(lines)
    with open(os.path.join(DATA, "agreement_tables.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)

    # ---- map data + figure ----
    cnt = classes[classes["sat_class"] != "insufficient_data"].assign(c=classes["sat_class"] == "concurrent")
    cnt_spei = classes[classes["spei_class"] != "insufficient_data"].assign(c=classes["spei_class"] == "concurrent")
    m = pd.DataFrame({
        "sat_concurrent_share": cnt.groupby("geoid")["c"].mean(),
        "spei_concurrent_share": cnt_spei.groupby("geoid")["c"].mean(),
        "class_agree_share": both.assign(a=both["sat_class"] == both["spei_class"]).groupby("geoid")["a"].mean(),
    }).reset_index()
    m.to_parquet(os.path.join(DATA, "agreement_map_counties.parquet"), index=False)
    try:
        import geopandas as gpd
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        geo = gpd.read_file(os.path.expanduser(
            "~/workspace/compound-triggers/data/raw/geo_counties.geojson"))
        geo["geoid"] = geo["GEOID"].astype(str).str.zfill(5)
        geo = geo.merge(m, on="geoid", how="left")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, col, title in [
            (axes[0], "sat_concurrent_share", "Satellite catalogue:\nshare of seasons concurrent"),
            (axes[1], "spei_concurrent_share", "SPEI catalogue:\nshare of seasons concurrent"),
            (axes[2], "class_agree_share", "Four-class agreement\nshare of seasons")]:
            geo.plot(column=col, ax=ax, cmap="viridis", vmin=0, vmax=1,
                     legend=True, missing_kwds={"color": "lightgrey"})
            ax.set_title(title, fontsize=10); ax.axis("off")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(FIG, f"agreement_map.{ext}"), dpi=200, bbox_inches="tight")
        print("agreement figure saved")
    except Exception as e:
        print(f"figure failed (map data still saved): {e}")


if __name__ == "__main__":
    main()
