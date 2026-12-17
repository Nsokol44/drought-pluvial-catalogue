#!/usr/bin/env python
"""Phase 1c: parse USCRN raw daily01 files into tidy parquet + station table.

Outputs:
  data/insitu/uscrn_daily.parquet    station_id, date, sm_5..sm_100, precip_mm, t_mean_c
  data/insitu/uscrn_stations.parquet station_id, name, state, lat, lon, network,
                                     first_year, last_year, n_days_with_sm20,
                                     cci_row, cci_col, geoid, qc_flag
  data/insitu/uscrn_coverage.json    coverage summary numbers

Column order in daily01 files (README, format 03):
  1 WBANNO 2 LST_DATE 3 CRX_VN 4 LON 5 LAT 6 T_MAX 7 T_MIN 8 T_MEAN 9 T_AVG
  10 P_DAILY_CALC 11 SOLARAD 12 SUR_TEMP_TYPE 13-15 SUR_TEMP 16-18 RH
  19 SM_5 20 SM_10 21 SM_20 22 SM_50 23 SM_100 24-28 SOIL_TEMP
Missing flag: -9999.0 (also -9999 in integer-ish fields).

County geometry source: ~/workspace/data-lake/geometries/us_counties_tl2023_500k.parquet
(3,235 counties, Census TIGER/Line 2023 500k, NAD83). frame_counties.parquet in the
parent project carries no geometry column, so it cannot be used for point-in-polygon.
CCI grid: ~/workspace/drought-pluvial/data/cci_window.json (lat descending, lon ascending).
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

BASE = Path(__file__).resolve().parents[1]
PROJ = BASE.parents[1]
RAW = BASE / "data" / "insitu" / "uscrn_raw"
OUT = BASE / "data" / "insitu"
COUNTY_GEOM = Path.home() / "workspace/data-lake/geometries/us_counties_tl2023_500k.parquet"
MISS = -9999.0

COLS = ["wban", "date", "sm_5", "sm_10", "sm_20", "sm_50", "sm_100", "precip_mm", "t_mean_c"]
# 0-based indices into whitespace-split tokens
IDX = {"wban": 0, "date": 1, "t_mean_c": 7, "precip_mm": 9,
       "sm_5": 18, "sm_10": 19, "sm_20": 20, "sm_50": 21, "sm_100": 22}


def parse_file(path):
    recs = []
    with open(path, errors="replace") as fh:
        for line in fh:
            # two year-2000 Asheville files are NUL-padded at the head
            p = line.replace("\x00", " ").split()
            if len(p) < 23 or not p[0].isdigit() or len(p[1]) != 8:
                continue
            try:
                rec = {k: (p[i] if k in ("wban", "date") else float(p[i])) for k, i in IDX.items()}
            except ValueError:
                continue
            recs.append(rec)
    return recs


def main():
    files = sorted(RAW.glob("*.txt"))
    print(f"raw files: {len(files)}", flush=True)
    frames = []
    for i, f in enumerate(files):
        recs = parse_file(f)
        if recs:
            frames.append(pd.DataFrame(recs))
        if (i + 1) % 500 == 0:
            print(f"  parsed {i+1}/{len(files)}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["station_id"] = df["wban"].astype(str).str.zfill(5)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    # Missing flags in daily01: -9999.0 generally; soil moisture also uses
    # -99.000. Any negative soil moisture is physically impossible -> NaN.
    for c in ["sm_5", "sm_10", "sm_20", "sm_50", "sm_100"]:
        df.loc[df[c] < 0, c] = np.nan
    for c in ["precip_mm", "t_mean_c"]:
        df.loc[df[c] <= MISS + 1, c] = np.nan
    df = df.drop(columns=["wban"]).sort_values(["station_id", "date"]).reset_index(drop=True)
    df = df[["station_id", "date", "sm_5", "sm_10", "sm_20", "sm_50", "sm_100",
             "precip_mm", "t_mean_c"]]
    df.to_parquet(OUT / "uscrn_daily.parquet", index=False)
    print(f"daily rows: {len(df):,}  stations: {df.station_id.nunique()}", flush=True)

    # ---- station table -------------------------------------------------
    st = pd.read_csv(BASE / "data" / "insitu" / "stations.tsv", sep="\t", dtype=str)
    st = st[st.COUNTRY == "US"]
    st = st[~st.STATE.isin(["AK", "HI", "PR"])]
    st["station_id"] = st.WBAN.str.zfill(5)
    st["name"] = (st.STATE + " " + st.LOCATION + " " + st.VECTOR + " — " + st.NAME).str.strip()
    st = st.rename(columns={"STATE": "state", "LATITUDE": "lat", "LONGITUDE": "lon",
                            "NETWORK": "network"})
    st["lat"] = st.lat.astype(float)
    st["lon"] = st.lon.astype(float)
    st = st[["station_id", "name", "state", "lat", "lon", "network"]].drop_duplicates("station_id")

    agg = df.groupby("station_id").agg(
        first_year=("date", lambda s: s.dt.year.min()),
        last_year=("date", lambda s: s.dt.year.max()),
        n_days_with_sm20=("sm_20", lambda s: int(s.notna().sum())),
        n_days=("date", "size")).reset_index()
    st = st.merge(agg, on="station_id", how="left")
    for c in ["first_year", "last_year", "n_days_with_sm20", "n_days"]:
        st[c] = st[c].astype("Int64")

    # ---- CCI pixel (nearest center) ------------------------------------
    grid = json.loads((PROJ / "data" / "cci_window.json").read_text())
    lats = np.array(grid["lat"])   # descending 50.375..23.625
    lons = np.array(grid["lon"])   # ascending -125.375..-65.625
    st["cci_row"] = np.abs(lats[None, :] - st.lat.values[:, None]).argmin(axis=1)
    st["cci_col"] = np.abs(lons[None, :] - st.lon.values[:, None]).argmin(axis=1)

    # ---- county point-in-polygon ---------------------------------------
    counties = gpd.read_parquet(COUNTY_GEOM)[["geoid", "geometry"]]
    pts = gpd.GeoDataFrame(st[["station_id"]].copy(),
                           geometry=[Point(x, y) for x, y in zip(st.lon, st.lat)],
                           crs=counties.crs)
    joined = gpd.sjoin(pts, counties, how="left", predicate="within")
    # coastal/border points can fall just outside 'within'; retry with intersects on misses
    miss = joined.geoid.isna()
    if miss.any():
        joined2 = gpd.sjoin(pts[miss], counties, how="left", predicate="intersects")
        joined.loc[miss, "geoid"] = joined2.geoid.values
    st["geoid"] = joined.groupby(level=0).geoid.first().values
    # last resort: nearest polygon (e.g. GA Brunswick 23 S sits on Cumberland
    # Island, just offshore of the simplified 500k shoreline)
    still = st.geoid.isna() & st.lat.notna()
    if still.any():
        near = gpd.sjoin_nearest(pts[still.values], counties, how="left")
        st.loc[still, "geoid"] = near.geoid.values
        print("nearest-county fallback for:", st.loc[still, "station_id"].tolist(), flush=True)

    # ---- QC flags --------------------------------------------------------
    qc = {}
    daily_idx = df.set_index(["station_id", "date"])
    for sid, g in df.groupby("station_id"):
        flags = []
        sm = g.set_index("date")["sm_20"]
        active_years = sm.index.year.unique()
        if len(active_years) == 0 or sm.notna().sum() == 0:
            flags.append("no_sm20_data")
        else:
            first, last = sm[sm.notna()].index.min(), sm[sm.notna()].index.max()
            span_days = (last - first).days + 1
            miss_frac = 1 - sm.notna().sum() / max(span_days, 1)
            if miss_frac > 0.5:
                flags.append(f"sm20_missing_gt50pct_in_active_span({miss_frac:.0%})")
            for yr, yg in sm.groupby(sm.index.year):
                v = yg.dropna()
                if len(v) >= 300 and v.nunique() <= 3:
                    flags.append(f"sm20_near_constant_year_{yr}")
        qc[sid] = ";".join(flags) if flags else "ok"
    st["qc_flag"] = st.station_id.map(qc).fillna("no_daily_files")

    st.to_parquet(OUT / "uscrn_stations.parquet", index=False)
    print(st.head(), flush=True)

    # ---- coverage summary -------------------------------------------------
    sm_any = df[df.sm_20.notna()]
    per_station_years = (sm_any.assign(yr=sm_any.date.dt.year)
                         .groupby("station_id").yr.nunique())
    era = {}
    for label, (a, b) in {"pre2015": (2000, 2014), "2015plus": (2015, 2023)}.items():
        sub = sm_any[(sm_any.date.dt.year >= a) & (sm_any.date.dt.year <= b)]
        era[label] = {"stations_with_sm20": int(sub.station_id.nunique()),
                      "days_with_sm20": int(len(sub))}
    summary = {
        "conus_stations_in_table": int(len(st)),
        "stations_with_any_file_rows": int(df.station_id.nunique()),
        "stations_with_any_sm20": int(sm_any.station_id.nunique()),
        "stations_with_any_sm_any_depth": int(df[df[["sm_5", "sm_10", "sm_20", "sm_50", "sm_100"]].notna().any(axis=1)].station_id.nunique()),
        "stations_ge5yr_sm20": int((per_station_years >= 5).sum()),
        "sm20_year_range": [int(sm_any.date.dt.year.min()), int(sm_any.date.dt.year.max())] if len(sm_any) else None,
        "total_daily_rows": int(len(df)),
        "date_range": [str(df.date.min().date()), str(df.date.max().date())],
        "era": era,
        "networks": st.network.value_counts().to_dict(),
        "stations_no_county_match": int(st.geoid.isna().sum()),
        "qc_flagged_stations": int((st.qc_flag != "ok").sum()),
        "qc_flag_counts": st[st.qc_flag != "ok"].qc_flag.str.split(";").explode().value_counts().to_dict(),
        "county_geometry_source": str(COUNTY_GEOM),
    }
    (OUT / "uscrn_coverage.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
