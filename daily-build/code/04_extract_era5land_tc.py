#!/usr/bin/env python
"""Extract ERA5-Land daily layer-1 soil moisture at USCRN stations via EE.

Band note: the task brief names the CDS variable
volumetric_water_content_of_soil_layer_1 (0-7 cm). In the EE catalogue
collection ECMWF/ERA5_LAND/DAILY_AGGR the same quantity is the band
`volumetric_soil_water_layer_1` (daily mean; _min/_max also exist).
Verified live 2026-12-15 from the collection's band list.

Station set: stations in data/insitu/uscrn_stations.parquet whose daily
data (data/insitu/uscrn_daily.parquet, 2009-2023) have >=5 distinct
years with sm_20 AND >=5 distinct years with sm_5. That yields 90
stations (recorded in results/tc_station_selection.csv).

Checkpointing: one parquet per station in results/era5_checkpoints/;
stations already checkpointed are skipped.
Run with the data-lake venv (has ee):
  ~/workspace/data-lake/.venv/bin/python code/04_extract_era5land_tc.py
"""
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/hatch/workspace/data-lake/earthengine")
from ee_common import init  # noqa: E402
import ee  # noqa: E402

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(BUILD, "results", "era5_checkpoints")
os.makedirs(CKPT, exist_ok=True)
BAND = "volumetric_soil_water_layer_1"
CHUNKS = [("2009-01-01", "2014-01-01"), ("2014-01-01", "2019-01-01"),
          ("2019-01-01", "2024-01-01")]


def select_stations():
    st = pd.read_parquet(os.path.join(BUILD, "data", "insitu",
                                      "uscrn_stations.parquet"))
    d = pd.read_parquet(os.path.join(BUILD, "data", "insitu",
                                     "uscrn_daily.parquet"))
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d.date >= "2009-01-01") & (d.date <= "2023-12-31")]
    rows = []
    for sid, sub in d.groupby("station_id"):
        rows.append({
            "station_id": sid,
            "yrs_sm5": sub.loc[sub.sm_5.notna(), "date"].dt.year.nunique(),
            "yrs_sm20": sub.loc[sub.sm_20.notna(), "date"].dt.year.nunique(),
            "n_sm5": int(sub.sm_5.notna().sum()),
            "n_sm20": int(sub.sm_20.notna().sum())})
    cov = pd.DataFrame(rows)
    sel = st.merge(cov, on="station_id", how="inner")
    sel = sel[(sel.yrs_sm20 >= 5) & (sel.yrs_sm5 >= 5)].copy()
    sel = sel.sort_values("station_id").reset_index(drop=True)
    sel.to_csv(os.path.join(BUILD, "results", "tc_station_selection.csv"),
               index=False)
    return sel


def fetch_station(lon, lat):
    pt = ee.Geometry.Point([lon, lat])
    col = (ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
           .select(BAND))
    out = []
    for (a, b) in CHUNKS:
        last = None
        for attempt in range(4):
            try:
                reg = col.filterDate(a, b).getRegion(pt, 1000).getInfo()
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"    chunk {a} attempt {attempt+1} failed: {e}",
                      flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError(f"getRegion failed for {a}: {last}")
        hdr = reg[0]
        it, iv = hdr.index("time"), hdr.index(BAND)
        for r in reg[1:]:
            out.append((pd.Timestamp(r[it], unit="ms").normalize(), r[iv]))
    df = pd.DataFrame(out, columns=["date", "era5_sm1"])
    df = df.drop_duplicates("date").sort_values("date")
    return df


def main():
    proj = init()
    print(f"EE init project={proj}", flush=True)
    sel = select_stations()
    print(f"{len(sel)} stations selected", flush=True)
    fails = []
    for i, s in sel.iterrows():
        sid = str(s.station_id)
        out = os.path.join(CKPT, f"era5_{sid}.parquet")
        if os.path.exists(out):
            print(f"[{sid}] checkpoint exists, skip", flush=True)
            continue
        try:
            df = fetch_station(float(s.lon), float(s.lat))
            df.insert(0, "station_id", s.station_id)
            df.to_parquet(out, index=False)
            print(f"[{sid}] {len(df)} days, "
                  f"{df.era5_sm1.notna().sum()} finite", flush=True)
        except Exception as e:  # noqa: BLE001
            fails.append((sid, str(e)))
            print(f"[{sid}] FAILED: {e}", flush=True)
    if fails:
        print("FAILURES:", fails, flush=True)
    parts = []
    for f in sorted(os.listdir(CKPT)):
        if f.startswith("era5_") and f.endswith(".parquet"):
            parts.append(pd.read_parquet(os.path.join(CKPT, f)))
    if parts:
        all_df = pd.concat(parts, ignore_index=True)
        all_df = all_df.sort_values(["station_id", "date"])
        all_df.to_parquet(os.path.join(
            BUILD, "results", "era5land_station_daily.parquet"), index=False)
        print(f"combined: {len(all_df)} rows, "
              f"{all_df.station_id.nunique()} stations", flush=True)


if __name__ == "__main__":
    main()
