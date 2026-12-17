#!/usr/bin/env python
"""14_pull_nwis.py - Phase 1b: USGS daily discharge for qualifying
basins (PREREGISTRATION_RUNOFF.md: NWIS parameter 00060, statistic
00003, January 1 - October 31 of each season year, eras 2002-2008 and
2015-2023).

Raw JSON responses are kept per gauge in tests/data/nwis/ and a parsed
table is written to tests/results/nwis_daily_flow.parquet
(date, gage_id, q_cfs).  Only completeness is summarised at this
stage; no outcome quantity is computed here.
"""
import os, json, time
import numpy as np
import pandas as pd
import requests

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(TESTS, "results")
RAW = os.path.join(TESTS, "data", "nwis")
os.makedirs(RAW, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) "
        "Gecko/20100101 Firefox/128.0"}
BLOCKS = [("2002-01-01", "2008-10-31"), ("2015-01-01", "2023-10-31")]


def fetch(gage):
    out = []
    for (d0, d1) in BLOCKS:
        path = os.path.join(RAW, f"{gage}_{d0[:4]}_{d1[:4]}.json")
        if not os.path.exists(path):
            url = ("https://waterservices.usgs.gov/nwis/dv/?format=json"
                   f"&sites={gage}&statCd=00003&parameterCd=00060"
                   f"&startDT={d0}&endDT={d1}")
            last = None
            for attempt in range(6):
                try:
                    r = requests.get(url, headers=UA, timeout=180)
                    r.raise_for_status()
                    with open(path, "w") as fh:
                        fh.write(r.text)
                    last = None
                    break
                except Exception as e:      # transient NWIS/network
                    last = e               # errors: retry with backoff
                    time.sleep(5 * (attempt + 1))
            if last is not None:
                raise last
            time.sleep(0.3)
        with open(path) as fh:
            d = json.load(fh)
        ts = d["value"]["timeSeries"]
        if not ts:
            continue
        for v in ts[0]["values"][0]["value"]:
            out.append({"date": v["dateTime"][:10],
                        "q_cfs": float(v["value"])})
    return out


def main():
    areas = pd.read_parquet(os.path.join(RES, "basin_areas.parquet"))
    gauges = sorted(areas.loc[areas.qualifies, "gage_id"])
    rows, summary = [], []
    for g in gauges:
        vals = fetch(g)
        df = pd.DataFrame(vals)
        if len(df):
            df["gage_id"] = g
            rows.append(df)
        # completeness per registered season
        for era, (y0, y1) in {"2002-2008": (2002, 2008),
                              "2015-2023": (2015, 2023)}.items():
            for y in range(y0, y1 + 1):
                if len(df):
                    s = df[(df.date >= f"{y}-04-01")
                           & (df.date <= f"{y}-10-31")]
                    nd = s["date"].nunique()
                    ok = s["q_cfs"] >= 0
                    nd_ok = s.loc[ok, "date"].nunique()
                else:
                    nd = nd_ok = 0
                summary.append({"gage_id": g, "year": y, "era": era,
                                "season_days_present": int(nd),
                                "season_days_valid": int(nd_ok),
                                "frac_valid": nd_ok / 214.0})
    flow = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    flow["date"] = pd.to_datetime(flow["date"])
    flow = flow.sort_values(["gage_id", "date"]).reset_index(drop=True)
    flow.to_parquet(os.path.join(RES, "nwis_daily_flow.parquet"))
    summ = pd.DataFrame(summary)
    summ.to_parquet(os.path.join(RES, "nwis_completeness.parquet"))
    print(flow.shape)
    print(summ.groupby("era")["frac_valid"].describe())
    print("basin-seasons >=90% valid:",
          int((summ.frac_valid >= 0.90).sum()), "of", len(summ))


if __name__ == "__main__":
    main()
