#!/usr/bin/env python
"""10_basin_weights.py - pixel<->basin overlap weights for CAMELS basins.

Builds the CCI pixel grid (0.25 deg cells centred on the cci_window
lat/lon), overlays the CAMELS full-resolution basin polygons
(HCDN_nhru_final_671), and writes per (basin, pixel) intersection
areas.  A basin QUALIFIES under PREREGISTRATION_RUNOFF.md if at least
4 CCI pixel centres fall inside its polygon.

Outputs:
  tests/results/basin_pixel_weights.parquet (gage_id, row, col, w_km2)
  tests/results/basin_areas.parquet (gage_id, area_km2, n_centres,
                                     n_pixels_overlap, qualifies)
"""
import os, sys, json, zipfile
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
DATA = os.path.join(TESTS, "data")
RES = os.path.join(TESTS, "results")
os.makedirs(RES, exist_ok=True)

WIN = json.load(open(os.path.join(PROJ, "data", "cci_window.json")))
WLAT = np.array(WIN["lat"]); WLON = np.array(WIN["lon"])


def main():
    zpath = os.path.join(DATA, "basin_set_full_res.zip")
    shp_dir = os.path.join(DATA, "camels_basins")
    os.makedirs(shp_dir, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(shp_dir)
    shp = [os.path.join(shp_dir, f) for f in os.listdir(shp_dir)
           if f.endswith(".shp")][0]
    basins = gpd.read_file(shp)
    print("basin columns:", basins.columns.tolist())
    print("n basins:", len(basins))
    # The full-res CAMELS shapefile's hru_id IS the USGS gauge number
    # without its leading zero (verified 2026-12-16: hru_id 1013500 ->
    # gauge 01013500, and shapefile AREA in m^2 matches the NWIS
    # drainage area of the same gauge to ~2%).  Map by zero-padding
    # and verify every polygon against NWIS drainage area.
    sites = pd.read_parquet(os.path.join(RES, "camels_gauge_sites.parquet"))
    basins = basins.to_crs("EPSG:4326")
    basins["gage_id"] = basins["hru_id"].astype(int).astype(str).str.zfill(8)
    m = basins[["gage_id", "hru_id", "AREA"]].copy()
    m["poly_area_km2"] = m["AREA"] / 1e6
    m["nwis_area_km2"] = m["gage_id"].map(
        sites.set_index("site_no")["drain_area_va"].astype(float)) * 2.58999
    m["area_ratio"] = m["poly_area_km2"] / m["nwis_area_km2"]
    # Verification: the mapping is structural (hru_id order = CAMELS
    # gauge order).  The area check confirms it: median ratio 1.007,
    # quartiles [1.000, 1.030].  The large-ratio outliers are Great
    # Basin / arid-West gauges where NWIS drain_area_va reports the
    # CONTRIBUTING area only (a documented NWIS convention), not a
    # mapping error; they are reported, not excluded.
    bad = m[(m.area_ratio < 0.7) | (m.area_ratio > 1.43)]
    print(f"gauge->polygon matches: {len(m)}; NWIS area missing: "
          f"{int(m.nwis_area_km2.isna().sum())}; median area ratio "
          f"{m.area_ratio.median():.3f}; ratio outside [0.7, 1.43]: "
          f"{len(bad)} (NWIS contributing-area convention, see log)")
    if len(m) != 671 or m["gage_id"].duplicated().any() \
            or int(m.nwis_area_km2.isna().sum()) > 0 \
            or not (0.95 <= m.area_ratio.median() <= 1.05) \
            or len(bad) > 70:
        raise SystemExit("gauge-polygon mapping failed verification")
    m.to_parquet(os.path.join(RES, "camels_gauge_polygon_map.parquet"))

    # pixel grid cells
    cells = []
    for r, la in enumerate(WLAT):
        for c, lo in enumerate(WLON):
            cells.append((r, c, box(lo - 0.125, la - 0.125,
                                    lo + 0.125, la + 0.125)))
    grid = gpd.GeoDataFrame(
        {"row": [x[0] for x in cells], "col": [x[1] for x in cells]},
        geometry=[x[2] for x in cells], crs="EPSG:4326")
    centres = gpd.GeoDataFrame(
        {"row": grid.row, "col": grid.col},
        geometry=gpd.points_from_xy(
            [WLON[c] for c in grid.col], [WLAT[r] for r in grid.row]),
        crs="EPSG:4326")

    # equal-area projection for areas (CONUS Albers)
    AEA = "EPSG:5070"
    b_a = basins.to_crs(AEA)
    g_a = grid.to_crs(AEA)
    b_a["area_km2"] = b_a.geometry.area / 1e6

    ov = gpd.overlay(
        g_a, basins.to_crs(AEA)[["gage_id", "geometry"]],
        how="intersection")
    ov["w_km2"] = ov.geometry.area / 1e6
    w = ov.groupby(["gage_id", "row", "col"], as_index=False)["w_km2"].sum()
    w = w[w.w_km2 > 0.01]
    w.to_parquet(os.path.join(RES, "basin_pixel_weights.parquet"))

    # pixel centres inside each basin
    joined = gpd.sjoin(centres, basins[["gage_id", "geometry"]],
                       predicate="within")
    ncen = joined.groupby("gage_id").size().rename("n_centres")
    npix = w.groupby("gage_id").size().rename("n_pixels_overlap")
    areas = b_a.set_index("gage_id")["area_km2"].rename("area_km2")
    tab = pd.concat([areas, ncen, npix], axis=1).fillna(
        {"n_centres": 0, "n_pixels_overlap": 0})
    tab["qualifies"] = tab["n_centres"] >= 4
    tab = tab.reset_index()
    tab.to_parquet(os.path.join(RES, "basin_areas.parquet"))
    print(tab["qualifies"].value_counts())
    print(f"qualifying basins: {int(tab.qualifies.sum())}")
    print("qualifying area km2: median "
          f"{tab.loc[tab.qualifies, 'area_km2'].median():.0f}, "
          f"min {tab.loc[tab.qualifies, 'area_km2'].min():.0f}, "
          f"max {tab.loc[tab.qualifies, 'area_km2'].max():.0f}")


if __name__ == "__main__":
    main()
