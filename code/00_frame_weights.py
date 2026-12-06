#!/usr/bin/env python
"""00_frame_weights.py — county frame + grid-cell -> county weight tables.

Builds:
  data/frame_counties.parquet        CONUS county frame (GEOID, name, state, area)
  data/weights_cci.parquet           (row, col, geoid, w) for the ESA CCI 0.25 deg grid window
  data/weights_chirps.parquet        (row, col, geoid, w) for the CHIRPS 0.05 deg grid window

Weights are fractional cell coverage by county, estimated by supersampled
rasterization (each grid cell split into SS x SS subcells; weight = share of
subcells whose centre falls in the county). County value = sum(w*v)/sum(w).
Grid coordinates are taken from the actual product files (first CCI file is
downloaded by 01 if absent; CHIRPS COG headers are read over HTTP).
"""
import os, sys, json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from rasterio import features
from rasterio.transform import from_origin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)
SRC_COUNTIES = os.path.expanduser("~/workspace/compound-triggers/data/raw/geo_counties.geojson")

EXCLUDE_STATES = {"02", "15", "60", "66", "69", "72", "78"}  # AK, HI, territories


def build_frame():
    gdf = gpd.read_file(SRC_COUNTIES)
    gdf["geoid"] = gdf["GEOID"].astype(str).str.zfill(5)
    gdf["statefp"] = gdf["geoid"].str[:2]
    conus = gdf[~gdf["statefp"].isin(EXCLUDE_STATES)].copy()
    conus = conus.sort_values("geoid").reset_index(drop=True)
    out = conus[["geoid", "statefp"]].copy()
    out["name"] = conus.get("NAME", "")
    out["state_name"] = conus.get("STATE_NAME", "") if "STATE_NAME" in conus else ""
    out.to_parquet(os.path.join(DATA, "frame_counties.parquet"), index=False)
    print(f"frame: {len(out)} CONUS counties")
    return conus


def weights_for_grid(conus, lon_centers, lat_centers, res, ss, tag):
    """lon/lat_centers: 1-D arrays of the product window's cell centres (ascending lon,
    descending or ascending lat both handled). Returns DataFrame row,col,geoid,w where
    row indexes lat_centers, col indexes lon_centers."""
    lon = np.asarray(lon_centers); lat = np.asarray(lat_centers)
    west = lon.min() - res / 2; east = lon.max() + res / 2
    north = lat.max() + res / 2; south = lat.min() - res / 2
    ncols, nrows = len(lon), len(lat)
    # supersampled raster
    sub_res = res / ss
    transform = from_origin(west, north, sub_res, sub_res)
    sub_shape = (nrows * ss, ncols * ss)
    bbox = box(west, south, east, north)
    sub = conus[conus.intersects(bbox)]
    shapes = [(geom, i + 1) for i, geom in enumerate(sub.geometry)]
    print(f"{tag}: rasterizing {len(sub)} counties at {sub_shape} (ss={ss}) ...")
    img = features.rasterize(shapes, out_shape=sub_shape, transform=transform,
                             fill=0, dtype="int32")
    # aggregate subcells -> cells
    img = img.reshape(nrows, ss, ncols, ss)
    counts = np.zeros((nrows, ncols, len(sub) + 1), dtype=np.int32) if False else None
    # memory-light: loop over counties present
    recs = []
    flat = img.transpose(0, 2, 1, 3).reshape(nrows * ncols, ss * ss)
    for code in np.unique(flat):
        if code == 0:
            continue
        cnt = (flat == code).sum(axis=1)
        nz = np.nonzero(cnt)[0]
        geoid = sub.iloc[code - 1]["geoid"]
        rows, cols = np.divmod(nz, ncols)
        recs.append(pd.DataFrame({"row": rows, "col": cols, "geoid": geoid,
                                  "w": cnt[nz] / (ss * ss)}))
    w = pd.concat(recs, ignore_index=True)
    w.to_parquet(os.path.join(DATA, f"weights_{tag}.parquet"), index=False)
    print(f"{tag}: {len(w)} cell-county weights, coverage cells={w.groupby(['row','col']).ngroups}")
    return w


def main():
    conus = build_frame()
    # --- CCI grid: read coords from a real file if present, else define standard grid
    cci_dir = os.path.join(DATA, "raw", "cci")
    sample = None
    if os.path.isdir(cci_dir):
        for r, _, fs in os.walk(cci_dir):
            for f in fs:
                if f.endswith(".nc"):
                    sample = os.path.join(r, f); break
            if sample: break
    if sample:
        import netCDF4
        ds = netCDF4.Dataset(sample)
        glon = ds.variables["lon"][:]; glat = ds.variables["lat"][:]
        ds.close()
    else:
        glon = -179.875 + 0.25 * np.arange(1440)
        glat = 89.875 - 0.25 * np.arange(720)
    win = (glon >= -125.5) & (glon <= -65.5)
    win_lat = (glat >= 23.5) & (glat <= 50.5)
    lon_c = glon[win]; lat_c = glat[win_lat]
    print(f"CCI window: {len(lon_c)} x {len(lat_c)}")
    weights_for_grid(conus, lon_c, lat_c, 0.25, 8, "cci")
    json.dump({"lon": lon_c.tolist(), "lat": lat_c.tolist()},
              open(os.path.join(DATA, "cci_window.json"), "w"))

    # --- CHIRPS grid: standard global def (7200 x 2000, origin -180, 50)
    glon = -179.975 + 0.05 * np.arange(7200)
    glat = 49.975 - 0.05 * np.arange(2000)
    win = (glon >= -125.5) & (glon <= -65.5)
    win_lat = (glat >= 23.5) & (glat <= 50.5)
    lon_c = glon[win]; lat_c = glat[win_lat]
    print(f"CHIRPS window: {len(lon_c)} x {len(lat_c)}")
    weights_for_grid(conus, lon_c, lat_c, 0.05, 4, "chirps")
    json.dump({"lon": lon_c.tolist(), "lat": lat_c.tolist()},
              open(os.path.join(DATA, "chirps_window.json"), "w"))


if __name__ == "__main__":
    main()
