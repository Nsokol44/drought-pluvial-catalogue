# Drought–Pluvial Catalogue

Analysis code and result tables for: Nicholas J. Sokol, "Drought and Pluvial
in the Same Season: A Satellite-State Catalogue of Concurrent County-Seasons
in the Contiguous United States, 2000–2023."

The study identifies county growing seasons (April–October) that held both a
drought state and a pluvial state, from satellite-observed land-surface
states — ESA CCI soil moisture (combined v09.2), CHIRPS v2 precipitation,
and JRC Global Surface Water v1.4 standing water — each ranked against the
county's own history. A parallel catalogue built from SPEI-3 (SPEIbase
v2.10) under the identical season rule provides the agreement comparison,
and every county-season is joined to USDA Risk Management Agency
crop-insurance cause-of-loss records for a pre-declared damage comparison.

## Repository contents

- `code/` — the full analysis pipeline (Python), numbered in run order.
- `run_all.sh` — reruns the pipeline end to end.
- `data/` — the direct result tables the pipeline produces:
  - `frame_counties.csv` — the 3,109-county study frame.
  - `county_season_classes.csv` — the four-class label (concurrent /
    drought_only / pluvial_only / neither / insufficient_data) for all
    74,616 county-seasons under both observing systems.
  - `event_catalogue_satellite.csv` — the 17,540 concurrent county-seasons
    from the satellite catalogue, with order and gap structure.
  - `event_catalogue_spei.csv` — the 11,358 concurrent county-seasons from
    the index catalogue.
  - `agreement_map_counties.csv` — county-level agreement shares.
  - `agreement_tables.txt` — the agreement tabulations (overall four-class
    agreement 0.492, Cohen's kappa 0.290, by year and by Census division).
  - `county_year_damage.csv` — county-season damage records (loss costs by
    cause bucket; NFIP paid claims and claim counts where covered).
  - `damage_comparison.txt`, `damage_comparison_groups.csv` — the
    pre-declared damage comparison: raw group summaries and within-county
    contrasts against neither seasons.
  - `CATALOGUE_DICTIONARY.md` — definitions for every catalogue field.

The Parquet versions of these tables are the pipeline's native outputs;
the CSV files here carry identical values in text form.

## Rerunning

Requirements: Python 3 with numpy, pandas, geopandas, rasterio, netCDF4,
requests, and pyarrow. Two inputs live outside this repository, at the paths
the scripts name: the county geometry and SPEI series and the crop-insurance
records held in the `compound-triggers` project, and the NFIP county record
held in the severe-weather-economic-disruption project. The satellite source
products are public from their providers (CEDA archive, Climate Hazards
Center, JRC open data archive) and are pulled by stages 01–03; the raw
archives are not redistributed here.

```sh
bash run_all.sh
```

Stage order: `00` builds the county frame and grid-to-county weights;
`01`–`03` pull and aggregate the three satellite products to county-month
tables (`03b`–`03d` are the repair and manifest-completion passes for the
standing-water pull); `04` builds monthly states and percentiles; `05`
builds both catalogues and their agreement; `06` runs the damage
comparison.
