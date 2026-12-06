# Catalogue data dictionary — drought–pluvial study

Dated 2026-12-04. Definitions per DESIGN_MEMO.md and DESIGN_DECISIONS_2026-12-04.md.

## data/county_month_states.parquet
One row per county × month, 2000-01 to 2023-12 (3,109 counties × 288 months).

| column | meaning |
|---|---|
| geoid | county FIPS (5-character string) |
| year, month | calendar year and month |
| sm | ESA CCI Soil Moisture v09.2 combined, county monthly mean of daily values (m³/m³); missing if under 10 valid days |
| precip | CHIRPS v2 monthly precipitation, county area-weighted mean (mm/month) |
| water_frac | JRC GSW v1.4 standing-water share of observed pixels (300 m working resolution); 2000–2021 only; missing where under half the county's pixels were observed |
| obs_frac | share of the county's sampled pixels observed in the GSW monthly history that month |
| spei1, spei3, spei6 | on-disk SPEI (SPEIbase v2.10) at 1/3/6-month scales from the compound-triggers project |
| water_usable | county has a usable standing-water history (water present in ≥ 60 of 154 season months, 2000–2021) |
| sm_pct, precip_pct, water_pct | percentile of the month's value within the county's own history for that calendar month: (n below + 0.5 · n equal) / n valid; histories are 2000–2023 (soil moisture, precipitation) and 2000–2021 (water) |
| sat_drought | satellite drought month: sm_pct ≤ 0.20 AND precip_pct ≤ 0.40 |
| sat_pluvial | satellite pluvial month: sm_pct ≥ 0.80 AND (precip_pct ≥ 0.60 OR (water_usable AND water_pct ≥ 0.80)) |
| spei_drought | SPEI drought month: spei3 ≤ −1.0 |
| spei_pluvial | SPEI pluvial month: spei3 ≥ +1.0 |

## data/county_season_classes.parquet
One row per county × growing season (April–October), 2000–2023, for both systems.

| column | meaning |
|---|---|
| geoid, year | county and season year |
| sat_class / spei_class | concurrent / drought_only / pluvial_only / neither / insufficient_data (fewer than 5 of 7 season months observed in that system) |
| sat_n_drought_months, sat_n_pluvial_months (and spei_ equivalents) | counts of threshold months in the season |
| sat_drought_months, sat_pluvial_months (and spei_ equivalents) | comma-separated month numbers |
| sat_n_obs_months (and spei_) | season months with the system's signals observed |
| sat_first_drought_month, sat_first_pluvial_month (concurrent rows only) | first month each threshold was crossed |
| sat_order | drought_first / pluvial_first / same_month, by first crossings |
| sat_gap_months | absolute difference between first drought and first pluvial month |
| sat_whiplash | gap ≤ 1 month |
| state_fips, division | county's state and Census division |

## data/event_catalogue_satellite.parquet / data/event_catalogue_spei.parquet
The concurrent rows of the season-classes table for each system — the event
catalogues proper.

## data/county_year_damage.parquet
One row per county × year with the damage-side aggregates: liability_total
(Summary of Business, all crops), ind_drought / ind_moisture / ind_other /
ind_total (cause-of-loss indemnities by bucket), lc_total / lc_drought /
lc_moisture (indemnity / liability), nfip_paid19 and nfip_claims (NFIP
county-year sums from the Aid project's on-disk record; present only where
that record covers the county-year).

## data/agreement_map_counties.parquet
Per county: sat_concurrent_share and spei_concurrent_share (share of
classifiable seasons classed concurrent in each catalogue) and
class_agree_share (share of seasons where both systems were classifiable and
agreed on the four-class label). Source data for figures/agreement_map.
