#!/usr/bin/env bash
# Rerun the drought-pluvial pipeline end to end.
# Run from the repository root. Requires the external inputs named in
# README.md (county geometry, SPEI series, crop-insurance and NFIP records).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

$PY code/00_frame_weights.py
$PY code/01_pull_cci.py
$PY code/02_pull_chirps.py
$PY code/03_pull_gsw.py
$PY code/03b_repair_gsw.py
$PY code/03c_manifest_reconcile.py
$PY code/03d_manifest_urls.py
$PY code/04_states.py
$PY code/05_catalogue.py
$PY code/06_damage.py
