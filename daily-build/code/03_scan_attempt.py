#!/usr/bin/env python
"""Phase 1c STRETCH: one genuine, time-boxed attempt at SCAN daily soil
moisture via the NRCS AWDB REST services (wcc.sc.egov.usda.gov).
If the route resists scripting, log and stop (per task instructions).
"""
import json, time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
LOG = BASE / "logs" / "scan_attempt.log"
REST = "https://wcc.sc.egov.usda.gov/awdbRestServices/services/REST"
H = {"User-Agent": "drought-pluvial-research/1.0 (academic data pull)", "Accept": "application/json"}
lines = []


def note(msg):
    print(msg, flush=True)
    lines.append(msg)


try:
    # 1) station discovery for the six target states
    sts = []
    for state in ["TX", "OK", "KS", "IA", "NE", "MO"]:
        r = requests.get(f"{REST}/stations/getStations",
                         params={"stateCds": state, "networkCds": "SCAN",
                                 "logicalAnd": "true", "returnForecastPointMetadata": "false",
                                 "returnReservoirMetadata": "false", "returnSubBasin": "false",
                                 "activeOnly": "false"},
                         headers=H, timeout=60)
        note(f"getStations {state}: HTTP {r.status_code}, {len(r.content)} bytes")
        if r.status_code == 200:
            data = r.json()
            note(f"  -> {len(data)} stations")
            sts.extend(data)
        time.sleep(1)
    note(f"total SCAN stations discovered in TX/OK/KS/IA/NE/MO: {len(sts)}")
    (BASE / "data" / "insitu" / "scan_stations_discovered.json").write_text(json.dumps(sts, indent=1))

    # 2) one data pull: first station, SMS depth -20 in (element SMS, depth -20), daily 2015-2023
    if sts:
        s0 = sts[0]
        trip = s0["stationTriplet"]
        note(f"test station: {s0.get('name')} triplet={trip}")
        r = requests.get(f"{REST}/data/getData",
                         params={"stationTriplets": trip, "elements": "SMS:-20",
                                 "ordinal": 1, "durationName": "DAILY",
                                 "beginDate": "2015-01-01", "endDate": "2023-12-31",
                                 "periodRef": "BEGINNING", "beginMonth": 1, "beginDay": 1,
                                 "endMonth": 12, "endDay": 31, "alwaysReturnDailyFeb29": "false"},
                         headers=H, timeout=120)
        note(f"getData SMS:-20: HTTP {r.status_code}, {len(r.content)} bytes")
        if r.status_code == 200:
            (BASE / "data" / "insitu" / "scan_test_pull.json").write_text(r.text)
            note("test pull saved to data/insitu/scan_test_pull.json")
except Exception as e:  # noqa: BLE001
    note(f"SCAN attempt failed: {e!r}")

LOG.write_text("\n".join(lines) + "\n")
