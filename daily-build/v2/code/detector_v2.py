#!/usr/bin/env python
"""detector_v2.py - the v2 daily detector: detection IS the transition.

Written for the v2 recalibration build (2026-12-16). v1
(daily-build/code/detector_daily.py) scored transitions by response
anomalousness and failed its frozen validation (BUILD_REPORT_DAILY.md).
v2 changes the object of detection, per Nick's framing: with daily data
we should see pluvials dry out and droughts get wet — the object of
detection is the TRANSITION itself.

A v2 transition is a hysteretic state change (dry->wet or wet->dry) in
which:
  * the departing state satisfied its entry rule (the entry run is the
    minimum hold: dry entry pct <= 20 for >= 10 valid days; wet entry
    pct >= 80 for >= 5 valid days with a rainfall confirmation);
  * SEASON LINKAGE: the departing spell ended on or after March 1 of
    the arrival year, so a transition is one growing season's story
    and not a pairing across winters (pilot diagnostic, round 2:
    58.5% of uncapped pairings failed this rule; median inter-spell
    lag was 258 calendar days);
  * the COMMITTED crossing — from the first valid day outside the
    departing state's exit band to the arriving entry's confirmation —
    completes within a window capped at K_CAP x the pixel's drydown
    timescale tau (counted in VALID days; gaps inside the window pause
    the clock). Pilot diagnostic, round 2: the stricter midline (50th
    percentile) crossing has median 12 valid days and 95th percentile
    1.45 tau, so a cap of 3 tau excludes about 0.2% of crossings;
  * the arriving state persists >= POST valid days (wet 5, dry 10:
    flash wetting, gradual drydown — the asymmetry is deliberate).

GAP BRIDGING: entry runs and spells bridge gaps of up to BRIDGE
consecutive invalid (missing/quality-masked) days when the valid
values on both sides agree with the run/spell condition. A valid day
that violates the condition, or a gap longer than BRIDGE, ends the
run/spell at its last consistent valid day. The identical rule runs on
satellite pixels and in-situ station series.

ADAPTIVE REFINEMENT (two-pass): pass 1 runs this machine on a 5-day
smoothed percentile series (screening; nominates candidate pixels);
pass 2 re-runs it on the raw percentile series for candidate pixels,
timing crossings on unsmoothed daily data. `detect()` below runs one
pass; the two-pass driver is run_v2.py / insitu_v2.py.

CHARACTERIZATION (never detection): each confirmed transition is also
scored with v1's response statistics — response anomaly A (D2W),
drydown acceleration rho with demand discount (W2D), lag gate — by
calling detector_daily._make_transition imported unchanged from the v1
code. Those values ride along as char_* fields and are reported as
distributions only.

Parameters are module constants; pilot diagnostics (pilot box only)
may set them before the freeze in PREREGISTRATION_V2.md. After the
freeze they do not change.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "code"))
import detector_daily as dd  # v1 code, imported unchanged (read-only)

# ---- v2 parameters (frozen form: PREREGISTRATION_V2.md) ----
P_DRY_IN, P_DRY_OUT = 20.0, 30.0     # as v1
P_WET_IN, P_WET_OUT = 80.0, 70.0     # as v1
N_DRY_ENTRY = 10                     # valid days, dry entry run
N_WET_ENTRY = 5                      # valid days, wet entry run
POST_DRY = 10                        # valid days, dry persistence
POST_WET = 5                         # valid days, wet persistence
BRIDGE = 3                           # max consecutive invalid days bridged
WET_RAIN_MIN = 10.0                  # mm over the crossing window
K_CAP = 3.0                          # crossing cap = ceil(K_CAP * tau)
CAP_DEFAULT = 60                     # valid days, when tau not estimable
SMOOTH_WIN = 5                       # pass-1 smoothing window (days)
SEASON_MONTHS = (4, 10)              # Apr 1 - Oct 31 (catalogue)


def smooth_series(x, win=SMOOTH_WIN):
    """Centered NaN-aware moving average; NaN where the input is NaN
    (the valid mask is preserved exactly, so bridging sees the same
    gaps in both passes)."""
    v = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(v)
    vv = np.where(ok, v, 0.0)
    k = np.ones(win)
    num = np.convolve(vv, k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    out[~ok] = np.nan
    return out.astype(np.float32)


def _entry_ok(state, v):
    return v <= P_DRY_IN if state == 1 else v >= P_WET_IN


def _consistent(state, v):
    return v <= P_DRY_OUT if state == 1 else v >= P_WET_OUT


def _outside_departed(state, v):
    """Value is outside the DEPARTED state's exit band."""
    return v > P_DRY_OUT if state == 1 else v < P_WET_OUT


def run_machine_v2(pct, pr, tau, bridge=BRIDGE, k_cap=K_CAP,
                   cap_default=CAP_DEFAULT):
    """Run the v2 state machine on one percentile series.

    pct: (ndays,) float, NaN = invalid day. pr: (ndays,) precipitation
    (complete; NaN treated as 0). tau: pixel drydown timescale (days)
    or NaN. Returns (transitions, spells, n_censored) where spells are
    all completed/open state spells and transitions are the CONFIRMED
    transitions (post-persistence met), each a dict with index-based
    timing fields; the caller attaches dates/characterization.
    """
    n = len(pct)
    pr0 = np.where(np.isfinite(pr), pr, 0.0)
    cap_days = int(np.ceil(k_cap * tau)) if np.isfinite(tau) and tau > 0 \
        else int(cap_default)

    spells = []          # completed spells
    cur = None           # open spell dict
    # entry runs per state: dict(valid, start, last_valid, gap)
    runs = {1: {"valid": 0, "start": -1, "gap": 0},
            2: {"valid": 0, "start": -1, "gap": 0}}
    pending = None       # transition candidate awaiting persistence
    transitions = []
    n_censored = 0

    def close_spell(reason):
        nonlocal cur, pending
        if cur is None:
            return
        cur["end_day"] = cur["last_consistent"]
        cur["end_reason"] = reason
        spells.append(cur)
        if pending is not None:
            # arriving spell ended before persistence was met
            pending = None
            # (the candidate is discarded, not censored: it was
            # observed to fail the persistence rule)
        cur = None

    for t in range(n):
        v = pct[t]
        valid = np.isfinite(v)
        # --- 1. open-spell consistency / exit ---
        if cur is not None:
            if valid and _consistent(cur["state"], v):
                cur["last_consistent"] = t
                cur["gap"] = 0
                if t > cur["confirm_day"]:
                    cur["post_valid"] += 1
                    if pending is not None \
                            and cur["post_valid"] >= (
                                POST_WET if cur["state"] == 2
                                else POST_DRY):
                        transitions.append(pending)
                        pending = None
            elif valid:
                close_spell("exit")
            else:
                cur["gap"] += 1
                if cur["gap"] > bridge:
                    close_spell("gap")
        # --- 2. entry runs ---
        for s in (1, 2):
            r = runs[s]
            if cur is not None and cur["state"] == s:
                r["valid"] = 0
                r["gap"] = 0
                continue
            if valid:
                if _entry_ok(s, v):
                    if r["valid"] == 0:
                        r["start"] = t
                    r["valid"] += 1
                    r["gap"] = 0
                else:
                    r["valid"] = 0
                    r["gap"] = 0
            else:
                r["gap"] += 1
                if r["gap"] > bridge:
                    r["valid"] = 0
                    r["gap"] = 0
        # --- 3. entry completion (only when not already in that state)
        if cur is None:
            for s in (1, 2):
                r = runs[s]
                need = N_DRY_ENTRY if s == 1 else N_WET_ENTRY
                if r["valid"] < need:
                    continue
                prev = spells[-1] if spells else None
                # crossing start: first valid day after the departing
                # spell's end that lies outside its exit band
                if prev is not None and prev["state"] != s:
                    cs = None
                    for u in range(prev["end_day"] + 1, r["start"] + 1):
                        if np.isfinite(pct[u]) and _outside_departed(
                                prev["state"], pct[u]):
                            cs = u
                            break
                    if cs is None:
                        cs = r["start"]
                    cross_valid = int(np.isfinite(
                        pct[cs:t + 1]).sum())
                else:
                    cs, cross_valid = r["start"], 0
                if s == 2:
                    w0 = cs if prev is not None and prev["state"] != s \
                        else r["start"]
                    if float(np.nansum(pr0[w0:t + 1])) < WET_RAIN_MIN:
                        continue  # entry not yet confirmed; run lives
                # entry completes today: new spell opens
                spell = {"state": s, "entry_start": r["start"],
                         "confirm_day": t, "last_consistent": t,
                         "gap": 0, "post_valid": 0,
                         "entry_valid": r["valid"]}
                if prev is not None and prev["state"] != s \
                        and cross_valid <= cap_days:
                    pending = {
                        "kind": "D2W" if s == 2 else "W2D",
                        "prev_state": prev["state"],
                        "prev_start": prev["entry_start"],
                        "prev_end": prev["end_day"],
                        "arr_start": r["start"],
                        "arr_confirm": t,
                        "cross_start": cs,
                        "cross_valid_days": cross_valid,
                        "cap_days": cap_days,
                        "lag_cal_days": int(r["start"] - prev["end_day"]
                                            - 1)}
                cur = spell
                runs[1]["valid"] = runs[2]["valid"] = 0
                runs[1]["gap"] = runs[2]["gap"] = 0
                break
    if cur is not None:
        cur["end_day"] = cur["last_consistent"]
        cur["end_reason"] = "record_end"
        spells.append(cur)
        if pending is not None:
            n_censored += 1
    return transitions, spells, n_censored


def detect(pct, sm, pr, eto_pct, diag, dates, smooth=False, bridge=BRIDGE,
           k_cap=K_CAP, cap_default=CAP_DEFAULT):
    """One pass of the v2 detector for one series (pixel or station).

    pct/sm/pr/eto_pct: (ndays,) arrays; diag: v1 pixel_diagnostics
    dict; dates: DatetimeIndex. If smooth, the machine runs on the
    smoothed percentile series (pass 1); otherwise on the raw series
    (pass 2). Returns the in-season (Apr-Oct, by arriving-spell start)
    confirmed transitions with dates and v1 characterization attached.
    Characterization failure never affects detection.
    """
    series = smooth_series(pct) if smooth else pct
    trs_raw, _spells, _cens = run_machine_v2(series, pr, diag["tau"],
                                             bridge=bridge, k_cap=k_cap,
                                             cap_default=cap_default)
    out = []
    for tr in trs_raw:
        mid = dates[tr["arr_start"]]
        if not (SEASON_MONTHS[0] <= mid.month <= SEASON_MONTHS[1]):
            continue
        # season linkage (frozen): departing spell ended on/after
        # March 1 of the arrival year
        if dates[tr["prev_end"]] < pd.Timestamp(int(mid.year), 3, 1):
            continue
        tr = dict(tr)
        tr["mid_ix"] = tr["arr_start"]
        tr["year"] = int(mid.year)
        tr["mid_date"] = str(mid.date())
        tr["cross_start_date"] = str(dates[tr["cross_start"]].date())
        # characterization via v1 machinery (imported unchanged)
        try:
            c = dd._make_transition(
                tr["kind"],
                (tr["prev_state"], tr["prev_start"], tr["prev_end"]),
                tr["arr_start"], sm, pr, eto_pct, diag, dates,
                lag_days=max(tr["lag_cal_days"], 0),
                arrive_end=tr["arr_confirm"])
            tr["char_score"] = c.get("score", np.nan)
            tr["char_A"] = c.get("A", np.nan)
            tr["char_rho"] = c.get("rho", np.nan)
            tr["char_gate"] = c.get("gate", np.nan)
            tr["char_demand_pct"] = c.get("demand_pct", np.nan)
            tr["char_w2d_method"] = c.get("w2d_method")
        except Exception:
            tr["char_score"] = np.nan
            tr["char_A"] = np.nan
            tr["char_rho"] = np.nan
            tr["char_gate"] = np.nan
            tr["char_demand_pct"] = np.nan
            tr["char_w2d_method"] = None
        out.append(tr)
    return out
