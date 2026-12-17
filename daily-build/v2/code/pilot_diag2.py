#!/usr/bin/env python
"""pilot_diag2.py - second pilot diagnostic round (satellite pilot box
only; no validation data). Settles three freeze questions raised by
pilot_diag.py:

  1. MIDLINE CROSSING DURATION. pilot_diag showed the exit-band ->
     entry-completion span has median ~87 valid days (~5 tau), so a
     tau-scaled cap on that span would exclude most of the phenomenon
     by construction. The candidate redefinition: the crossing starts
     at the LAST valid day before the arriving entry run on which the
     percentile was still on the departing side of the midline (50);
     its duration is the valid-day count from there to entry
     completion. This script measures that duration's distribution
     (and its ratio to tau) from uncapped machine runs.
  2. BRIDGE 3 vs 7: transition counts by kind under both, full box.
  3. SEASON LINKAGE: share of uncapped transitions whose departing
     spell ended before March 1 of the arrival year (i.e. would be
     unlinked by the candidate rule: departing end >= Mar 1 of the
     arrival year), and the inter-spell lag distribution.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
sys.path.insert(0, os.path.join(V1, "code"))
sys.path.insert(0, HERE)
import detector_daily as dd
import run_detector as rd
import detector_v2 as dv2

RESULTS = os.path.join(V2, "results")
L = []


def midline_crossing(pct, prev_end, arr_start, arr_confirm, prev_state):
    """Valid days from the last departing-side-of-midline day to the
    entry completion day (inclusive of both ends' valid days)."""
    cs = arr_start
    for u in range(arr_start, prev_end, -1):
        v = pct[u]
        if np.isfinite(v) and ((prev_state == 1 and v <= 50.0)
                               or (prev_state == 2 and v >= 50.0)):
            cs = u
            break
    return int(np.isfinite(pct[cs:arr_confirm + 1]).sum()), cs


def main():
    r0, r1, c0, c1 = 34, 58, 54, 86
    dates, sm, pr, eto = rd.load_tile(r0, r1, c0, c1)
    nd = len(dates)
    sm_f = sm.reshape(nd, -1).T
    pr_f = pr.reshape(nd, -1).T
    eto_f = eto.reshape(nd, -1).T
    pct = dd.doy_percentile_matrix(sm_f, dates)
    epct = dd.doy_percentile_matrix(eto_f, dates)
    npix = sm_f.shape[0]
    width = c1 - c0

    for bridge in (3, 7):
        n_by_kind = {"D2W": 0, "W2D": 0}
        mid_rows = []
        lag_rows = []
        unlinked = 0
        n_tr = 0
        for p in range(npix):
            diag = dd.pixel_diagnostics(sm_f[p], pr_f[p])
            trs = dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p], diag,
                             dates, smooth=False, bridge=bridge,
                             k_cap=1e9)
            for tr in trs:
                n_by_kind[tr["kind"]] += 1
                n_tr += 1
                arr_year = dates[tr["arr_start"]].year
                if dates[tr["prev_end"]] < pd.Timestamp(arr_year, 3, 1):
                    unlinked += 1
                if p % 4 == 0:
                    dur, _cs = midline_crossing(
                        pct[p], tr["prev_end"], tr["arr_start"],
                        tr["arr_confirm"], tr["prev_state"])
                    mid_rows.append({
                        "kind": tr["kind"], "dur": dur,
                        "tau": diag["tau"],
                        "ratio": dur / diag["tau"]
                        if np.isfinite(diag["tau"]) else np.nan,
                        "lag_cal": tr["lag_cal_days"],
                        "cross_valid_exitband": tr["cross_valid_days"]})
                    lag_rows.append(tr["lag_cal_days"])
        L.append(f"\nBRIDGE={bridge}: transitions {n_tr} "
                 f"(D2W {n_by_kind['D2W']}, W2D {n_by_kind['W2D']}); "
                 f"departing spell ended before Mar 1 of arrival year: "
                 f"{unlinked} ({unlinked / max(n_tr, 1):.3f})")
        if bridge == 3 and mid_rows:
            dm = pd.DataFrame(mid_rows)
            dm.to_parquet(os.path.join(
                RESULTS, "pilot_diag2_crossing.parquet"))
            L.append(f"MIDLINE CROSSING (bridge=3, every 4th pixel, "
                     f"n={len(dm)}):")
            for k, gg in [("all", dm), ("D2W", dm[dm["kind"] == "D2W"]),
                          ("W2D", dm[dm["kind"] == "W2D"])]:
                if not len(gg):
                    continue
                q = np.nanquantile(gg["dur"], [.5, .75, .9, .95])
                qr = np.nanquantile(gg["ratio"], [.5, .75, .9, .95])
                L.append(f"  {k}: dur days q50/75/90/95 = "
                         f"{np.round(q, 1)}; dur/tau = {np.round(qr, 2)}")
                for K in (2.0, 3.0, 4.0):
                    cap = np.ceil(K * gg["tau"]).fillna(
                        dv2.CAP_DEFAULT)
                    L.append(f"    share excluded at K_CAP={K:.0f}: "
                             f"{(gg['dur'] > cap).mean():.3f}")
            L.append(f"  inter-spell lag (calendar days) q50/75/90: "
                     f"{np.round(np.quantile(dm['lag_cal'], [.5, .75, .9]), 0)}")
            L.append(f"  departing spell ended before Mar 1 of arrival "
                     f"year (subsample transitions): counted in the "
                     f"bridge=3 full run below")
        if bridge == 3:
            pass
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(RESULTS, "pilot_diag2_summary.txt"),
              "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
