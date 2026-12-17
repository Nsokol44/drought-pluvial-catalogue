#!/usr/bin/env python
"""pilot_diag.py - v2 pilot-box diagnostics (SATELLITE PILOT BOX ONLY).

Run BEFORE the freeze, to set the v2 parameters from evidence. No
validation data are touched: no station series, no event checks, no
nulls. The box is the v1 pilot box (lat 36-42, lon -112..-104; window
rows 34..58, cols 54..86; 768 pixels).

Diagnostics produced (results/pilot_diag_summary.txt):
  * gap-length distribution of the percentile series on Apr-Oct days
    (how much fragmentation bridging has to absorb; share of gaps
    <= BRIDGE);
  * pass-1 vs pass-2 transition counts by kind, and the timing shift
    of matched transitions (pass 2 re-times pass 1);
  * v2 counts vs the v1 pilot count (5,310 transitions, from the v1
    pilot outputs, read-only);
  * the UNCAPPED crossing-duration distribution (machine rerun on a
    pixel subsample with an effectively infinite cap): cross_valid
    days and cross_valid / tau quantiles — the evidence for K_CAP;
  * with the candidate cap (K_CAP = 3): share of uncapped crossings
    the cap would exclude, by kind;
  * per-pixel-season detection rates under the candidate parameters.
"""
import os, sys, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
V1CODE = os.path.join(V1, "code")
sys.path.insert(0, V1CODE)
sys.path.insert(0, HERE)
import detector_daily as dd
import run_detector as rd
import detector_v2 as dv2

RESULTS = os.path.join(V2, "results")
L = []


def gap_lengths(mask_valid):
    """Lengths of consecutive-False runs in a boolean valid mask."""
    out = []
    run = 0
    for v in mask_valid:
        if v:
            if run:
                out.append(run)
                run = 0
        else:
            run += 1
    if run:
        out.append(run)
    return out


def main():
    r0, r1, c0, c1 = 34, 58, 54, 86
    dates, sm, pr, eto = rd.load_tile(r0, r1, c0, c1)
    nd = len(dates)
    sm_f = sm.reshape(nd, -1).T
    pr_f = pr.reshape(nd, -1).T
    eto_f = eto.reshape(nd, -1).T
    pct = dd.doy_percentile_matrix(sm_f, dates)
    epct = dd.doy_percentile_matrix(eto_f, dates)
    season_mask = (dates.month >= 4) & (dates.month <= 10)
    npix = sm_f.shape[0]
    L.append(f"pilot box pixels: {npix}; days: {nd}")

    # ---- gap statistics (Apr-Oct days) ----
    all_gaps = []
    for p in range(npix):
        all_gaps.extend(gap_lengths(np.isfinite(pct[p][season_mask])))
    g = np.array(all_gaps)
    L.append(f"\nGAPS (Apr-Oct, percentile series): {len(g)} gaps total")
    for lo, hi, lab in [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"),
                        (6, 10, "6-10"), (11, 10 ** 9, ">10")]:
        L.append(f"  len {lab}: {((g >= lo) & (g <= hi)).sum()} "
                 f"({((g >= lo) & (g <= hi)).mean():.3f})")
    L.append(f"  share of gaps <= 3 days: {(g <= 3).mean():.3f}; "
             f"share of invalid days in gaps <= 3: "
             f"{g[g <= 3].sum() / g.sum():.3f}")

    # ---- pass 1 / pass 2 with candidate parameters ----
    p1_all, p2_all, uncap = [], [], []
    taus = []
    for p in range(npix):
        r, c = r0 + p // (c1 - c0), c0 + p % (c1 - c0)
        diag = dd.pixel_diagnostics(sm_f[p], pr_f[p])
        taus.append(diag["tau"])
        t1 = dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p], diag, dates,
                        smooth=True)
        t2 = dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p], diag, dates,
                        smooth=False)
        for t in t1:
            t.update(row=r, col=c)
        for t in t2:
            t.update(row=r, col=c)
        p1_all.extend(t1)
        p2_all.extend(t2)
        if p % 4 == 0:
            tu = dv2.detect(pct[p], sm_f[p], pr_f[p], epct[p], diag,
                            dates, smooth=False, k_cap=1e9)
            for t in tu:
                t.update(row=r, col=c, tau=diag["tau"])
            uncap.extend(tu)
    taus = np.array(taus, dtype=float)
    L.append(f"\ntau: finite for {np.isfinite(taus).sum()}/{npix} pixels; "
             f"median {np.nanmedian(taus):.1f} d; "
             f"IQR [{np.nanquantile(taus, .25):.1f}, "
             f"{np.nanquantile(taus, .75):.1f}]")
    d1 = pd.DataFrame(p1_all)
    d2 = pd.DataFrame(p2_all)
    L.append(f"\nPASS 1 (smoothed): {len(d1)} transitions "
             f"(D2W {(d1['kind'] == 'D2W').sum() if len(d1) else 0}, "
             f"W2D {(d1['kind'] == 'W2D').sum() if len(d1) else 0})")
    L.append(f"PASS 2 (raw, candidate pixels = all here): {len(d2)} "
             f"transitions (D2W {(d2['kind'] == 'D2W').sum() if len(d2) else 0}, "
             f"W2D {(d2['kind'] == 'W2D').sum() if len(d2) else 0})")
    L.append("v1 pilot (read-only outputs): 5,310 transitions")
    # timing shift of matched pass1->pass2 transitions
    if len(d1) and len(d2):
        shifts = []
        for (r, c, k), g1 in d1.groupby(["row", "col", "kind"]):
            g2 = d2[(d2["row"] == r) & (d2["col"] == c)
                    & (d2["kind"] == k)]
            if not len(g2):
                continue
            a = pd.to_datetime(g1["mid_date"]).values
            b = pd.to_datetime(g2["mid_date"]).values
            for x in a:
                shifts.append(np.min(np.abs((b - x)
                                             .astype("timedelta64[D]")
                                             .astype(int))))
        shifts = np.array(shifts)
        L.append(f"matched pass-1 transitions: {len(shifts)}; "
                 f"|timing shift| days: median {np.median(shifts):.0f}, "
                 f"p90 {np.quantile(shifts, .9):.0f}, "
                 f"max {shifts.max() if len(shifts) else 0}")
    # per-pixel-season detection rate
    if len(d2):
        ps = d2.groupby(["row", "col", "year"]).size()
        L.append(f"pixel-seasons with >= 1 pass-2 transition: "
                 f"{len(ps)} of {npix * 24} "
                 f"({len(ps) / (npix * 24):.3f})")
    # ---- uncapped crossing durations (subsample) ----
    du = pd.DataFrame(uncap)
    if len(du):
        du["ratio"] = du["cross_valid_days"] / du["tau"]
        du.to_parquet(os.path.join(RESULTS, "pilot_diag_crossing.parquet"))
        L.append(f"\nUNCAPPED crossings (every 4th pixel; n={len(du)}):")
        for k, gg in [("all", du), ("D2W", du[du["kind"] == "D2W"]),
                      ("W2D", du[du["kind"] == "W2D"])]:
            if not len(gg):
                continue
            q = np.nanquantile(gg["cross_valid_days"], [.5, .75, .9, .95])
            qr = np.nanquantile(gg["ratio"], [.5, .75, .9, .95])
            L.append(f"  {k}: cross_valid days q50/75/90/95 = "
                     f"{np.round(q, 1)}; cross/tau = {np.round(qr, 2)}")
            for K in (2.0, 3.0, 4.0):
                cap = np.ceil(K * gg["tau"]).fillna(dv2.CAP_DEFAULT)
                L.append(f"    share excluded at K_CAP={K:.0f}: "
                         f"{(gg['cross_valid_days'] > cap).mean():.3f}")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(RESULTS, "pilot_diag_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
