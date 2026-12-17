#!/usr/bin/env python
"""figures_pilot.py - diagnostic figures for pilot pixels.

For each chosen pixel: (1) one example season's daily soil moisture and
percentile series with state shading and scored transitions marked;
(2) the pixel's wetting-response bins R(theta) and drydown tau summary.
Written for human inspection of the detector's behaviour, not for the
manuscript. Usage: python figures_pilot.py r0 c0 r1 c1 ... (window rows
and cols) — picks, per pixel, its highest-scoring transition season.
"""
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector_daily as dd
import run_detector as rd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(BUILD, "figures")
os.makedirs(FIGDIR, exist_ok=True)


def pixel_fig(r, c):
    # load the tile containing this pixel
    t = rd.TILE if hasattr(rd, "TILE") else 12
    r0, c0 = (r // t) * t, (c // t) * t
    dates, sm, pr, eto = rd.load_tile(r0, r0 + t, c0, c0 + t)
    i, j = r - r0, c - c0
    s = sm[:, i, j]; p = pr[:, i, j]; e = eto[:, i, j]
    pct = dd.doy_percentile_matrix(s[None, :], dates)[0]
    epct = dd.doy_percentile_matrix(e[None, :], dates)[0]
    diag = dd.pixel_diagnostics(s, p)
    trs, state = dd.run_state_machine(pct, s, p, epct, diag, dates)
    if not trs:
        print(f"pixel {r},{c}: no in-season transitions")
        return
    scored = [t_ for t_ in trs if np.isfinite(t_.get("score", np.nan))]
    best = max(scored or trs, key=lambda t_: t_.get("score", -1))
    yr = best["year"]
    sel = (dates.year == yr) & (dates.month >= 3) & (dates.month <= 11)
    ix = np.where(sel)[0]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax = axes[0]
    ax.plot(dates[ix], s[ix], lw=0.7, color="k")
    ax.set_ylabel("SM (m3/m3)")
    st = state[ix]
    for k, col in [(1, "tan"), (2, "steelblue")]:
        m = st == k
        ax.fill_between(dates[ix], 0, 0.7, where=m, color=col, alpha=0.35,
                        step="mid")
    for t_ in trs:
        if t_["year"] == yr:
            ax.axvline(dates[t_["mid_ix"]], color="red", lw=1)
            ax.annotate(f"{t_['kind']} s={t_.get('score', float('nan')):.2f}",
                        (dates[t_["mid_ix"]], 0.62), fontsize=7, color="red")
    ax.set_title(f"pixel row {r} col {c} ({rd.WLAT[r]:.3f}, {rd.WLON[c]:.3f}) "
                 f"season {yr}; tau={diag['tau']:.1f} d, "
                 f"theta*={diag['theta_star']:.3f}, "
                 f"segments={diag['n_segments']}, events={diag['n_events']}")
    ax = axes[1]
    ax.plot(dates[ix], pct[ix], lw=0.7, color="k")
    for y, ls in [(20, "--"), (80, "--"), (30, ":"), (70, ":")]:
        ax.axhline(y, color="grey", ls=ls, lw=0.6)
    ax.set_ylabel("DOY percentile")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    out = os.path.join(FIGDIR, f"pilot_pixel_{r}_{c}_{yr}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    args = [int(x) for x in sys.argv[1:]]
    for k in range(0, len(args), 2):
        pixel_fig(args[k], args[k + 1])
