#!/usr/bin/env python
"""nulls_v2.py - the two pre-specified nulls under the v2 pipeline.

Same arms and construction as v1 (code/nulls.py, imported for its
IAAFT and forcing-swap machinery):
  real      : observed soil moisture + observed precipitation.
  surrogate : 10 IAAFT replicates of the soil-moisture series (real
              precipitation kept) — breaks antecedent-state/response
              pairing while preserving the marginal distribution,
              autocorrelation (approximately) and the seasonal cycle.
  swap      : real soil moisture + precipitation from +5 years.

The v2 pipeline (pixel diagnostics + two-pass detection, pass 2 run
for every pixel here so the null comparison is not entangled with
screening) is run per pixel per arm. The comparison statistics are
DETECTION statistics, as frozen in PREREGISTRATION_V2.md:
per-pixel-season transition counts (D2W, W2D, pooled). Primary tests:
Mann-Whitney U one-sided (real > null) on the per-pixel-season counts
for {surrogate, swap} x {D2W, W2D, pooled} = 6 tests, Bonferroni
corrected, with a percentile bootstrap (2,000 resamples) on the mean
count difference. Also reported: share of pixel-seasons with >= 1
transition, by arm.

Pilot box only (lat 36-42, lon -112..-104), as v1.
Usage: python nulls_v2.py [--workers 3]
Writes results/nulls_v2_comparison.{json,md} and per-arm transition
parquets results/nulls_v2_{arm}_transitions.parquet.
"""
import os, sys, json, argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
V1 = os.path.dirname(V2)
V1CODE = os.path.join(V1, "code")
sys.path.insert(0, V1CODE)
sys.path.insert(0, HERE)
import detector_daily as dd
import run_detector as rd
import detector_v2 as dv2
import nulls as v1nulls

RESULTS = os.path.join(V2, "results")
SEED = 20261215
REPS = 10
SHIFT = 5


def _pixel(args):
    p, sm, pr, eto, dates = args
    diag = dd.pixel_diagnostics(sm, pr)
    pct = dd.doy_percentile_matrix(sm[None, :], dates)[0]
    epct = dd.doy_percentile_matrix(eto[None, :], dates)[0]
    trs = dv2.detect(pct, sm, pr, epct, diag, dates, smooth=False)
    return p, trs


def run_arm(sm_f, pr_f, eto_f, dates, workers):
    """Run the v2 detector (pass 2 form) on every pixel of the box."""
    args = [(p, sm_f[p], pr_f[p], eto_f[p], dates)
            for p in range(sm_f.shape[0])]
    out = [None] * len(args)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, trs in ex.map(_pixel, args):
            out[p] = trs
    return out


def counts_frame(trs_by_pixel, npix, arm, rep):
    rows = []
    for p, trs in enumerate(trs_by_pixel):
        by = {}
        for t in trs:
            by.setdefault(t["year"], []).append(t)
        for y in range(2000, 2024):
            ys = by.get(y, [])
            rows.append({"pixel": p, "year": y, "arm": arm, "rep": rep,
                         "n_d2w": sum(1 for t in ys
                                      if t["kind"] == "D2W"),
                         "n_w2d": sum(1 for t in ys
                                      if t["kind"] == "W2D")})
    df = pd.DataFrame(rows)
    df["n_all"] = df["n_d2w"] + df["n_w2d"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    r0, r1, c0, c1 = 34, 58, 54, 86
    dates, sm, pr, eto = rd.load_tile(r0, r1, c0, c1)
    nd = len(dates)
    sm_f = sm.reshape(nd, -1).T
    pr_f = pr.reshape(nd, -1).T
    eto_f = eto.reshape(nd, -1).T
    npix = sm_f.shape[0]
    print(f"box pixels {npix}", flush=True)

    frames = []
    # real
    trs = run_arm(sm_f, pr_f, eto_f, dates, a.workers)
    frames.append(counts_frame(trs, npix, "real", -1))
    print("real done", flush=True)
    # swap
    pr_sw = np.stack([v1nulls.swap_series(pr_f[p], dates, SHIFT)
                      for p in range(npix)])
    trs = run_arm(sm_f, pr_sw, eto_f, dates, a.workers)
    frames.append(counts_frame(trs, npix, "swap", -1))
    print("swap done", flush=True)
    # surrogates
    rng_master = np.random.default_rng(SEED)
    for rep in range(REPS):
        sm_su = np.empty_like(sm_f)
        for p in range(npix):
            rng = np.random.default_rng(rng_master.integers(0, 2 ** 31))
            sm_su[p] = v1nulls.iaaft_surrogate(sm_f[p], dates, rng)[0]
        trs = run_arm(sm_su, pr_f, eto_f, dates, a.workers)
        frames.append(counts_frame(trs, npix, "surrogate", rep))
        print(f"surrogate rep {rep} done", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(os.path.join(RESULTS, "nulls_v2_counts.parquet"))

    real = df[df["arm"] == "real"]
    out = {"arms": {}, "tests": []}
    for arm in ["real", "swap", "surrogate"]:
        sub = df[df["arm"] == arm]
        out["arms"][arm] = {
            "mean_n_all": float(sub["n_all"].mean()),
            "share_seasons_ge1": float((sub["n_all"] >= 1).mean()),
            "mean_n_d2w": float(sub["n_d2w"].mean()),
            "mean_n_w2d": float(sub["n_w2d"].mean())}
    rng = np.random.default_rng(SEED)
    for arm in ["surrogate", "swap"]:
        null = df[df["arm"] == arm]
        for col in ["n_d2w", "n_w2d", "n_all"]:
            x = real[col].to_numpy(dtype=float)
            y = null[col].to_numpy(dtype=float)
            u = stats.mannwhitneyu(x, y, alternative="greater")
            # bootstrap on the mean difference
            diffs = []
            for _ in range(2000):
                diffs.append(rng.choice(x, len(x)).mean()
                             - rng.choice(y, len(y)).mean())
            lo, hi = np.quantile(diffs, [.025, .975])
            out["tests"].append({
                "null": arm, "stat": col, "p_raw": float(u.pvalue),
                "p_bonf": float(min(u.pvalue * 6, 1.0)),
                "mean_diff": float(x.mean() - y.mean()),
                "boot95": [float(lo), float(hi)]})
    with open(os.path.join(RESULTS, "nulls_v2_comparison.json"),
              "w") as f:
        json.dump(out, f, indent=1)
    lines = ["# Null-model comparison v2 (pilot box)", "",
             "Statistics: per-pixel-season transition counts. Family = "
             "6 primary tests; Bonferroni column multiplies by 6.", ""]
    for arm, s in out["arms"].items():
        lines.append(f"- {arm}: mean transitions/season "
                     f"{s['mean_n_all']:.4f} (D2W {s['mean_n_d2w']:.4f}, "
                     f"W2D {s['mean_n_w2d']:.4f}); share of pixel-seasons "
                     f"with >= 1 transition {s['share_seasons_ge1']:.4f}")
    lines.append("")
    for t in out["tests"]:
        lines.append(f"- {t['null']}:{t['stat']}: mean diff "
                     f"{t['mean_diff']:.4f} (boot 95% CI "
                     f"[{t['boot95'][0]:.4f}, {t['boot95'][1]:.4f}]), "
                     f"p_raw={t['p_raw']:.3g}, p_bonf={t['p_bonf']:.3g}")
    txt = "\n".join(lines) + "\n"
    print(txt)
    with open(os.path.join(RESULTS, "nulls_v2_comparison.md"),
              "w") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
