#!/usr/bin/env python
"""nulls.py - the two pre-specified null models for the daily coupling
detector (BUILD_LOG.md Phase 3, nulls subsection).

Arms (the detector itself is NOT modified; detector_daily functions are
reused verbatim through the same per-pixel call sequence as
run_detector.run_tile):

  real       : observed soil moisture + observed precipitation.
  surrogate  : IAAFT surrogates of the soil-moisture series (real
               precipitation kept).  Breaks the pairing between the
               antecedent soil-moisture state and the precipitation
               forcing while preserving, per pixel, the marginal
               distribution of soil moisture, its autocorrelation
               (power spectrum, approximately) and its seasonal cycle
               (see iaaft_surrogate: the day-of-year climatology is
               removed before the transform and added back after, so
               the seasonal cycle is preserved exactly, not just in
               spectral power).
  swap       : real soil moisture + precipitation taken from a
               different year (+SHIFT years, wrapping inside
               2000-2023, same month-day calendar alignment).  Each
               series keeps its own structure; the physical
               state-response linkage is broken.  Reference ET is NOT
               swapped: the pre-specified null swaps precipitation
               only.  The drydown segments, the R(theta) curve and the
               wet-entry rain confirmation all consume the swapped
               precipitation, so the whole precipitation linkage is
               broken, as specified.

Gap / mask handling for the surrogate arm (documented choice):
  The detector's input soil-moisture series carries NaNs (quality
  mask).  IAAFT is generated on the VALID SUBSERIES ONLY: the valid
  values (for the anomaly series, the valid anomalies) are taken in
  chronological order, gaps are compressed out, the transform runs on
  that contiguous series, and the surrogate values are written back to
  exactly the original valid positions.  The valid-data mask of the
  surrogate is therefore identical to the real mask, position by
  position.  Cost of this choice: lag distances that straddle a gap
  are shortened in the compressed series, so autocorrelation across
  long gaps is only approximately preserved.  This is stated here
  rather than hidden; the alternative (interpolating gaps before the
  transform) would invent data the product did not retrieve.

Outputs (checkpointed per 12x12 tile, resumable like run_detector):
  results/nulls_{tag}_transitions_r{RR}_c{CC}.parquet
  results/nulls_{tag}_pixel_seasons_r{RR}_c{CC}.parquet
with columns as in run_detector plus `arm` in
{'real', 'surrogate', 'swap'} and `rep` (-1 for real/swap, 0..n-1 for
surrogate replicates).  Existing tile files are skipped unless --force.

Usage (pilot box, the run recorded in BUILD_LOG.md):
  python nulls.py --box 36 42 -112 -104 --tag pilot --reps 10 \
      --shift-years 5 --seed 20261215 --workers 4
  python nulls.py --tag pilot --compare-only

CONUS extension: the same command with a larger --box (or no --box for
the full window) and a different --tag.  Loading is done in chunks of
--chunk-rows x --chunk-cols window cells (default: the whole box in
one load, which suits the pilot; for CONUS set the chunk to the tile
size, e.g. --chunk-rows 12 --chunk-cols 12, to bound memory).  Never
use the default (empty) tag: that tag namespace belongs to the main
detector run.
"""
import os, sys, glob, json, argparse, time, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector_daily as dd
import run_detector as rd

BUILD = rd.BUILD
RESULTS = rd.RESULTS
WLAT, WLON = rd.WLAT, rd.WLON

# ---------------------------------------------------------------- IAAFT

def iaaft(x, n_iter=100, rng=None):
    """Standard IAAFT surrogate of a 1-D contiguous series.

    Iteratively imposes the original Fourier amplitudes and the
    original rank-order (amplitude) distribution.  Returns a series
    with exactly the original sorted values and approximately the
    original power spectrum."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 16:
        return x.copy()
    rng = rng or np.random.default_rng()
    sorted_x = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    s = rng.permutation(x)
    for _ in range(n_iter):
        S = np.fft.rfft(s)
        phase = np.angle(S)
        s = np.fft.irfft(amp * np.exp(1j * phase), n=n)
        # rank-order remap onto the original amplitude distribution
        order = np.argsort(s, kind="stable")
        s[order] = sorted_x
    return s


def doy_climatology(sm, dates):
    """Per-day-of-year mean of a (ndays,) series (NaN-aware).  doy with
    no valid value fall back to the mean of neighbouring doy, then to
    the global mean."""
    doy = dates.dayofyear.values
    clim = np.full(366, np.nan)
    for d in range(366):
        v = sm[doy == d + 1]
        v = v[np.isfinite(v)]
        if len(v):
            clim[d] = v.mean()
    if np.isnan(clim).any():
        idx = np.arange(366)
        ok = np.isfinite(clim)
        clim = np.interp(idx, idx[ok], clim[ok], period=366)
    return clim


def iaaft_surrogate(sm, dates, rng, n_iter=100):
    """Season-preserving IAAFT surrogate of one pixel's soil-moisture
    series, on the valid subseries, re-masked to the original mask.

    Returns (surrogate, info) where info counts clipped values.
    The day-of-year climatology is subtracted, the anomalies on valid
    days are IAAFT-transformed (gaps compressed), and the climatology
    is added back.  The result is clipped to the physical input range
    [0, 0.65] that load_tile's quality mask enforces on the real
    series (clipping is counted, not silent)."""
    sm = np.asarray(sm, dtype=np.float64)
    valid = np.isfinite(sm)
    out = np.full_like(sm, np.nan)
    if valid.sum() < 365:
        out[valid] = sm[valid]
        return out.astype(np.float32), {"n_clipped": 0, "short": True}
    clim = doy_climatology(sm, dates)
    clim_series = clim[dates.dayofyear.values - 1]
    anom_valid = sm[valid] - clim_series[valid]
    surr_anom = iaaft(anom_valid, n_iter=n_iter, rng=rng)
    vals = clim_series[valid] + surr_anom
    n_clip = int(((vals < 0.0) | (vals > 0.65)).sum())
    vals = np.clip(vals, 0.0, 0.65)
    out[valid] = vals
    return out.astype(np.float32), {"n_clipped": n_clip, "short": False}


# ------------------------------------------------------------ forcing swap

def swap_index(dates, shift_years=5, year0=2000, year1=2023):
    """Source-day index for the +shift_years forcing swap.

    For each target day (year y, month m, day d) the source is the
    same month-day in year year0 + (y - year0 + shift) mod (span).
    Feb 29 targets whose source year is not a leap year take Feb 28
    of the source year (the only calendar collision in 2000-2023)."""
    span = year1 - year0 + 1
    pos = {d: i for i, d in enumerate(dates)}
    ix = np.empty(len(dates), dtype=int)
    for i, d in enumerate(dates):
        y2 = year0 + (d.year - year0 + shift_years) % span
        try:
            src = pd.Timestamp(year=y2, month=d.month, day=d.day)
        except ValueError:  # Feb 29 -> Feb 28 in a non-leap source year
            src = pd.Timestamp(year=y2, month=2, day=28)
        ix[i] = pos[src]
    return ix


def swap_series(arr, dates, shift_years=5):
    """Apply the year swap along the last (time) axis of arr."""
    return arr[..., swap_index(dates, shift_years)]


# ------------------------------------------------------------ pixel worker

def _pixel_rows(args):
    """One pixel through the detector, exactly as run_detector does.
    args: (r, c, sm, pr, pct, epct, dates) -> (ps_rows, tr_rows)."""
    r, c, sm, pr, pct, epct, dates = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diag = dd.pixel_diagnostics(sm, pr)
        trs, _ = dd.run_state_machine(pct, sm, pr, epct, diag, dates)
    ss = dd.season_scores(trs)
    season_mask = (dates.month >= 4) & (dates.month <= 10)
    valid_season = np.isfinite(sm[season_mask])
    yrs = dates.year.values[season_mask]
    cov = {y: float(valid_season[yrs == y].mean()) for y in np.unique(yrs)}
    ps = []
    for y in range(2000, 2024):
        s = ss.get(y, (np.nan, np.nan, np.nan, 0))
        ps.append({"row": r, "col": c, "year": y, "score": s[0],
                   "score_d2w": s[1], "score_w2d": s[2],
                   "n_transitions": s[3], "tau": diag["tau"],
                   "theta_star": diag["theta_star"],
                   "n_segments": diag["n_segments"],
                   "n_events": diag["n_events"],
                   "season_valid_frac": cov.get(y, np.nan)})
    tr = [{"row": r, "col": c, "year": t["year"], "kind": t["kind"],
           "mid_date": str(dates[t["mid_ix"]].date()),
           "score": t.get("score", np.nan),
           "lag_days": t.get("lag_days", np.nan),
           "gate": t.get("gate", np.nan), "A": t.get("A", np.nan),
           "rho": t.get("rho", np.nan),
           "demand_pct": t.get("demand_pct", np.nan)} for t in trs]
    return ps, tr


def _surrogate_pixel(args):
    p, sm, dates, seed, rep = args
    # Deterministic per (seed, chunk pixel position, replicate).
    rng = np.random.default_rng(np.random.SeedSequence([seed, p, rep]))
    s, info = iaaft_surrogate(sm, dates, rng)
    return p, s, info["n_clipped"]


# ------------------------------------------------------------ chunk runner

def run_chunk(r_lo, r_hi, c_lo, c_hi, tag, reps, seed, shift_years,
              workers, tile=12, force=False):
    """Load one chunk of the window once, run all arms, and write the
    per-tile checkpoint parquets inside it."""
    tiles = [(r0, min(r0 + tile, r_hi), c0, min(c0 + tile, c_hi))
             for r0 in range(r_lo, r_hi, tile)
             for c0 in range(c_lo, c_hi, tile)]
    todo = []
    for t in tiles:
        f = os.path.join(RESULTS, f"nulls_{tag}_pixel_seasons"
                                  f"_r{t[0]:03d}_c{t[2]:03d}.parquet")
        if os.path.exists(f) and not force:
            print(f"tile r{t[0]} c{t[2]}: exists, skip", flush=True)
        else:
            todo.append(t)
    if not todo:
        return
    t_load = time.time()
    dates, sm, pr, eto = rd.load_tile(r_lo, r_hi, c_lo, c_hi)
    print(f"chunk r{r_lo}-{r_hi} c{c_lo}-{c_hi}: loaded "
          f"{sm.shape} in {time.time() - t_load:.0f}s", flush=True)
    nd = len(dates)
    h, w = r_hi - r_lo, c_hi - c_lo
    sm_f = sm.reshape(nd, -1).T.astype(np.float64)   # (npix, ndays)
    pr_f = pr.reshape(nd, -1).T
    eto_f = eto.reshape(nd, -1).T
    epct = dd.doy_percentile_matrix(eto_f, dates)
    pct_real = dd.doy_percentile_matrix(sm_f.astype(np.float32), dates)
    pr_swap = swap_series(pr_f, dates, shift_years)

    arms = [("real", -1, sm_f, pr_f, pct_real),
            ("swap", -1, sm_f, pr_swap, pct_real)]
    surr_pct_cache = {}
    # surrogate soil-moisture arrays are built per replicate (needed
    # for the percentile matrix, which is a whole-chunk operation)
    surr_sm = {}
    for rep in range(reps):
        args = [(p, sm_f[p], dates, seed, rep)
                for p in range(sm_f.shape[0])]
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as ex:
                got = list(ex.map(_surrogate_pixel, args))
        else:
            got = [_surrogate_pixel(a) for a in args]
        arr = np.empty_like(sm_f, dtype=np.float32)
        nclip = 0
        for p, s, nc in got:
            arr[p] = s
            nclip += nc
        surr_sm[rep] = arr
        print(f"surrogate rep {rep}: built, {nclip} values clipped "
              f"to [0, 0.65]", flush=True)
    for rep in range(reps):
        pct_s = dd.doy_percentile_matrix(surr_sm[rep], dates)
        arms.append(("surrogate", rep, surr_sm[rep].astype(np.float64),
                     pr_f, pct_s))

    # accumulate rows per tile
    tile_ps = {t: [] for t in todo}
    tile_tr = {t: [] for t in todo}

    def tile_of(r, c):
        for t in todo:
            if t[0] <= r < t[1] and t[2] <= c < t[3]:
                return t
        return None

    for arm, rep, sm_a, pr_a, pct_a in arms:
        t0 = time.time()
        tasks = []
        for p in range(sm_a.shape[0]):
            r, c = r_lo + p // w, c_lo + p % w
            if tile_of(r, c) is None:
                continue
            tasks.append((r, c, sm_a[p].astype(np.float32),
                          pr_a[p], pct_a[p], epct[p], dates))
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_pixel_rows, tasks, chunksize=8))
        else:
            results = [_pixel_rows(t) for t in tasks]
        for (ps_rows, tr_rows), task in zip(results, tasks):
            t = tile_of(task[0], task[1])
            for row in ps_rows:
                row = dict(row, arm=arm, rep=rep)
                tile_ps[t].append(row)
            for row in tr_rows:
                row = dict(row, arm=arm, rep=rep)
                tile_tr[t].append(row)
        print(f"arm {arm} rep {rep}: {time.time() - t0:.0f}s", flush=True)

    for t in todo:
        pd.DataFrame(tile_ps[t]).to_parquet(os.path.join(
            RESULTS, f"nulls_{tag}_pixel_seasons"
                     f"_r{t[0]:03d}_c{t[2]:03d}.parquet"))
        pd.DataFrame(tile_tr[t]).to_parquet(os.path.join(
            RESULTS, f"nulls_{tag}_transitions"
                     f"_r{t[0]:03d}_c{t[2]:03d}.parquet"))
        print(f"tile r{t[0]} c{t[2]}: wrote {len(tile_ps[t])} "
              f"pixel-seasons, {len(tile_tr[t])} transitions", flush=True)


# ------------------------------------------------------------ comparison

def compare(tag, out_prefix=None, n_boot=2000, seed=20261215):
    """Distribution comparison, real vs each null arm.  Writes
    results/nulls_{tag}_comparison.json and .md and returns the dict.

    Family of primary tests (declared here, before the numbers):
    Mann-Whitney U, one-sided (real > null), on finite scores, for
    {surrogate-pooled, swap} x {D2W transitions, W2D transitions,
    pixel-season scores} = 6 tests.  Raw p-values are reported with
    the family size; Bonferroni-adjusted values are given alongside.
    Percentile bootstrap CIs on the median difference accompany each
    Mann-Whitney test.  For the surrogate arm, replicate-level spread
    (per-replicate medians) is reported as well."""
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(seed)
    tr = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(
        os.path.join(RESULTS, f"nulls_{tag}_transitions_*.parquet")))],
        ignore_index=True)
    ps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(
        os.path.join(RESULTS, f"nulls_{tag}_pixel_seasons_*.parquet")))],
        ignore_index=True)

    def summ(df):
        fin = df[np.isfinite(df["score"])]
        return {"n": int(len(df)),
                "share_finite": float(np.isfinite(df["score"]).mean())
                if len(df) else np.nan,
                "median": float(fin["score"].median()) if len(fin)
                else np.nan,
                "p90": float(fin["score"].quantile(0.9)) if len(fin)
                else np.nan}

    def boot_med_diff(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        if len(a) < 5 or len(b) < 5:
            return [np.nan, np.nan]
        diffs = []
        for _ in range(n_boot):
            diffs.append(np.median(rng.choice(a, len(a), replace=True))
                         - np.median(rng.choice(b, len(b),
                                                replace=True)))
        return [float(np.percentile(diffs, 2.5)),
                float(np.percentile(diffs, 97.5))]

    out = {"tag": tag, "family_size": 6, "tests": {}, "summaries": {}}
    real_tr = tr[tr.arm == "real"]
    real_ps = ps[ps.arm == "real"]
    out["summaries"]["real"] = {
        "transitions_all": summ(real_tr),
        "transitions_D2W": summ(real_tr[real_tr.kind == "D2W"]),
        "transitions_W2D": summ(real_tr[real_tr.kind == "W2D"]),
        "pixel_seasons": summ(real_ps),
        "share_ps_ge_0.5": float((real_ps["score"] >= 0.5).mean())}
    for arm in ["surrogate", "swap"]:
        a_tr, a_ps = tr[tr.arm == arm], ps[ps.arm == arm]
        out["summaries"][arm] = {
            "transitions_all": summ(a_tr),
            "transitions_D2W": summ(a_tr[a_tr.kind == "D2W"]),
            "transitions_W2D": summ(a_tr[a_tr.kind == "W2D"]),
            "pixel_seasons": summ(a_ps),
            "share_ps_ge_0.5": float((a_ps["score"] >= 0.5).mean())}
        for label, rdf, adf in [
                ("D2W", real_tr[real_tr.kind == "D2W"],
                 a_tr[a_tr.kind == "D2W"]),
                ("W2D", real_tr[real_tr.kind == "W2D"],
                 a_tr[a_tr.kind == "W2D"]),
                ("pixel_seasons", real_ps, a_ps)]:
            x = rdf["score"][np.isfinite(rdf["score"])].values
            y = adf["score"][np.isfinite(adf["score"])].values
            u = mannwhitneyu(x, y, alternative="greater")
            key = f"{arm}:{label}"
            out["tests"][key] = {
                "mannwhitney_U": float(u.statistic),
                "p_raw_onesided_real_greater": float(u.pvalue),
                "p_bonferroni_family6": float(min(1.0, u.pvalue * 6)),
                "median_diff_real_minus_null":
                    float(np.median(x) - np.median(y)),
                "median_diff_boot95CI": boot_med_diff(x, y)}
    # surrogate replicate spread (transition medians by kind + pooled)
    reps = {}
    for rep, g in tr[tr.arm == "surrogate"].groupby("rep"):
        reps[int(rep)] = {
            "median_all": float(g["score"].median()),
            "median_D2W": float(g[g.kind == "D2W"]["score"].median()),
            "median_W2D": float(g[g.kind == "W2D"]["score"].median())}
    out["surrogate_replicates"] = reps
    for kind_key, real_key in [("median_all", None),
                               ("median_D2W", "D2W"),
                               ("median_W2D", "W2D")]:
        rep_meds = np.array([v[kind_key] for v in reps.values()])
        if real_key is None:
            rm = out["summaries"]["real"]["transitions_all"]["median"]
        else:
            rm = out["summaries"]["real"][f"transitions_{real_key}"][
                "median"]
        out.setdefault("replicate_level", {})[kind_key] = {
            "real_median": float(rm),
            "rep_median_min": float(rep_meds.min()),
            "rep_median_max": float(rep_meds.max()),
            "rep_median_mean": float(rep_meds.mean()),
            "empirical_p_rep_median_ge_real":
                float((1 + (rep_meds >= rm).sum()) / (1 + len(rep_meds)))}
    base = out_prefix or os.path.join(RESULTS, f"nulls_{tag}_comparison")
    with open(base + ".json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    lines = [f"# Null-model comparison (tag {tag})", "",
             "Raw p-values are one-sided Mann-Whitney (real > null); "
             "family size = 6 primary tests; Bonferroni column "
             "multiplies by 6.", ""]
    for k, v in out["tests"].items():
        lines.append(f"- {k}: median diff {v['median_diff_real_minus_null']:.4f} "
                     f"(boot 95% CI {v['median_diff_boot95CI']}), "
                     f"p_raw={v['p_raw_onesided_real_greater']:.3g}, "
                     f"p_bonf={v['p_bonferroni_family6']:.3g}")
    with open(base + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", nargs=4, type=float, default=None,
                    help="lat0 lat1 lon0 lon1 (window selection)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tile", type=int, default=12)
    ap.add_argument("--chunk-rows", type=int, default=None)
    ap.add_argument("--chunk-cols", type=int, default=None)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--shift-years", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    if a.compare_only:
        out = compare(a.tag)
        print(json.dumps(out, indent=1, default=float))
        return
    if a.box:
        lat0, lat1, lon0, lon1 = a.box
        rows = np.where((WLAT >= lat0) & (WLAT <= lat1))[0]
        cols = np.where((WLON >= lon0) & (WLON <= lon1))[0]
        r_lo, r_hi = int(rows.min()), int(rows.max()) + 1
        c_lo, c_hi = int(cols.min()), int(cols.max()) + 1
    else:
        r_lo, r_hi, c_lo, c_hi = 0, len(WLAT), 0, len(WLON)
    cr = a.chunk_rows or (r_hi - r_lo)
    cc = a.chunk_cols or (c_hi - c_lo)
    for cr0 in range(r_lo, r_hi, cr):
        for cc0 in range(c_lo, c_hi, cc):
            run_chunk(cr0, min(cr0 + cr, r_hi), cc0,
                      min(cc0 + cc, c_hi), a.tag, a.reps, a.seed,
                      a.shift_years, a.workers, tile=a.tile,
                      force=a.force)
    out = compare(a.tag)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
