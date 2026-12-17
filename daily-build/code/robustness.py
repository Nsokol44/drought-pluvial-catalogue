#!/usr/bin/env python
"""robustness.py - Phase 3 one-at-a-time parameter robustness sweeps.

Baseline parameters DO NOT change: this measures sensitivity only.
Each variant is run by monkeypatching detector_daily module constants
(and, for V7/V8, run_detector.load_tile with a replicated slab loader
whose masking expression differs), then calling run_detector.run_tile
at tile size 12. Tags are all rob_* so the concurrent default-tag CONUS
run is never touched. The pilot box reuses the existing "pilot" outputs
as its baseline; the Midwest box baseline is run with tag rob_base.

Usage:
  python robustness.py [--variants v1,v2,...] [--boxes pilot,midwest]
  python robustness.py --summarize
"""
import os, sys, glob, json, argparse, time
import numpy as np
import pandas as pd
import netCDF4

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detector_daily as dd
import run_detector as rd

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BUILD, "results")

BASELINE = dict(P_DRY_IN=dd.P_DRY_IN, P_DRY_OUT=dd.P_DRY_OUT,
                P_WET_IN=dd.P_WET_IN, P_WET_OUT=dd.P_WET_OUT,
                N_DRY=dd.N_DRY, N_WET=dd.N_WET,
                WET_RAIN_MIN=dd.WET_RAIN_MIN)

BOXES = {
    "pilot":   (36.0, 42.0, -112.0, -104.0),
    "midwest": (38.0, 44.0, -96.0, -88.0),
}
BASE_TAG = {"pilot": "pilot", "midwest": "rob_base"}

# variant -> (dd constant overrides, mask_mode)
VARIANTS = {
    "rob_base": ({}, "baseline"),
    "rob_v1": ({"N_DRY": 7}, "baseline"),
    "rob_v2": ({"N_DRY": 14}, "baseline"),
    "rob_v3": ({"N_WET": 3}, "baseline"),
    "rob_v4": ({"N_WET": 7}, "baseline"),
    "rob_v5": ({"P_DRY_IN": 15.0, "P_DRY_OUT": 25.0,
                "P_WET_IN": 85.0, "P_WET_OUT": 75.0}, "baseline"),
    "rob_v6": ({"P_DRY_IN": 25.0, "P_DRY_OUT": 35.0,
                "P_WET_IN": 75.0, "P_WET_OUT": 65.0}, "baseline"),
    "rob_v7": ({}, "strict"),   # any flag != 0 masked + unc + range
    "rob_v8": ({}, "nounc"),    # flag bits + range only, no unc screen
}
DESCR = {
    "rob_base": "baseline (Midwest only; pilot baseline is tag 'pilot')",
    "rob_v1": "N_DRY=7",
    "rob_v2": "N_DRY=14",
    "rob_v3": "N_WET=3",
    "rob_v4": "N_WET=7",
    "rob_v5": "entry pct 15/85, exits 25/75",
    "rob_v6": "entry pct 25/75, exits 35/65",
    "rob_v7": "strict quality mask (flag != 0, plus unc and range)",
    "rob_v8": "no uncertainty screen (flag bits + range only)",
}


def box_tiles(box):
    lat0, lat1, lon0, lon1 = BOXES[box]
    rows = np.where((rd.WLAT >= lat0) & (rd.WLAT <= lat1))[0]
    cols = np.where((rd.WLON >= lon0) & (rd.WLON <= lon1))[0]
    r_lo, r_hi = int(rows.min()), int(rows.max()) + 1
    c_lo, c_hi = int(cols.min()), int(cols.max()) + 1
    tiles = []
    for r0 in range(r_lo, r_hi, 12):
        for c0 in range(c_lo, c_hi, 12):
            tiles.append((r0, min(r0 + 12, r_hi), c0, min(c0 + 12, c_hi)))
    return tiles


def load_tile_masked(r0, r1, c0, c1, mask_mode):
    """Replicate run_detector.load_tile's slab loading, with the
    masking expression changed per mask_mode ('strict' or 'nounc').
    Everything else (file order, grid permutation, date sort) is
    identical to run_detector.load_tile."""
    sm_parts, pr_parts, eto_parts, times = [], [], [], []
    cci_files = sorted(glob.glob(os.path.join(rd.CCI_DIR, "cci_daily_*.nc")))
    forc_files = sorted(glob.glob(os.path.join(rd.FORCING_DIR, "forcing_*.nc")))
    if len(cci_files) != len(forc_files):
        raise RuntimeError(f"stack mismatch: {len(cci_files)} CCI vs "
                           f"{len(forc_files)} forcing monthly files")

    def slab_for(ds, var, perm):
        rperm, cperm = perm
        rows = np.where((rperm >= r0) & (rperm < r1))[0]
        cols = np.where((cperm >= c0) & (cperm < c1))[0]
        slab = np.asarray(ds[var][:, rows][:, :, cols], dtype=np.float32)
        ordr = np.argsort(rperm[rows]); ordc = np.argsort(cperm[cols])
        return slab[:, ordr][:, :, ordc]

    perm_c = perm_f = None
    for cf, ff in zip(cci_files, forc_files):
        ds = netCDF4.Dataset(cf)
        if perm_c is None:
            perm_c = rd._file_grid_perm(ds)
        sm_slab = slab_for(ds, "sm", perm_c)
        flag_slab = slab_for(ds, "flag", perm_c)
        if mask_mode == "strict":
            unc_slab = slab_for(ds, "sm_uncertainty", perm_c)
            bad = (flag_slab.astype(np.int32) != 0) \
                | (unc_slab > 0.05) | (sm_slab < 0.0) | (sm_slab > 0.65)
        elif mask_mode == "nounc":
            bad = ((flag_slab.astype(np.int32) & 45) != 0) \
                | (sm_slab < 0.0) | (sm_slab > 0.65)
        else:
            raise ValueError(mask_mode)
        sm_slab = np.where(bad, np.nan, sm_slab).astype(np.float32)
        sm_parts.append(sm_slab)
        t = netCDF4.num2date(ds["time"][:], ds["time"].units,
                             only_use_cftime_datetimes=False)
        times.extend(pd.to_datetime(list(t)))
        ds.close()
        df = netCDF4.Dataset(ff)
        if perm_f is None:
            perm_f = rd._file_grid_perm(df)
        pr_parts.append(slab_for(df, "pr", perm_f))
        eto_parts.append(slab_for(df, "eto", perm_f))
        df.close()
    dates = pd.DatetimeIndex(times)
    order = np.argsort(dates.values)
    return (dates[order],
            np.concatenate(sm_parts)[order],
            np.concatenate(pr_parts)[order],
            np.concatenate(eto_parts)[order])


def run_variant(tag, boxes):
    overrides, mask_mode = VARIANTS[tag]
    orig_load = rd.load_tile
    try:
        for k, v in BASELINE.items():
            setattr(dd, k, v)
        for k, v in overrides.items():
            setattr(dd, k, v)
        if mask_mode != "baseline":
            rd.load_tile = lambda r0, r1, c0, c1, _m=mask_mode: \
                load_tile_masked(r0, r1, c0, c1, _m)
        else:
            rd.load_tile = orig_load
        for box in boxes:
            if tag == "rob_base" and box == "pilot":
                continue  # pilot baseline already exists as tag 'pilot'
            for (r0, r1, c0, c1) in box_tiles(box):
                done = os.path.join(
                    RESULTS, f"pixel_seasons_{tag}_r{r0:03d}_c{c0:03d}.parquet")
                if os.path.exists(done):
                    print(f"{tag} {box} r{r0} c{c0}: exists, skip", flush=True)
                    continue
                t0 = time.time()
                nps, ntr = rd.run_tile(r0, r1, c0, c1, tag=tag)
                print(f"{tag} {box} r{r0} c{c0}: {nps} pixel-seasons, "
                      f"{ntr} transitions, {time.time()-t0:.0f}s", flush=True)
    finally:
        for k, v in BASELINE.items():
            setattr(dd, k, v)
        rd.load_tile = orig_load


# ---------------- summary ----------------

def load_box(tag, box):
    trs, pss = [], []
    for (r0, r1, c0, c1) in box_tiles(box):
        tf = os.path.join(RESULTS, f"transitions_{tag}_r{r0:03d}_c{c0:03d}.parquet")
        pf = os.path.join(RESULTS, f"pixel_seasons_{tag}_r{r0:03d}_c{c0:03d}.parquet")
        if not (os.path.exists(tf) and os.path.exists(pf)):
            return None, None
        trs.append(pd.read_parquet(tf)); pss.append(pd.read_parquet(pf))
    return pd.concat(trs, ignore_index=True), pd.concat(pss, ignore_index=True)


def metrics(tr, ps):
    out = {}
    for kind in ("ALL", "D2W", "W2D"):
        sub = tr if kind == "ALL" else tr[tr["kind"] == kind]
        fin = sub[np.isfinite(sub["score"])]
        out[f"n_{kind}"] = len(sub)
        out[f"finite_share_{kind}"] = (len(fin) / len(sub)) if len(sub) else np.nan
        out[f"median_score_{kind}"] = float(fin["score"].median()) if len(fin) else np.nan
        out[f"p90_score_{kind}"] = float(fin["score"].quantile(0.9)) if len(fin) else np.nan
    out["n_pixel_seasons"] = len(ps)
    out["share_ps_ge05"] = float((ps["score"] >= 0.5).mean()) if len(ps) else np.nan
    pix_tau = ps.drop_duplicates(subset=["row", "col"])["tau"]
    out["median_tau"] = float(pix_tau.median()) if pix_tau.notna().any() else np.nan
    out["share_ps_finite"] = float(np.isfinite(ps["score"]).mean()) if len(ps) else np.nan
    return out


def summarize():
    rows = []
    era_rows = []
    for box in ("pilot", "midwest"):
        base_tr, base_ps = load_box(BASE_TAG[box], box)
        if base_tr is None:
            print(f"WARNING: baseline missing for {box}")
            continue
        bm = metrics(base_tr, base_ps)
        entries = [("baseline", BASE_TAG[box], bm)]
        for tag in VARIANTS:
            if tag == "rob_base":
                continue
            tr, ps = load_box(tag, box)
            if tr is None:
                print(f"WARNING: {tag} missing for {box}")
                continue
            entries.append((tag, tag, metrics(tr, ps)))
        for label, tag, m in entries:
            r = {"box": box, "variant": label, "tag": tag,
                 "description": DESCR.get(tag, "baseline")}
            r.update(m)
            for k in ("n_ALL", "n_D2W", "n_W2D", "median_score_ALL",
                      "median_score_D2W", "median_score_W2D",
                      "p90_score_ALL", "share_ps_ge05", "median_tau"):
                b = bm[k]
                r[f"{k}_ratio_vs_base"] = (m[k] / b) if b not in (0, np.nan) and np.isfinite(b) and b != 0 else np.nan
                r[f"{k}_diff_vs_base"] = m[k] - b
            for k in ("finite_share_ALL", "finite_share_D2W", "finite_share_W2D"):
                r[f"{k}_diff_vs_base"] = m[k] - bm[k]
            rows.append(r)
        if box == "pilot":
            for era, (y0, y1) in {"2000-2008": (2000, 2008),
                                  "2009-2014": (2009, 2014),
                                  "2015-2023": (2015, 2023)}.items():
                sub = base_ps[(base_ps["year"] >= y0) & (base_ps["year"] <= y1)]
                fin = sub[np.isfinite(sub["score"])]
                era_rows.append({
                    "era": era, "n_pixel_seasons": len(sub),
                    "share_ge05": float((sub["score"] >= 0.5).mean()),
                    "median_score_finite": float(fin["score"].median()) if len(fin) else np.nan,
                    "p90_score_finite": float(fin["score"].quantile(0.9)) if len(fin) else np.nan,
                    "share_finite": float(np.isfinite(sub["score"]).mean()),
                })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "robustness_summary.csv"), index=False)
    era = pd.DataFrame(era_rows)
    era.to_csv(os.path.join(RESULTS, "robustness_era_split.csv"), index=False)
    lines = []
    lines.append("PHASE 3 ROBUSTNESS SWEEPS - TEXT SUMMARY")
    lines.append("One-at-a-time variations around the pre-set baseline; the "
                 "baseline was not changed and no parameter was selected from "
                 "these results. These are sensitivity measurements, not "
                 "significance tests (no multiplicity-adjusted inference is "
                 "claimed). Medians/p90 are over finite scores.")
    lines.append("")
    for box in ("pilot", "midwest"):
        sub = df[df["box"] == box]
        if sub.empty:
            continue
        lines.append(f"== {box} box (baseline tag {BASE_TAG[box]}) ==")
        for _, r in sub.iterrows():
            lines.append(
                f"{r['variant']:>9} [{r['description']}]: "
                f"n_trans={int(r['n_ALL'])} (x{r['n_ALL_ratio_vs_base']:.3f}), "
                f"D2W={int(r['n_D2W'])}, W2D={int(r['n_W2D'])}; "
                f"finite ALL/D2W/W2D={r['finite_share_ALL']:.3f}/"
                f"{r['finite_share_D2W']:.3f}/{r['finite_share_W2D']:.3f}; "
                f"med score ALL={r['median_score_ALL']:.5g} "
                f"(x{r['median_score_ALL_ratio_vs_base']:.3f}), "
                f"D2W={r['median_score_D2W']:.5g}, W2D={r['median_score_W2D']:.5g}; "
                f"p90 ALL={r['p90_score_ALL']:.5g}; "
                f"share_ps>=0.5={r['share_ps_ge05']:.5f} "
                f"(x{r['share_ps_ge05_ratio_vs_base']:.3f}); "
                f"median tau={r['median_tau']:.2f} d "
                f"(diff {r['median_tau_diff_vs_base']:+.2f})")
        lines.append("")
    lines.append("== Era split, EXISTING pilot baseline only (no rerun) ==")
    for _, r in era.iterrows():
        lines.append(f"{r['era']}: n={int(r['n_pixel_seasons'])}, "
                     f"share>=0.5={r['share_ge05']:.5f}, "
                     f"median finite score={r['median_score_finite']:.5g}, "
                     f"p90 finite={r['p90_score_finite']:.5g}, "
                     f"share finite={r['share_finite']:.3f}")
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(RESULTS, "robustness_summary.txt"), "w") as f:
        f.write(txt)
    print(txt)
    return df, era


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=None,
                    help="comma list of tags (default: rob_base + rob_v1..v8)")
    ap.add_argument("--boxes", default="pilot,midwest")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
        return
    tags = a.variants.split(",") if a.variants else list(VARIANTS.keys())
    boxes = a.boxes.split(",")
    for tag in tags:
        print(f"=== {tag}: {DESCR[tag]} ===", flush=True)
        run_variant(tag, boxes)


if __name__ == "__main__":
    main()
