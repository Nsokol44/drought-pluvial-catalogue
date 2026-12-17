#!/usr/bin/env python
"""02 — add-ons: (a) v1-style pooled distributional null comparison on the
saved scores; (b) in-situ areal fixes: masked Pearson, and station index
vs the station county's index (the genuinely areal aggregate)."""
import json, glob, os
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.expanduser("~/workspace/drought-pluvial")
DB = f"{ROOT}/method-detector/daily-build"
OUT = f"{DB}/index/results"
RNG = np.random.default_rng(7)

def cliffs(a, b):
    U = stats.mannwhitneyu(a, b).statistic
    return float(2*U/(len(a)*len(b)) - 1)

nd = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{DB}/results/nulls_pilot_pixel_seasons_r*.parquet"))],
               ignore_index=True)
add = {}
real = nd[nd.arm == "real"].score.fillna(0).values
for arm in ["surrogate", "swap"]:
    null = nd[nd.arm == arm].score.fillna(0).values
    u = stats.mannwhitneyu(real, null, alternative="greater")
    add[f"nulls_distributional_{arm}"] = {
        "n_real": int(len(real)), "n_null": int(len(null)),
        "mannwhitney_p_greater": float(u.pvalue),
        "cliffs_delta_pooled": cliffs(real, null),
        "mean_real": float(real.mean()), "mean_null": float(null.mean()),
        "ratio_of_means": float(real.mean()/null.mean()),
        "median_real": float(np.median(real)), "median_null": float(np.median(null)),
        "p90_real": float(np.quantile(real, .9)), "p90_null": float(np.quantile(null, .9))}

pairs = pd.read_parquet(f"{OUT}/insitu_areal_pairs.parquet")
ss = pd.read_parquet(f"{DB}/results/insitu_station_seasons.parquet")[["station_id","year","geoid"]]
cs = pd.read_parquet(f"{DB}/results/county_seasons_daily.parquet")[["geoid","year","detection_score"]]
pairs = pairs.merge(ss, on=["station_id","year"], how="left").merge(
    cs, on=["geoid","year"], how="left", suffixes=("", "_county"))
m = np.isfinite(pairs.station_score) & np.isfinite(pairs.pixel_score)
add["insitu_pearson_masked"] = float(np.corrcoef(pairs.station_score[m], pairs.pixel_score.fillna(0)[m])[0,1]) \
    if m.sum() > 10 else None
mc = np.isfinite(pairs.station_score) & np.isfinite(pairs.detection_score)
add["insitu_station_vs_county"] = {
    "n": int(mc.sum()),
    "spearman": float(stats.spearmanr(pairs.station_score[mc], pairs.detection_score[mc]).statistic),
    "pearson": float(np.corrcoef(pairs.station_score[mc], pairs.detection_score[mc])[0,1]),
    "share_county_zero": float((pairs.detection_score[mc] <= 0).mean())}
pairs.to_parquet(f"{OUT}/insitu_areal_pairs.parquet")

with open(f"{OUT}/battery.json") as f: B = json.load(f)
B["addons"] = add
with open(f"{OUT}/battery.json", "w") as f: json.dump(B, f, indent=1, default=str)
print(json.dumps(add, indent=1, default=str))
