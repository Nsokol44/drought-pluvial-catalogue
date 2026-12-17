#!/usr/bin/env python
"""01_index_validation.py — validation battery for the v1 daily score
reframed as a CONTINUOUS COUPLING INDEX (Nick's decision, 2026-12-16).

No detection claims. No thresholds are used inferentially; the only
cuts that appear (score > 0, the v1 phase-4 strata) are the ones the
v1 build itself published, reused descriptively and labeled as such.

Inputs are the SAVED v1/v2 outputs plus the monthly catalogue. The
only recomputation is aggregation of saved monthly county values to
season level and loading of saved pixel-season tiles.
Outputs: results/battery.json + several CSV tables.
"""
import json, os, glob
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(20261216)
ROOT = os.path.expanduser("~/workspace/drought-pluvial")
DB = os.path.join(ROOT, "method-detector/daily-build")
OUT = os.path.join(DB, "index/results")
os.makedirs(OUT, exist_ok=True)
RES = {}

FIPS2AB = {"01":"AL","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT",
"10":"DE","12":"FL","13":"GA","16":"ID","17":"IL","18":"IN","19":"IA",
"20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI",
"27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH",
"34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK",
"41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX",
"49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"}

def era(y):
    return "2000-2008" if y <= 2008 else ("2009-2014" if y <= 2014 else "2015-2023")

def q(x, ps=(0, .25, .5, .75, .9, .99)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0: return {}
    return {f"p{int(p*100)}": float(np.quantile(x, p)) for p in ps} | {"mean": float(x.mean()), "n": int(len(x))}

def boot_ci(fn, *arrs, n=1000):
    idx_all = np.arange(len(arrs[0])); vals = []
    for _ in range(n):
        ix = RNG.choice(idx_all, len(idx_all), replace=True)
        try: vals.append(fn(*[a[ix] for a in arrs]))
        except Exception: pass
    vals = np.array(vals, float); vals = vals[np.isfinite(vals)]
    if len(vals) < 50: return [float("nan")]*2
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]

def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0: return float("nan")
    # rank-based: delta = (2*U)/(n1*n2) - 1 with U from mannwhitneyu
    U = stats.mannwhitneyu(a, b).statistic
    return float(2*U/(len(a)*len(b)) - 1)

def spear(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10: return float("nan"), int(m.sum())
    return float(stats.spearmanr(x[m], y[m]).statistic), int(m.sum())

# ---------------------------------------------------------------- load
cs = pd.read_parquet(f"{DB}/results/county_seasons_daily.parquet")
cls = pd.read_parquet(f"{ROOT}/data/county_season_classes.parquet")[
    ["geoid","year","sat_class","sat_gap_months","sat_whiplash","sat_order",
     "division","state_fips"]]
df = cs.merge(cls, on=["geoid","year"], how="left")
df["era"] = df.year.map(era)
df["state"] = df.geoid.str[:2].map(FIPS2AB)

mon = pd.read_parquet(f"{ROOT}/data/county_month_states.parquet")
seas = mon[(mon.month >= 4) & (mon.month <= 10)].groupby(["geoid","year"]).agg(
    precip_season=("precip","sum"), sm_range=("sm", lambda s: np.nanmax(s)-np.nanmin(s) if s.notna().any() else np.nan),
    smpct_range=("sm_pct", lambda s: np.nanmax(s)-np.nanmin(s) if s.notna().any() else np.nan),
    spei1_mean=("spei1","mean"), spei3_mean=("spei3","mean"), spei6_mean=("spei6","mean")).reset_index()
df = df.merge(seas, on=["geoid","year"], how="left")
df.to_parquet(f"{OUT}/county_index_joined.parquet")
print("joined county frame:", df.shape)

# ------------------------------------------------- 1. distribution/structure
d = {}
d["county_overall"] = {c: q(df[c]) for c in ["detection_score","score_d2w","score_w2d"]}
d["county_share_zero"] = float((df.detection_score <= 0).mean())
d["county_by_era"] = {e: q(g.detection_score) | {"share_pos": float((g.detection_score>0).mean())}
                      for e, g in df.groupby("era")}
d["county_by_class"] = {e: q(g.detection_score) | {"share_pos": float((g.detection_score>0).mean())}
                        for e, g in df.groupby("sat_class")}
d["county_by_division"] = {e: q(g.detection_score) | {"share_pos": float((g.detection_score>0).mean())}
                           for e, g in df.groupby("division")}
d["county_dir_by_era"] = {e: {"d2w": q(g.score_d2w), "w2d": q(g.score_w2d)} for e, g in df.groupby("era")}
# pixel level: all CONUS tiles
tiles = [p for p in glob.glob(f"{DB}/results/pixel_seasons_r*_c*.parquet")
         if not any(s in p for s in ("rob_", "nulls", "pilot"))]
px = pd.concat([pd.read_parquet(p, columns=["year","score","score_d2w","score_w2d","n_transitions"]) for p in tiles],
               ignore_index=True)
px["era"] = px.year.map(era)
d["n_pixel_seasons"] = int(len(px))
d["pixel_overall_finite"] = {c: q(px[c]) for c in ["score","score_d2w","score_w2d"]}
d["pixel_share_finite"] = float(px.score.notna().mean())
d["pixel_by_era"] = {e: {"share_finite": float(g.score.notna().mean()), "finite_q": q(g.score)}
                     for e, g in px.groupby("era")}
# county aggregate vs its pixel constituents (saved aggregates only):
# detection_score IS the area-weighted pixel mean; frac_* are the shares of
# county area with pixel score >= 0.5 (v1's descriptive cut, reused as-is).
d["corr_county_vs_frac_ge05"] = spear(df.detection_score.values,
                                      (df.frac_d2w + df.frac_w2d).values)
d["corr_county_vs_ntrans"] = spear(df.detection_score.values, df.n_transitions.values.astype(float))
RES["distribution"] = d
px.to_parquet(f"{OUT}/pixel_seasons_all.parquet")
print("1 distribution done; pixels:", len(px))

# ------------------------------------------------- 2. nulls re-verified (pilot box)
nf = sorted(glob.glob(f"{DB}/results/nulls_pilot_pixel_seasons_r*.parquet"))
nd = pd.concat([pd.read_parquet(p) for p in nf], ignore_index=True)
nb = {}
for arm in ["real", "surrogate", "swap"]:
    g = nd[nd.arm == arm]
    nb[arm] = {"n": int(len(g)), "mean_score_zerofill": float(g.score.fillna(0).mean()),
               "share_finite": float(g.score.notna().mean()), "finite_q": q(g.score)}
real = nd[nd.arm == "real"].score.fillna(0).values
for arm in ["surrogate", "swap"]:
    pooled = nd[nd.arm == arm]
    # pair by pixel-season: average null reps within pixel-season, then compare
    # (zero-filled BEFORE averaging, the county-aggregation convention, so a
    # rep with no scored transition contributes 0 exactly as a real season does)
    key = ["row","col","year"]
    nullmean = pooled.assign(s0=pooled.score.fillna(0)).groupby(key).s0.mean().rename("nullmean")
    realk = nd[nd.arm == "real"].set_index(key).score.fillna(0)
    j = pd.concat([realk.rename("real"), nullmean], axis=1).dropna()
    nb[f"{arm}_paired"] = {
        "n_pixel_seasons": int(len(j)),
        "mean_real": float(j.real.mean()), "mean_null": float(j.nullmean.mean()),
        "ratio_of_means": float(j.real.mean()/j.nullmean.mean()) if j.nullmean.mean() > 0 else None,
        "cliffs_delta": cliffs_delta(j.real.values, j.nullmean.values),
        "spearman_real_vs_null": spear(j.real.values, j.nullmean.values)[0],
        "share_real_gt_null": float((j.real > j.nullmean).mean())}
RES["nulls"] = nb
print("2 nulls done")

# ------------------------------------------------- 3. event-year enrichment (continuous)
EVENTS = [  # from PREREGISTRATION_TRANSITION_EVENTS.md (v1/v2 set)
    ("T1","TX,OK",2015,"D2W"), ("T2","TX",2017,"D2W"), ("T3","LA",2016,"D2W"),
    ("T4","VT",2023,"D2W"), ("T5","IA,IL,IN,MO,KS,NE",2012,"W2D"),
    ("T6","MT,ND,SD",2017,"W2D"), ("T7","WA,OR",2021,"W2D"),
    ("C1","TX",2011,"CTRL"), ("C2","GA,AL",2007,"CTRL"), ("C3","NE,IA,MO",2019,"CTRL")]
MONTHLY_EV = [  # from data/strengthen_known_event_check.csv (monthly paper's list)
    ("D1","TX",2011), ("D2","IA,IL,IN,MO,KS,NE",2012), ("D3","MT,ND,SD",2017),
    ("D4","CA,OR,WA,NV,AZ,UT,ID,MT",2021), ("D5","GA,AL,TN,SC,NC",2007),
    ("P1","NE,IA,MO,SD,KS",2019), ("P2","TX,OK",2015), ("P3","IA,IL,WI,IN",2008),
    ("P4","TX",2017), ("P5","LA",2016)]
def enrich(states_csv, yr, col):
    st = states_csv.split(",")
    g = df[df.state.isin(st)]
    a = g[g.year == yr][col].values; b = g[g.year != yr][col].values
    return {"n_event": int(len(a)), "n_other": int(len(b)),
            "mean_event": float(np.nanmean(a)), "mean_other": float(np.nanmean(b)),
            "ratio_means": float(np.nanmean(a)/np.nanmean(b)) if np.nanmean(b) > 0 else None,
            "median_event": float(np.nanmedian(a)), "median_other": float(np.nanmedian(b)),
            "p90_event": float(np.nanquantile(a, .9)), "p90_other": float(np.nanquantile(b, .9)),
            "cliffs_delta": cliffs_delta(a, b)}
ev = {}
for eid, st, yr, dr in EVENTS:
    col = "score_d2w" if dr == "D2W" else ("score_w2d" if dr == "W2D" else "detection_score")
    ev[eid] = enrich(st, yr, col) | {"direction_col": col}
for eid, st, yr in MONTHLY_EV:
    ev["M_"+eid] = enrich(st, yr, "detection_score") | {"direction_col": "detection_score (either)"}
RES["events"] = ev
print("3 events done")

# ------------------------------------------------- 4. convergent validity
cv = {}
v2 = pd.read_parquet(f"{DB}/v2/results/county_seasons_v2.parquet")[
    ["geoid","year","detected_any","detected_d2w","detected_w2d","frac_d2w","frac_w2d","n_transitions"]]
m = df.merge(v2, on=["geoid","year"], how="inner", suffixes=("","_v2"))
cv["v2_frac_spearman"] = spear(m.detection_score.values, (m.frac_d2w_v2 if "frac_d2w_v2" in m else m.frac_d2w_y).values) if False else None
# column names after merge: v1 frac_d2w/frac_w2d collide -> suffixes apply to both
fr2 = (m["frac_d2w_y"] + m["frac_w2d_y"]).values if "frac_d2w_y" in m else (m.frac_d2w + m.frac_w2d).values
cv["v2_frac_spearman"] = spear(m.detection_score.values, fr2)
cv["v2_ntrans_spearman"] = spear(m.detection_score.values, m.n_transitions_v2.values.astype(float))
cv["v1score_by_v2_detected"] = {"detected": q(m[m.detected_any].detection_score),
                                "not_detected": q(m[~m.detected_any].detection_score)}
cv["v2_detection_rate_by_v1_decile"] = {}
dec = pd.qcut(m.detection_score.rank(method="first"), 10, labels=False)
for k, g in m.groupby(dec):
    cv["v2_detection_rate_by_v1_decile"][int(k)] = float(g.detected_any.mean())
cv["swing_sm_range"] = spear(df.detection_score.values, df.sm_range.values)
cv["swing_sm_range_ci"] = boot_ci(lambda a, b: stats.spearmanr(a[np.isfinite(a)&np.isfinite(b)], b[np.isfinite(a)&np.isfinite(b)]).statistic,
                                  df.detection_score.values, df.sm_range.values, n=300)
cv["swing_smpct_range"] = spear(df.detection_score.values, df.smpct_range.values)
conc = df[df.sat_class == "concurrent"]
cv["adjacency_whiplash"] = {"whiplash_true": q(conc[conc.sat_whiplash == True].detection_score),
                            "whiplash_false": q(conc[conc.sat_whiplash == False].detection_score),
                            "cliffs_delta": cliffs_delta(conc[conc.sat_whiplash == True].detection_score.values,
                                                         conc[conc.sat_whiplash == False].detection_score.values)}
cv["adjacency_gap_bands"] = {}
for band, gg in [("gap=1", conc[conc.sat_gap_months == 1]), ("gap=2", conc[conc.sat_gap_months == 2]),
                 ("gap=3", conc[conc.sat_gap_months == 3]), ("gap>=4", conc[conc.sat_gap_months >= 4])]:
    cv["adjacency_gap_bands"][band] = q(gg.detection_score)
cv["adjacency_gap_spearman"] = spear(conc.detection_score.values, conc.sat_gap_months.values)
cv["adjacency_order"] = {o: q(g.detection_score) for o, g in conc.groupby("sat_order")}
RES["convergent"] = cv
print("4 convergent done")

# ------------------------------------------------- 5. discriminant validity
dv = {}
for c in ["spei1_mean","spei3_mean","spei6_mean","precip_season"]:
    dv[f"spearman_vs_{c}"] = spear(df.detection_score.values, df[c].values)
    dv[f"pearson_vs_{c}"] = float(np.corrcoef(df.detection_score[np.isfinite(df[c])],
                                             df[c][np.isfinite(df[c])])[0,1])
# partial Spearman: index vs sm swing, controlling spei3 + precip (rank residuals)
sub = df[["detection_score","sm_range","spei3_mean","precip_season"]].dropna()
def rank_resid(y, X):
    ry = stats.rankdata(y); RX = np.column_stack([stats.rankdata(X[:, i]) for i in range(X.shape[1])])
    RX1 = np.column_stack([np.ones(len(ry)), RX])
    beta, *_ = np.linalg.lstsq(RX1, ry, rcond=None)
    return ry - RX1 @ beta
X = sub[["spei3_mean","precip_season"]].values
ri = rank_resid(sub.detection_score.values, X)
rs = rank_resid(sub.sm_range.values, X)
dv["partial_spearman_index_vs_smrange_given_spei3_precip"] = float(np.corrcoef(ri, rs)[0,1])
dv["raw_spearman_index_vs_smrange_on_sub"] = spear(sub.detection_score.values, sub.sm_range.values)
# variance added: OLS sm_range ~ spei3 + precip, then + index
import numpy.linalg as la
def r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X]); b, *_ = la.lstsq(X1, y, rcond=None)
    r = y - X1 @ b; return float(1 - (r @ r)/(((y - y.mean())**2).sum()))
y = sub.sm_range.values
dv["R2_swing_base"] = r2(y, X)
dv["R2_swing_plus_index"] = r2(y, np.column_stack([X, sub.detection_score.values]))
dv["R2_swing_index_only"] = r2(y, sub.detection_score.values.reshape(-1,1))
strata = pd.read_csv(f"{DB}/results/phase4_spei_strata.csv")
dv["spei_strata_v1_published"] = strata.to_dict("records")
RES["discriminant"] = dv
print("5 discriminant done")

# ------------------------------------------------- 6. reliability across sensitivity grid
pilot_files = {v: sorted(glob.glob(f"{DB}/results/pixel_seasons_rob_{v}_r*.parquet")) for v in
               ["base","v1","v2","v3","v4","v5","v6","v7","v8"]}
def load_variant(v):
    fs = pilot_files[v]
    if v == "base":  # midwest box only; pilot box baseline is pixel_seasons_pilot_*
        fs = fs + sorted(glob.glob(f"{DB}/results/pixel_seasons_pilot_r*.parquet"))
    out = pd.concat([pd.read_parquet(p, columns=["row","col","year","score"]) for p in fs], ignore_index=True)
    return out.set_index(["row","col","year"]).score.rename(v)
base = load_variant("base")
rel = {}
for v in ["v1","v2","v3","v4","v5","v6","v7","v8"]:
    s = load_variant(v)
    j = pd.concat([base, s], axis=1, join="inner")
    both_fin = j.dropna()
    rel[v] = {"n_pixel_seasons": int(len(j)),
              "spearman_zerofill": spear(j.base.fillna(0).values, j[v].fillna(0).values)[0],
              "spearman_both_finite": spear(both_fin.base.values, both_fin[v].values)[0],
              "n_both_finite": int(len(both_fin)),
              "median_abs_diff_both_finite": float(np.median(np.abs(both_fin.base - both_fin[v]))) if len(both_fin) else None}
RES["reliability"] = rel
print("6 reliability done")

# ------------------------------------------------- 7. in-situ, areal/continuous form
st_seas = pd.read_parquet(f"{DB}/results/insitu_station_seasons.parquet")
st_tr = pd.read_parquet(f"{DB}/results/insitu_station_transitions.parquet")
pixmap = st_tr.groupby("station_id")[["cci_row","cci_col"]].first()
tiles_cache = {}
def pixel_score(r, c, yr):
    tr_, tc_ = (int(r)//12)*12, (int(c)//12)*12
    key = (tr_, tc_)
    if key not in tiles_cache:
        p = f"{DB}/results/pixel_seasons_r{tr_:03d}_c{tc_:03d}.parquet"
        tiles_cache[key] = pd.read_parquet(p) if os.path.exists(p) else None
    t = tiles_cache[key]
    if t is None: return np.nan
    row = t[(t.row == r) & (t.col == c) & (t.year == yr)]
    return float(row.score.iloc[0]) if len(row) else np.nan
rows = []
for _, s in st_seas.iterrows():
    if s.station_id not in pixmap.index: continue
    r, c = pixmap.loc[s.station_id]
    rows.append({"station_id": s.station_id, "year": s.year,
                 "station_score": s.score, "station_d2w": s.score_d2w, "station_w2d": s.score_w2d,
                 "pixel_score": pixel_score(r, c, s.year)})
ins = pd.DataFrame(rows)
ins.to_parquet(f"{OUT}/insitu_areal_pairs.parquet")
ia = {"n_station_seasons": int(len(ins)),
      "note_conditioning": "station-seasons saved by v1 are those with >=1 station transition (591 of 90 stations x 2009-2023)"}
ia["spearman_station_vs_pixel"] = spear(ins.station_score.values, ins.pixel_score.fillna(0).values)
ia["spearman_station_vs_pixel_finiteonly"] = spear(ins.station_score.values, ins.pixel_score.values)
ia["pearson_station_vs_pixel_zerofill"] = float(np.corrcoef(ins.station_score, ins.pixel_score.fillna(0))[0,1])
ia["share_pixel_zero_when_station_pos"] = float((ins.pixel_score.fillna(0) <= 0).mean())
ia["station_score_q"] = q(ins.station_score); ia["pixel_score_q"] = q(ins.pixel_score.fillna(0))
RES["insitu_areal"] = ia
print("7 insitu done")

with open(f"{OUT}/battery.json", "w") as f:
    json.dump(RES, f, indent=1, default=str)
print("WROTE", f"{OUT}/battery.json")
