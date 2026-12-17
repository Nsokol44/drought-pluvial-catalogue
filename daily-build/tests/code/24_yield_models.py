#!/usr/bin/env python
"""24_yield_models.py - Phase 2: the registered crop-yield test.

Runs PREREGISTRATION_YIELDS.md exactly as sealed (2026-12-16
17:38 UTC).  Estimator: the Phase 1 pipeline (county fixed effects
by within-county demeaning, training-fold standardisation,
leave-one-year-out CV with pooled raw-unit scoring, year-block
bootstrap, seed 20261216), with the registered yield baseline:
county FE + state-specific linear trends + binned season SPEI-3 +
season precipitation + GDD + EDD + soil-moisture swing.  Normal
equations are used for speed; the primary spec's point estimates
are verified against the lstsq implementation before bootstraps run.

Specs (all checkpointed to results/yield_test_results.json):
  corn_rainfed_primary   - the claim's gate
  soy_rainfed_replication
  corn_irrigated         - falsification 1 (attenuation)
  corn_rainfed_jul       - falsification 2 (silking window)
  corn_rainfed_early     - falsification 2 (early window)
  corn_rainfed_lead      - falsification 3 (lead-year placebo)
  corn_rainfed_oct       - falsification 3 (October-window placebo)
  rma_corn_holdout       - second outcome family, fit 2000-2014,
                           scored out-of-sample on 2015-2023
"""
import json, os, sys
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
RES = os.path.join(TESTS, "results")
SEED = 20261216
OUT = os.path.join(RES, "yield_test_results.json")


# ---------- estimator (numpy, normal equations) ----------
def _gmean(mat, codes, ng, mask):
    """Per-row group means over mask rows, via per-column bincount
    (fast C accumulation; same group means as the Phase 1 form)."""
    idx = np.where(mask)[0]
    cc = codes[idx]
    c = np.bincount(cc, minlength=ng).astype(float)
    inv = 1.0 / np.maximum(c, 1.0)
    if mat.ndim == 1:
        s = np.bincount(cc, weights=mat[idx], minlength=ng)
        return (s * inv)[codes]
    sub = mat[idx]
    s = np.empty((ng, mat.shape[1]))
    for j in range(mat.shape[1]):
        s[:, j] = np.bincount(cc, weights=sub[:, j], minlength=ng)
    return (s * inv[:, None])[codes]


def _ols(X, y):
    XtX = X.T @ X
    XtX[np.diag_indices_from(XtX)] += 1e-10
    try:
        return np.linalg.solve(XtX, X.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(XtX) @ (X.T @ y)


def loyo_np(y, Xb, Xa, codes, folds, use_lstsq=False):
    ng = int(codes.max()) + 1
    pred_b = np.full(len(y), np.nan)
    pred_f = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr = folds != f
        te = folds == f
        ymu, ysd = y[tr].mean(), y[tr].std()
        ysd = ysd if ysd > 0 else 1.0
        yz = (y - ymu) / ysd

        def stdz(X):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            return (X - mu) / np.where(sd > 0, sd, 1.0)
        Xbz = stdz(Xb)
        ydm = yz - _gmean(yz, codes, ng, tr)
        Xbdm = Xbz - _gmean(Xbz, codes, ng, tr)
        if Xa is not None:
            xaz = stdz(Xa.reshape(-1, 1)).ravel()
            xadm = xaz - _gmean(xaz, codes, ng, tr)
            Xadm = np.hstack([Xbdm, xadm.reshape(-1, 1)])
        else:
            Xadm = Xbdm
        seen = np.bincount(codes[tr], minlength=ng) > 0
        inte = te & seen[codes]
        fit = (lambda X, t: np.linalg.lstsq(X, t, rcond=None)[0]) \
            if use_lstsq else _ols
        bb = fit(Xbdm[tr], ydm[tr])
        pred_b[inte] = ((yz[inte] - ydm[inte]) + Xbdm[inte] @ bb) \
            * ysd + ymu
        bf = fit(Xadm[tr], ydm[tr])
        pred_f[inte] = ((yz[inte] - ydm[inte]) + Xadm[inte] @ bf) \
            * ysd + ymu
    ok = np.isfinite(pred_b) & np.isfinite(pred_f)
    sst = np.sum((y[ok] - y[ok].mean()) ** 2)
    r2b = 1 - np.sum((y[ok] - pred_b[ok]) ** 2) / sst
    r2f = 1 - np.sum((y[ok] - pred_f[ok]) ** 2) / sst
    return float(r2b), float(r2f), float(r2f - r2b)


def insample_coef_np(y, X, codes):
    ng = int(codes.max()) + 1
    allm = np.ones(len(y), dtype=bool)
    yz = (y - y.mean()) / y.std()
    Xz = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    ydm = yz - _gmean(yz, codes, ng, allm)
    Xdm = Xz - _gmean(Xz, codes, ng, allm)
    return float(_ols(Xdm, ydm)[-1])


class Bundle:
    def __init__(self, df, ycol, base_cols, add_cols):
        self.years = sorted(df.year.unique())
        codes, cats = pd.factorize(df.geoid)
        self.codes_full = codes.astype(int)
        self.blocks = {}
        gmap = {g: i for i, g in enumerate(cats)}
        for yr in self.years:
            d = df[df.year == yr]
            self.blocks[yr] = {
                "y": d[ycol].values.astype(float),
                "Xb": d[base_cols].values.astype(float),
                "adds": {a: d[a].values.astype(float) for a in add_cols},
                "codes": d.geoid.map(gmap).values.astype(int)}
        self.y = df[ycol].values.astype(float)
        self.Xb = df[base_cols].values.astype(float)
        self.adds = {a: df[a].values.astype(float) for a in add_cols}
        self.codes = self.codes_full
        self.folds = df.year.values.astype(int)
        self.n_basins = len(cats)

    def loyo(self, add, use_lstsq=False):
        return loyo_np(self.y, self.Xb, self.adds[add], self.codes,
                       self.folds, use_lstsq=use_lstsq)

    def coef(self, add):
        X = np.hstack([self.Xb, self.adds[add].reshape(-1, 1)])
        return insample_coef_np(self.y, X, self.codes)

    def bootstrap(self, add, n_boot=1000):
        rng = np.random.default_rng(SEED)
        deltas = []
        for _ in range(n_boot):
            draw = rng.choice(self.years, size=len(self.years),
                              replace=True)
            ys, xbs, xas, cds, fds = [], [], [], [], []
            for k, yr in enumerate(draw):
                b = self.blocks[yr]
                ys.append(b["y"]); xbs.append(b["Xb"])
                xas.append(b["adds"][add]); cds.append(b["codes"])
                fds.append(np.full(len(b["y"]), k))
            try:
                _, _, d = loyo_np(np.concatenate(ys), np.vstack(xbs),
                                  np.concatenate(xas),
                                  np.concatenate(cds),
                                  np.concatenate(fds))
            except Exception:
                continue
            deltas.append(d)
        return np.array(deltas)


def run_spec(bundle, add, n_boot=1000):
    r2b, r2f, d = bundle.loyo(add)
    boot = bundle.bootstrap(add, n_boot)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] \
        if len(boot) else [float("nan"), float("nan")]
    return {"r2_base_oos": r2b, "r2_full_oos": r2f, "delta_r2_oos": d,
            "boot_ci95": ci, "boot_n": int(len(boot)),
            "coef_insample_std": bundle.coef(add),
            "n": int(len(bundle.y)), "n_counties": int(bundle.n_basins)}


# ---------- frame construction ----------
def build_frames():
    yld = pd.read_parquet(os.path.join(RES, "nass_yields.parquet"))
    irr = pd.read_parquet(os.path.join(RES, "census_irrigation_2017.parquet"))
    ci = pd.read_parquet(os.path.join(
        BUILD, "index", "results", "county_index_joined.parquet"))
    dd = pd.read_parquet(os.path.join(RES, "county_degree_days.parquet"))
    win = pd.read_parquet(os.path.join(RES, "county_window_indices.parquet"))
    base = ci[["geoid", "year", "detection_score", "spei3_mean",
               "precip_season", "sm_range", "state"]].merge(
        dd, on=["geoid", "year"], how="left").merge(
        win, on=["geoid", "year"], how="left").merge(
        irr[["geoid", "irr_frac"]], on="geoid", how="left")
    # SPEI bins (registered cut points)
    bins = pd.cut(base.spei3_mean, [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf],
                  labels=["b1", "b2", "b3", "b4", "b5"])
    for b in ["b1", "b2", "b4", "b5"]:
        base[f"spei_{b}"] = (bins == b).astype(float)
    base["trend"] = base.year - 2011.5
    frames = {}
    info = {}
    for crop in ["corn", "soy"]:
        y = yld[yld.crop == crop][["geoid", "year", "yield_bu_acre"]]
        d = y.merge(base, on=["geoid", "year"], how="inner")
        d["ln_yield"] = np.log(d.yield_bu_acre)
        need = ["ln_yield", "detection_score", "spei3_mean",
                "precip_season", "sm_range", "gdd", "edd", "irr_frac",
                "idx_jul", "idx_early", "idx_oct"]
        d = d.dropna(subset=need)
        cnt = d.groupby("geoid")["year"].transform("count")
        d = d[cnt >= 15].copy()
        # state trend columns for the states present
        states = sorted(d.state.unique())
        for s in states:
            d[f"tr_{s}"] = np.where(d.state == s, d.trend, 0.0)
        # within-year standardisation over this crop's analysis sample
        for col, zc in [("detection_score", "idx_z"), ("idx_jul", "jul_z"),
                        ("idx_early", "early_z"), ("idx_oct", "oct_z")]:
            g = d.groupby("year")[col]
            d[zc] = (d[col] - g.transform("mean")) / g.transform("std")
        # lead-year placebo: idx_z of year+1 aligned to year
        lead = d[["geoid", "year", "idx_z"]].copy()
        lead["year"] = lead.year - 1
        lead = lead.rename(columns={"idx_z": "lead_z"})
        d = d.merge(lead, on=["geoid", "year"], how="left")
        frames[crop] = d
        info[crop] = {"rows": int(len(d)),
                      "counties": int(d.geoid.nunique()),
                      "states": len(states)}
    return frames, info


BASE_TAIL = ["precip_season", "gdd", "edd", "sm_range",
             "spei_b1", "spei_b2", "spei_b4", "spei_b5"]


def base_cols(df):
    return BASE_TAIL + [c for c in df.columns if c.startswith("tr_")]


def save(results):
    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=1)


def main():
    frames, info = build_frames()
    results = {"frames": info, "specs": {}}
    print("frames:", json.dumps(info), flush=True)

    corn = frames["corn"]
    rainfed = corn[corn.irr_frac < 0.10].copy()
    irrigated = corn[corn.irr_frac >= 0.30].copy()
    bc = base_cols(corn)
    adds = ["idx_z", "jul_z", "early_z", "oct_z", "lead_z"]

    b = Bundle(rainfed, "ln_yield", bc, adds)
    # verify normal equations against lstsq on the primary spec
    d_ne = b.loyo("idx_z")
    d_ls = b.loyo("idx_z", use_lstsq=True)
    results["estimator_check"] = {
        "normal_eq": d_ne, "lstsq": d_ls,
        "max_abs_diff": float(max(abs(np.array(d_ne) - np.array(d_ls))))}
    print("estimator check:", results["estimator_check"], flush=True)
    results["specs"]["corn_rainfed_primary"] = run_spec(b, "idx_z")
    print("corn primary:", json.dumps(results["specs"]["corn_rainfed_primary"]), flush=True)
    save(results)
    results["specs"]["corn_rainfed_jul"] = run_spec(b, "jul_z")
    results["specs"]["corn_rainfed_early"] = run_spec(b, "early_z")
    results["specs"]["corn_rainfed_oct"] = run_spec(b, "oct_z")
    bl = rainfed.dropna(subset=["lead_z"])
    blead = Bundle(bl, "ln_yield", bc, ["lead_z"])
    results["specs"]["corn_rainfed_lead"] = run_spec(blead, "lead_z")
    print("corn windows+placebos done", flush=True)
    save(results)

    bi = Bundle(irrigated, "ln_yield", bc, ["idx_z"])
    results["specs"]["corn_irrigated"] = run_spec(bi, "idx_z")
    print("corn irrigated:", json.dumps(results["specs"]["corn_irrigated"]), flush=True)
    save(results)

    soy = frames["soy"]
    soy_rf = soy[soy.irr_frac < 0.10].copy()
    bs = Bundle(soy_rf, "ln_yield", base_cols(soy), ["idx_z"])
    results["specs"]["soy_rainfed_replication"] = run_spec(bs, "idx_z")
    print("soy:", json.dumps(results["specs"]["soy_rainfed_replication"]), flush=True)
    save(results)

    # ---- RMA second outcome family ----
    lp = pd.read_csv(os.path.join(
        PROJ, "..", "compound-triggers", "data", "processed",
        "loss_panel.csv"))
    lp = lp[lp.crop == "corn"].copy()
    lp["geoid"] = lp.fips.astype(str).str.zfill(5)
    rbase = frames["corn"][
        ["geoid", "year", "idx_z"] + bc].drop_duplicates(
        ["geoid", "year"])
    r = lp.merge(rbase, on=["geoid", "year"], how="inner")
    r = r.dropna(subset=["loss_cost", "idx_z"] + bc)
    trn = r[r.year <= 2014]
    tst = r[r.year >= 2015]
    codes_tr, cats = pd.factorize(trn.geoid)
    gmap = {g: i for i, g in enumerate(cats)}
    tst = tst[tst.geoid.isin(gmap)].copy()
    codes_te = tst.geoid.map(gmap).values.astype(int)
    ytr = trn.loss_cost.values.astype(float)
    yte = tst.loss_cost.values.astype(float)
    ng = len(cats)
    allm_tr = np.ones(len(trn), dtype=bool)

    def fit_predict(addcol):
        Xtr = trn[bc + [addcol]].values.astype(float) \
            if addcol else trn[bc].values.astype(float)
        Xte = tst[bc + [addcol]].values.astype(float) \
            if addcol else tst[bc].values.astype(float)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        Xtrz = (Xtr - mu) / sd
        Xtez = (Xte - mu) / sd
        ymu, ysd = ytr.mean(), ytr.std()
        yz = (ytr - ymu) / ysd
        ydm = yz - _gmean(yz, codes_tr, ng, allm_tr)
        Xdm = Xtrz - _gmean(Xtrz, codes_tr, ng, allm_tr)
        beta = _ols(Xdm, ydm)
        # test predictions: county training mean of yz + demeaned X beta
        # per-row county training means for test rows:
        sums = np.bincount(codes_tr, weights=yz, minlength=ng)
        cnts = np.bincount(codes_tr, minlength=ng).astype(float)
        cmean_y = (sums / np.maximum(cnts, 1))[codes_te]
        xsums = np.zeros((ng, Xtr.shape[1]))
        np.add.at(xsums, codes_tr, Xtrz)
        cmean_x = (xsums / np.maximum(cnts, 1)[:, None])[codes_te]
        pred = (cmean_y + (Xtez - cmean_x) @ beta) * ysd + ymu
        return pred, beta

    pb, _ = fit_predict(None)
    pf_, beta_f = fit_predict("idx_z")
    sst = np.sum((yte - yte.mean()) ** 2)
    r2b = 1 - np.sum((yte - pb) ** 2) / sst
    r2f = 1 - np.sum((yte - pf_) ** 2) / sst
    # in-sample (training) standardised coefficient on idx_z
    Xall = trn[bc + ["idx_z"]].values.astype(float)
    coef = insample_coef_np(ytr, Xall, codes_tr)
    results["specs"]["rma_corn_holdout"] = {
        "n_train": int(len(trn)), "n_test": int(len(tst)),
        "r2_base_oos": float(r2b), "r2_full_oos": float(r2f),
        "delta_r2_oos": float(r2f - r2b), "coef_insample_std": coef}
    print("rma:", json.dumps(results["specs"]["rma_corn_holdout"]), flush=True)
    save(results)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
