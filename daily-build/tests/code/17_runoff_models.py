#!/usr/bin/env python
"""17_runoff_models.py - Phase 1: the registered runoff test.

Assembles basin-seasons passing ALL registered inclusion rules
(predictor rule from 12_basin_predictors; streamflow >=90% valid
season days and season P > 0 from 15_basin_outcomes; complete
covariates), then, separately by era (2002-2008, 2015-2023):

  baseline : basin FE + spei1_mar + spei3_mar + p_season_mm +
             event_rain_mm + event_peak_mm + sm_march + sm_swing
  full     : baseline + signed_anom        (primary test)
  placebo  : baseline + signed_anom_placebo (kill-condition check)

Estimation exactly as registered: covariates and outcome standardised
within era (training-fold statistics inside cross-validation), basin
fixed effects by within-basin demeaning (training-fold basin means
inside CV), OLS; leave-one-year-out CV; delta R2_oos pooled over
held-out years; block bootstrap by year (1,000 draws, seed 20261216)
recomputing the full LOYO delta R2 per draw; full-era in-sample sign
of the signed-anomaly coefficient.

Secondary models (no claim status): outcomes qp_anom and
rb_flashiness x predictors signed_anom / idx_d2w / idx_w2d / idx_all,
same pipeline, 500 bootstrap draws.

Implementation note (2026-12-16): the estimator is computed with
numpy group operations instead of pandas loops after a first,
pandas-based run was killed by a VM restart ~25 minutes in, before
any result was written or seen.  The estimator itself — folds,
standardisation, demeaning, prediction rule, pooled raw-unit
scoring, bootstrap design and seed — is unchanged.  Results are
checkpointed to runoff_test_results.json after each era.

Outputs: tests/results/runoff_test_results.json and
tests/results/runoff_analysis_frame.parquet
"""
import os, json
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(TESTS, "results")
SEED = 20261216
BASE_X = ["spei1_mar", "spei3_mar", "p_season_mm", "event_rain_mm",
          "event_peak_mm", "sm_march", "sm_swing"]
ERAS = {"2002-2008": (2002, 2008), "2015-2023": (2015, 2023)}


def _gmean(mat, codes, ng, mask):
    """Per-row group means of mat computed over mask rows only."""
    idx = np.where(mask)[0]
    if mat.ndim == 1:
        s = np.bincount(codes[idx], weights=mat[idx], minlength=ng)
        c = np.bincount(codes[idx], minlength=ng).astype(float)
        return (s / np.maximum(c, 1.0))[codes]
    s = np.zeros((ng, mat.shape[1]))
    np.add.at(s, codes[idx], mat[idx])
    c = np.bincount(codes[idx], minlength=ng).astype(float)
    return (s / np.maximum(c, 1.0)[:, None])[codes]


def loyo_np(y, Xb, Xa, codes, folds):
    """Leave-one-fold-out CV.  y raw outcome; Xb baseline matrix;
    Xa single added predictor column (or None); codes basin codes;
    folds fold id per row.  Identical estimator to the registered
    spec: training-fold standardisation, training-fold basin means,
    predictions scored pooled in raw units."""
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
        Xall = np.hstack([Xbz, stdz(Xa.reshape(-1, 1))]) \
            if Xa is not None else Xbz
        ydm = yz - _gmean(yz, codes, ng, tr)
        Xbdm = Xbz - _gmean(Xbz, codes, ng, tr)
        Xadm = Xall - _gmean(Xall, codes, ng, tr)
        seen = np.bincount(codes[tr], minlength=ng) > 0
        inte = te & seen[codes]
        # (yz - ydm) at any row is that basin's TRAINING mean of yz,
        # i.e. the fixed-effect part of the prediction.
        bb, *_ = np.linalg.lstsq(Xbdm[tr], ydm[tr], rcond=None)
        pred_b[inte] = ((yz[inte] - ydm[inte]) + Xbdm[inte] @ bb) \
            * ysd + ymu
        if Xa is not None:
            bf, *_ = np.linalg.lstsq(Xadm[tr], ydm[tr], rcond=None)
            pred_f[inte] = ((yz[inte] - ydm[inte]) + Xadm[inte] @ bf) \
                * ysd + ymu
        else:
            pred_f[inte] = pred_b[inte]
    ok = np.isfinite(pred_b) & np.isfinite(pred_f)
    sst = np.sum((y[ok] - y[ok].mean()) ** 2)
    r2b = 1 - np.sum((y[ok] - pred_b[ok]) ** 2) / sst
    r2f = 1 - np.sum((y[ok] - pred_f[ok]) ** 2) / sst
    return float(r2b), float(r2f), float(r2f - r2b)


def insample_coef_np(y, X, codes):
    """Full-era demeaned OLS; coefficient on the LAST column of X."""
    ng = int(codes.max()) + 1
    allm = np.ones(len(y), dtype=bool)
    yz = (y - y.mean()) / y.std()
    Xz = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    ydm = yz - _gmean(yz, codes, ng, allm)
    Xdm = Xz - _gmean(Xz, codes, ng, allm)
    beta, *_ = np.linalg.lstsq(Xdm, ydm, rcond=None)
    return float(beta[-1])


class Bundle:
    """Numpy view of one era frame for fast bootstrap resampling."""

    def __init__(self, df, ycol, add_cols):
        self.years = sorted(df.year.unique())
        self.blocks = {}
        codes, cats = pd.factorize(df.gage_id)
        self.n_basins = len(cats)
        for yr in self.years:
            d = df[df.year == yr]
            c, _ = pd.factorize(d.gage_id)
            # map block-local codes onto the era-global codes
            gmap = {g: i for i, g in enumerate(cats)}
            cc = d.gage_id.map(gmap).values.astype(int)
            self.blocks[yr] = {
                "y": d[ycol].values.astype(float),
                "Xb": d[BASE_X].values.astype(float),
                "adds": {a: d[a].values.astype(float) for a in add_cols},
                "codes": cc}
        self.y = df[ycol].values.astype(float)
        self.Xb = df[BASE_X].values.astype(float)
        self.adds = {a: df[a].values.astype(float) for a in add_cols}
        self.codes = codes.astype(int)
        self.folds = df.year.values.astype(int)

    def loyo(self, add):
        Xa = self.adds[add] if add else None
        return loyo_np(self.y, self.Xb, Xa, self.codes, self.folds)

    def coef(self, add):
        X = np.hstack([self.Xb, self.adds[add].reshape(-1, 1)])
        return insample_coef_np(self.y, X, self.codes)

    def bootstrap(self, add, n_boot):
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
                _, _, d = loyo_np(np.concatenate(ys),
                                  np.vstack(xbs),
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
            "n": int(len(bundle.y)), "n_basins": int(bundle.n_basins)}


def main():
    pred = pd.read_parquet(os.path.join(RES, "basin_season_predictors.parquet"))
    cov = pd.read_parquet(os.path.join(RES, "basin_season_covariates.parquet"))
    out = pd.read_parquet(os.path.join(RES, "basin_season_outcomes.parquet"))
    plac = pd.read_parquet(os.path.join(
        RES, "basin_season_predictors_placebo.parquet"))
    df = pred.merge(cov, on=["gage_id", "year"]).merge(
        out, on=["gage_id", "year"]).merge(plac, on=["gage_id", "year"],
                                           how="left")
    df = df[(df.contrib_share >= 0.20) & (df.contrib_pixels >= 2)
            & np.isfinite(df.signed_anom) & (df.included == True)
            & (df.p_season_mm > 0)]
    need = BASE_X + ["signed_anom", "quickflow_ratio"]
    df = df.dropna(subset=need)
    df.to_parquet(os.path.join(RES, "runoff_analysis_frame.parquet"))
    results = {"n_frame": int(len(df)), "eras": {}}
    out_path = os.path.join(RES, "runoff_test_results.json")
    for era, (y0, y1) in ERAS.items():
        e = df[(df.year >= y0) & (df.year <= y1)].copy()
        ent = {"n": int(len(e)), "n_basins": int(e.gage_id.nunique())}
        bnd = Bundle(e, "quickflow_ratio",
                     ["signed_anom", "idx_d2w", "idx_w2d", "idx_all"])
        ent["primary"] = run_spec(bnd, "signed_anom")
        print(era, "primary:", json.dumps(ent["primary"]), flush=True)
        ep = e.dropna(subset=["signed_anom_placebo"])
        if len(ep) >= 40:
            bpl = Bundle(ep, "quickflow_ratio", ["signed_anom_placebo"])
            ent["placebo"] = run_spec(bpl, "signed_anom_placebo")
        else:
            ent["placebo"] = {"n": int(len(ep)), "skipped": True}
        print(era, "placebo:", json.dumps(ent["placebo"]), flush=True)
        ent["secondary"] = {}
        for oc in ["qp_anom", "rb_flashiness"]:
            ee = e.dropna(subset=[oc])
            bsec = Bundle(ee, oc, ["signed_anom", "idx_d2w",
                                   "idx_w2d", "idx_all"])
            for px in ["signed_anom", "idx_d2w", "idx_w2d", "idx_all"]:
                ent["secondary"][f"{oc}~{px}"] = run_spec(
                    bsec, px, n_boot=500)
            print(era, oc, "secondary done", flush=True)
        results["eras"][era] = ent
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
