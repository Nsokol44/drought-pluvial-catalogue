#!/usr/bin/env python
"""26_rma_holdout.py - Phase 2 RMA second outcome family, exactly as
registered in PREREGISTRATION_YIELDS.md: same baseline structure as
the yield models, outcome corn loss cost from the existing RMA
panel, fit on 2000-2014, evaluated out-of-sample on 2015-2023.
The fitting code is the RMA block of 24_yield_models.py, run
standalone so it does not wait on the LOYO bootstrap specs; results
go to results/rma_holdout_result.json (merged into
yield_test_results.json at assembly time).
"""
import json, os, sys
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(TESTS)
PROJ = os.path.dirname(os.path.dirname(BUILD))
RES = os.path.join(TESTS, "results")
sys.path.insert(0, os.path.join(TESTS, "code"))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "m24", os.path.join(TESTS, "code", "24_yield_models.py"))
m24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m24)
_gmean = m24._gmean
_ols = m24._ols
insample_coef_np = m24.insample_coef_np


def main():
    frames, info = m24.build_frames()
    corn = frames["corn"]
    bc = m24.base_cols(corn)
    lp = pd.read_csv(os.path.join(
        PROJ, "..", "compound-triggers", "data", "processed",
        "loss_panel.csv"))
    lp = lp[lp.crop == "corn"].copy()
    lp["geoid"] = lp.fips.astype(str).str.zfill(5)
    rbase = corn[["geoid", "year", "idx_z"] + bc].drop_duplicates(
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
    Xall = trn[bc + ["idx_z"]].values.astype(float)
    coef = insample_coef_np(ytr, Xall, codes_tr)
    out = {"n_train": int(len(trn)), "n_test": int(len(tst)),
           "n_counties_train": int(len(cats)),
           "r2_base_oos": float(r2b), "r2_full_oos": float(r2f),
           "delta_r2_oos": float(r2f - r2b),
           "coef_insample_std": coef}
    with open(os.path.join(RES, "rma_holdout_result.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
