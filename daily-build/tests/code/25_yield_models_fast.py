#!/usr/bin/env python
"""25_yield_models_fast.py - Phase 2 yield test, fast estimator.

The direct implementation (24_yield_models.py) is correct but slow
(~4 s per LOYO evaluation; ~1 hour per 1,000-draw bootstrap spec).
This module computes the IDENTICAL estimator in closed form from
sufficient statistics:

  * per-year Gram matrices of the joint vector [y, X] and per-county
    sums give, for any leave-one-year-out fold, the training-fold
    standardisation, the training-fold county means, and the
    demeaned training Gram matrix
        sum_{t in T_i} (z_t - m_i)(z_t - m_i)'
            = sum_{t in T_i} z_t z_t' - (n_i - 1) m_i m_i'
    so each fold is O(n_counties * k^2) instead of O(n_rows * k^2);
  * the year-block bootstrap reweights the year blocks by their
    draw multiplicities and applies the same algebra with fold =
    block instance.

Equivalence is not asserted: verify() below compares the fast
estimator against 24_yield_models.py's direct implementation on
the primary spec (point estimates and the first bootstrap draws
under the same seed) and the run proceeds only if they agree.

The estimator itself - folds, standardisation, demeaning,
prediction rule, pooled raw-unit scoring, bootstrap design and
seed - is exactly the registered one.  Outputs are written to
results/yield_test_results.json in the same schema as script 24.
"""
import json, os, sys, time
import numpy as np
import pandas as pd

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(TESTS, "results")
SEED = 20261216
OUT = os.path.join(RES, "yield_test_results.json")
RIDGE = 1e-10

sys.path.insert(0, os.path.join(TESTS, "code"))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "m24", os.path.join(TESTS, "code", "24_yield_models.py"))
m24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m24)


class FastBundle:
    """Panel arranged as [county, year] matrices per variable."""

    def __init__(self, df, ycol, base_cols, add_cols):
        self.years = sorted(df.year.unique())
        yix = {y: j for j, y in enumerate(self.years)}
        counties = sorted(df.geoid.unique())
        cix = {g: i for i, g in enumerate(counties)}
        self.ng = len(counties)
        self.ny = len(self.years)
        self.cols = [ycol] + list(base_cols) + list(add_cols)
        self.k = len(self.cols)
        self.base_ix = list(range(1, 1 + len(base_cols)))
        self.add_ix = {a: 1 + len(base_cols) + j
                       for j, a in enumerate(add_cols)}
        V = np.zeros((self.ng, self.ny, self.k))
        P = np.zeros((self.ng, self.ny), dtype=bool)
        rows = df.assign(_c=df.geoid.map(cix), _y=df.year.map(yix))
        vals = rows[self.cols].values.astype(float)
        V[rows._c.values, rows._y.values] = vals
        P[rows._c.values, rows._y.values] = True
        self.V = V
        self.P = P
        # per-year Gram of [y, X] over present rows, and year sums
        self.gram_y = np.einsum("cyk,cyl->ykl", V, V)
        self.sum_y = V.sum(axis=0)          # (ny, k)
        self.n_y = P.sum(axis=0)            # (ny,)
        # county sums over all years
        self.sum_c = V.sum(axis=1)          # (ng, k)
        self.n_c = P.sum(axis=1)            # (ng,)

    # ---- core: one LOYO pass given year multiplicities ----
    def _loyo_mult(self, mult):
        """mult: (ny,) integer multiplicity of each year block in the
        (bootstrap) sample; the estimation sample is the multiset of
        year blocks.  Folds are block instances.  Returns
        (sse_base, sse_full_by_add, sst, npred) accumulated over
        held-out instances in RAW outcome units, plus per-add dict.
        Predictions are computed for every present county-year of
        each held-out instance whose county also appears in the
        remaining instances."""
        V, P = self.V, self.P
        ny, ng, k = self.ny, self.ng, self.k
        # sample totals
        tot_gram = np.einsum("y,ykl->kl", mult, self.gram_y)
        tot_sum = mult @ self.sum_y
        tot_n = float(mult @ self.n_y)
        sum_c = np.einsum("cyk,y->ck", V, mult)     # (ng, k)
        n_c = P @ mult                              # (ng,)
        sse_b = 0.0
        sse_f = {a: 0.0 for a in self.add_ix}
        sst_acc = []      # held-out raw y values for the SST centre
        pred_rows = []    # (y_true) aligned with sse accumulation
        ytrues = []
        # iterate instances by expanding multiplicities
        inst_years = np.repeat(np.arange(ny), mult)
        for f in inst_years:
            tr_gram = tot_gram - self.gram_y[f]
            tr_sum = tot_sum - self.sum_y[f]
            tr_n = tot_n - self.n_y[f]
            mu = tr_sum / tr_n
            var = np.diag(tr_gram) / tr_n - mu ** 2
            sd = np.sqrt(np.maximum(var, 0.0))
            sd = np.where(sd > 0, sd, 1.0)
            # county training sums (remove this instance's year once)
            sc = sum_c - V[:, f, :]
            nc = n_c - P[:, f]
            # standardised county training means m_i (k,)
            # z = (x - mu)/sd ; m_i = (sc_i - nc_i * mu) / (nc_i * sd)
            with np.errstate(invalid="ignore", divide="ignore"):
                M = (sc - nc[:, None] * mu[None, :]) / \
                    (np.maximum(nc, 1)[:, None] * sd[None, :])
            M = np.where(nc[:, None] > 0, M, 0.0)
            # demeaned training Gram over standardised vars:
            # G = sum_tr z z' - sum_i nc_i m_i m_i'
            Gtr = (tr_gram - np.outer(tr_sum, mu) - np.outer(mu, tr_sum)
                   + tr_n * np.outer(mu, mu)) / np.outer(sd, sd)
            G = Gtr - (M * nc[:, None]).T @ M
            # cross vector with y (index 0)
            test = P[:, f] & (nc > 0)
            if not test.any():
                continue
            zt = (V[test, f, :] - mu[None, :]) / sd[None, :]
            mt = M[test]
            ytrue = V[test, f, 0]
            ytrues.append(ytrue)
            # regressors exclude the outcome (index 0); the rhs is
            # the demeaned Gram's cross-vector G[x, 0]
            Gb = G[np.ix_(self.base_ix, self.base_ix)]
            Gb = Gb.copy(); Gb[np.diag_indices_from(Gb)] += RIDGE
            bb = np.linalg.solve(Gb, G[self.base_ix, 0])
            pred_b = mt[:, 0] + (zt[:, self.base_ix] - mt[:, self.base_ix]) \
                @ bb
            sse_b += float(np.sum((ytrue - (pred_b * sd[0] + mu[0])) ** 2))
            for a, ai in self.add_ix.items():
                cols = self.base_ix + [ai]
                Gf = G[np.ix_(cols, cols)]
                Gf = Gf.copy(); Gf[np.diag_indices_from(Gf)] += RIDGE
                bf = np.linalg.solve(Gf, G[cols, 0])
                xa = np.concatenate(
                    [zt[:, self.base_ix], zt[:, [ai]]], axis=1)
                ma = np.concatenate(
                    [mt[:, self.base_ix], mt[:, [ai]]], axis=1)
                pred_f = mt[:, 0] + (xa - ma) @ bf
                sse_f[a] += float(
                    np.sum((ytrue - (pred_f * sd[0] + mu[0])) ** 2))
        yall = np.concatenate(ytrues) if ytrues else np.array([])
        sst = float(np.sum((yall - yall.mean()) ** 2)) if len(yall) else np.nan
        out = {"sse_base": sse_b, "sse_full": sse_f, "sst": sst,
               "n_pred": int(len(yall))}
        return out

    def loyo(self, add):
        mult = np.ones(self.ny, dtype=int)
        r = self._loyo_mult(mult)
        r2b = 1 - r["sse_base"] / r["sst"]
        r2f = 1 - r["sse_full"][add] / r["sst"]
        return float(r2b), float(r2f), float(r2f - r2b)

    def coef(self, add):
        """Full-sample demeaned standardised coefficient on add."""
        V, P = self.V, self.P
        n = P.sum()
        mu = V.sum(axis=(0, 1)) / n
        gram = np.einsum("cyk,cyl->kl", V, V)
        var = np.diag(gram) / n - mu ** 2
        sd = np.sqrt(np.maximum(var, 0.0))
        sd = np.where(sd > 0, sd, 1.0)
        M = (self.sum_c - self.n_c[:, None] * mu[None, :]) / \
            (self.n_c[:, None] * sd[None, :])
        Gtr = (gram - n * np.outer(mu, mu)) / np.outer(sd, sd)
        G = Gtr - (M * self.n_c[:, None]).T @ M
        cols = self.base_ix + [self.add_ix[add]]
        Gf = G[np.ix_(cols, cols)]
        Gf = Gf.copy(); Gf[np.diag_indices_from(Gf)] += RIDGE
        beta = np.linalg.solve(Gf, G[cols, 0])
        return float(beta[-1])

    def bootstrap(self, add, n_boot=1000):
        rng = np.random.default_rng(SEED)
        deltas = []
        for _ in range(n_boot):
            draw = rng.choice(self.years, size=len(self.years),
                              replace=True)
            mult = np.zeros(self.ny, dtype=int)
            yix = {y: j for j, y in enumerate(self.years)}
            for y in draw:
                mult[yix[y]] += 1
            r = self._loyo_mult(mult)
            deltas.append((1 - r["sse_full"][add] / r["sst"])
                          - (1 - r["sse_base"] / r["sst"]))
        return np.array(deltas)


def run_spec(fb, add, n_boot=1000):
    r2b, r2f, d = fb.loyo(add)
    boot = fb.bootstrap(add, n_boot)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] \
        if len(boot) else [float("nan"), float("nan")]
    return {"r2_base_oos": r2b, "r2_full_oos": r2f, "delta_r2_oos": d,
            "boot_ci95": ci, "boot_n": int(len(boot)),
            "coef_insample_std": fb.coef(add),
            "n": int(fb.P.sum()), "n_counties": int(fb.ng)}


def verify(frames):
    """Fast vs direct on the primary spec: LOYO point estimates,
    in-sample coefficient, and the first 5 bootstrap deltas under
    the same seed (the direct bootstrap consumes rng draws in the
    same order)."""
    corn = frames["corn"]
    rainfed = corn[corn.irr_frac < 0.10].copy()
    bc = m24.base_cols(corn)
    fb = FastBundle(rainfed, "ln_yield", bc, ["idx_z"])
    db = m24.Bundle(rainfed, "ln_yield", bc, ["idx_z"])
    fast_loyo = fb.loyo("idx_z")
    dir_loyo = db.loyo("idx_z")
    fast_coef = fb.coef("idx_z")
    dir_coef = db.coef("idx_z")
    # direct bootstrap, first 5 draws only, replicating m24.Bundle
    rng = np.random.default_rng(SEED)
    years = sorted(rainfed.year.unique())
    blocks = {}
    for yr in years:
        blocks[yr] = rainfed[rainfed.year == yr]
    dir_d = []
    for _ in range(5):
        draw = rng.choice(years, size=len(years), replace=True)
        ys, xbs, xas, cds, fds = [], [], [], [], []
        codes_map = {g: i for i, g in enumerate(sorted(rainfed.geoid.unique()))}
        for kk, yr in enumerate(draw):
            dblk = blocks[yr]
            ys.append(dblk["ln_yield"].values.astype(float))
            xbs.append(dblk[bc].values.astype(float))
            xas.append(dblk["idx_z"].values.astype(float))
            cds.append(dblk.geoid.map(codes_map).values.astype(int))
            fds.append(np.full(len(dblk), kk))
        _, _, dd = m24.loyo_np(np.concatenate(ys), np.vstack(xbs),
                               np.concatenate(xas), np.concatenate(cds),
                               np.concatenate(fds))
        dir_d.append(dd)
    fast_d = []
    rng2 = np.random.default_rng(SEED)
    yix = {y: j for j, y in enumerate(fb.years)}
    for _ in range(5):
        draw = rng2.choice(fb.years, size=len(fb.years), replace=True)
        mult = np.zeros(fb.ny, dtype=int)
        for y in draw:
            mult[yix[y]] += 1
        r = fb._loyo_mult(mult)
        fast_d.append((1 - r["sse_full"]["idx_z"] / r["sst"])
                      - (1 - r["sse_base"] / r["sst"]))
    chk = {"fast_loyo": fast_loyo, "direct_loyo": dir_loyo,
           "fast_coef": fast_coef, "direct_coef": dir_coef,
           "fast_boot5": fast_d, "direct_boot5": dir_d,
           "max_loyo_diff": float(max(abs(np.array(fast_loyo)
                                          - np.array(dir_loyo)))),
           "max_coef_diff": float(abs(fast_coef - dir_coef)),
           "max_boot_diff": float(max(abs(np.array(fast_d)
                                          - np.array(dir_d))))}
    return chk


def main():
    frames, info = m24.build_frames()
    chk = verify(frames)
    print("VERIFY:", json.dumps(chk, indent=1), flush=True)
    assert chk["max_loyo_diff"] < 1e-8, chk
    assert chk["max_coef_diff"] < 1e-8, chk
    assert chk["max_boot_diff"] < 1e-8, chk
    results = {"frames": info, "estimator_check_fast_vs_direct": chk,
               "specs": {}}

    def save():
        with open(OUT, "w") as fh:
            json.dump(results, fh, indent=1)

    corn = frames["corn"]
    bc = m24.base_cols(corn)
    adds = ["idx_z", "jul_z", "early_z", "oct_z", "lead_z"]
    rainfed = corn[corn.irr_frac < 0.10].copy()
    fb = FastBundle(rainfed, "ln_yield", bc, adds)
    for spec_name, add in [("corn_rainfed_primary", "idx_z"),
                           ("corn_rainfed_jul", "jul_z"),
                           ("corn_rainfed_early", "early_z"),
                           ("corn_rainfed_oct", "oct_z")]:
        t0 = time.time()
        results["specs"][spec_name] = run_spec(fb, add)
        print(spec_name, json.dumps(results["specs"][spec_name]),
              f"({time.time() - t0:.0f}s)", flush=True)
        save()
    bl = rainfed.dropna(subset=["lead_z"])
    fbl = FastBundle(bl, "ln_yield", bc, ["lead_z"])
    results["specs"]["corn_rainfed_lead"] = run_spec(fbl, "lead_z")
    print("corn_rainfed_lead", json.dumps(results["specs"]["corn_rainfed_lead"]), flush=True)
    save()
    irrigated = corn[corn.irr_frac >= 0.30].copy()
    fbi = FastBundle(irrigated, "ln_yield", bc, ["idx_z"])
    results["specs"]["corn_irrigated"] = run_spec(fbi, "idx_z")
    print("corn_irrigated", json.dumps(results["specs"]["corn_irrigated"]), flush=True)
    save()
    soy = frames["soy"]
    soy_rf = soy[soy.irr_frac < 0.10].copy()
    fbs = FastBundle(soy_rf, "ln_yield", m24.base_cols(soy), ["idx_z"])
    results["specs"]["soy_rainfed_replication"] = run_spec(fbs, "idx_z")
    print("soy", json.dumps(results["specs"]["soy_rainfed_replication"]), flush=True)
    save()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
