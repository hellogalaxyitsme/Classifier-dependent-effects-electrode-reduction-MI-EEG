"""Strictly single-threaded CPU fit time and batch prediction latency benchmark.

Measures wall-clock fit time and batch prediction time divided by test trial count
from precomputed unit-normalized trial covariances across the first ten subjects
(fold 0) of Cho 2017 (C = 64, 2-class) and HGD (C = 128, 4-class). Sets single-thread
BLAS/OpenMP environment variables before importing NumPy/SciPy.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mech.data import channel_names, load_subject, subjects
from mech.decoders import oas, ridge, subset
from mech.weighted_decoders import (
    anova_f_ratio,
    invsqrtm_spd,
    logm_batch,
    m22_idx,
    precision_channel_weights,
    safe_mean_riemann,
    stratified_folds,
    sym_to_vec,
)


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Single-threaded CPU profiling on Cho 2017 and HGD.")
    ap.add_argument("--reps", type=int, default=5, help="Timed repetitions per subject and method.")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "cpu_profiling"))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    from pyriemann.classification import MDM
    from pyriemann.tangentspace import TangentSpace
    rows = []

    for ds in ("cho2017", "schirrmeister2017"):
        m22 = m22_idx(channel_names(ds))
        for subj in subjects(ds)[:10]:
            d = load_subject(ds, subj)
            S, y, T = d["S"], d["y"], d["T"]
            C = S.shape[1]
            tr, te = stratified_folds(y, 42)[0]
            c = np.trace(S[tr], axis1=1, axis2=2).mean() / C
            Str, Ste, ytr, yte = S[tr] / c, S[te] / c, y[tr], y[te]
            Str_m, Ste_m = subset(Str, m22), subset(Ste, m22)

            def bench(name, fn_fit, fn_pred):
                # Untimed warm-up followed by median over args.reps repetitions
                _ = fn_pred(fn_fit())
                fits, preds = [], []
                yp = None
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    model = fn_fit()
                    t1 = time.perf_counter()
                    yp = fn_pred(model)
                    t2 = time.perf_counter()
                    fits.append((t1 - t0) * 1000.0)
                    preds.append((t2 - t1) * 1000.0)
                fit_ms = float(np.median(fits))
                pred_ms = float(np.median(preds))
                rows.append(dict(
                    dataset=ds, subject=subj, C=C, n_train=len(ytr), n_test=len(yte),
                    method=name, fit_ms=fit_ms, pred_ms=pred_ms,
                    pred_per_trial_ms=pred_ms / len(yte),
                    total_ms=fit_ms + pred_ms, acc=float(np.mean(yp == yte)),
                ))

            bench("MDM_full",
                  lambda: MDM(metric="riemann").fit(ridge(Str), ytr),
                  lambda m: m.predict(ridge(Ste)))
            bench("MDM_M22",
                  lambda: MDM(metric="riemann").fit(ridge(Str_m), ytr),
                  lambda m: m.predict(ridge(Ste_m)))

            def pred_weighted(model):
                Minv2, cls, means, w = model
                W = Minv2 @ ridge(Ste) @ Minv2
                Zte, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                return cls[np.argmin(((Zte[:, None, :] - means[None, :, :]) ** 2) @ w, axis=1)]

            def fit_fd():
                Ctr = ridge(Str)
                Minv2 = invsqrtm_spd(safe_mean_riemann(Ctr))
                W = Minv2 @ Ctr @ Minv2
                Ztr, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                v = Ztr.var(axis=0)
                w = 1.0 / (v + max(float(np.median(v)), 1e-12))
                cls = np.unique(ytr)
                return Minv2, cls, np.stack([Ztr[ytr == cc].mean(axis=0) for cc in cls], axis=0), w

            def fit_pfd():
                Ctr = ridge(Str)
                wp = precision_channel_weights(Str)
                Minv2 = invsqrtm_spd(safe_mean_riemann(Ctr))
                W = Minv2 @ Ctr @ Minv2
                Ztr, iu = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                v = Ztr.var(axis=0)
                w = np.outer(wp, wp)[iu[0], iu[1]] / (v + max(float(np.median(v)), 1e-12))
                cls = np.unique(ytr)
                return Minv2, cls, np.stack([Ztr[ytr == cc].mean(axis=0) for cc in cls], axis=0), w

            def fit_js():
                Ctr = ridge(Str)
                Minv2 = invsqrtm_spd(safe_mean_riemann(Ctr))
                W = Minv2 @ Ctr @ Minv2
                Ztr, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                F, msw = anova_f_ratio(Ztr, ytr)
                eta = np.maximum(0.0, 1.0 - 1.0 / np.clip(F, 1e-12, None))
                tw = max(float(np.median(msw)), 1e-12)
                if np.any(eta > 0):
                    w = eta / (msw + tw)
                else:
                    v = Ztr.var(axis=0)
                    w = 1.0 / (v + max(float(np.median(v)), 1e-12))
                cls = np.unique(ytr)
                return Minv2, cls, np.stack([Ztr[ytr == cc].mean(axis=0) for cc in cls], axis=0), w

            def fit_tslda():
                Ctr = oas(Str, T)
                Minv2 = invsqrtm_spd(safe_mean_riemann(Ctr))
                W = Minv2 @ Ctr @ Minv2
                Ztr, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                sc = StandardScaler()
                Xtr = sc.fit_transform(Ztr)
                cls, cnt = np.unique(ytr, return_counts=True)
                pri = cnt / len(ytr)
                n, d_ = Xtr.shape
                means = np.stack([Xtr[ytr == cc].mean(axis=0) for cc in cls], axis=0)
                Xc = Xtr - means[np.searchsorted(cls, ytr)]
                G = Xc @ Xc.T
                mu = (np.trace(G) / n) / d_
                trS2 = np.sum(G ** 2) / (n ** 2)
                delta = (trS2 - d_ * (mu ** 2)) / d_
                beta_ = (np.sum(np.sum(Xc ** 2, axis=1) ** 2) / (n ** 2) - trS2 / n) / d_
                alpha = min(max(beta_, 0.0), delta) / delta if delta > 1e-18 else 1.0
                if alpha >= 1.0 - 1e-12 or mu <= 1e-12:
                    Wmat = means / max(mu, 1e-12)
                else:
                    lam = (alpha * mu) / (1.0 - alpha)
                    sol = np.linalg.solve(G + (n * lam) * np.eye(n), Xc @ means.T)
                    Wmat = ((means.T - Xc.T @ sol) / ((1.0 - alpha) * lam)).T
                intercept = -0.5 * np.sum(Wmat * means, axis=1) + np.log(pri)
                return Minv2, sc, cls, Wmat, intercept

            def pred_tslda(model):
                Minv2, sc, cls, Wmat, intercept = model
                W = Minv2 @ oas(Ste, T) @ Minv2
                Zte, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                return cls[np.argmax(sc.transform(Zte) @ Wmat.T + intercept[None, :], axis=1)]

            def fit_tslr():
                Ctr = oas(Str, T)
                Minv2 = invsqrtm_spd(safe_mean_riemann(Ctr))
                W = Minv2 @ Ctr @ Minv2
                Ztr, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=5, max_iter=3000))
                clf.fit(Ztr, ytr)
                return Minv2, clf

            def pred_tslr(model):
                Minv2, clf = model
                W = Minv2 @ oas(Ste, T) @ Minv2
                Zte, _ = sym_to_vec(logm_batch(0.5 * (W + np.swapaxes(W, -1, -2))))
                return clf.predict(Zte)

            def fit_tslr_m22():
                ts = TangentSpace(metric="riemann")
                Ztr = ts.fit_transform(oas(Str_m, T))
                clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=5, max_iter=3000))
                clf.fit(Ztr, ytr)
                return ts, clf

            bench("FD_MDM_full", fit_fd, pred_weighted)
            bench("PFD_MDM_full", fit_pfd, pred_weighted)
            bench("JS_MDM_full", fit_js, pred_weighted)
            bench("TS_LDA_full", fit_tslda, pred_tslda)
            bench("TSLR_full", fit_tslr, pred_tslr)
            bench("TSLR_M22", fit_tslr_m22, lambda m: m[1].predict(m[0].transform(oas(Ste_m, T))))

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "cpu_profiling_raw.csv", index=False)
    summ = df.groupby(["dataset", "method"])[["fit_ms", "pred_per_trial_ms"]].agg(["median", "mean"])
    summ.to_csv(outdir / "cpu_profiling_summary.csv")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
