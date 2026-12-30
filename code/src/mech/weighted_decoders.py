"""Variance-weighted tangent-space nearest-centroid estimators and dual-Woodbury LDA.

Implements closed-form coordinate-weighted tangent-space classifiers operating on
common-reference Riemannian tangent features:

  tMDM      Unweighted tangent-space nearest centroid (w_j = 1)
  sMDM      Inverse-variance tangent-space centroid (w_j = 1 / (v_j + 1e-12))
  PW-AIRM   Precision-weighted geodesic AIRM using per-class Riemannian means
  PW-tMDM   Precision-weighted common-reference tangent-space centroid
  FD-MDM    Fluctuation-damped tangent-space centroid (w_j = 1 / (v_j + tau_med))
  dLDA      Regularized within-class diagonal tangent centroid (w_j = 1 / (s_{w,j}^2 + tau_w))
  PFD-MDM   Precision- and fluctuation-damped tangent-space centroid
  JS-MDM    Positive-part James-Stein coordinate shrinkage with within-class damping
  TS-LDA    Exact pooled Ledoit-Wolf shrinkage LDA via the dual Woodbury identity
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .decoders import oas, ridge, subset

warnings.filterwarnings("ignore")

MIN_PER_CLASS = 20

BNCI22 = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def sesskey(s):
    """Sort key placing numeric session identifiers ahead of string identifiers."""
    try:
        return (0, int(s), "")
    except ValueError:
        return (1, 0, str(s))


def m22_idx(names):
    """Return channel indices matching the 22-position central sensorimotor template."""
    lut = {n.lower(): i for i, n in enumerate(names)}
    return np.array([lut[n.lower()] for n in BNCI22 if n.lower() in lut], dtype=int)


def stratified_folds(y, seed: int):
    """Return stratified k-fold splits (up to 5 folds, bounded by minimum class count)."""
    _, counts = np.unique(y, return_counts=True)
    n_splits = max(2, min(5, int(counts.min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def invsqrtm_spd(M: np.ndarray) -> np.ndarray:
    """Symmetric inverse square root of a positive-definite matrix."""
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-12, None)
    return (V * (w ** -0.5)) @ V.T


def logm_batch(Ms: np.ndarray) -> np.ndarray:
    """Batched matrix logarithm for symmetric positive-definite matrices (N, C, C)."""
    w, V = np.linalg.eigh(Ms)
    w = np.clip(w, 1e-12, None)
    return (V * np.log(w)[:, None, :]) @ np.swapaxes(V, -1, -2)


def safe_mean_riemann(Cs: np.ndarray) -> np.ndarray:
    """Compute the affine-invariant Riemannian mean with fallback tolerance."""
    from pyriemann.utils.mean import mean_riemann
    try:
        return mean_riemann(Cs)
    except Exception:
        return mean_riemann(Cs, tol=1e-6, maxiter=100)


def tangent_matrices(Cs: np.ndarray, M_ref: np.ndarray) -> np.ndarray:
    """Map SPD matrices Cs onto the tangent space at M_ref."""
    Minv2 = invsqrtm_spd(M_ref)
    W = Minv2 @ Cs @ Minv2
    W = 0.5 * (W + np.swapaxes(W, -1, -2))
    return logm_batch(W)


def sym_to_vec(Ls: np.ndarray):
    """Vectorize upper triangles of symmetric matrices with sqrt(2) off-diagonal scaling."""
    _, C, _ = Ls.shape
    iu = np.triu_indices(C)
    vecs = Ls[:, iu[0], iu[1]].copy()
    off = iu[0] != iu[1]
    vecs[:, off] *= np.sqrt(2.0)
    return vecs, iu


def recenter_unloaded(X: np.ndarray) -> np.ndarray:
    """Batch unsupervised Riemannian re-centering on unloaded SPD matrices."""
    from pyriemann.utils.mean import mean_riemann
    Mi = invsqrtm_spd(mean_riemann(X))
    out = Mi @ X @ Mi
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def recenter_loaded(X: np.ndarray) -> np.ndarray:
    """Batch unsupervised Riemannian re-centering on 1e-6 trace-loaded SPD matrices."""
    Xr = ridge(X)
    Mi = invsqrtm_spd(safe_mean_riemann(Xr))
    out = Mi @ Xr @ Mi
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def weighted_centroid_predict(Ztr: np.ndarray, ytr: np.ndarray,
                              Zte: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted nearest-centroid classifier in tangent space."""
    classes = np.unique(ytr)
    means = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes], axis=0)
    diff = Zte[:, None, :] - means[None, :, :]
    d2 = (diff ** 2) @ weights
    return classes[np.argmin(d2, axis=1)]


def anova_f_ratio(Ztr: np.ndarray, ytr: np.ndarray):
    """Coordinate-wise one-way ANOVA F-statistics and within-class mean squares."""
    classes = np.unique(ytr)
    K = len(classes)
    N, d = Ztr.shape
    grand = Ztr.mean(axis=0)
    ssb = np.zeros(d)
    ssw = np.zeros(d)
    for c in classes:
        Zc = Ztr[ytr == c]
        mc = Zc.mean(axis=0)
        ssb += len(Zc) * (mc - grand) ** 2
        ssw += ((Zc - mc) ** 2).sum(axis=0)
    msb = ssb / max(K - 1, 1)
    msw = ssw / max(N - K, 1)
    F = msb / np.clip(msw, 1e-12, None)
    return F, msw


def precision_channel_weights(Str: np.ndarray) -> np.ndarray:
    """Dimensionless square-root spatial precision weights from the training mixture."""
    C = Str.shape[1]
    mix = Str.mean(axis=0)
    prec_diag = np.diag(np.linalg.inv(mix + (1e-4 * np.trace(mix) / C) * np.eye(C)))
    p0 = max(float(np.median(prec_diag)), 1e-12)
    return np.sqrt(np.clip(prec_diag / p0, 0.0, None))


def dual_woodbury_lw_lda(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray) -> np.ndarray:
    """Exact pooled Ledoit-Wolf shrinkage LDA via the Woodbury identity in O(n^2 d + n^3)."""
    sc = StandardScaler()
    Xtr = sc.fit_transform(Ztr)
    Xte = sc.transform(Zte)
    classes, counts = np.unique(ytr, return_counts=True)
    priors = counts / len(ytr)
    n, d = Xtr.shape
    means = np.stack([Xtr[ytr == c].mean(axis=0) for c in classes], axis=0)
    Xc = Xtr - means[np.searchsorted(classes, ytr)]
    G = Xc @ Xc.T
    trS = np.trace(G) / n
    mu = trS / d
    trS2 = np.sum(G ** 2) / (n ** 2)
    delta = (trS2 - d * (mu ** 2)) / d
    row_n2 = np.sum(Xc ** 2, axis=1)
    beta_ = (np.sum(row_n2 ** 2) / (n ** 2) - trS2 / n) / d
    alpha = min(max(beta_, 0.0), delta) / delta if delta > 1e-18 else 1.0
    if alpha >= 1.0 - 1e-12 or mu <= 1e-12:
        W = means / max(mu, 1e-12)
    else:
        lam = (alpha * mu) / (1.0 - alpha)
        A = G + (n * lam) * np.eye(n)
        sol = np.linalg.solve(A, Xc @ means.T)
        W = ((means.T - Xc.T @ sol) / ((1.0 - alpha) * lam)).T
    intercept = -0.5 * np.sum(W * means, axis=1) + np.log(priors)
    scores = Xte @ W.T + intercept[None, :]
    return classes[np.argmax(scores, axis=1)]


def eval_weighted_split(Str: np.ndarray, ytr: np.ndarray,
                        Ste: np.ndarray, yte: np.ndarray,
                        T: int, m22=None, include_m22: bool = True,
                        rc_fn=None) -> dict:
    """Evaluate MDM, weighted tangent-space prototypes, TS-LDA, TS-LR, and M22 baselines."""
    from pyriemann.classification import MDM
    res = {}
    C = Str.shape[1]
    classes = np.unique(ytr)
    cv_inner = max(2, min(5, int(np.unique(ytr, return_counts=True)[1].min())))

    Str_f, Ste_f = (rc_fn(Str), rc_fn(Ste)) if rc_fn is not None else (Str, Ste)
    Ctr_r, Cte_r = ridge(Str_f), ridge(Ste_f)
    Ctr_o, Cte_o = oas(Str_f, T), oas(Ste_f, T)

    mdm_r = MDM(metric="riemann").fit(Ctr_r, ytr)
    res["MDM"] = float(np.mean(mdm_r.predict(Cte_r) == yte))
    Mk_r = np.stack(mdm_r.covmeans_, axis=0)

    w_prec = precision_channel_weights(Str_f)
    Wmat = np.outer(w_prec, w_prec)
    Lte_k_sq = np.stack([tangent_matrices(Cte_r, Mk_r[k]) ** 2 for k in range(len(classes))], axis=1)
    d2_pw = (Lte_k_sq * Wmat[None, None, :, :]).sum(axis=(-2, -1))
    res["PW_AIRM_sqrt"] = float(np.mean(classes[np.argmin(d2_pw, axis=1)] == yte))

    M_r = safe_mean_riemann(Ctr_r)
    Ztr_r, iu = sym_to_vec(tangent_matrices(Ctr_r, M_r))
    Zte_r, _ = sym_to_vec(tangent_matrices(Cte_r, M_r))

    w_p_vec = Wmat[iu[0], iu[1]]
    v_r = Ztr_r.var(axis=0)
    tau_med = max(float(np.median(v_r)), 1e-12)

    res["PW_tMDM_sqrt"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, w_p_vec) == yte))
    res["FD_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (v_r + tau_med)) == yte))
    res["PFD_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, w_p_vec / (v_r + tau_med)) == yte))

    F_r, msw_r = anova_f_ratio(Ztr_r, ytr)
    eta_r = np.maximum(0.0, 1.0 - 1.0 / np.clip(F_r, 1e-12, None))
    tau_w_r = max(float(np.median(msw_r)), 1e-12)
    if np.any(eta_r > 0):
        res["JS_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, eta_r / (msw_r + tau_w_r)) == yte))
        res["JS_MDM_unreg"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, eta_r / np.clip(msw_r, 1e-12, None)) == yte))
    else:
        res["JS_MDM"] = res["FD_MDM"]
        res["JS_MDM_unreg"] = res["FD_MDM"]

    M_o = safe_mean_riemann(Ctr_o)
    Ztr_o, _ = sym_to_vec(tangent_matrices(Ctr_o, M_o))
    Zte_o, _ = sym_to_vec(tangent_matrices(Cte_o, M_o))
    res["TS_LDA_O"] = float(np.mean(dual_woodbury_lw_lda(Ztr_o, ytr, Zte_o) == yte))

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=cv_inner, max_iter=3000),
    )
    clf.fit(Ztr_o, ytr)
    res["TSLR"] = float(np.mean(clf.predict(Zte_o) == yte))

    if include_m22 and m22 is not None and 18 <= len(m22) < C:
        Str_m, Ste_m = subset(Str, m22), subset(Ste, m22)
        if rc_fn is not None:
            Str_m, Ste_m = rc_fn(Str_m), rc_fn(Ste_m)
        res["MDM_M22"] = float(np.mean(MDM(metric="riemann").fit(ridge(Str_m), ytr).predict(ridge(Ste_m)) == yte))
        Ctr_om, Cte_om = oas(Str_m, T), oas(Ste_m, T)
        M_om = safe_mean_riemann(Ctr_om)
        Ztr_om, _ = sym_to_vec(tangent_matrices(Ctr_om, M_om))
        Zte_om, _ = sym_to_vec(tangent_matrices(Cte_om, M_om))
        clf_m = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=cv_inner, max_iter=3000),
        )
        clf_m.fit(Ztr_om, ytr)
        res["TSLR_M22"] = float(np.mean(clf_m.predict(Zte_om) == yte))
    else:
        res["MDM_M22"] = np.nan
        res["TSLR_M22"] = np.nan

    res["n_test"] = int(len(yte))
    return res


def eval_ablation_split(Str: np.ndarray, ytr: np.ndarray,
                        Ste: np.ndarray, yte: np.ndarray,
                        T: int, m22=None, include_tslr_m22: bool = False) -> dict:
    """Matched component ablation on identical 1e-6 trace-loaded covariances and mean M."""
    from pyriemann.classification import MDM
    C = Str.shape[1]
    Ctr_r, Cte_r = ridge(Str), ridge(Ste)
    res = {}

    res["MDM"] = float(np.mean(MDM(metric="riemann").fit(Ctr_r, ytr).predict(Cte_r) == yte))

    M_r = safe_mean_riemann(Ctr_r)
    Ztr_r, iu = sym_to_vec(tangent_matrices(Ctr_r, M_r))
    Zte_r, _ = sym_to_vec(tangent_matrices(Cte_r, M_r))
    d = Ztr_r.shape[1]

    v_r = Ztr_r.var(axis=0)
    tau_med = max(float(np.median(v_r)), 1e-12)
    F_r, msw_r = anova_f_ratio(Ztr_r, ytr)
    tau_w = max(float(np.median(msw_r)), 1e-12)
    eta_r = np.maximum(0.0, 1.0 - 1.0 / np.clip(F_r, 1e-12, None))

    w_prec = precision_channel_weights(Str)
    w_p = w_prec[iu[0]] * w_prec[iu[1]]

    res["tMDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, np.ones(d)) == yte))
    res["sMDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (v_r + 1e-12)) == yte))
    res["FD_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (v_r + tau_med)) == yte))
    res["dLDA"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (msw_r + tau_w)) == yte))
    res["PFD_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, w_p / (v_r + tau_med)) == yte))
    if np.any(eta_r > 0):
        res["JS_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, eta_r / (msw_r + tau_w)) == yte))
    else:
        res["JS_MDM"] = res["FD_MDM"]
    res["TS_LDA_R"] = float(np.mean(dual_woodbury_lw_lda(Ztr_r, ytr, Zte_r) == yte))

    Ctr_o, Cte_o = oas(Str, T), oas(Ste, T)
    M_o = safe_mean_riemann(Ctr_o)
    Ztr_o, _ = sym_to_vec(tangent_matrices(Ctr_o, M_o))
    Zte_o, _ = sym_to_vec(tangent_matrices(Cte_o, M_o))
    res["TS_LDA_O"] = float(np.mean(dual_woodbury_lw_lda(Ztr_o, ytr, Zte_o) == yte))

    if include_tslr_m22 and m22 is not None and 18 <= len(m22) < C:
        Str_m, Ste_m = subset(Str, m22), subset(Ste, m22)
        Ctr_om, Cte_om = oas(Str_m, T), oas(Ste_m, T)
        M_om = safe_mean_riemann(Ctr_om)
        Ztr_om, _ = sym_to_vec(tangent_matrices(Ctr_om, M_om))
        Zte_om, _ = sym_to_vec(tangent_matrices(Cte_om, M_om))
        cv_inner = max(2, min(5, int(np.unique(ytr, return_counts=True)[1].min())))
        clf_m = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=cv_inner, max_iter=3000),
        )
        clf_m.fit(Ztr_om, ytr)
        res["TSLR_M22"] = float(np.mean(clf_m.predict(Zte_om) == yte))
    else:
        res["TSLR_M22"] = np.nan

    return res
