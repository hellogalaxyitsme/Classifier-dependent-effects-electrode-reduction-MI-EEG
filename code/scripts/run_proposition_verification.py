"""Monte Carlo numerical evaluation of Propositions 2 and 4 plus OAS shrinkage diagnostic.

Evaluates:
  1. Empirical nuisance decision variance Var(Delta_{D,w}) with 95% percentile
     bootstrap CIs versus Proposition 2 and Proposition 4 uniform bounds across
     sigma, q, and n_tr sweeps (2,000 replicates per exact block-diagonal setting).
  2. Class-conditional normalized decision margin (SNR_w) with 95% bootstrap CIs
     under exact block-diagonal covariances and nonzero finite-sample
     cross-covariances (T = 200, 200 replicates).
  3. Empirical JS-MDM null-coordinate zero-weight rate versus P(F_{1, n_tr - 2} <= 1).
  4. Synthetic classification accuracy across sigma in [0, 2.0] (40 replicates)
     comparing trace-loaded (1e-6) and OAS tangent-space estimators alongside
     mean OAS shrinkage intensity rho.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mech.decoders import oas, ridge
from mech.weighted_decoders import (
    anova_f_ratio,
    dual_woodbury_lw_lda,
    precision_channel_weights,
    sym_to_vec,
    tangent_matrices,
    weighted_centroid_predict,
)


def _riemann_mean_batched(Xs: np.ndarray, max_iter: int = 25, tol: float = 1e-6) -> np.ndarray:
    """Vectorized affine-invariant Riemannian mean using batched eigh."""
    M = np.mean(Xs, axis=0)
    for _ in range(max_iter):
        w, V = eigh(M)
        w = np.maximum(w, 1e-12)
        M_isq = (V * (w ** -0.5)) @ V.T
        M_sq = (V * (w ** 0.5)) @ V.T
        W = M_isq @ Xs @ M_isq
        W = 0.5 * (W + np.swapaxes(W, -1, -2))
        wx, Vx = np.linalg.eigh(W)
        wx = np.maximum(wx, 1e-12)
        Ls = (Vx * np.log(wx)[:, None, :]) @ np.swapaxes(Vx, -1, -2)
        J = Ls.mean(axis=0)
        if np.linalg.norm(J, "fro") < tol:
            break
        wj, Vj = eigh(J)
        M = M_sq @ ((Vj * np.exp(wj)) @ Vj.T) @ M_sq
        M = 0.5 * (M + M.T)
    return M


def _bootstrap_var_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = 1000):
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.var(x[idx], axis=1, ddof=1)
    return float(np.var(x, ddof=1)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _bootstrap_snr_ci(d1: np.ndarray, d2: np.ndarray, rng: np.random.Generator, n_boot: int = 1000):
    """Class-conditional normalized decision margin SNR_w with 95% bootstrap CI."""
    n = len(d1)

    def _calc(a, b):
        m = 0.5 * (np.mean(b, axis=-1) - np.mean(a, axis=-1))
        v = 0.5 * (np.var(a, axis=-1, ddof=1) + np.var(b, axis=-1, ddof=1))
        return m / np.sqrt(np.maximum(v, 1e-24))

    est = float(_calc(d1, d2))
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = _calc(d1[idx], d2[idx])
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_variance_and_snr_sweeps(
    outdir: Path,
    seed: int = 20261230,
    n_reps_exact: int = 2000,
    n_reps_crosscov: int = 200,
):
    rng = np.random.default_rng(seed)
    boot_rng = np.random.default_rng(seed + 1)
    p = 4
    T_info = 200
    L1_A = np.linalg.cholesky(np.diag([1.25, 0.75, 1.0, 1.0]))
    L2_A = np.linalg.cholesky(np.diag([0.75, 1.25, 1.0, 1.0]))

    def eval_condition(q, n1, sigma, n_reps, cross_cov=False, T_full=200):
        n2 = n1
        n_tr = n1 + n2
        n_te_per = 100

        tot1_mdm, tot2_mdm, dD_mdm = np.zeros(n_reps), np.zeros(n_reps), np.zeros(n_reps)
        tot1_fd, tot2_fd, dD_fd = np.zeros(n_reps), np.zeros(n_reps), np.zeros(n_reps)
        tot1_js, tot2_js, dD_js = np.zeros(n_reps), np.zeros(n_reps), np.zeros(n_reps)
        zero_rates = []
        acc_mdm, acc_fd, acc_js, acc_pfd = [], [], [], []
        tau_fd_list, tau_js_list = [], []

        for rep in range(n_reps):
            E1_tr = rng.standard_normal((n1, p, T_info))
            E2_tr = rng.standard_normal((n2, p, T_info))
            E1_te = rng.standard_normal((n_te_per, p, T_info))
            E2_te = rng.standard_normal((n_te_per, p, T_info))
            X1_tr_A = np.einsum("ij,njt->nit", L1_A, E1_tr)
            X2_tr_A = np.einsum("ij,njt->nit", L2_A, E2_tr)
            X1_te_A = np.einsum("ij,njt->nit", L1_A, E1_te)
            X2_te_A = np.einsum("ij,njt->nit", L2_A, E2_te)
            A1_tr = np.einsum("nit,njt->nij", X1_tr_A, X1_tr_A) / T_info
            A2_tr = np.einsum("nit,njt->nij", X2_tr_A, X2_tr_A) / T_info
            A1_te = np.einsum("nit,njt->nij", X1_te_A, X1_te_A) / T_info
            A2_te = np.einsum("nit,njt->nij", X2_te_A, X2_te_A) / T_info

            if not cross_cov:
                A_tr = np.concatenate([A1_tr, A2_tr], axis=0)
                A_te = np.concatenate([A1_te, A2_te], axis=0)
                M_A = _riemann_mean_batched(A_tr)
                ZA_tr, _ = sym_to_vec(tangent_matrices(A_tr, M_A))
                ZA_te, _ = sym_to_vec(tangent_matrices(A_te, M_A))

                M1_A = _riemann_mean_batched(A1_tr)
                M2_A = _riemann_mean_batched(A2_tr)
                L1_te = tangent_matrices(A_te, M1_A)
                L2_te = tangent_matrices(A_te, M2_A)
                deltaA_mdm = np.sum(L1_te ** 2, axis=(-2, -1)) - np.sum(L2_te ** 2, axis=(-2, -1))

                logD_tr = sigma * rng.standard_normal((n_tr, q))
                logD_te = sigma * rng.standard_normal((2 * n_te_per, q))
                g1, g2, g_all = logD_tr[:n1].mean(axis=0), logD_tr[n1:].mean(axis=0), logD_tr.mean(axis=0)
                deltaD_mdm = np.sum((logD_te - g1) ** 2 - (logD_te - g2) ** 2, axis=1)

                ZD_tr, ZD_te = logD_tr - g_all, logD_te - g_all
                d_tot = (p + q) * (p + q + 1) // 2
                n_zeros = d_tot - ZA_tr.shape[1] - q

                vA, vD = ZA_tr.var(axis=0), ZD_tr.var(axis=0)
                tau_fd = max(float(np.median(np.concatenate([vA, vD, np.zeros(n_zeros)]))), 1e-12)
                tau_fd_list.append(tau_fd)

                zA1, zA2 = ZA_tr[:n1].mean(0), ZA_tr[n1:].mean(0)
                zD1, zD2 = ZD_tr[:n1].mean(0), ZD_tr[n1:].mean(0)
                swA = (np.sum((ZA_tr[:n1] - zA1) ** 2, axis=0) + np.sum((ZA_tr[n1:] - zA2) ** 2, axis=0)) / (n_tr - 2)
                swD = (np.sum((ZD_tr[:n1] - zD1) ** 2, axis=0) + np.sum((ZD_tr[n1:] - zD2) ** 2, axis=0)) / (n_tr - 2)
                tau_js = max(float(np.median(np.concatenate([swA, swD, np.zeros(n_zeros)]))), 1e-12)
                tau_js_list.append(tau_js)

                msbA = n1 * (zA1 - ZA_tr.mean(0)) ** 2 + n2 * (zA2 - ZA_tr.mean(0)) ** 2
                msbD = n1 * (zD1 - ZD_tr.mean(0)) ** 2 + n2 * (zD2 - ZD_tr.mean(0)) ** 2
                FA = msbA / np.maximum(swA, 1e-12)
                FD_stat = msbD / np.maximum(swD, 1e-12) if sigma > 0 else np.zeros(q)
                etaA = np.maximum(0.0, 1.0 - 1.0 / np.maximum(FA, 1e-12))
                etaD = np.maximum(0.0, 1.0 - 1.0 / np.maximum(FD_stat, 1e-12)) if sigma > 0 else np.zeros(q)
                if sigma > 0:
                    zero_rates.append(float((FD_stat <= 1.0).mean()))

                wA_fd, wD_fd = 1.0 / (vA + tau_fd), 1.0 / (vD + tau_fd)
                wA_js, wD_js = etaA / (swA + tau_js), etaD / (swD + tau_js)
                if max(FA.max(), FD_stat.max()) <= 1.0:
                    wA_js, wD_js = wA_fd, wD_fd

                dA_fd = np.sum(wA_fd * ((ZA_te - zA1) ** 2 - (ZA_te - zA2) ** 2), axis=1)
                dD_fd_vec = np.sum(wD_fd * ((ZD_te - zD1) ** 2 - (ZD_te - zD2) ** 2), axis=1)
                dA_js = np.sum(wA_js * ((ZA_te - zA1) ** 2 - (ZA_te - zA2) ** 2), axis=1)
                dD_js_vec = np.sum(wD_js * ((ZD_te - zD1) ** 2 - (ZD_te - zD2) ** 2), axis=1)

                tot_mdm = deltaA_mdm + deltaD_mdm
                tot_fd = dA_fd + dD_fd_vec
                tot_js = dA_js + dD_js_vec

                tot1_mdm[rep], tot2_mdm[rep], dD_mdm[rep] = tot_mdm[0], tot_mdm[n_te_per], deltaD_mdm[0]
                tot1_fd[rep], tot2_fd[rep], dD_fd[rep] = tot_fd[0], tot_fd[n_te_per], dD_fd_vec[0]
                tot1_js[rep], tot2_js[rep], dD_js[rep] = tot_js[0], tot_js[n_te_per], dD_js_vec[0]

                y_te = np.concatenate([np.zeros(n_te_per), np.ones(n_te_per)])
                acc_mdm.append(float(((tot_mdm > 0) == y_te).mean()))
                acc_fd.append(float(((tot_fd > 0) == y_te).mean()))
                acc_js.append(float(((tot_js > 0) == y_te).mean()))
            else:
                sd_tr = np.exp(0.5 * sigma * rng.standard_normal((n_tr, q)))
                sd_te = np.exp(0.5 * sigma * rng.standard_normal((2 * n_te_per, q)))
                N_tr = rng.standard_normal((n_tr, q, T_full)) * sd_tr[:, :, None]
                N_te = rng.standard_normal((2 * n_te_per, q, T_full)) * sd_te[:, :, None]
                E_tr = np.concatenate([np.concatenate([X1_tr_A, X2_tr_A], axis=0), N_tr], axis=1)
                E_te = np.concatenate([np.concatenate([X1_te_A, X2_te_A], axis=0), N_te], axis=1)
                S_tr = ridge(np.einsum("nit,njt->nij", E_tr, E_tr) / T_full)
                S_te = ridge(np.einsum("nit,njt->nij", E_te, E_te) / T_full)

                M = _riemann_mean_batched(S_tr, max_iter=20)
                Z_tr, iu = sym_to_vec(tangent_matrices(S_tr, M))
                Z_te, _ = sym_to_vec(tangent_matrices(S_te, M))
                is_A = (iu[0] < p) & (iu[1] < p)
                is_D = ~is_A

                M1 = _riemann_mean_batched(S_tr[:n1], max_iter=20)
                M2 = _riemann_mean_batched(S_tr[n1:], max_iter=20)
                L1_te = tangent_matrices(S_te, M1)
                L2_te = tangent_matrices(S_te, M2)
                tot_mdm = np.sum(L1_te ** 2, axis=(-2, -1)) - np.sum(L2_te ** 2, axis=(-2, -1))

                v = Z_tr.var(axis=0)
                tau_fd = max(float(np.median(v)), 1e-12)
                tau_fd_list.append(tau_fd)
                z1, z2 = Z_tr[:n1].mean(0), Z_tr[n1:].mean(0)
                sw = (np.sum((Z_tr[:n1] - z1) ** 2, axis=0) + np.sum((Z_tr[n1:] - z2) ** 2, axis=0)) / (n_tr - 2)
                tau_js = max(float(np.median(sw)), 1e-12)
                tau_js_list.append(tau_js)
                msb = n1 * (z1 - Z_tr.mean(0)) ** 2 + n2 * (z2 - Z_tr.mean(0)) ** 2
                F_stat = msb / np.maximum(sw, 1e-12)
                eta = np.maximum(0.0, 1.0 - 1.0 / np.maximum(F_stat, 1e-12))
                zero_rates.append(float((F_stat[is_D] <= 1.0).mean()))

                w_fd = 1.0 / (v + tau_fd)
                w_js = eta / (sw + tau_js) if F_stat.max() > 1.0 else w_fd
                pc = precision_channel_weights(S_tr)
                w_pfd = (pc[iu[0]] * pc[iu[1]]) / (v + tau_fd)

                diff_sq = (Z_te - z1) ** 2 - (Z_te - z2) ** 2
                tot_fd = diff_sq @ w_fd
                tot_js = diff_sq @ w_js
                tot_pfd = diff_sq @ w_pfd
                dD_fd_vec = diff_sq[:, is_D] @ w_fd[is_D]
                dD_js_vec = diff_sq[:, is_D] @ w_js[is_D]

                tot1_mdm[rep], tot2_mdm[rep], dD_mdm[rep] = tot_mdm[0], tot_mdm[n_te_per], np.nan
                tot1_fd[rep], tot2_fd[rep], dD_fd[rep] = tot_fd[0], tot_fd[n_te_per], dD_fd_vec[0]
                tot1_js[rep], tot2_js[rep], dD_js[rep] = tot_js[0], tot_js[n_te_per], dD_js_vec[0]

                y_te = np.concatenate([np.zeros(n_te_per), np.ones(n_te_per)])
                acc_mdm.append(float(((tot_mdm > 0) == y_te).mean()))
                acc_fd.append(float(((tot_fd > 0) == y_te).mean()))
                acc_js.append(float(((tot_js > 0) == y_te).mean()))
                acc_pfd.append(float(((tot_pfd > 0) == y_te).mean()))

        if not cross_cov:
            vD_mdm, vD_mdm_lo, vD_mdm_hi = _bootstrap_var_ci(dD_mdm, boot_rng)
        else:
            vD_mdm, vD_mdm_lo, vD_mdm_hi = np.nan, np.nan, np.nan
        vD_fd, vD_fd_lo, vD_fd_hi = _bootstrap_var_ci(dD_fd, boot_rng)
        vD_js, vD_js_lo, vD_js_hi = _bootstrap_var_ci(dD_js, boot_rng)

        snr_mdm, snr_mdm_lo, snr_mdm_hi = _bootstrap_snr_ci(tot1_mdm, tot2_mdm, boot_rng)
        snr_fd, snr_fd_lo, snr_fd_hi = _bootstrap_snr_ci(tot1_fd, tot2_fd, boot_rng)
        snr_js, snr_js_lo, snr_js_hi = _bootstrap_snr_ci(tot1_js, tot2_js, boot_rng)

        V_prop2 = 4 * q * (sigma ** 4) * (2.0 / n1) + 2 * q * (sigma ** 4) * (2.0 / (n1 ** 2))
        B_fd = q * (n_tr ** 2) / ((n_tr - 4) * (n_tr - 6)) * (8.0 / n1 + 4.0 / (n1 ** 2))
        B_js = q * ((n_tr - 2) ** 2) / ((n_tr - 4) * (n_tr - 6)) * (8.0 / n1 + 4.0 / (n1 ** 2))

        return dict(
            cross_cov=cross_cov, n_reps=n_reps, q=q, n_tr=n_tr, sigma=sigma,
            varD_mdm_emp=vD_mdm, varD_mdm_lo=vD_mdm_lo, varD_mdm_hi=vD_mdm_hi, varD_prop2_th=V_prop2,
            varD_fd_emp=vD_fd, varD_fd_lo=vD_fd_lo, varD_fd_hi=vD_fd_hi, bound_fd_th=B_fd,
            varD_js_emp=vD_js, varD_js_lo=vD_js_lo, varD_js_hi=vD_js_hi, bound_js_th=B_js,
            snr_mdm=snr_mdm, snr_mdm_lo=snr_mdm_lo, snr_mdm_hi=snr_mdm_hi,
            snr_fd=snr_fd, snr_fd_lo=snr_fd_lo, snr_fd_hi=snr_fd_hi,
            snr_js=snr_js, snr_js_lo=snr_js_lo, snr_js_hi=snr_js_hi,
            tau_fd_med=float(np.median(tau_fd_list)),
            tau_js_med=float(np.median(tau_js_list)),
            zero_rate_emp=float(np.mean(zero_rates)) if zero_rates else np.nan,
            zero_rate_th=float(stats.f.cdf(1.0, 1, n_tr - 2)),
            acc_mdm=float(np.mean(acc_mdm)) * 100.0,
            acc_fd=float(np.mean(acc_fd)) * 100.0,
            acc_js=float(np.mean(acc_js)) * 100.0,
            acc_pfd=float(np.mean(acc_pfd)) * 100.0 if acc_pfd else np.nan,
        )

    rows = []
    for sig in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        r = eval_condition(q=16, n1=50, sigma=sig, n_reps=n_reps_exact, cross_cov=False)
        r["sweep"] = "sigma_exact"
        rows.append(r)
    for q in [4, 8, 16, 32, 64]:
        r = eval_condition(q=q, n1=50, sigma=1.0, n_reps=n_reps_exact, cross_cov=False)
        r["sweep"] = "q_exact"
        rows.append(r)
    for n1 in [20, 50, 100]:
        r = eval_condition(q=16, n1=n1, sigma=1.0, n_reps=n_reps_exact, cross_cov=False)
        r["sweep"] = "ntr_exact"
        rows.append(r)
    for sig in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        r = eval_condition(q=16, n1=50, sigma=sig, n_reps=n_reps_crosscov, cross_cov=True, T_full=200)
        r["sweep"] = "sigma_crosscov"
        rows.append(r)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(outdir / "proposition_verification.csv", index=False)
    print(f"Saved {outdir / 'proposition_verification.csv'} ({len(df_out)} rows)")


def run_synthetic_accuracy_sweep(outdir: Path, seed: int = 12345, n_rep: int = 40):
    rng = np.random.default_rng(seed)
    p, q, n_per, n_te = 4, 16, 50, 400
    L1 = np.linalg.cholesky(np.diag([1.25, 0.75, 1.0, 1.0]))
    L2 = np.linalg.cholesky(np.diag([0.75, 1.25, 1.0, 1.0]))
    rows = []
    for sig in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        for rep in range(n_rep):
            def make_covs(L, n):
                X = L @ rng.normal(0.0, 1.0, size=(n, p, 200))
                X -= X.mean(axis=-1, keepdims=True)
                return (X @ np.swapaxes(X, -1, -2)) / 200.0

            A_tr = np.concatenate([make_covs(L1, n_per), make_covs(L2, n_per)], axis=0)
            A_te = np.concatenate([make_covs(L1, n_te), make_covs(L2, n_te)], axis=0)
            ytr = np.array([0] * n_per + [1] * n_per)
            yte = np.array([0] * n_te + [1] * n_te)

            def aug(A):
                out = np.zeros((len(A), p + q, p + q))
                out[:, :p, :p] = A
                out[:, np.arange(p, p + q), np.arange(p, p + q)] = np.exp(
                    sig * rng.normal(0.0, 1.0, size=(len(A), q))
                )
                return out

            Str, Ste = aug(A_tr), aug(A_te)
            C = p + q
            mu = np.trace(Str, axis1=-2, axis2=-1) / C
            alpha = np.mean(Str ** 2, axis=(-2, -1))
            den = 201.0 * (alpha - mu ** 2 / C)
            rho = np.where(den == 0, 1.0, np.minimum((alpha + mu ** 2) / np.where(den == 0, 1.0, den), 1.0))

            Ctr_r, Cte_r = ridge(Str), ridge(Ste)
            M1, M2 = _riemann_mean_batched(Ctr_r[:n_per]), _riemann_mean_batched(Ctr_r[n_per:])
            L1_te, L2_te = tangent_matrices(Cte_r, M1), tangent_matrices(Cte_r, M2)
            mdm_acc = float(np.mean((np.sum(L1_te ** 2, (-2, -1)) > np.sum(L2_te ** 2, (-2, -1))) == yte))

            M_r = _riemann_mean_batched(Ctr_r)
            Ztr_r, iu = sym_to_vec(tangent_matrices(Ctr_r, M_r))
            Zte_r, _ = sym_to_vec(tangent_matrices(Cte_r, M_r))
            v_r = Ztr_r.var(axis=0)
            tau_med = max(float(np.median(v_r)), 1e-12)
            pc = precision_channel_weights(Str)
            wp = pc[iu[0]] * pc[iu[1]]
            F_r, msw_r = anova_f_ratio(Ztr_r, ytr)
            eta_r = np.maximum(0.0, 1.0 - 1.0 / np.clip(F_r, 1e-12, None))
            tw = max(float(np.median(msw_r)), 1e-12)

            res = {
                "sigma": sig,
                "rep": rep,
                "oas_rho": float(np.mean(rho)),
                "MDM": mdm_acc,
                "PW_tMDM_sqrt": float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, wp) == yte)),
                "FD_MDM": float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (v_r + tau_med)) == yte)),
                "PFD_MDM": float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, wp / (v_r + tau_med)) == yte)),
                "JS_MDM": (
                    float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, eta_r / (msw_r + tw)) == yte))
                    if np.any(eta_r > 0)
                    else np.nan
                ),
                "TS_LDA_R": float(np.mean(dual_woodbury_lw_lda(Ztr_r, ytr, Zte_r) == yte)),
            }
            if np.isnan(res["JS_MDM"]):
                res["JS_MDM"] = res["FD_MDM"]

            clf_r = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=5, max_iter=2000))
            clf_r.fit(Ztr_r, ytr)
            res["TSLR_R"] = float(np.mean(clf_r.predict(Zte_r) == yte))

            Ctr_o, Cte_o = oas(Str, 200), oas(Ste, 200)
            M_o = _riemann_mean_batched(Ctr_o)
            Ztr_o, _ = sym_to_vec(tangent_matrices(Ctr_o, M_o))
            Zte_o, _ = sym_to_vec(tangent_matrices(Cte_o, M_o))
            res["TS_LDA_O"] = float(np.mean(dual_woodbury_lw_lda(Ztr_o, ytr, Zte_o) == yte))
            clf_o = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=5, max_iter=2000))
            clf_o.fit(Ztr_o, ytr)
            res["TSLR_O"] = float(np.mean(clf_o.predict(Zte_o) == yte))
            rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "synthetic_accuracy_sigma.csv", index=False)
    print(f"Saved {outdir / 'synthetic_accuracy_sigma.csv'} ({len(df)} rows)")


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Numerical evaluation of Propositions 2 and 4 plus OAS shrinkage diagnostic.")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "proposition_verification"))
    ap.add_argument("--n-reps-exact", type=int, default=2000)
    ap.add_argument("--n-reps-crosscov", type=int, default=200)
    ap.add_argument("--skip-accuracy", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    run_variance_and_snr_sweeps(outdir, n_reps_exact=args.n_reps_exact, n_reps_crosscov=args.n_reps_crosscov)
    if not args.skip_accuracy:
        run_synthetic_accuracy_sweep(outdir)


if __name__ == "__main__":
    main()
