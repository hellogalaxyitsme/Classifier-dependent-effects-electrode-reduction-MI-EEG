"""Direct Monte Carlo verification of Propositions 2 and 4.

Verifies:
  1. Empirical nuisance decision variance Var(Delta_{D,w}) versus Proposition 2
     Eq. (1) and Proposition 4 uniform bounds across sigma, q, and n_tr sweeps.
  2. Normalized informative decision margin (SNR) under both exact block-diagonal
     covariances and nonzero finite-sample cross-covariances (T = 200).
  3. Empirical JS-MDM null-coordinate zeroing rate versus P(F_{1, n_tr - 2} <= 1).
  4. Synthetic classification accuracy across sigma in [0, 2.0] (40 replicates).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import eigh

from mech.weighted_decoders import eval_weighted_split


def _sym_logm(A: np.ndarray) -> np.ndarray:
    w, V = eigh(A)
    w = np.maximum(w, 1e-12)
    return (V * np.log(w)) @ V.T


def _sym_invsqrtm(A: np.ndarray) -> np.ndarray:
    w, V = eigh(A)
    w = np.maximum(w, 1e-12)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def _riemann_mean(Xs: np.ndarray, max_iter: int = 30, tol: float = 1e-6) -> np.ndarray:
    M = np.mean(Xs, axis=0)
    for _ in range(max_iter):
        w, V = eigh(M)
        w = np.maximum(w, 1e-12)
        M_isq = (V * (1.0 / np.sqrt(w))) @ V.T
        M_sq = (V * np.sqrt(w)) @ V.T
        J = np.zeros_like(M)
        for X in Xs:
            J += _sym_logm(M_isq @ X @ M_isq)
        J /= len(Xs)
        norm = np.linalg.norm(J, "fro")
        wj, Vj = eigh(J)
        M = M_sq @ ((Vj * np.exp(wj)) @ Vj.T) @ M_sq
        M = 0.5 * (M + M.T)
        if norm < tol:
            break
    return M


def _vec_upper(L: np.ndarray) -> np.ndarray:
    C = L.shape[0]
    iu = np.triu_indices(C)
    v = L[iu].copy()
    v[iu[0] != iu[1]] *= np.sqrt(2.0)
    return v


def run_variance_and_snr_sweeps(outdir: Path, seed: int = 20261230):
    rng = np.random.default_rng(seed)
    p = 4
    T_info = 200
    L1_A = np.linalg.cholesky(np.diag([1.25, 0.75, 1.0, 1.0]))
    L2_A = np.linalg.cholesky(np.diag([0.75, 1.25, 1.0, 1.0]))

    def eval_condition(q, n1, sigma, n_reps=400, cross_cov=False, T_full=200):
        n2 = n1
        n_tr = n1 + n2
        n_te_per = 100
        dA_mdm_list, dD_mdm_list = [], []
        dA_fd_list, dD_fd_list = [], []
        dA_js_list, dD_js_list = [], []
        zero_rates = []
        acc_mdm, acc_fd, acc_js, acc_pfd = [], [], [], []
        tau_fd_list, tau_js_list = [], []

        for _ in range(n_reps):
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
                M_A = _riemann_mean(A_tr)
                M_A_isq = _sym_invsqrtm(M_A)
                ZA_tr = np.array([_vec_upper(_sym_logm(M_A_isq @ X @ M_A_isq)) for X in A_tr])
                ZA_te = np.array([_vec_upper(_sym_logm(M_A_isq @ X @ M_A_isq)) for X in A_te])

                M1_isq = _sym_invsqrtm(_riemann_mean(A1_tr))
                M2_isq = _sym_invsqrtm(_riemann_mean(A2_tr))
                deltaA_mdm = np.array([
                    np.linalg.norm(_sym_logm(M1_isq @ X @ M1_isq), "fro") ** 2
                    - np.linalg.norm(_sym_logm(M2_isq @ X @ M2_isq), "fro") ** 2
                    for X in A_te
                ])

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
                dD_fd = np.sum(wD_fd * ((ZD_te - zD1) ** 2 - (ZD_te - zD2) ** 2), axis=1)
                dA_js = np.sum(wA_js * ((ZA_te - zA1) ** 2 - (ZA_te - zA2) ** 2), axis=1)
                dD_js = np.sum(wD_js * ((ZD_te - zD1) ** 2 - (ZD_te - zD2) ** 2), axis=1)

                dA_mdm_list.append((deltaA_mdm[0], deltaA_mdm[n_te_per]))
                dD_mdm_list.append(deltaD_mdm[0])
                dA_fd_list.append((dA_fd[0], dA_fd[n_te_per]))
                dD_fd_list.append(dD_fd[0])
                dA_js_list.append((dA_js[0], dA_js[n_te_per]))
                dD_js_list.append(dD_js[0])

                y_te = np.concatenate([np.zeros(n_te_per), np.ones(n_te_per)])
                acc_mdm.append(float((((deltaA_mdm + deltaD_mdm) > 0) == y_te).mean()))
                acc_fd.append(float((((dA_fd + dD_fd) > 0) == y_te).mean()))
                acc_js.append(float((((dA_js + dD_js) > 0) == y_te).mean()))
            else:
                C = p + q
                sd_tr = np.exp(0.5 * sigma * rng.standard_normal((n_tr, q)))
                sd_te = np.exp(0.5 * sigma * rng.standard_normal((2 * n_te_per, q)))
                N_tr = rng.standard_normal((n_tr, q, T_full)) * sd_tr[:, :, None]
                N_te = rng.standard_normal((2 * n_te_per, q, T_full)) * sd_te[:, :, None]
                E_tr = np.concatenate([np.concatenate([X1_tr_A, X2_tr_A], axis=0), N_tr], axis=1)
                E_te = np.concatenate([np.concatenate([X1_te_A, X2_te_A], axis=0), N_te], axis=1)
                S_tr = np.einsum("nit,njt->nij", E_tr, E_tr) / T_full
                S_te = np.einsum("nit,njt->nij", E_te, E_te) / T_full
                S_tr = S_tr + 1e-6 * (np.trace(S_tr, axis1=1, axis2=2)[:, None, None] / C) * np.eye(C)[None]
                S_te = S_te + 1e-6 * (np.trace(S_te, axis1=1, axis2=2)[:, None, None] / C) * np.eye(C)[None]

                M_isq = _sym_invsqrtm(_riemann_mean(S_tr, max_iter=20))
                Z_tr = np.array([_vec_upper(_sym_logm(M_isq @ X @ M_isq)) for X in S_tr])
                Z_te = np.array([_vec_upper(_sym_logm(M_isq @ X @ M_isq)) for X in S_te])

                iu = np.triu_indices(C)
                is_A = (iu[0] < p) & (iu[1] < p)
                is_D = ~is_A

                M1_isq = _sym_invsqrtm(_riemann_mean(S_tr[:n1], max_iter=20))
                M2_isq = _sym_invsqrtm(_riemann_mean(S_tr[n1:], max_iter=20))
                delta_mdm = np.array([
                    np.linalg.norm(_sym_logm(M1_isq @ X @ M1_isq), "fro") ** 2
                    - np.linalg.norm(_sym_logm(M2_isq @ X @ M2_isq), "fro") ** 2
                    for X in S_te
                ])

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

                Sbar = S_tr.mean(axis=0)
                prec_diag = np.diag(np.linalg.inv(Sbar + (1e-4 * np.trace(Sbar) / C) * np.eye(C)))
                pc = np.sqrt(np.maximum(prec_diag / max(float(np.median(prec_diag)), 1e-12), 0.0))
                w_pfd = (pc[iu[0]] * pc[iu[1]]) / (v + tau_fd)

                diff_sq = (Z_te - z1) ** 2 - (Z_te - z2) ** 2
                dA_fd, dD_fd = np.sum(w_fd[is_A] * diff_sq[:, is_A], axis=1), np.sum(w_fd[is_D] * diff_sq[:, is_D], axis=1)
                dA_js, dD_js = np.sum(w_js[is_A] * diff_sq[:, is_A], axis=1), np.sum(w_js[is_D] * diff_sq[:, is_D], axis=1)
                d_pfd = np.sum(w_pfd * diff_sq, axis=1)

                y_te = np.concatenate([np.zeros(n_te_per), np.ones(n_te_per)])
                acc_mdm.append(float(((delta_mdm > 0) == y_te).mean()))
                acc_fd.append(float((((dA_fd + dD_fd) > 0) == y_te).mean()))
                acc_js.append(float((((dA_js + dD_js) > 0) == y_te).mean()))
                acc_pfd.append(float(((d_pfd > 0) == y_te).mean()))

                dA_mdm_list.append((delta_mdm[0], delta_mdm[n_te_per]))
                dD_mdm_list.append(0.0)
                dA_fd_list.append((dA_fd[0], dA_fd[n_te_per]))
                dD_fd_list.append(dD_fd[0])
                dA_js_list.append((dA_js[0], dA_js[n_te_per]))
                dD_js_list.append(dD_js[0])

        def snr(dA_pairs, dD_arr):
            a1 = np.array([x[0] for x in dA_pairs])
            a2 = np.array([x[1] for x in dA_pairs])
            margin = float(np.mean(a2) - np.mean(a1)) / 2.0
            var_A = 0.5 * (float(np.var(a1, ddof=1)) + float(np.var(a2, ddof=1)))
            var_D = float(np.var(dD_arr, ddof=1))
            return margin, var_A, var_D, margin / np.sqrt(max(var_A + var_D, 1e-24))

        _, _, vD_mdm, snr_mdm = snr(dA_mdm_list, dD_mdm_list)
        m_fd, _, vD_fd, snr_fd = snr(dA_fd_list, dD_fd_list)
        m_js, _, vD_js, snr_js = snr(dA_js_list, dD_js_list)

        V_prop2 = 4 * q * (sigma ** 4) * (2.0 / n1) + 2 * q * (sigma ** 4) * (2.0 / (n1 ** 2))
        B_fd = q * (n_tr ** 2) / ((n_tr - 4) * (n_tr - 6)) * (8.0 / n1 + 4.0 / (n1 ** 2))
        B_js = q * ((n_tr - 2) ** 2) / ((n_tr - 4) * (n_tr - 6)) * (8.0 / n1 + 4.0 / (n1 ** 2))

        return dict(
            cross_cov=cross_cov, q=q, n_tr=n_tr, sigma=sigma,
            varD_mdm_emp=vD_mdm, varD_prop2_th=V_prop2,
            varD_fd_emp=vD_fd, bound_fd_th=B_fd,
            varD_js_emp=vD_js, bound_js_th=B_js,
            snr_mdm=snr_mdm, snr_fd=snr_fd, snr_js=snr_js,
            margin_fd=m_fd, margin_js=m_js,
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
        r = eval_condition(q=16, n1=50, sigma=sig, n_reps=400, cross_cov=False)
        r["sweep"] = "sigma_exact"
        rows.append(r)
    for q in [4, 8, 16, 32, 64]:
        r = eval_condition(q=q, n1=50, sigma=1.0, n_reps=300, cross_cov=False)
        r["sweep"] = "q_exact"
        rows.append(r)
    for n1 in [20, 50, 100]:
        r = eval_condition(q=16, n1=n1, sigma=1.0, n_reps=300, cross_cov=False)
        r["sweep"] = "ntr_exact"
        rows.append(r)
    for sig in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        r = eval_condition(q=16, n1=50, sigma=sig, n_reps=60, cross_cov=True, T_full=200)
        r["sweep"] = "sigma_crosscov"
        rows.append(r)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(outdir / "proposition_verification.csv", index=False)
    print(f"Saved {outdir / 'proposition_verification.csv'} ({len(df_out)} rows)")


def run_synthetic_accuracy_sweep(outdir: Path, seed: int = 12345):
    rng = np.random.default_rng(seed)
    p, q, n_per, n_te, n_rep = 4, 16, 50, 400, 40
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
                eps = rng.normal(0.0, 1.0, size=(len(A), q))
                out[:, np.arange(p, p + q), np.arange(p, p + q)] = np.exp(sig * eps)
                return out

            res = eval_weighted_split(aug(A_tr), ytr, aug(A_te), yte, T=200, include_m22=False)
            res.update(dict(sigma=sig, rep=rep))
            rows.append(res)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "synthetic_accuracy_sigma.csv", index=False)
    print(f"Saved {outdir / 'synthetic_accuracy_sigma.csv'} ({len(df)} rows)")


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Direct Monte Carlo verification of Propositions 2 and 4.")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "proposition_verification"))
    ap.add_argument("--skip-accuracy", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    run_variance_and_snr_sweeps(outdir)
    if not args.skip_accuracy:
        run_synthetic_accuracy_sweep(outdir)


if __name__ == "__main__":
    main()
