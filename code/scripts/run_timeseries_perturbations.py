"""Voltage time-series sensor-noise perturbations injected prior to covariance estimation.

Loads real EEG epochs via MOABB (Weibo 2014 n=10 at 200 Hz; Brandl 2020 n=16 at
1000 Hz; pooled N=26), extracts M22 channels, applies an 8-30 Hz zero-phase
fourth-order Butterworth filter, and injects 32 synthetic 8-30 Hz voltage channels
before constructing spatial sample covariances S_n = E_n E_n^T / T:

  TS_Clean         Clean M22 time series
  TS_Indep_s05     32 independent 8-30 Hz channels, log-variance scale sigma = 0.5
  TS_Indep_s10     32 independent 8-30 Hz channels, log-variance scale sigma = 1.0
  TS_Spread        Fixed spatial spreading of cortical voltages into 32 noisy channels
  TS_ArtTopo       Three 8-30 Hz artifact sources with fresh per-trial random mixing
                   topographies on peripheral channels and 10% RMS amplitude (1% power) cortical leakage
  TS_ContactSpike  Full-epoch 8x amplitude (64x variance) loose-contact surges on three
                   uniformly sampled peripheral channels per trial (applied post-filtering)

Noise amplitudes are scaled strictly from training-fold median cortical channel RMS.
"""
from __future__ import annotations

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mech.decoders import oas, ridge
from mech.weighted_decoders import (
    anova_f_ratio,
    dual_woodbury_lw_lda,
    m22_idx,
    precision_channel_weights,
    safe_mean_riemann,
    stratified_folds,
    sym_to_vec,
    tangent_matrices,
    weighted_centroid_predict,
)

warnings.filterwarnings("ignore")


def _bandpass_8_30(X: np.ndarray, fs: float) -> np.ndarray:
    sos = signal.butter(4, [8.0, 30.0], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, X, axis=-1)


def _make_bl_noise(rng, n_trials: int, q: int, T: int, fs: float) -> np.ndarray:
    filt = _bandpass_8_30(rng.standard_normal((n_trials, q, T)), fs)
    return filt / max(float(np.std(filt)), 1e-12)


def _covs_from_ts(E: np.ndarray) -> np.ndarray:
    return np.einsum("nct,ndt->ncd", E, E) / float(E.shape[-1])


def _eval_split(Str, ytr, Ste, yte, T):
    from pyriemann.classification import MDM
    C = Str.shape[1]
    c_scale = np.trace(Str, axis1=1, axis2=2).mean() / C
    Str_n, Ste_n = Str / c_scale, Ste / c_scale
    Ctr_r, Cte_r = ridge(Str_n), ridge(Ste_n)
    Ctr_o, Cte_o = oas(Str_n, T), oas(Ste_n, T)

    res = {"MDM": float(np.mean(MDM(metric="riemann").fit(Ctr_r, ytr).predict(Cte_r) == yte))}

    M_r = safe_mean_riemann(Ctr_r)
    Ztr_r, iu = sym_to_vec(tangent_matrices(Ctr_r, M_r))
    Zte_r, _ = sym_to_vec(tangent_matrices(Cte_r, M_r))
    d = Ztr_r.shape[1]

    v_r = Ztr_r.var(axis=0)
    tau_med = max(float(np.median(v_r)), 1e-12)
    F_r, msw_r = anova_f_ratio(Ztr_r, ytr)
    tau_w = max(float(np.median(msw_r)), 1e-12)
    eta_r = np.maximum(0.0, 1.0 - 1.0 / np.clip(F_r, 1e-12, None))

    pc = precision_channel_weights(Str_n)
    w_p = pc[iu[0]] * pc[iu[1]]

    res["tMDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, np.ones(d)) == yte))
    res["FD_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (v_r + tau_med)) == yte))
    res["dLDA"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, 1.0 / (msw_r + tau_w)) == yte))
    res["PFD_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, w_p / (v_r + tau_med)) == yte))
    if np.any(eta_r > 0):
        res["JS_MDM"] = float(np.mean(weighted_centroid_predict(Ztr_r, ytr, Zte_r, eta_r / (msw_r + tau_w)) == yte))
    else:
        res["JS_MDM"] = res["FD_MDM"]

    M_o = safe_mean_riemann(Ctr_o)
    Ztr_o, _ = sym_to_vec(tangent_matrices(Ctr_o, M_o))
    Zte_o, _ = sym_to_vec(tangent_matrices(Cte_o, M_o))
    res["TS_LDA_O"] = float(np.mean(dual_woodbury_lw_lda(Ztr_o, ytr, Zte_o) == yte))

    cv_inner = max(2, min(5, int(np.unique(ytr, return_counts=True)[1].min())))
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=np.logspace(-4, 1, 6), cv=cv_inner, max_iter=3000),
    )
    clf.fit(Ztr_o, ytr)
    res["TSLR"] = float(np.mean(clf.predict(Zte_o) == yte))
    return res


def _run_subject(args):
    import mne
    import moabb.datasets as md
    from moabb.paradigms import MotorImagery

    mne.set_log_level("ERROR")
    ds_name, subj, seeds, ckpt_path = args
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        return str(ckpt_path), True, 0.0
    t0 = time.time()

    par = MotorImagery(events=["left_hand", "right_hand"], n_classes=2, fmin=0.5, fmax=45.0, resample=None)
    ds = getattr(md, ds_name)()
    epo, y_raw, meta = par.get_data(dataset=ds, subjects=[subj], return_epochs=True)
    first_sess = sorted(meta["session"].unique())[0]
    mask = (meta["session"] == first_sess).values
    X_all = epo.get_data(copy=False)[mask]
    y_str = y_raw[mask]
    classes = sorted(np.unique(y_str))
    y = np.array([classes.index(v) for v in y_str], dtype=int)
    fs = float(epo.info["sfreq"])
    ch_idx = m22_idx(list(epo.ch_names))

    E_m22 = _bandpass_8_30(X_all[:, ch_idx, :], fs)
    _, p, T = E_m22.shape
    q = 32

    rows = []
    for seed in seeds:
        for fi, (tr, te) in enumerate(stratified_folds(y, seed)):
            rng = np.random.default_rng(10000 * seed + 100 * subj + fi)
            Etr, Ete = E_m22[tr], E_m22[te]
            ytr, yte = y[tr], y[te]
            s_med = float(np.sqrt(max(float(np.median(np.mean(Etr ** 2, axis=(0, 2)))), 1e-24)))

            B_tr = _make_bl_noise(rng, len(tr), q, T, fs)
            B_te = _make_bl_noise(rng, len(te), q, T, fs)

            res = _eval_split(_covs_from_ts(Etr), ytr, _covs_from_ts(Ete), yte, T)
            res.update(dict(dataset=ds_name.lower(), subject=subj, seed=seed, fold=fi, cond="TS_Clean"))
            rows.append(res)

            for lbl, sig in (("TS_Indep_s05", 0.5), ("TS_Indep_s10", 1.0)):
                g_tr = np.exp(0.5 * sig * rng.standard_normal((len(tr), q)))[:, :, None]
                g_te = np.exp(0.5 * sig * rng.standard_normal((len(te), q)))[:, :, None]
                res = _eval_split(
                    _covs_from_ts(np.concatenate([Etr, s_med * g_tr * B_tr], axis=1)), ytr,
                    _covs_from_ts(np.concatenate([Ete, s_med * g_te * B_te], axis=1)), yte, T,
                )
                res.update(dict(dataset=ds_name.lower(), subject=subj, seed=seed, fold=fi, cond=lbl))
                rows.append(res)

            L_sp = rng.standard_normal((q, p)) / np.sqrt(p)
            g_tr = np.exp(0.5 * rng.standard_normal((len(tr), q)))[:, :, None]
            g_te = np.exp(0.5 * rng.standard_normal((len(te), q)))[:, :, None]
            P_tr = 0.5 * np.einsum("qp,npt->nqt", L_sp, Etr) + s_med * g_tr * B_tr
            P_te = 0.5 * np.einsum("qp,npt->nqt", L_sp, Ete) + s_med * g_te * B_te
            res = _eval_split(
                _covs_from_ts(np.concatenate([Etr, P_tr], axis=1)), ytr,
                _covs_from_ts(np.concatenate([Ete, P_te], axis=1)), yte, T,
            )
            res.update(dict(dataset=ds_name.lower(), subject=subj, seed=seed, fold=fi, cond="TS_Spread"))
            rows.append(res)

            def apply_art_topo(E_base, B_base):
                nt = len(E_base)
                src = _make_bl_noise(rng, nt, 3, T, fs)
                amps = np.exp(0.5 * rng.standard_normal((nt, 3)))[:, :, None]
                src = s_med * amps * src
                A_per = rng.standard_normal((nt, q, 3)) / np.sqrt(3.0)
                A_cor = rng.standard_normal((nt, p, 3)) / np.sqrt(3.0)
                E_cor = E_base + 0.10 * np.einsum("nps,nst->npt", A_cor, src)
                E_per = 0.30 * s_med * B_base + np.einsum("nqs,nst->nqt", A_per, src)
                return np.concatenate([E_cor, E_per], axis=1)

            res = _eval_split(
                _covs_from_ts(apply_art_topo(Etr, B_tr)), ytr,
                _covs_from_ts(apply_art_topo(Ete, B_te)), yte, T,
            )
            res.update(dict(dataset=ds_name.lower(), subject=subj, seed=seed, fold=fi, cond="TS_ArtTopo"))
            rows.append(res)

            def apply_contact_spike(E_base, B_base):
                P = s_med * B_base.copy()
                for ii in range(len(E_base)):
                    P[ii, rng.choice(q, size=3, replace=False), :] *= 8.0
                return np.concatenate([E_base, P], axis=1)

            res = _eval_split(
                _covs_from_ts(apply_contact_spike(Etr, B_tr)), ytr,
                _covs_from_ts(apply_contact_spike(Ete, B_te)), yte, T,
            )
            res.update(dict(dataset=ds_name.lower(), subject=subj, seed=seed, fold=fi, cond="TS_ContactSpike"))
            rows.append(res)

    tmp = ckpt_path.with_suffix(".tmp.gz")
    pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(ckpt_path)
    return str(ckpt_path), False, time.time() - t0


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Voltage time-series perturbations prior to covariance estimation.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "timeseries_perturbations"))
    args = ap.parse_args()

    seeds = tuple(int(x) for x in args.seeds.split(","))
    outdir = Path(args.outdir)
    ckpt_dir = outdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for ds_name, n_subj in (("Weibo2014", 10), ("Brandl2020", 16)):
        for s in range(1, n_subj + 1):
            jobs.append((ds_name, s, seeds, str(ckpt_dir / f"{ds_name.lower()}_s{s}.csv.gz")))

    t0 = time.time()
    print(f"Time-series perturbations: {len(jobs)} subject jobs, workers={args.workers}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_subject, j) for j in jobs]
        for f in as_completed(futs):
            path, _, dt = f.result()
            done += 1
            print(f"  [{done}/{len(jobs)}] {Path(path).name} dt={dt:.1f}s", flush=True)

    all_df = pd.concat([pd.read_csv(j[-1]) for j in jobs], ignore_index=True)
    all_df.to_csv(outdir / "timeseries_perturbations_raw.csv.gz", index=False, compression="gzip")

    mcols = ["MDM", "tMDM", "FD_MDM", "dLDA", "PFD_MDM", "JS_MDM", "TS_LDA_O", "TSLR"]
    subj = all_df.groupby(["dataset", "subject", "cond"], as_index=False)[mcols].mean()
    for c in mcols:
        subj[c] *= 100.0
    clean = subj[subj["cond"] == "TS_Clean"].set_index(["dataset", "subject"])
    sum_rows = []
    for cond in ("TS_Clean", "TS_Indep_s05", "TS_Indep_s10", "TS_Spread", "TS_ArtTopo", "TS_ContactSpike"):
        cur = subj[subj["cond"] == cond].set_index(["dataset", "subject"])
        row = {"cond": cond}
        for c in mcols:
            row[c] = float(cur[c].mean()) if cond == "TS_Clean" else float((cur[c] - clean[c]).mean())
        sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(outdir / "timeseries_perturbations_summary.csv", index=False)
    print(sum_df.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
