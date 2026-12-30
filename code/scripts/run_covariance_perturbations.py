"""Five-condition covariance-level sensor-noise perturbations on clean M22 covariances.

Appends q = 32 class-independent channels to clean M22 covariances across the four
development datasets (N = 129, seeds 42-44), scaled strictly from training-fold median
channel variance:
  clean      Clean M22 covariances
  tv_indep   Independent log-variance fluctuations (sigma = 1)
  tv_spread  Fixed cortical spreading into noisy peripheral channels
  tv_leak    Cortical spreading plus 10% variance/power peripheral-to-cortical leakage (~31.6% RMS)
  bl_diag    8-30 Hz band-limited stationary Gaussian noise (diagonal block)
  bl_full    8-30 Hz band-limited stationary Gaussian noise (full 32x32 block)
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from mech.data import channel_names, load_subject, subjects
from mech.decoders import subset
from mech.weighted_decoders import eval_weighted_split, m22_idx, stratified_folds

DEV_DATASETS = ("schirrmeister2017", "cho2017", "lee2019_mi", "bnci2014_001")
DEV_FS = {"cho2017": 250.0, "lee2019_mi": 1000.0, "schirrmeister2017": 500.0, "bnci2014_001": 250.0}


def _run_job(args):
    ds, subj, seed, m22, ckpt_path = args
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        return str(ckpt_path), True, 0.0
    t0 = time.time()
    d = load_subject(ds, subj)
    S_full, y, T = d["S"], d["y"], d["T"]
    fs = DEV_FS[ds]
    S_m22 = subset(S_full, m22) if len(m22) < S_full.shape[1] else S_full
    p = S_m22.shape[1]
    q = 32
    nyq = fs / 2.0
    b, a = signal.butter(4, [8.0 / nyq, 30.0 / nyq], btype="band")
    pad = int(round(fs))
    rows = []

    rng = np.random.default_rng([abs(hash(ds)) % 100000, int(subj), int(seed), 777])
    B_mix = rng.normal(0.0, 1.0 / np.sqrt(p), size=(q, p))
    G_mix = rng.normal(0.0, np.sqrt(0.1 / q), size=(p, q))
    L_spread = np.block([[np.eye(p), np.zeros((p, q))], [B_mix, np.eye(q)]])
    L_leak = np.block([[np.eye(p), G_mix], [B_mix, np.eye(q)]])

    def blk(A, D):
        out = np.zeros((len(A), p + q, p + q))
        out[:, :p, :p] = A
        out[:, p:, p:] = D
        return out

    for fi, (tr, te) in enumerate(stratified_folds(y, seed)):
        c_scale = np.trace(S_m22[tr], axis1=1, axis2=2).mean() / p
        Str0, Ste0 = S_m22[tr] / c_scale, S_m22[te] / c_scale
        ytr, yte = y[tr], y[te]
        med_var = float(np.median(np.diagonal(Str0, axis1=1, axis2=2).mean(axis=0)))
        ntr, nte = len(ytr), len(yte)
        ntot = ntr + nte

        m = eval_weighted_split(Str0, ytr, Ste0, yte, T, include_m22=False)
        m.update(dict(dataset=ds, subject=subj, seed=seed, fold=fi, cond="clean"))
        rows.append(m)

        eps = rng.normal(0.0, 1.0, size=(ntot, q))
        d_var = med_var * np.exp(1.0 * eps - 0.5)
        D_tv = np.zeros((ntot, q, q))
        D_tv[:, np.arange(q), np.arange(q)] = d_var
        Str_tv, Ste_tv = blk(Str0, D_tv[:ntr]), blk(Ste0, D_tv[ntr:])
        m = eval_weighted_split(Str_tv, ytr, Ste_tv, yte, T, include_m22=False)
        m.update(dict(dataset=ds, subject=subj, seed=seed, fold=fi, cond="tv_indep"))
        rows.append(m)

        m = eval_weighted_split(L_spread @ Str_tv @ L_spread.T, ytr,
                                L_spread @ Ste_tv @ L_spread.T, yte, T, include_m22=False)
        m.update(dict(dataset=ds, subject=subj, seed=seed, fold=fi, cond="tv_spread"))
        rows.append(m)

        m = eval_weighted_split(L_leak @ Str_tv @ L_leak.T, ytr,
                                L_leak @ Ste_tv @ L_leak.T, yte, T, include_m22=False)
        m.update(dict(dataset=ds, subject=subj, seed=seed, fold=fi, cond="tv_leak"))
        rows.append(m)

        raw = rng.normal(0.0, 1.0, size=(ntot, q, T + 2 * pad))
        filt = signal.filtfilt(b, a, raw, axis=-1)[:, :, pad:pad + T]
        filt -= filt.mean(axis=-1, keepdims=True)
        Cbl = (filt @ np.swapaxes(filt, -1, -2)) / T
        bl_mean = float(np.diagonal(Cbl[:ntr], axis1=1, axis2=2).mean())
        Cbl *= med_var / max(bl_mean, 1e-12)

        D_bl = np.zeros_like(Cbl)
        D_bl[:, np.arange(q), np.arange(q)] = np.diagonal(Cbl, axis1=1, axis2=2)
        m = eval_weighted_split(blk(Str0, D_bl[:ntr]), ytr, blk(Ste0, D_bl[ntr:]), yte, T, include_m22=False)
        m.update(dict(dataset=ds, subject=subj, seed=seed, fold=fi, cond="bl_diag"))
        rows.append(m)

        m = eval_weighted_split(blk(Str0, Cbl[:ntr]), ytr, blk(Ste0, Cbl[ntr:]), yte, T, include_m22=False)
        m.update(dict(dataset=ds, subject=subj, seed=seed, fold=fi, cond="bl_full"))
        rows.append(m)

    tmp = ckpt_path.with_suffix(".tmp.gz")
    pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(ckpt_path)
    return str(ckpt_path), False, time.time() - t0


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Covariance-level sensor-noise perturbation stress tests.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "covariance_perturbations"))
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    outdir = Path(args.outdir)
    ckpt_dir = outdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for ds in DEV_DATASETS:
        m22 = m22_idx(channel_names(ds))
        for subj in subjects(ds):
            for seed in seeds:
                ck = ckpt_dir / f"{ds}_s{subj}_seed{seed}.csv.gz"
                jobs.append((ds, subj, seed, m22, str(ck)))

    t0 = time.time()
    print(f"Covariance perturbations: {len(jobs)} jobs, workers={args.workers}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] elapsed={time.time() - t0:.1f}s", flush=True)

    df = pd.concat([pd.read_csv(j[-1]) for j in jobs], ignore_index=True)
    df.to_csv(outdir / "covariance_perturbations_raw.csv.gz", index=False, compression="gzip")
    p_cols = [c for c in df.columns if c not in ("dataset", "subject", "seed", "fold", "cond", "n_test", "MDM_M22", "TSLR_M22")]
    subj_p = df.groupby(["dataset", "subject", "cond"])[p_cols].mean() * 100.0
    clean = subj_p.xs("clean", level="cond")
    ptbl = pd.DataFrame(index=p_cols)
    ptbl["clean_mean"] = clean.groupby("dataset").mean().mean()
    for cond in ("tv_indep", "tv_spread", "tv_leak", "bl_diag", "bl_full"):
        ptbl[f"d_{cond}"] = (subj_p.xs(cond, level="cond") - clean).groupby("dataset").mean().mean()
    ptbl.to_csv(outdir / "covariance_perturbations_summary.csv")
    print(ptbl.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
