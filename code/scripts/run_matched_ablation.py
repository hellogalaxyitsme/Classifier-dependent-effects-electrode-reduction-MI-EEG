"""Matched twelve-dataset estimator ablation on identical trace-loaded tangent features.

Isolates each algorithmic component on identical 1e-6 trace-loaded covariances and
single training Riemannian mean M across all twelve motor-EEG datasets (N=502):
  MDM       geodesic AIRM with per-class Riemannian means
  tMDM      unweighted tangent-space nearest centroid (w_j = 1)
  sMDM      inverse-variance tangent centroid (w_j = 1 / (v_j + 1e-12))
  FD_MDM    median-floored total-variance damping (w_j = 1 / (v_j + tau_med))
  dLDA      regularized diagonal within-class centroid (w_j = 1 / (s_{w,j}^2 + tau_w))
  PFD_MDM   precision- and fluctuation-damped tangent centroid
  JS_MDM    positive-part James-Stein shrinkage with within-class damping
  TS_LDA_R  dual-Woodbury Ledoit-Wolf LDA on identical trace-loaded tangent features
  TS_LDA_O  dual-Woodbury Ledoit-Wolf LDA on OAS-estimated tangent features
  TSLR_M22  5-fold inner-CV TS-LR on M22 (computed for dense development arrays)
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from mech.data import channel_names, cov_path, load_subject, subjects
from mech.weighted_decoders import (
    MIN_PER_CLASS,
    eval_ablation_split,
    m22_idx,
    sesskey,
    stratified_folds,
)

# (dataset, role, max_sessions, include_tslr_m22)
SPECS = [
    ("grossewentrup2009",    "ADD",  1,    False),
    ("schirrmeister2017",    "DEV",  None, True),
    ("stieger2021",          "CONF", None, False),
    ("brandl2020",           "ADD",  1,    False),
    ("cho2017",              "DEV",  None, True),
    ("lee2019_mi",           "DEV",  None, True),
    ("yang2025",             "CONF", None, False),
    ("weibo2014",            "ADD",  1,    False),
    ("physionetmi",          "CONF", None, False),
    ("guttmannflury2025_mi", "ADD",  1,    False),
    ("dreyer2023",           "CONF", None, False),
    ("bnci2014_001",         "DEV",  None, False),
]


def _run_job(args):
    ds, role, subj, seed, m22, max_sessions, do_tslr_m22, ckpt_path = args
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        return str(ckpt_path), True, 0.0
    t0 = time.time()
    raw = np.load(cov_path(ds, subj), allow_pickle=True)
    if ds == "physionetmi" and float(raw["fs"]) != 160.0:
        pd.DataFrame([]).to_csv(ckpt_path, index=False, compression="gzip")
        return str(ckpt_path), False, time.time() - t0

    if role == "DEV":
        d = load_subject(ds, subj)
        elig = [("0", d["S"], d["y"])]
        T = d["T"]
    else:
        d = load_subject(ds, subj, session=None)
        S_all, y_all, T = d["S"], d["y"], d["T"]
        sess_list = sorted(set(d["session"].tolist()), key=sesskey)
        elig = []
        for sess in sess_list:
            m = d["session"] == sess
            y = y_all[m]
            if len(np.unique(y)) >= 2 and np.bincount(y).min() >= MIN_PER_CLASS:
                elig.append((sess, S_all[m], y))
        if max_sessions is not None:
            elig = elig[:max_sessions]

    rows = []
    for si, (sess, S, y) in enumerate(elig):
        C = S.shape[1]
        for fi, (tr, te) in enumerate(stratified_folds(y, seed)):
            c = np.trace(S[tr], axis1=1, axis2=2).mean() / C
            Str, Ste, ytr, yte = S[tr] / c, S[te] / c, y[tr], y[te]
            res = eval_ablation_split(Str, ytr, Ste, yte, T, m22=m22, include_tslr_m22=do_tslr_m22)
            res.update(dict(
                role=role, dataset=ds, subject=subj, session=str(sess),
                sess_idx=si, seed=seed, fold=fi, C=C,
            ))
            rows.append(res)

    tmp = ckpt_path.with_suffix(".tmp.gz")
    pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(ckpt_path)
    return str(ckpt_path), False, time.time() - t0


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Matched twelve-dataset estimator ablation.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "matched_ablation"))
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    outdir = Path(args.outdir)
    ckpt_dir = outdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for ds, role, max_sess, do_m22 in SPECS:
        names = channel_names(ds)
        m22 = m22_idx(names) if names is not None else None
        for subj in subjects(ds):
            for seed in seeds:
                ck = ckpt_dir / f"{ds}_s{subj}_seed{seed}.csv.gz"
                jobs.append((ds, role, subj, seed, m22, max_sess, do_m22, str(ck)))

    t0 = time.time()
    print(f"Matched ablation: {len(jobs)} jobs, workers={args.workers}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 150 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] elapsed={time.time() - t0:.1f}s", flush=True)

    dfs = [pd.read_csv(j[-1]) for j in jobs if Path(j[-1]).exists() and Path(j[-1]).stat().st_size > 20]
    dfs = [d for d in dfs if len(d) > 0]
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(outdir / "matched_ablation12_raw.csv.gz", index=False, compression="gzip")

    mcols = ["MDM", "tMDM", "sMDM", "FD_MDM", "dLDA", "PFD_MDM", "JS_MDM", "TS_LDA_R", "TS_LDA_O", "TSLR_M22"]
    subj_df = (
        all_df.groupby(["role", "dataset", "subject", "session"], as_index=False)[mcols].mean()
        .groupby(["role", "dataset", "subject"], as_index=False)[mcols].mean()
    )
    summary = subj_df.groupby(["role", "dataset"], as_index=False)[mcols].mean()
    for c in mcols:
        summary[c] *= 100.0
    summary.to_csv(outdir / "matched_ablation12_summary.csv", index=False)
    print(summary.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
