"""Twelve-dataset within-session evaluation of variance-weighted Riemannian estimators.

Evaluates geodesic MDM, precision- and fluctuation-weighted tangent-space centroid
estimators (PW-AIRM, PW-tMDM, FD-MDM, PFD-MDM, JS-MDM, unregularized JS-MDM),
dual-Woodbury Ledoit-Wolf TS-LDA, TS-LR, and fixed M22 baselines across four
development datasets (N=129) and eight additional evaluation datasets (N=373) using
stratified 5-fold within-session cross-validation across three split seeds (42-44).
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
    eval_weighted_split,
    m22_idx,
    sesskey,
    stratified_folds,
)

# (dataset, role, max_sessions) ordered largest arrays first for load balancing
DATASET_SPECS = [
    ("schirrmeister2017",    "DEV",  None),
    ("cho2017",              "DEV",  None),
    ("lee2019_mi",           "DEV",  None),
    ("bnci2014_001",         "DEV",  None),
    ("grossewentrup2009",    "ADD",  1),
    ("stieger2021",          "CONF", None),
    ("brandl2020",           "ADD",  1),
    ("yang2025",             "CONF", None),
    ("weibo2014",            "ADD",  1),
    ("physionetmi",          "CONF", None),
    ("guttmannflury2025_mi", "ADD",  1),
    ("dreyer2023",           "CONF", None),
]


def _run_job(args):
    ds, role, subj, seed, m22, max_sessions, ckpt_path = args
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
            res = eval_weighted_split(Str, ytr, Ste, yte, T, m22=m22, include_m22=True)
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
    ap = argparse.ArgumentParser(description="Twelve-dataset within-session evaluation of weighted Riemannian estimators.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--roles", type=str, default="DEV,CONF,ADD", help="Comma-separated roles to run (DEV, CONF, ADD).")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "weighted_within"))
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    roles = set(args.roles.split(","))
    outdir = Path(args.outdir)
    ckpt_dir = outdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for ds, role, max_sess in DATASET_SPECS:
        if role not in roles:
            continue
        names = channel_names(ds)
        m22 = m22_idx(names) if names is not None else None
        for subj in subjects(ds):
            for seed in seeds:
                ck = ckpt_dir / f"{ds}_s{subj}_seed{seed}.csv.gz"
                jobs.append((ds, role, subj, seed, m22, max_sess, str(ck)))

    t0 = time.time()
    print(f"Within-session evaluation: {len(jobs)} jobs, workers={args.workers}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] elapsed={time.time() - t0:.1f}s", flush=True)

    dfs = [pd.read_csv(j[-1]) for j in jobs if Path(j[-1]).exists() and Path(j[-1]).stat().st_size > 20]
    dfs = [d for d in dfs if len(d) > 0]
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(outdir / "within_session_raw.csv.gz", index=False, compression="gzip")

    mcols = ["MDM", "MDM_M22", "PW_AIRM_sqrt", "PW_tMDM_sqrt", "FD_MDM", "PFD_MDM",
             "JS_MDM", "JS_MDM_unreg", "TS_LDA_O", "TSLR", "TSLR_M22"]
    subj_df = (
        all_df.groupby(["role", "dataset", "subject", "session"], as_index=False)[mcols].mean()
        .groupby(["role", "dataset", "subject"], as_index=False)[mcols].mean()
    )
    summary = subj_df.groupby(["role", "dataset"], as_index=False)[mcols].mean()
    for c in mcols:
        summary[c] *= 100.0
    summary.to_csv(outdir / "within_session_summary.csv", index=False)
    print(summary.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
