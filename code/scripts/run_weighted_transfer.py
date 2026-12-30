"""Cross-session transfer evaluation for variance-weighted Riemannian estimators.

Evaluates 813 directed/consecutive session pairs across five cohorts:
  - Lee 2019 (54 subjects, 108 pairs)
  - Yang 2025 (51 subjects, 153 forward pairs)
  - Stieger 2021 (62 subjects, 520 consecutive pairs)
  - HGD train-to-test split (14 subjects, 14 pairs)
  - BNCI 2014-001 (9 subjects, 18 pairs)

Modes:
  raw        No cross-session adaptation
  rc         Exact unloaded batch unsupervised per-session Riemannian re-centering
  rc_loaded  1e-6 trace-loaded batch unsupervised per-session Riemannian re-centering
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
    recenter_loaded,
    recenter_unloaded,
    sesskey,
)

XSESS_DATASETS = ("hgd_runs", "stieger2021", "yang2025", "lee2019_2s", "bnci2014_001")
XSESS_PAIRS = {
    "bnci2014_001": [("0train", "1test"), ("1test", "0train")],
    "lee2019_2s": [("1", "2"), ("2", "1")],
    "yang2025": [("0", "1"), ("1", "2"), ("0", "2")],
}
METHOD_COLS = [
    "MDM", "MDM_M22", "PW_AIRM_sqrt", "PW_tMDM_sqrt", "FD_MDM",
    "PFD_MDM", "JS_MDM", "JS_MDM_unreg", "TS_LDA_O", "TSLR", "TSLR_M22",
]


def _run_job(args):
    ds, subj, m22, modes, ckpt_path = args
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        return str(ckpt_path), True, 0.0
    t0 = time.time()
    d = load_subject(ds, subj, session=None)
    S_all, y_all, T = d["S"], d["y"], d["T"]
    lab = np.load(cov_path(ds, subj), allow_pickle=True)["run"].astype(str) if ds == "hgd_runs" else d["session"]
    sess = [
        ss for ss in sorted(set(lab.tolist()), key=sesskey)
        if len(np.unique(y_all[lab == ss])) > 1 and np.bincount(y_all[lab == ss]).min() >= MIN_PER_CLASS
    ]
    if ds == "stieger2021":
        pairs = list(zip(sess[:-1], sess[1:]))
    elif ds == "hgd_runs":
        pairs = [("0train", "1test")] if ("0train" in sess and "1test" in sess) else []
    else:
        pairs = [p for p in XSESS_PAIRS[ds] if p[0] in sess and p[1] in sess]

    rc_map = {"raw": None, "rc": recenter_unloaded, "rc_loaded": recenter_loaded}
    rows = []
    C = S_all.shape[1]
    for pi, (a, b) in enumerate(pairs):
        tr, te = np.flatnonzero(lab == a), np.flatnonzero(lab == b)
        c = np.trace(S_all[tr], axis1=1, axis2=2).mean() / C
        Str, Ste, ytr, yte = S_all[tr] / c, S_all[te] / c, y_all[tr], y_all[te]

        for mode in modes:
            try:
                res = eval_weighted_split(Str, ytr, Ste, yte, T, m22=m22, include_m22=True, rc_fn=rc_map[mode])
                res["status"] = "ok"
            except Exception as exc:
                res = {k: np.nan for k in METHOD_COLS}
                res["n_test"] = int(len(yte))
                res["status"] = f"err:{type(exc).__name__}"
            res.update(dict(dataset=ds, subject=subj, pair_idx=pi, pair=f"{a}->{b}", mode=mode, C=C))
            rows.append(res)

    tmp = ckpt_path.with_suffix(".tmp.gz")
    pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(ckpt_path)
    return str(ckpt_path), False, time.time() - t0


def main():
    proj = Path(os.environ.get("P", "."))
    ap = argparse.ArgumentParser(description="Cross-session transfer evaluation across five motor-EEG cohorts.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--modes", type=str, default="raw,rc,rc_loaded")
    ap.add_argument("--outdir", type=str, default=str(proj / "runs" / "weighted_transfer"))
    args = ap.parse_args()

    modes = tuple(args.modes.split(","))
    outdir = Path(args.outdir)
    ckpt_dir = outdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for ds in XSESS_DATASETS:
        m22 = m22_idx(channel_names(ds))
        for subj in subjects(ds):
            jobs.append((ds, subj, m22, modes, str(ckpt_dir / f"{ds}_s{subj}.csv.gz")))

    t0 = time.time()
    print(f"Cross-session transfer: {len(jobs)} jobs, modes={modes}, workers={args.workers}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] elapsed={time.time() - t0:.1f}s", flush=True)

    df = pd.concat([pd.read_csv(j[-1]) for j in jobs], ignore_index=True)
    df.to_csv(outdir / "cross_session_all.csv.gz", index=False, compression="gzip")
    ok = df[df["status"] == "ok"]
    summ = (ok.groupby(["mode", "dataset", "subject"])[METHOD_COLS].mean() * 100.0).groupby(["mode", "dataset"]).mean()
    summ.to_csv(outdir / "cross_session_summary.csv")
    print(summ.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
