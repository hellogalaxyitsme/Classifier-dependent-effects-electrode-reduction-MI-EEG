"""Aggregate analyses for the variance-weighted tangent-space decoding study.

Reproduces all pooled DerSimonian-Laird and REML/HKSJ random-effects estimates,
matched-ablation contrasts, matched participant-level accuracy-reduction rates
(N = 483 with exact McNemar tests), covariance and time-series perturbation
summaries, and cross-session paired comparisons from results/variance_weighted/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar


def random_effects_pool(diffs_list):
    """DerSimonian-Laird and REML/HKSJ random-effects meta-analysis over per-dataset arrays."""
    k = len(diffs_list)
    yi = np.array([np.mean(d) for d in diffs_list], dtype=float)
    vi = np.array([np.var(d, ddof=1) / len(d) for d in diffs_list], dtype=float)

    w_fe = 1.0 / vi
    mu_fe = float(np.sum(w_fe * yi) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (yi - mu_fe) ** 2))
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2_dl = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
    w_dl = 1.0 / (vi + tau2_dl)
    mu_dl = float(np.sum(w_dl * yi) / np.sum(w_dl))
    se_dl = float(np.sqrt(1.0 / np.sum(w_dl)))
    ci_dl = (mu_dl - 1.96 * se_dl, mu_dl + 1.96 * se_dl)
    p_dl = float(2.0 * (1.0 - stats.norm.cdf(abs(mu_dl / se_dl))))

    def neg_reml(tau2):
        w = 1.0 / (vi + tau2)
        mu = np.sum(w * yi) / np.sum(w)
        return 0.5 * (np.sum(np.log(vi + tau2)) + np.log(np.sum(w)) + np.sum(w * (yi - mu) ** 2))

    tau2_reml = float(minimize_scalar(neg_reml, bounds=(0.0, max(500.0, float(np.var(yi)) * 10.0)), method="bounded").x)
    w_reml = 1.0 / (vi + tau2_reml)
    mu_reml = float(np.sum(w_reml * yi) / np.sum(w_reml))
    q_hk = float(np.sum(w_reml * (yi - mu_reml) ** 2) / (k - 1))
    se_hk = float(np.sqrt(max(1e-12, q_hk) / np.sum(w_reml)))
    tcrit = float(stats.t.ppf(0.975, df=k - 1))
    ci_hk = (mu_reml - tcrit * se_hk, mu_reml + tcrit * se_hk)
    p_hk = float(2.0 * (1.0 - stats.t.cdf(abs(mu_reml / se_hk), df=k - 1)))
    return dict(k=k, mu_dl=mu_dl, ci_dl=ci_dl, p_dl=p_dl, mu_reml=mu_reml, ci_hk=ci_hk, p_hk=p_hk)


def holm_adjust(pvals):
    """Holm step-down adjusted p-values for a family of two-sided p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def exact_mcnemar(a: np.ndarray, b: np.ndarray):
    """Exact two-sided McNemar binomial test on paired binary indicators a, b."""
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n = n10 + n01
    p = float(stats.binomtest(min(n10, n01), n, 0.5).pvalue) if n > 0 else 1.0
    return n10, n01, p


def load_within_12(res_dir: Path) -> pd.DataFrame:
    dev = pd.read_csv(res_dir / "within_session_dev_raw.csv.gz").rename(columns={
        "FD_MDM_R_p1": "FD_MDM",
        "PFD_MDM_R": "PFD_MDM",
        "JS_MDM_R_reg": "JS_MDM",
        "JS_MDM_R": "JS_MDM_unreg",
    })
    dev["role"] = "DEV"
    ev = pd.read_csv(res_dir / "within_session_eval_raw.csv.gz")
    ab = pd.read_csv(res_dir / "matched_ablation12_raw.csv.gz")

    mcols = ["MDM", "MDM_M22", "PW_AIRM_sqrt", "PW_tMDM_sqrt", "FD_MDM",
             "PFD_MDM", "JS_MDM", "JS_MDM_unreg", "TS_LDA_O", "TSLR"]
    dev_s = dev.groupby(["role", "dataset", "subject"], as_index=False)[mcols].mean()
    ab_dev_m22 = (
        ab[ab["dataset"].isin(["cho2017", "lee2019_mi", "schirrmeister2017"])]
        .groupby(["dataset", "subject"], as_index=False)["TSLR_M22"].mean()
    )
    dev_s = dev_s.merge(ab_dev_m22, on=["dataset", "subject"], how="left")

    ev_s = (
        ev.groupby(["role", "dataset", "subject", "session"], as_index=False)[mcols + ["TSLR_M22"]].mean()
        .groupby(["role", "dataset", "subject"], as_index=False)[mcols + ["TSLR_M22"]].mean()
    )
    out = pd.concat([dev_s, ev_s], ignore_index=True)
    for c in mcols + ["TSLR_M22"]:
        out[c] *= 100.0
    return out


def main():
    ap = argparse.ArgumentParser(description="Reproduce pooled tables and statistical tests for weighted decoders.")
    ap.add_argument("--resdir", type=str, default="results/variance_weighted")
    args = ap.parse_args()
    res_dir = Path(args.resdir)

    all12 = load_within_12(res_dir)
    all_ds = sorted(all12["dataset"].unique())
    print(f"=== TWELVE-DATASET WITHIN-SESSION SUMMARY (N = {len(all12)}) ===")
    for col in ("MDM_M22", "PW_tMDM_sqrt", "FD_MDM", "PFD_MDM", "JS_MDM", "TS_LDA_O", "TSLR", "TSLR_M22"):
        diffs, pvals = [], []
        for ds in all_ds:
            sub = all12[all12["dataset"] == ds]
            d = (sub[col] - sub["MDM"]).dropna().values
            if len(d) >= 2:
                diffs.append(d)
                pvals.append(float(stats.ttest_1samp(d, 0.0).pvalue))
        r = random_effects_pool(diffs)
        pholm = holm_adjust(pvals)
        n_sig = int(np.sum(pholm < 0.05))
        print(f"  {col:12s} vs MDM (k={r['k']:2d}, Holm<0.05: {n_sig:2d}/{r['k']:2d}, max p_Holm={pholm.max():.4f}): "
              f"DL {r['mu_dl']:+6.2f} [{r['ci_dl'][0]:+6.2f}, {r['ci_dl'][1]:+6.2f}] | "
              f"HKSJ {r['mu_reml']:+6.2f} [{r['ci_hk'][0]:+6.2f}, {r['ci_hk'][1]:+6.2f}]")

    print("\n=== MATCHED PARTICIPANT-LEVEL ACCURACY REDUCTIONS (N = 483) ===")
    m483 = all12[all12["MDM_M22"].notna()].copy()
    for col in ("MDM_M22", "PFD_MDM", "TS_LDA_O", "TSLR", "FD_MDM", "JS_MDM"):
        d = (m483[col] - m483["MDM"]).values
        k3, k5 = int((d < -3.0).sum()), int((d < -5.0).sum())
        print(f"  {col:10s}: >3 pp = {k3:2d}/{len(m483)} ({100*k3/len(m483):4.1f}%) | "
              f">5 pp = {k5:2d}/{len(m483)} ({100*k5/len(m483):4.1f}%)")
    for thresh in (3.0, 5.0):
        js_loss = ((m483["JS_MDM"] - m483["MDM"]) < -thresh).astype(int).values
        m22_loss = ((m483["MDM_M22"] - m483["MDM"]) < -thresh).astype(int).values
        ts_loss = ((m483["TSLR"] - m483["MDM"]) < -thresh).astype(int).values
        n10, n01, p_m22 = exact_mcnemar(m22_loss, js_loss)
        t10, t01, p_ts = exact_mcnemar(ts_loss, js_loss)
        print(f"  McNemar >{thresh:.0f} pp | M22 vs JS: ({n10},{n01}) p={p_m22:.2e} | TS-LR vs JS: ({t10},{t01}) p={p_ts:.3f}")

    print("\n=== MATCHED TWELVE-DATASET ABLATION CONTRASTS (N = 502) ===")
    ab = pd.read_csv(res_dir / "matched_ablation12_raw.csv.gz")
    ab_cols = ["MDM", "tMDM", "sMDM", "FD_MDM", "dLDA", "PFD_MDM", "JS_MDM", "TS_LDA_R", "TS_LDA_O"]
    ab_s = (
        ab.groupby(["dataset", "subject", "session"], as_index=False)[ab_cols].mean()
        .groupby(["dataset", "subject"], as_index=False)[ab_cols].mean()
    )
    for a, b in (("tMDM", "MDM"), ("sMDM", "tMDM"), ("FD_MDM", "sMDM"),
                 ("dLDA", "FD_MDM"), ("JS_MDM", "dLDA"), ("TS_LDA_R", "JS_MDM"), ("TS_LDA_O", "TS_LDA_R")):
        diffs = [(ab_s[ab_s["dataset"] == ds][a] - ab_s[ab_s["dataset"] == ds][b]).values * 100.0 for ds in all_ds]
        r = random_effects_pool(diffs)
        print(f"  {a:8s} - {b:8s}: DL {r['mu_dl']:+5.2f} [{r['ci_dl'][0]:+5.2f}, {r['ci_dl'][1]:+5.2f}] | "
              f"HKSJ {r['mu_reml']:+5.2f} [{r['ci_hk'][0]:+5.2f}, {r['ci_hk'][1]:+5.2f}] p={r['p_hk']:.2e}")

    print("\n=== VOLTAGE TIME-SERIES PERTURBATIONS (POOLED N = 26) ===")
    ts = pd.read_csv(res_dir / "timeseries_perturbations_raw.csv.gz")
    tcols = ["MDM", "FD_MDM", "PFD_MDM", "JS_MDM", "TS_LDA_O", "TSLR"]
    ts_s = ts.groupby(["dataset", "subject", "cond"], as_index=False)[tcols].mean()
    for c in tcols:
        ts_s[c] *= 100.0
    cl = ts_s[ts_s["cond"] == "TS_Clean"].set_index(["dataset", "subject"])
    for cond in ("TS_Clean", "TS_Indep_s05", "TS_Indep_s10", "TS_Spread", "TS_ArtTopo", "TS_ContactSpike"):
        cur = ts_s[ts_s["cond"] == cond].set_index(["dataset", "subject"])
        vals = [f"{c}={cur[c].mean():5.2f}" if cond == "TS_Clean" else f"{c}={(cur[c]-cl[c]).mean():+5.2f}" for c in tcols]
        print(f"  {cond:16s}: " + "  ".join(vals))

    print("\n=== LOADED BATCH RE-CENTERED CROSS-SESSION TRANSFER (JS-MDM vs TS-LR, HOLM k=3) ===")
    x_l = pd.read_csv(res_dir / "cross_session_loaded_rc.csv.gz")
    rows_xs = []
    for ds in ("lee2019_2s", "yang2025", "stieger2021"):
        sub = x_l[x_l["dataset"] == ds].groupby("subject")[["MDM", "MDM_M22", "JS_MDM", "TSLR", "TSLR_M22"]].mean() * 100.0
        d = (sub["JS_MDM"] - sub["TSLR"]).values
        se = np.std(d, ddof=1) / np.sqrt(len(d))
        ci = stats.t.ppf(0.975, df=len(d) - 1) * se
        _, p = stats.ttest_1samp(d, 0.0)
        rows_xs.append((ds, len(d), sub["JS_MDM"].mean(), sub["TSLR"].mean(), d.mean(), ci, float(p)))
    ph_xs = holm_adjust([r[6] for r in rows_xs])
    for (ds, n_s, js_m, ts_m, dm, ci, pv), ph in zip(rows_xs, ph_xs):
        print(f"  {ds:12s} (n={n_s:2d}): JS={js_m:5.2f}  TS-LR={ts_m:5.2f}  "
              f"diff={dm:+5.2f} [{dm-ci:+5.2f}, {dm+ci:+5.2f}] p={pv:.2e} p_Holm={ph:.2e}")

    print("\n=== EXACT UNLOADED RE-CENTERED CROSS-SESSION TRANSFER (HGD & BNCI) ===")
    x_u = pd.read_csv(res_dir / "cross_session_raw_and_exact_rc.csv.gz")
    for ds in ("hgd_runs", "bnci2014_001"):
        sub = x_u[(x_u["dataset"] == ds) & (x_u["mode"] == "rc")].groupby("subject")[["JS_MDM", "TSLR"]].mean() * 100.0
        d = (sub["JS_MDM"] - sub["TSLR"]).values
        se = np.std(d, ddof=1) / np.sqrt(len(d))
        ci = stats.t.ppf(0.975, df=len(d) - 1) * se
        _, p = stats.ttest_1samp(d, 0.0)
        print(f"  {ds:12s} (n={len(d):2d}): JS={sub['JS_MDM'].mean():5.2f}  TS-LR={sub['TSLR'].mean():5.2f}  "
              f"diff={d.mean():+5.2f} [{d.mean()-ci:+5.2f}, {d.mean()+ci:+5.2f}] p={p:.4f}")


if __name__ == "__main__":
    main()
