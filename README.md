# Finite-Sample Noise Propagation and Variance-Weighted Covariance Decoding for High-Density EEG

This repository contains the analysis code, participant-level and aggregate
results, and historical frozen analysis plans supporting our study of
finite-sample sensor-variance noise propagation and variance-weighted
Riemannian covariance decoding across twelve public motor-EEG datasets
(502 participants, 22–128 channels, 813 cross-session transfer pairs).

## Core Theoretical & Variance-Weighted Results

Under an unloaded block-diagonal covariance model, trial-to-trial fluctuations
in class-independent sensor variances contribute $O(q\sigma^4/n_{\mathrm{tr}})$
decision variance to geodesic minimum-distance-to-the-Riemannian-mean (MDM)
decoding, whereas closed-form inverse-variance and James–Stein-inspired
coordinate-weighting rules in common tangent space (FD-MDM, PFD-MDM, JS-MDM)
achieve uniform $O(q/n_{\mathrm{tr}})$ nuisance-variance bounds (for FD-MDM
and JS-MDM) without inner-loop hyperparameter tuning.

Key result files and implementations for the variance-weighted study:
- **Weighted estimators & dual-Woodbury TS-LDA:** [`code/src/mech/weighted_decoders.py`](code/src/mech/weighted_decoders.py)
- **Aggregate reproduction script:** [`code/scripts/analyze_weighted_results.py`](code/scripts/analyze_weighted_results.py)
- **Proposition 2 & 4 numerical evaluation + OAS diagnostic:** [`code/scripts/run_proposition_verification.py`](code/scripts/run_proposition_verification.py) and [`results/variance_weighted/proposition_verification.csv`](results/variance_weighted/proposition_verification.csv) / [`results/variance_weighted/synthetic_accuracy_sigma.csv`](results/variance_weighted/synthetic_accuracy_sigma.csv)
- **Twelve-dataset within-session summary ($N=502$):** [`results/variance_weighted/within_session_12dataset_summary.csv`](results/variance_weighted/within_session_12dataset_summary.csv)
- **Matched trace-loaded component ablation:** [`results/variance_weighted/matched_ablation12_summary.csv`](results/variance_weighted/matched_ablation12_summary.csv)
- **Covariance & voltage time-series perturbations:** [`results/variance_weighted/covariance_perturbations_summary.csv`](results/variance_weighted/covariance_perturbations_summary.csv) and [`results/variance_weighted/timeseries_perturbations_summary.csv`](results/variance_weighted/timeseries_perturbations_summary.csv)
- **Cross-session transfer (813 pairs) & CPU profiling:** [`results/variance_weighted/cross_session_summary.csv`](results/variance_weighted/cross_session_summary.csv) and [`results/variance_weighted/cpu_profiling_summary.csv`](results/variance_weighted/cpu_profiling_summary.csv)

## Relationship to Original Frozen Electrode-Reduction Analyses

The repository preserves the original frozen electrode-reduction analysis plans
(with SHA-256 hashes and frozen scripts in [`analysis_plans/`](analysis_plans/))
developed to investigate classifier-dependent electrode reduction across MDM,
FgMDM, TS-LR, and CSP-LDA on the twelve cohorts, alongside the subsequent
theoretical noise-propagation proofs, variance-weighted tangent-space
estimators, matched ablations, voltage-level perturbations, and runtime
profiling added in `code/src/mech/weighted_decoders.py` and
[`results/variance_weighted/`](results/variance_weighted/).

Raw recordings and intermediate covariance caches are not distributed here.
All datasets are public and are obtained through MOABB.

## Repository Layout

```text
code/src/mech/               Covariance caches, channel rankings, baseline and variance-weighted decoders
code/scripts/                Cache builders, experiment runners, analyses and numerical checks
code/channel_info/           Channel names of every dataset in cache order
code/env.sh                  Environment variables used by the scripts
analysis_plans/              Historical frozen electrode-reduction plans, SHA-256 hashes and frozen code
docs/                        Data access, preprocessing, experiments, analysis plans and results index
results/                     Aggregate electrode-reduction tables and numerical checks
results/participant_level/   Participant-level accuracies of the electrode-reduction experiments
results/variance_weighted/   Variance-weighted estimator evaluations, ablations, perturbations, transfer and CPU profiling
results/development/         Printed summaries of the development experiments
```

## Included Analyses

- **Theoretical verification & variance-weighted decoders (FD-MDM, PFD-MDM, JS-MDM, dual-Woodbury TS-LDA):**
  Monte Carlo numerical evaluation of Propositions 2 and 4 (2,000 exact and 200
  finite-window cross-covariance replicates) with OAS shrinkage diagnostics,
  twelve-dataset within-session evaluation ($N = 502$), matched trace-loaded
  component ablation, participant-level accuracy-reduction analysis ($N = 483$),
  covariance-level and voltage time-series sensor-noise perturbations,
  cross-session transfer (813 pairs), and single-threaded CPU profiling.
- **Historical electrode-reduction & noise-rejection controls:**
  Within-session comparison of full montages, channel rankings (whitening score
  T1, label-permuted SH, precision ranking PREC, Riemannian backward
  elimination, CSP filter weights, random subsets) and central template M22
  across MDM, MDM-OAS, FgMDM, TS-LR, and CSP-LDA; decoder-by-reduction
  interactions, subset agreement (Jaccard and Nogueira stability), PREP-inspired
  bad-channel detection, nested channel-count selection, and session transfer.

## Not Included

- Raw EEG recordings and MOABB downloads.
- Per-trial covariance caches (`cache/`) and fold-level run files (`runs/`).
- The MOABB 1.5.0 epoch files of the development datasets (see
  [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md)).

## Environment

The scripts target Python 3.12 on Linux. All decoders run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
source code/env.sh
```

`code/env.sh` sets the project root `P` (default: the repository root), under
which `cache/`, `runs/` and `results/` are written, together with the MNE data
directory and single-threaded BLAS settings for parallel runs.

## Quick Checks

```bash
python -m compileall -q code
python code/scripts/run_mech.py --help
python code/scripts/run_gaps.py --help
python code/scripts/run_transfer_mixing.py --help
python code/scripts/run_weighted_within.py --help
python code/scripts/run_matched_ablation.py --help
python code/scripts/run_proposition_verification.py --help
python code/scripts/analyze_weighted_results.py
```

The historical frozen analysis code can be checked against the recorded hashes;
see [`docs/ANALYSIS_PLANS.md`](docs/ANALYSIS_PLANS.md).

## Reproducibility

Start with [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the run
order. Experiments and their codes are described in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md), the historical frozen plans in
[`docs/ANALYSIS_PLANS.md`](docs/ANALYSIS_PLANS.md), preprocessing in
[`docs/PREPROCESSING.md`](docs/PREPROCESSING.md), and the electrode-reduction
result files in [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md).

## License

MIT; see [`LICENSE`](LICENSE).
