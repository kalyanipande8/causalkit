"""Real benchmarking module: simulates many cohorts with known true ATE
across varying confounding strength and sample size, runs all 3 estimators,
and measures real bias and 95% CI coverage for each."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import simulate_cohort
from .estimators import ipw_estimate, aipw_estimate, tmle_estimate
from .estimators_v2 import (
    dml_estimate,
    gcomputation_estimate,
    hajek_ipw_estimate,
    overlap_weight_estimate,
    psm_estimate,
)

# v0.1 default, kept so existing calls and published numbers still mean the same
ESTIMATORS = {"IPTW": ipw_estimate, "AIPW": aipw_estimate, "TMLE": tmle_estimate}

ALL_ESTIMATORS = {
    "IPTW-HT": ipw_estimate,
    "IPTW-Hajek": hajek_ipw_estimate,
    "AIPW": aipw_estimate,
    "TMLE": tmle_estimate,
    "DML-PLR": dml_estimate,
    "G-computation": gcomputation_estimate,
    # Overlap weights and PSM target different estimands, so their "bias"
    # against the cohort ATE is not a defect. Excluded from the default set and
    # available explicitly, because scoring them against the wrong truth is
    # worse than not scoring them.
}

ESTIMAND_NOTES = {
    "OverlapWeights": "targets the ATO, not the cohort ATE",
    "PSM": "targets the ATT among matched treated units",
}


def run_benchmark(n_reps=30, sample_sizes=(500, 2000), confound_strengths=(0.5, 1.5),
                   true_ate=2.0, base_seed=1000, estimators=None) -> pd.DataFrame:
    """Bias, RMSE and 95% coverage for each estimator against the known truth.

    ``estimators`` defaults to the v0.1 three so published numbers remain
    comparable; pass ``ALL_ESTIMATORS`` for the full v0.2 set.

    On replicate counts: 25 replicates, as used for the v0.1 table, is not
    enough to rank the weighting estimators. Their errors are heavy-tailed, and
    the ordering of Horvitz-Thompson and Hajek flips between blocks of 60
    replicates. Use at least a few hundred before reporting a ranking.
    """
    ESTIMATORS_LOCAL = estimators if estimators is not None else ESTIMATORS
    rows = []
    covariates = [f"x{i}" for i in range(5)]
    rep_counter = 0
    for n in sample_sizes:
        for cs in confound_strengths:
            estimates = {name: [] for name in ESTIMATORS_LOCAL}
            covered = {name: 0 for name in ESTIMATORS_LOCAL}
            for rep in range(n_reps):
                seed = base_seed + rep_counter
                rep_counter += 1
                df = simulate_cohort(n=n, true_ate=true_ate, confound_strength=cs, seed=seed)
                for name, fn in ESTIMATORS_LOCAL.items():
                    r = fn(df, covariates)
                    estimates[name].append(r["ate"])
                    if r["ci_low"] <= true_ate <= r["ci_high"]:
                        covered[name] += 1
            for name in ESTIMATORS_LOCAL:
                arr = np.array(estimates[name])
                rows.append({
                    "sample_size": n,
                    "confound_strength": cs,
                    "estimator": name,
                    "n_reps": n_reps,
                    "true_ate": true_ate,
                    "mean_estimate": float(arr.mean()),
                    "bias": float(arr.mean() - true_ate),
                    "rmse": float(np.sqrt(np.mean((arr - true_ate) ** 2))),
                    "coverage_95": covered[name] / n_reps,
                })
    return pd.DataFrame(rows)
