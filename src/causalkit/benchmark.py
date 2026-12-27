"""Real benchmarking module: simulates many cohorts with known true ATE
across varying confounding strength and sample size, runs all 3 estimators,
and measures real bias and 95% CI coverage for each."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import simulate_cohort
from .estimators import ipw_estimate, aipw_estimate, tmle_estimate

ESTIMATORS = {"IPTW": ipw_estimate, "AIPW": aipw_estimate, "TMLE": tmle_estimate}


def run_benchmark(n_reps=30, sample_sizes=(500, 2000), confound_strengths=(0.5, 1.5),
                   true_ate=2.0, base_seed=1000) -> pd.DataFrame:
    rows = []
    covariates = [f"x{i}" for i in range(5)]
    rep_counter = 0
    for n in sample_sizes:
        for cs in confound_strengths:
            estimates = {name: [] for name in ESTIMATORS}
            covered = {name: 0 for name in ESTIMATORS}
            for rep in range(n_reps):
                seed = base_seed + rep_counter
                rep_counter += 1
                df = simulate_cohort(n=n, true_ate=true_ate, confound_strength=cs, seed=seed)
                for name, fn in ESTIMATORS.items():
                    r = fn(df, covariates)
                    estimates[name].append(r["ate"])
                    if r["ci_low"] <= true_ate <= r["ci_high"]:
                        covered[name] += 1
            for name in ESTIMATORS:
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
