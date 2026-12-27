"""Simulate observational cohorts with a known, hidden true average treatment
effect (ATE), independent of any estimator defined elsewhere in the package.

The data-generating process:
  X ~ N(0, I) (p covariates)
  propensity logit = confound_strength * (X[:,0] + 0.5*X[:,1]) + noise
  T ~ Bernoulli(sigmoid(propensity logit))
  Y0 = baseline(X) + eps
  Y1 = Y0 + true_ate + heterogeneity(X)
  Y_observed = T * Y1 + (1-T) * Y0

A negative-control outcome Y_nc is also generated, drawn to depend on X but
NOT on treatment assignment at all, so its true causal effect is exactly 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_cohort(
    n: int = 2000,
    p: int = 5,
    true_ate: float = 2.0,
    confound_strength: float = 1.0,
    heterogeneity_strength: float = 0.5,
    seed: int | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))

    logit = confound_strength * (X[:, 0] + 0.5 * X[:, 1]) + rng.normal(scale=0.3, size=n)
    prop = 1.0 / (1.0 + np.exp(-logit))
    T = rng.binomial(1, prop)

    baseline = 1.0 + 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2]
    het = heterogeneity_strength * X[:, 0]
    eps = rng.normal(scale=1.0, size=n)

    Y0 = baseline + eps
    Y1 = Y0 + true_ate + het
    Y = np.where(T == 1, Y1, Y0)

    # Negative control: depends on covariates, NOT on treatment. True effect = 0.
    Y_nc = 0.8 * X[:, 1] - 0.3 * X[:, 3] + rng.normal(scale=1.0, size=n)

    cols = {f"x{i}": X[:, i] for i in range(p)}
    df = pd.DataFrame(cols)
    df["treatment"] = T
    df["outcome"] = Y
    df["negative_control_outcome"] = Y_nc
    df["true_propensity"] = prop
    df["individual_true_effect"] = true_ate + het
    df.attrs["true_ate"] = true_ate
    return df
