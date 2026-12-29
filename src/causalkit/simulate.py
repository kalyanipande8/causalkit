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


def simulate_binary_outcome_cohort(
    n: int = 2000,
    p: int = 5,
    true_risk_difference: float = 0.10,
    baseline_risk: float = 0.25,
    confound_strength: float = 1.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Cohort with a binary outcome and a known true risk difference.

    v0.1 supported continuous outcomes only, which rules out most clinical
    questions: mortality, readmission, and response are all binary. The truth
    here is a *marginal* risk difference, computed from the simulated potential
    outcomes rather than from a coefficient, because a logistic coefficient is
    not a risk difference and is not collapsible — conditioning on covariates
    changes it even with no confounding at all. Validating a binary-outcome
    estimator against an odds ratio from the generating model is a standard way
    to conclude an estimator is biased when it is correct.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))

    logit_ps = confound_strength * (X[:, 0] + 0.5 * X[:, 1]) + rng.normal(scale=0.3, size=n)
    prop = 1.0 / (1.0 + np.exp(-logit_ps))
    T = rng.binomial(1, prop)

    # risk under control, driven by covariates and bounded away from 0 and 1 so
    # that a constant risk difference stays a valid probability in both arms
    linear = 0.6 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * X[:, 2]
    risk0 = np.clip(baseline_risk + 0.08 * linear, 0.03, 0.90)
    risk1 = np.clip(risk0 + true_risk_difference, 0.03, 0.97)

    Y0 = rng.binomial(1, risk0)
    Y1 = rng.binomial(1, risk1)
    Y = np.where(T == 1, Y1, Y0)

    Y_nc = rng.binomial(1, np.clip(0.2 + 0.05 * X[:, 3], 0.02, 0.95))

    df = pd.DataFrame({f"x{i}": X[:, i] for i in range(p)})
    df["treatment"] = T
    df["outcome"] = Y
    df["negative_control_outcome"] = Y_nc
    df["true_propensity"] = prop
    df["risk0"] = risk0
    df["risk1"] = risk1
    # the marginal truth, averaged over the covariate distribution
    df.attrs["true_ate"] = float(np.mean(risk1 - risk0))
    df.attrs["true_risk_difference"] = float(np.mean(risk1 - risk0))
    df.attrs["outcome_type"] = "binary"
    return df
