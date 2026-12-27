"""Real diagnostics: propensity-score overlap and negative-control checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .estimators import ipw_estimate, aipw_estimate, tmle_estimate, _clip


def overlap_diagnostic(df: pd.DataFrame, covariates: list[str], treatment="treatment") -> dict:
    """Fits the propensity model and reports common-support statistics:
    fraction of units with estimated propensity outside [0.1, 0.9], and the
    min/max propensity in each treatment arm (a crude common-support check)."""
    X = df[covariates].values
    T = df[treatment].values
    model = LogisticRegression(max_iter=1000)
    model.fit(X, T)
    g1 = _clip(model.predict_proba(X)[:, 1])

    extreme_frac = float(np.mean((g1 < 0.1) | (g1 > 0.9)))
    treated_range = (float(g1[T == 1].min()), float(g1[T == 1].max()))
    control_range = (float(g1[T == 0].min()), float(g1[T == 0].max()))
    overlap_lo = max(treated_range[0], control_range[0])
    overlap_hi = min(treated_range[1], control_range[1])

    return {
        "propensity_scores": g1,
        "extreme_propensity_fraction": extreme_frac,
        "treated_range": treated_range,
        "control_range": control_range,
        "common_support_interval": (overlap_lo, overlap_hi),
        "adequate_overlap": extreme_frac < 0.1,
    }


def negative_control_diagnostic(df: pd.DataFrame, covariates: list[str], treatment="treatment",
                                 negative_control_outcome="negative_control_outcome") -> dict:
    """Runs all 3 estimators against a known-null (negative control) outcome.
    A well-calibrated estimator should produce an ATE estimate near 0 with a
    95% CI that contains 0."""
    results = {}
    for name, fn in [("IPTW", ipw_estimate), ("AIPW", aipw_estimate), ("TMLE", tmle_estimate)]:
        r = fn(df, covariates, treatment=treatment, outcome=negative_control_outcome)
        results[name] = {
            "ate_estimate": r["ate"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "ci_contains_zero": r["ci_low"] <= 0 <= r["ci_high"],
        }
    return results
