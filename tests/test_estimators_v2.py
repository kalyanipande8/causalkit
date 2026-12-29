"""Tests for the v0.2 estimators, learners, and binary-outcome support."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causalkit import (
    aipw_estimate,
    bootstrap_ci,
    dml_estimate,
    gcomputation_estimate,
    hajek_ipw_estimate,
    overlap_weight_estimate,
    psm_estimate,
    simulate_binary_outcome_cohort,
    simulate_cohort,
)
from causalkit.nuisance import cross_fit, fit_propensity, resolve_learner

COVARIATES = [f"x{i}" for i in range(5)]
ATE_ESTIMATORS = (
    hajek_ipw_estimate,
    aipw_estimate,
    dml_estimate,
    gcomputation_estimate,
)


@pytest.fixture(scope="module")
def cohort():
    return simulate_cohort(n=3000, true_ate=2.0, confound_strength=1.0, seed=7)


# --- correctness --------------------------------------------------------------


@pytest.mark.parametrize("estimator", ATE_ESTIMATORS)
def test_ate_estimators_recover_the_truth(cohort, estimator):
    result = estimator(cohort, COVARIATES)
    assert abs(result["ate"] - 2.0) < 0.25, f"{result['method']} off by too much"
    assert result["ci_low"] < result["ate"] < result["ci_high"]


@pytest.mark.parametrize("estimator", ATE_ESTIMATORS)
def test_estimators_return_the_shared_interface(cohort, estimator):
    result = estimator(cohort, COVARIATES)
    for key in ("ate", "se", "ci_low", "ci_high", "method"):
        assert key in result, f"{estimator.__name__} is missing {key}"
    assert np.isfinite(result["ate"])


def test_hajek_is_invariant_to_shifting_the_outcome(cohort):
    """The property that motivates the self-normalised form.

    Horvitz-Thompson is not shift-invariant; Hajek is. This is the one concrete
    advantage that survived the benchmark, so it is worth pinning.
    """
    shifted = cohort.copy()
    shifted["outcome"] = shifted["outcome"] + 100.0
    a = hajek_ipw_estimate(cohort, COVARIATES)["ate"]
    b = hajek_ipw_estimate(shifted, COVARIATES)["ate"]
    assert abs(a - b) < 1e-6


def test_horvitz_thompson_is_not_shift_invariant(cohort):
    """The contrast that justifies the previous test."""
    from causalkit import ipw_estimate

    shifted = cohort.copy()
    shifted["outcome"] = shifted["outcome"] + 100.0
    a = ipw_estimate(cohort, COVARIATES)["ate"]
    b = ipw_estimate(shifted, COVARIATES)["ate"]
    assert abs(a - b) > 0.01


# --- estimands ----------------------------------------------------------------


def test_overlap_weights_declare_a_different_estimand(cohort):
    result = overlap_weight_estimate(cohort, COVARIATES)
    assert "ATO" in result["estimand"]
    assert result["ato"] == result["ate"]


def test_matching_reports_unmatched_treated_units(cohort):
    result = psm_estimate(cohort, COVARIATES, caliper=0.05)
    assert "ATT" in result["estimand"]
    assert result["n_matched"] + result["n_unmatched"] == int(cohort["treatment"].sum())
    assert 0.0 <= result["matched_fraction"] <= 1.0


def test_tight_caliper_drops_more_units_than_a_loose_one(cohort):
    tight = psm_estimate(cohort, COVARIATES, caliper=0.01)
    loose = psm_estimate(cohort, COVARIATES, caliper=1.0)
    assert tight["n_unmatched"] >= loose["n_unmatched"]


# --- learners -----------------------------------------------------------------


@pytest.mark.parametrize("learner", ["linear", "gbm", "forest"])
def test_named_learners_all_run_and_recover_the_truth(learner):
    df = simulate_cohort(n=1500, true_ate=2.0, confound_strength=1.0, seed=3)
    # the v0.1 estimators keep their original signature, so the learner path is
    # exercised through the v0.2 estimators
    result = dml_estimate(df, COVARIATES, learner=learner)
    assert abs(result["ate"] - 2.0) < 0.4, f"learner {learner} off by too much"


def test_custom_learner_tuple_is_accepted():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    classifier, regressor = resolve_learner(
        (HistGradientBoostingClassifier(), HistGradientBoostingRegressor())
    )
    assert hasattr(classifier, "predict_proba")
    assert hasattr(regressor, "predict")


def test_unknown_learner_name_raises():
    with pytest.raises(ValueError, match="unknown learner"):
        resolve_learner("magic")


def test_learner_tuple_with_regressor_first_raises():
    from sklearn.linear_model import LinearRegression, LogisticRegression

    with pytest.raises(ValueError, match="must be a classifier"):
        resolve_learner((LinearRegression(), LogisticRegression()))


def test_cross_fitting_predictions_are_out_of_fold(cohort):
    """Out-of-fold predictions must differ from in-sample ones.

    If they match, cross-fitting is not happening and the influence function is
    being evaluated on residuals the nuisance model has already seen.
    """
    X = cohort[COVARIATES].to_numpy(dtype=float)
    T = cohort["treatment"].to_numpy()
    Y = cohort["outcome"].to_numpy(dtype=float)
    out_of_fold = cross_fit(X, T, Y, learner="gbm", seed=0).g1
    in_sample = fit_propensity(X, T, learner="gbm")
    assert np.mean(np.abs(out_of_fold - in_sample)) > 1e-6


def test_cross_fitting_folds_are_stratified_on_treatment():
    """Regression test: unstratified folds could leave an arm nearly empty.

    A heavily imbalanced treatment used to produce a fold with too few treated
    units to fit the treated-arm model, and the result was a biased estimate
    rather than an error.
    """
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 5))
    T = rng.binomial(1, 0.06, n)  # ~6% treated
    Y = X[:, 0] + 2.0 * T + rng.normal(size=n)
    fits = cross_fit(X, T, Y, n_splits=5, seed=0, learner="linear")
    assert np.isfinite(fits.g1).all()
    assert np.isfinite(fits.q1).all()


def test_cross_fitting_raises_when_an_arm_is_too_small():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    T = np.zeros(60, dtype=int)
    T[:1] = 1  # a single treated unit cannot be split across folds
    Y = rng.normal(size=60)
    with pytest.raises(ValueError):
        cross_fit(X, T, Y, n_splits=5, learner="linear")


# --- binary outcomes ----------------------------------------------------------


def test_binary_cohort_truth_is_a_marginal_risk_difference():
    df = simulate_binary_outcome_cohort(n=4000, true_risk_difference=0.10, seed=5)
    assert df.attrs["outcome_type"] == "binary"
    assert set(df["outcome"].unique()) <= {0, 1}
    # the stored truth is averaged over potential outcomes, not a coefficient
    assert df.attrs["true_risk_difference"] == pytest.approx(
        float((df["risk1"] - df["risk0"]).mean()), abs=1e-12
    )


@pytest.mark.parametrize(
    "estimator", [hajek_ipw_estimate, aipw_estimate, gcomputation_estimate]
)
def test_estimators_recover_a_binary_risk_difference(estimator):
    df = simulate_binary_outcome_cohort(
        n=6000, true_risk_difference=0.10, confound_strength=1.0, seed=9
    )
    truth = df.attrs["true_risk_difference"]
    result = estimator(df, COVARIATES)
    assert abs(result["ate"] - truth) < 0.04, f"{result['method']} off by too much"


# --- bootstrap and validation -------------------------------------------------


def test_bootstrap_widens_the_g_computation_interval(cohort):
    """G-computation's plug-in interval is known to be too narrow.

    Measured coverage is 0.33-0.36 against a nominal 0.95. The bootstrap, which
    refits the outcome model in every replicate, should give a wider interval.
    """
    plug_in = gcomputation_estimate(cohort, COVARIATES)
    booted = bootstrap_ci(gcomputation_estimate, cohort, COVARIATES, n_boot=40, seed=1)
    plug_in_width = plug_in["ci_high"] - plug_in["ci_low"]
    boot_width = booted["ci_high"] - booted["ci_low"]
    assert boot_width > plug_in_width


def test_treatment_must_be_binary(cohort):
    bad = cohort.copy()
    bad["treatment"] = 2
    with pytest.raises(ValueError, match="0/1"):
        hajek_ipw_estimate(bad, COVARIATES)


def test_dml_raises_when_treatment_is_deterministic():
    rng = np.random.default_rng(0)
    n = 500
    X = rng.normal(size=(n, 5))
    T = (X[:, 0] > 0).astype(int)  # perfectly predictable from X
    df = pd.DataFrame({f"x{i}": X[:, i] for i in range(5)})
    df["treatment"] = T
    df["outcome"] = X[:, 0] + 2.0 * T + rng.normal(size=n)
    with pytest.raises(ValueError):
        dml_estimate(df, COVARIATES, learner="forest")
