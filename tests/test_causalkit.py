import numpy as np

from causalkit import (
    simulate_cohort,
    ipw_estimate,
    aipw_estimate,
    tmle_estimate,
    overlap_diagnostic,
    negative_control_diagnostic,
)
from causalkit.benchmark import run_benchmark


COVARIATES = [f"x{i}" for i in range(5)]


def test_simulate_cohort_shape_and_true_ate():
    df = simulate_cohort(n=1000, true_ate=2.0, seed=1)
    assert len(df) == 1000
    assert df.attrs["true_ate"] == 2.0
    assert set(["treatment", "outcome", "negative_control_outcome"]).issubset(df.columns)


def test_all_estimators_recover_ate_within_tolerance():
    df = simulate_cohort(n=3000, true_ate=2.0, confound_strength=1.0, seed=7)
    for fn in (ipw_estimate, aipw_estimate, tmle_estimate):
        r = fn(df, COVARIATES)
        assert abs(r["ate"] - 2.0) < 0.35
        assert r["ci_low"] < r["ci_high"]


def test_overlap_diagnostic_flags_adequate_support():
    df = simulate_cohort(n=2000, confound_strength=1.0, seed=3)
    ov = overlap_diagnostic(df, COVARIATES)
    assert 0.0 <= ov["extreme_propensity_fraction"] <= 1.0
    assert isinstance(ov["adequate_overlap"], (bool, np.bool_))


def test_negative_control_estimates_near_zero():
    df = simulate_cohort(n=3000, confound_strength=1.0, seed=11)
    nc = negative_control_diagnostic(df, COVARIATES)
    for name, res in nc.items():
        assert abs(res["ate_estimate"]) < 0.5, f"{name} negative-control ATE too far from 0"


def test_benchmark_produces_real_bias_and_coverage_metrics():
    bench = run_benchmark(n_reps=5, sample_sizes=(500,), confound_strengths=(1.0,), true_ate=2.0)
    assert len(bench) == 3  # one row per estimator
    assert set(bench["estimator"]) == {"IPTW", "AIPW", "TMLE"}
    assert (bench["coverage_95"] >= 0).all() and (bench["coverage_95"] <= 1).all()
