# causalkit

Validate treatment-effect estimates on observational data, and find out when
they are wrong.

Eight estimators, two diagnostics, and a benchmark that scores every estimator
against a **known true effect** — including against DoWhy and EconML on the same
cohorts.

```bash
pip install -e ".[dev]"
```

```python
from causalkit import simulate_cohort, aipw_estimate, overlap_diagnostic

df = simulate_cohort(n=2000, true_ate=2.0, confound_strength=1.5, seed=42)
covariates = [f"x{i}" for i in range(5)]

overlap_diagnostic(df, covariates)   # look at this first
aipw_estimate(df, covariates)
```

## Why a known truth

Real observational data never comes with a ground-truth effect, so an estimator
cannot be validated on it — you can compute an answer but not check it. Every
number in this package's benchmarks comes from simulated cohorts where the true
effect is set by construction, which is the only setting in which "this
estimator is unbiased" is a measurement rather than a claim.

What the benchmarks actually found is on the [Benchmarks](benchmarks.md) page,
including two results that went against the hypothesis they were testing.

## Scope

- Binary treatment, continuous or binary outcome
- Cross-sectional data; no time-varying treatments or survival outcomes
- Pluggable nuisance learners: linear, gradient boosting, random forest, or any
  scikit-learn-compatible pair
