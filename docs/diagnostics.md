# Diagnostics

Run these before reading any effect estimate. An estimate from a cohort with no
common support is not a weak estimate, it is an extrapolation wearing a
confidence interval.

## Overlap

```python
from causalkit import overlap_diagnostic
ov = overlap_diagnostic(df, covariates)
ov["extreme_propensity_fraction"]   # share outside [0.1, 0.9]
ov["common_support_interval"]
ov["adequate_overlap"]
```

`adequate_overlap` is a convenience threshold (under 10% extreme), not a
standard. Positivity is a property of your question and covariate set, not a
number a library can rule on.

## Negative control

```python
from causalkit import negative_control_diagnostic
negative_control_diagnostic(df, covariates)
```

Runs the estimators against an outcome generated independently of treatment, so
the true effect is exactly zero. A non-null result here means the pipeline is
manufacturing signal, and nothing else it produces should be believed.

The reverse does not hold: passing a negative control does not establish that
the primary estimate is unconfounded. It rules out one failure mode.
