# Choosing an estimator

The honest summary: **if you have one choice, use AIPW or TMLE.** They were the
only estimators in the benchmark with both low RMSE and roughly nominal
coverage. Everything else is here because it answers a different question or
because you will meet it in someone else's paper.

| Estimator | Estimand | Use when | Fails when |
|---|---|---|---|
| `aipw_estimate` | ATE | default choice | both nuisance models wrong |
| `tmle_estimate` | ATE | default choice; respects outcome bounds | both nuisance models wrong |
| `dml_estimate` | partially linear θ | you want the DML interface; effects near-homogeneous | effects strongly heterogeneous (θ ≠ ATE) |
| `gcomputation_estimate` | ATE | outcome model is trusted and overlap is poor | outcome model wrong; **intervals too narrow** |
| `hajek_ipw_estimate` | ATE | you want weighting only, no outcome model | extreme weights |
| `ipw_estimate` | ATE | comparison with older work | extreme weights |
| `overlap_weight_estimate` | **ATO** | overlap is poor and you accept a different population | you needed the full-cohort ATE |
| `psm_estimate` | **ATT, matched** | reproducing a matched design | caliper drops many treated units |

## Three estimands, not one

`overlap_weight_estimate` returns the effect in the **overlap population**, not
the cohort ATE. `psm_estimate` returns the **ATT among matched treated units**,
a population defined partly by your caliper. `dml_estimate` returns a
**variance-weighted** average of conditional effects that equals the ATE only
under homogeneous effects.

These are not interchangeable, and swapping one for another because it gave a
narrower interval is the most common way a correct estimator produces a wrong
conclusion. Each of those functions reports an `estimand` key saying what it
returned.

## Pluggable learners

```python
aipw_estimate(df, covariates, learner="gbm")

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
aipw_estimate(df, covariates,
              learner=(HistGradientBoostingClassifier(), HistGradientBoostingRegressor()))
```

Flexible learners make cross-fitting essential rather than optional: a boosted
nuisance model fitted and evaluated on the same rows overfits the residuals the
influence function depends on, and the resulting bias does not shrink with n.
Every estimator here that takes a learner cross-fits.

## Intervals

Influence-function Wald intervals by default. For `gcomputation_estimate` these
are **known to be too narrow** (measured coverage 0.38 against a nominal 0.95),
because they treat the fitted outcome model as correct. Use `bootstrap_ci` when
the interval matters:

```python
from causalkit import bootstrap_ci, gcomputation_estimate
bootstrap_ci(gcomputation_estimate, df, covariates, n_boot=500)
```
