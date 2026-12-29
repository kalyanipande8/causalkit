# causalkit

[![tests](https://github.com/kalyanipande8/causalkit/actions/workflows/ci.yml/badge.svg)](https://github.com/kalyanipande8/causalkit/actions/workflows/ci.yml)
[![docs](https://github.com/kalyanipande8/causalkit/actions/workflows/docs.yml/badge.svg)](https://kalyanipande8.github.io/causalkit/)
[![version](https://img.shields.io/badge/version-0.2.0-blue)](CHANGELOG.md)

Validate treatment-effect estimates on observational data — and find out when
they are wrong.

Eight estimators, two diagnostics, and a benchmark that scores every estimator
against a **known true effect**, including head-to-head against DoWhy and EconML
on identical cohorts.

**Docs:** <https://kalyanipande8.github.io/causalkit/> · **Changelog:**
[CHANGELOG.md](CHANGELOG.md)

```bash
pip install -e ".[dev]"            # library + tests
pip install -e ".[all]"            # + DoWhy, EconML, docs
```

```python
from causalkit import simulate_cohort, aipw_estimate, overlap_diagnostic

df = simulate_cohort(n=2000, true_ate=2.0, confound_strength=1.5, seed=42)
covariates = [f"x{i}" for i in range(5)]

overlap_diagnostic(df, covariates)   # read this first
aipw_estimate(df, covariates)        # {'ate': 2.01, 'ci_low': 1.93, ...}
```

## What's real vs synthetic

**Real:** every estimator is implemented from scratch — IPTW (Horvitz-Thompson
and Hájek), cross-fitted AIPW, cross-fitted TMLE with a genuine one-parameter
logistic fluctuation, double machine learning, g-computation, overlap weights,
and propensity score matching. Nuisance learners are pluggable (linear, gradient
boosting, random forest, or any scikit-learn pair). All benchmark numbers are
computed by running the code; nothing is precomputed or tuned to a target.

**Synthetic:** there is no real-world dataset here. `simulate.py` generates
cohorts with confounded treatment assignment and a known true effect, plus a
negative-control outcome with a true effect of exactly zero. This is the only
setting in which "this estimator is unbiased" is a measurement rather than a
claim — real observational data never comes with a ground truth.

## Which estimator to use

**If you have one choice, use AIPW or TMLE.** They were the only estimators with
both low RMSE and roughly nominal coverage. Everything else is here because it
answers a different question, or because you will meet it in someone else's paper.

| Estimator | Estimand | Use when | Fails when |
|---|---|---|---|
| `aipw_estimate` | ATE | default | both nuisance models wrong |
| `tmle_estimate` | ATE | default; respects outcome bounds | both nuisance models wrong |
| `dml_estimate` | partially linear θ | DML interface; near-homogeneous effects | strong heterogeneity (θ ≠ ATE) |
| `gcomputation_estimate` | ATE | outcome model trusted | **intervals far too narrow** |
| `hajek_ipw_estimate` | ATE | weighting only, no outcome model | extreme weights |
| `overlap_weight_estimate` | **ATO** | poor overlap, different population acceptable | you needed the cohort ATE |
| `psm_estimate` | **ATT, matched** | reproducing a matched design | caliper drops many treated |

Three of these do **not** estimate the ATE. Swapping one for another because it
gave a narrower interval is a common route to a confidently wrong answer, so
each reports an `estimand` key naming what it returned.

## Measured results

100 replicates per scenario, true ATE = 2.0. Full tables in
[the benchmark docs](https://kalyanipande8.github.io/causalkit/benchmarks/).

| n | confounding | estimator | bias | RMSE | 95% coverage |
|---|---|---|---:|---:|---:|
| 500 | 1.5 | IPTW-HT | +0.078 | 0.291 | 1.00 |
| 500 | 1.5 | AIPW | +0.026 | 0.183 | 0.97 |
| 500 | 1.5 | TMLE | +0.023 | 0.145 | 0.93 |
| 500 | 1.5 | DML-PLR | +0.003 | 0.122 | 0.93 |
| 500 | 1.5 | G-computation | +0.003 | 0.116 | **0.33** |
| 2000 | 1.5 | IPTW-HT | +0.023 | 0.141 | 1.00 |
| 2000 | 1.5 | AIPW | +0.001 | 0.070 | 0.93 |
| 2000 | 1.5 | TMLE | +0.003 | 0.070 | 0.92 |
| 2000 | 1.5 | DML-PLR | −0.002 | 0.056 | 0.94 |
| 2000 | 1.5 | G-computation | −0.003 | 0.056 | **0.35** |

### Honest findings

**A point estimate and an interval are different products.** G-computation has
the **lowest RMSE in every scenario** and **coverage of 0.33–0.36** against a
nominal 0.95. Its point estimates are the most accurate in the table and its
intervals are wrong two times in three, because the plug-in variance treats the
fitted outcome model as known. Ranking estimators by RMSE would put it first.

**Weighting costs 2–5× RMSE under strong confounding**, reproducing the failure
mode doubly robust methods exist to fix.

**AIPW/TMLE under-coverage is real, not noise.** v0.1 measured 0.92 on 25
replicates and flagged it as possibly noise. At 100 replicates it is
consistently ~0.93 across every scenario.

**The improvement I expected did not materialise.** Hájek IPW was added to fix
Horvitz-Thompson's inflated variance and 1.00 coverage. It does not. Over **400
paired replicates**: RMSE 0.167 vs 0.169, Hájek closer in **208 of 400**,
Wilcoxon **p = 0.40**. Both still over-cover at ~0.99. Hájek remains the better
default on principle — it is provably invariant to shifting the outcome, which
is pinned as a test — but it is not what fixes the intervals. Reported rather
than quietly dropped.

**25 replicates cannot rank weighting estimators.** Their errors are
heavy-tailed, and the Horvitz-Thompson/Hájek ordering **flips between blocks of
60 replicates**. v0.1's table, built on 25, states orders of magnitude, not a
ranking. This is the most transferable thing in the repo.

### Against DoWhy and EconML

60 replicates, n=2000, confounding 1.5:

| Estimator | bias | RMSE | coverage |
|---|---:|---:|---:|
| causalkit DML-PLR | +0.002 | 0.048 | 0.98 |
| EconML LinearDML | +0.002 | 0.048 | 1.00 |
| causalkit TMLE | +0.002 | 0.063 | 0.95 |
| causalkit AIPW | +0.001 | 0.066 | 0.98 |
| EconML LinearDR | −0.004 | 0.073 | 0.98 |
| DoWhy PSW | +0.123 | 0.156 | 0.00 |

**causalkit agrees with EconML** to three decimals in bias and RMSE — that
agreement is the evidence the from-scratch implementations are correct.

On the DoWhy row: a consistent +0.12 bias appeared, and all three documented
weighting schemes returned **identical values**, suggesting the
`weighting_scheme` parameter had no effect in DoWhy 0.14 and that this wrapper
may not be exercising the estimator its documentation describes. **Reported as
an observation about this wrapper's use of the API, not a defect claim.** The
exact calls are in `causalkit/external.py`; reproduce before concluding.

## Limitations

- **`simulate_cohort` generates a linear outcome**, so the default linear
  learners are correctly specified. This flatters g-computation and DML. The
  doubly robust estimators are built to survive misspecification, and the
  benchmark does not currently test that — the most important gap here.
- Binary treatment only; no time-varying treatment or survival outcomes.
- `psm_estimate` intervals ignore propensity-model estimation (Abadie-Imbens
  standard errors not implemented).
- Four simulated scenarios and one generator. Conclusions about which estimator
  wins are specific to it.

## Layout

```
src/causalkit/
  simulate.py       cohort generation, continuous and binary outcomes
  nuisance.py       pluggable learners, cross-fitting, positivity checks
  estimators.py     v0.1: IPTW, AIPW, TMLE
  estimators_v2.py  v0.2: Hajek, overlap weights, g-computation, DML, PSM
  diagnostics.py    overlap and negative-control checks
  benchmark.py      bias / RMSE / coverage against the known truth
  external.py       head-to-head with DoWhy and EconML
docs/               MkDocs Material site, published to GitHub Pages
tests/              34 tests
```

MIT licensed.
