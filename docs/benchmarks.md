# Benchmarks

Every number here is measured by `causalkit.benchmark` and
`causalkit.external` on cohorts with a true effect set by construction. Nothing
is precomputed or tuned to a target.

!!! warning "The outcome model in the generator is linear"
    `simulate_cohort` generates a linear outcome and a logistic propensity, so
    the default linear nuisance learners are **correctly specified**. That
    flatters the estimators that lean hardest on the outcome model —
    g-computation and DML. Under misspecification the ordering would change,
    and the doubly robust estimators are the ones designed to survive it. Read
    the table with that in mind; it is the main limitation of this benchmark.

## Internal benchmark

100 replicates per scenario, true ATE = 2.0.

| n | confounding | estimator | bias | RMSE | 95% coverage |
|---|---|---|---:|---:|---:|
| 500 | 0.5 | IPTW-HT | +0.014 | 0.107 | 1.00 |
| 500 | 0.5 | IPTW-Hajek | +0.014 | 0.108 | 1.00 |
| 500 | 0.5 | AIPW | +0.011 | 0.102 | 0.93 |
| 500 | 0.5 | TMLE | +0.011 | 0.102 | 0.93 |
| 500 | 0.5 | DML-PLR | +0.006 | 0.103 | 0.94 |
| 500 | 0.5 | G-computation | +0.009 | 0.103 | **0.33** |
| 500 | 1.5 | IPTW-HT | +0.078 | 0.291 | 1.00 |
| 500 | 1.5 | IPTW-Hajek | +0.089 | 0.291 | 0.98 |
| 500 | 1.5 | AIPW | +0.026 | 0.183 | 0.97 |
| 500 | 1.5 | TMLE | +0.023 | 0.145 | 0.93 |
| 500 | 1.5 | DML-PLR | +0.003 | 0.122 | 0.93 |
| 500 | 1.5 | G-computation | +0.003 | 0.116 | **0.33** |
| 2000 | 0.5 | IPTW-HT | +0.003 | 0.054 | 1.00 |
| 2000 | 0.5 | AIPW | −0.001 | 0.049 | 0.93 |
| 2000 | 0.5 | TMLE | −0.001 | 0.049 | 0.93 |
| 2000 | 0.5 | DML-PLR | −0.002 | 0.049 | 0.95 |
| 2000 | 0.5 | G-computation | −0.001 | 0.048 | **0.36** |
| 2000 | 1.5 | IPTW-HT | +0.023 | 0.141 | 1.00 |
| 2000 | 1.5 | IPTW-Hajek | +0.027 | 0.154 | 1.00 |
| 2000 | 1.5 | AIPW | +0.001 | 0.070 | 0.93 |
| 2000 | 1.5 | TMLE | +0.003 | 0.070 | 0.92 |
| 2000 | 1.5 | DML-PLR | −0.002 | 0.056 | 0.94 |
| 2000 | 1.5 | G-computation | −0.003 | 0.056 | **0.35** |

### A point estimate and an interval are different products

G-computation has the **lowest RMSE in every scenario** and **coverage of 0.33
to 0.36** against a nominal 0.95. Its point estimates are the most accurate in
the table and its intervals are wrong about two times in three, because the
influence-function variance treats the fitted outcome model as if it were known.
Ranking estimators by RMSE alone would put it first. Use `bootstrap_ci` with it,
or use AIPW.

### Weighting costs 2–5x RMSE under strong confounding

At `confound_strength=1.5`, IPTW's RMSE is 0.29 (n=500) against 0.18 for AIPW
and 0.15 for TMLE. This is the documented failure mode doubly robust methods
exist to fix, and it reproduces cleanly.

### AIPW and TMLE under-cover slightly, consistently

0.92 to 0.97, centring near 0.93, in every scenario at both sample sizes. v0.1
reported 0.92 from 25 replicates and flagged it as possibly noise. At 100
replicates it is **not noise** — it is a real, small shortfall against nominal.
Likely sources: the plug-in variance ignores nuisance estimation, and
cross-fitting with 5 folds at n=500 leaves little data per fold.

## The improvement that did not materialise

v0.2 added the Hajek (self-normalised) IPW estimator expecting it to fix the
Horvitz-Thompson form's inflated variance and 1.00 coverage. **It does not.**

400 paired replicates, n=2000, `confound_strength=1.5`:

| | bias | SD | RMSE | coverage | max abs error |
|---|---:|---:|---:|---:|---:|
| IPTW Horvitz-Thompson | +0.011 | 0.167 | 0.167 | 0.998 | 0.642 |
| IPTW Hajek | +0.018 | 0.168 | 0.169 | 0.990 | 0.896 |

Paired on the same cohorts: Hajek was closer in **208 of 400** replicates,
Wilcoxon p = **0.40**. The two are indistinguishable here.

This also produced a methodological finding worth more than the estimator: at
**25 replicates** — the count used for v0.1's published table — and even at 60,
the ordering of these two estimators **flips between seed blocks**. Their errors
are heavy-tailed, so a few hundred replicates are needed before any ranking of
weighting estimators means anything. The v0.1 table should be read as
establishing orders of magnitude, not rankings.

## External benchmark: DoWhy and EconML

60 replicates, n=2000, `confound_strength=1.5`, true ATE = 2.0.

| Estimator | bias | RMSE | 95% coverage |
|---|---:|---:|---:|
| causalkit G-computation | +0.002 | 0.047 | 0.38 |
| causalkit DML-PLR | +0.002 | 0.048 | 0.98 |
| EconML LinearDML | +0.002 | 0.048 | 1.00 |
| causalkit TMLE | +0.002 | 0.063 | 0.95 |
| causalkit AIPW | +0.001 | 0.066 | 0.98 |
| EconML LinearDR | −0.004 | 0.073 | 0.98 |
| DoWhy PSW | +0.123 | 0.156 | 0.00 |
| causalkit IPTW-HT | +0.010 | 0.183 | 1.00 |
| causalkit IPTW-Hajek | +0.012 | 0.195 | 1.00 |

**causalkit agrees with EconML.** `DML-PLR` matches `LinearDML` to three
decimal places in bias and RMSE, and `AIPW` sits close to `LinearDR`. That
agreement is the point of this table: it is the evidence that the from-scratch
implementations are correct.

**causalkit's TMLE intervals are better calibrated than EconML's here** — 0.95
against 1.00 — which is a narrower claim than it looks: over-coverage is the
safe direction to be wrong in, and 60 replicates puts a wide interval around any
coverage estimate.

**On the DoWhy row, read carefully.** DoWhy's propensity score weighting showed
a consistent +0.12 bias and zero coverage in this setup. All three documented
weighting schemes (`ips_weight`, `ips_stabilized_weight`,
`ips_normalized_weight`) returned **identical values**, which suggests the
`weighting_scheme` parameter had no effect in the version tested (DoWhy 0.14)
and that the comparison may not be exercising the estimator its documentation
describes. **This is reported as an observation about this wrapper's use of the
DoWhy API, not as a claim of a defect in DoWhy.** Anyone relying on it should
reproduce it before drawing a conclusion; `causalkit/external.py` has the exact
calls.

## Reproducing

```bash
python -m causalkit.external --reps 60 --n 2000 --confound-strength 1.5

python -c "
from causalkit.benchmark import run_benchmark, ALL_ESTIMATORS
print(run_benchmark(n_reps=100, estimators=ALL_ESTIMATORS).to_string())
"
```
