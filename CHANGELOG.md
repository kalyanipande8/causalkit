# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-28

### Added
- **Five estimators**: `hajek_ipw_estimate` (self-normalised IPW),
  `overlap_weight_estimate` (ATO), `gcomputation_estimate` (standardisation),
  `dml_estimate` (partially linear double machine learning), and
  `psm_estimate` (nearest-neighbour matching with a caliper).
- **Pluggable nuisance learners** (`causalkit.nuisance`): `"linear"`, `"gbm"`,
  `"forest"`, or any `(classifier, regressor)` pair. Closes the v0.1 roadmap
  item about Super Learner-style flexible nuisance models.
- **Binary outcome support**: `simulate_binary_outcome_cohort` generates a known
  *marginal risk difference*, computed from potential outcomes rather than from
  a logistic coefficient, which is not collapsible and is not a risk difference.
  Closes the second v0.1 roadmap item.
- **External benchmark** (`causalkit.external`): runs causalkit, DoWhy and
  EconML over identical cohorts and reports bias, RMSE and coverage side by side.
- `bootstrap_ci` for any estimator, refitting nuisance models per replicate.
- Documentation site (MkDocs Material + mkdocstrings), published to GitHub Pages.
- Release workflow that verifies the git tag matches the packaged version.
- `ALL_ESTIMATORS` benchmark preset; `run_benchmark` now takes an `estimators`
  argument.

### Changed
- Cross-fitting folds are now **stratified on treatment**. With unstratified
  folds and imbalanced treatment, a fold can contain too few treated units to
  fit the treated-arm outcome model; that produced a quietly biased estimate
  rather than an error.
- `results/benchmark.csv` regenerated at 100 replicates per scenario, up from 25.

### Findings
These are measured results, recorded because they contradict what was expected.

- **Hajek IPW does not fix Horvitz-Thompson's intervals.** It was added for that
  purpose. Over 400 paired replicates the two are indistinguishable: RMSE 0.167
  vs 0.169, Hajek closer in 208 of 400, Wilcoxon p = 0.40. Both still
  over-cover at ~0.99.
- **25 replicates cannot rank the weighting estimators.** Their errors are
  heavy-tailed and the Horvitz-Thompson/Hajek ordering flips between blocks of
  60 replicates. v0.1's table, built on 25, should be read as orders of
  magnitude rather than a ranking.
- **AIPW/TMLE under-coverage is real, not noise.** v0.1 reported 0.92 from 25
  replicates and flagged it as possibly noise. At 100 replicates it is
  consistently ~0.93 across every scenario and both sample sizes.
- **G-computation has the lowest RMSE and the worst coverage** (0.33-0.36
  against nominal 0.95). Point accuracy and interval validity are separate
  properties; ranking by RMSE alone would recommend it.
- **causalkit agrees with EconML** to three decimal places in bias and RMSE
  (`DML-PLR` vs `LinearDML`), which is the evidence that the from-scratch
  implementations are correct.

### Known limitations
- `simulate_cohort` generates a linear outcome, so the default linear learners
  are correctly specified. This flatters g-computation and DML; the doubly
  robust estimators are the ones built to survive misspecification, and the
  benchmark does not currently test that.
- `psm_estimate` intervals do not account for the estimated propensity model
  (Abadie-Imbens standard errors are not implemented).
- The Mantel-Haenszel-style interval for matching is a paired-sample
  approximation.

## [0.1.0] - 2026-12-27

### Added
- IPTW (Horvitz-Thompson), cross-fitted AIPW, and cross-fitted TMLE with a
  one-parameter logistic fluctuation.
- Overlap and negative-control diagnostics.
- Benchmark module measuring bias, RMSE and 95% coverage on simulated cohorts
  with a known true ATE.
- pytest suite and GitHub Actions CI.
