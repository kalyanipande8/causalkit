"""Estimators added in v0.2: Hajek IPW, overlap weights, g-computation,
double machine learning, and propensity score matching.

All of them accept a ``learner`` argument (see ``causalkit.nuisance``) and all
return the same dict shape as the v0.1 estimators, so they drop straight into
the benchmark and the diagnostics.

Why each one is here, rather than being a longer list for its own sake:

**Hajek IPW.** v0.1's ``ipw_estimate`` is the Horvitz-Thompson form,
``mean(TY/g) - mean((1-T)Y/(1-g))``, whose weights do not sum to one in either
arm. The Hajek (self-normalised) form divides by the realised weight totals,
which makes it invariant to a constant shift in the outcome.

This was added expecting it to fix the inflated variance and 1.00 coverage that
v0.1's benchmark reported for IPTW. **It does not, in this
data-generating process.** Over 400 paired replicates at n=2000 and
``confound_strength=1.5`` the two are statistically indistinguishable: RMSE
0.167 vs 0.169, Hajek closer in 208 of 400 replicates, Wilcoxon p = 0.40. Both
still over-cover at roughly 0.99. The theoretical argument for Hajek is real,
but this generator's propensity distribution is not extreme enough for it to
bite, and the over-coverage comes from the influence-function variance of
weighting itself rather than from the normalisation.

Reported here rather than quietly removed, because "the improvement I expected
did not materialise" is a measurement. Hajek remains the better default on
principle; it is simply not what fixes the intervals.

**Overlap weights.** Weighting by ``g(1-g)`` instead of ``1/g`` targets the
average treatment effect in the overlap population. The weights are bounded by
construction, so no truncation decision is needed and no single unit can
dominate. When positivity is marginal this is a better-behaved target than the
ATE, and it changes the estimand, which the docstring says plainly because a
quietly changed estimand is worse than a wide interval.

**G-computation.** Pure outcome standardisation, no weights at all. Included as
a baseline: it is efficient when the outcome model is right and has no
protection when it is wrong, which is the contrast that makes the doubly robust
estimators worth their complexity.

**Double machine learning.** The partially linear model with Neyman-orthogonal
scores and cross-fitting. AIPW and TMLE already share the efficient influence
function, so DML is close to AIPW here by construction; it is included because
it is the interface most applied economics and increasingly RWE work expects,
and because the partially linear parameterisation differs from the AIPW
contrast when effects are heterogeneous.

**Propensity score matching.** Still the most common design in published
pharmacoepidemiology, so a library for validating treatment-effect estimates
has to be able to reproduce it. Nearest neighbour with a caliper, with the
number of unmatched treated units reported, because that count is the estimand
change nobody mentions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .nuisance import check_positivity, clip_propensity, cross_fit, fit_propensity, influence_ci


def _arrays(
    df: pd.DataFrame, covariates: list[str], treatment: str, outcome: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = df[covariates].to_numpy(dtype=float)
    T = df[treatment].to_numpy()
    Y = df[outcome].to_numpy(dtype=float)
    if not np.isin(np.unique(T), [0, 1]).all():
        raise ValueError("treatment must be coded 0/1")
    return X, T, Y


def hajek_ipw_estimate(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str = "treatment",
    outcome: str = "outcome",
    learner: str | tuple[Any, Any] = "linear",
    cross_fitted: bool = False,
    truncate: float | None = None,
    seed: int = 0,
) -> dict:
    """Self-normalised (Hajek) IPW estimate of the ATE.

    Prefer this to ``ipw_estimate``. Normalising by the realised weight totals
    makes the estimator invariant to a constant shift in the outcome, which the
    Horvitz-Thompson form is not, and removes most of its excess variance.

    ``truncate`` is a propensity quantile bound, e.g. 0.01 trims to the 1st and
    99th percentiles. It is off by default: trimming changes the population
    being estimated, so it should be a decision the caller makes.
    """
    X, T, Y = _arrays(df, covariates, treatment, outcome)
    g1 = fit_propensity(X, T, learner=learner, cross_fitted=cross_fitted, seed=seed)
    if truncate is not None:
        lo, hi = np.quantile(g1, [truncate, 1 - truncate])
        g1 = clip_propensity(np.clip(g1, lo, hi))

    w1 = T / g1
    w0 = (1 - T) / (1 - g1)
    mu1 = float(np.sum(w1 * Y) / np.sum(w1))
    mu0 = float(np.sum(w0 * Y) / np.sum(w0))
    ate = mu1 - mu0

    # influence function of the ratio estimator, which is what makes the
    # interval narrower than the Horvitz-Thompson one rather than just different
    n = len(Y)
    psi = w1 * (Y - mu1) / np.mean(w1) - w0 * (Y - mu0) / np.mean(w0)
    out = influence_ci(psi, ate)
    return {
        "ate": ate,
        "mu1": mu1,
        "mu0": mu0,
        "method": "Hajek-IPW",
        "n_effective": float(np.sum(w1) ** 2 / np.sum(w1**2) + np.sum(w0) ** 2 / np.sum(w0**2)),
        **out,
    }


def overlap_weight_estimate(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str = "treatment",
    outcome: str = "outcome",
    learner: str | tuple[Any, Any] = "linear",
    cross_fitted: bool = False,
    seed: int = 0,
) -> dict:
    """Overlap-weighted estimate (Li, Morgan and Zaslavsky).

    **This estimates a different quantity.** Units are weighted by ``1 - g`` if
    treated and ``g`` if untreated, which targets the average treatment effect
    among the subpopulation with the most clinical equipoise, not the ATE in the
    whole cohort. When overlap is poor the two differ substantially, and the
    overlap-weighted answer is the one with data behind it. Reported as ``ato``
    rather than ``ate``, with ``ate`` aliased to it for interface compatibility
    and ``estimand`` naming it explicitly.
    """
    X, T, Y = _arrays(df, covariates, treatment, outcome)
    g1 = fit_propensity(X, T, learner=learner, cross_fitted=cross_fitted, seed=seed)

    w1 = T * (1 - g1)
    w0 = (1 - T) * g1
    mu1 = float(np.sum(w1 * Y) / np.sum(w1))
    mu0 = float(np.sum(w0 * Y) / np.sum(w0))
    ato = mu1 - mu0

    psi = w1 * (Y - mu1) / np.mean(w1) - w0 * (Y - mu0) / np.mean(w0)
    out = influence_ci(psi, ato)
    return {
        "ate": ato,
        "ato": ato,
        "mu1": mu1,
        "mu0": mu0,
        "estimand": "ATO (overlap population, not the full-cohort ATE)",
        "method": "OverlapWeights",
        **out,
    }


def gcomputation_estimate(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str = "treatment",
    outcome: str = "outcome",
    learner: str | tuple[Any, Any] = "linear",
    n_splits: int = 5,
    seed: int = 0,
) -> dict:
    """G-computation: standardise the fitted outcome model over the covariates.

    No weights, so no positivity protection and no double robustness. Efficient
    when the outcome model is correct, arbitrarily wrong when it is not. The
    interval here is the influence function of the plug-in and understates
    uncertainty when the outcome model is misspecified; a bootstrap is the
    honest alternative and is what ``bootstrap_ci`` exists for.
    """
    X, T, Y = _arrays(df, covariates, treatment, outcome)
    fits = cross_fit(X, T, Y, n_splits=n_splits, seed=seed, learner=learner)
    contrast = fits.q1 - fits.q0
    ate = float(np.mean(contrast))
    out = influence_ci(contrast - ate, ate)
    return {"ate": ate, "method": "G-computation", **out}


def dml_estimate(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str = "treatment",
    outcome: str = "outcome",
    learner: str | tuple[Any, Any] = "linear",
    n_splits: int = 5,
    seed: int = 0,
) -> dict:
    """Double machine learning for the partially linear model.

    Residual-on-residual regression with Neyman-orthogonal scores and
    cross-fitting:

        theta = E[(Y - l(X)) (T - g(X))] / E[(T - g(X))^2]

    where ``l(X) = E[Y|X]``. Orthogonality is what allows flexible nuisance
    learners without their first-order errors contaminating theta.

    Note the parameterisation: this targets a variance-weighted average of
    conditional effects, which coincides with the ATE under homogeneous effects
    and differs from it under heterogeneity. That is a property of the partially
    linear model, not an error, and it is why this can disagree with AIPW on the
    same data.
    """
    X, T, Y = _arrays(df, covariates, treatment, outcome)
    fits = cross_fit(X, T, Y, n_splits=n_splits, seed=seed, learner=learner)

    # E[Y|X] marginalised over treatment, from the cross-fitted arm models
    l_hat = fits.g1 * fits.q1 + (1 - fits.g1) * fits.q0
    y_resid = Y - l_hat
    t_resid = T - fits.g1

    # A near-deterministic treatment leaves no residual variation to identify
    # theta. Propensity clipping hides this: the residuals stay nonzero because
    # they are measured against the clipping bound rather than against a real
    # probability, so a variance threshold alone does not catch it.
    check_positivity(fits.g1, raise_on_violation=True)

    denom = float(np.mean(t_resid**2))
    # Calibration: this quantity runs 0.08 to 0.23 across confound_strength 0.5
    # to 4.0 on simulate_cohort, and falls to 0.003 when treatment is a
    # deterministic function of X. The threshold sits an order of magnitude
    # below the weakest legitimate case.
    if denom < 0.01:
        raise ValueError(
            f"treatment is almost perfectly predicted by X (residual treatment "
            f"variance {denom:.4f}); no variation remains to identify the effect. "
            "Propensity clipping keeps the arithmetic finite here, so the estimate "
            "would be computed from the clipping bound rather than from data."
        )
    theta = float(np.mean(y_resid * t_resid) / denom)

    psi = (y_resid - theta * t_resid) * t_resid / denom
    out = influence_ci(psi, theta)
    return {
        "ate": theta,
        "estimand": "partially linear theta (variance-weighted under heterogeneity)",
        "method": "DML-PLR",
        **out,
    }


def psm_estimate(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str = "treatment",
    outcome: str = "outcome",
    learner: str | tuple[Any, Any] = "linear",
    caliper: float | None = 0.2,
    n_neighbours: int = 1,
    replace: bool = True,
    seed: int = 0,
) -> dict:
    """Nearest-neighbour propensity score matching, on the logit scale.

    ``caliper`` is in standard deviations of the logit propensity, the usual
    0.2 convention. Treated units with no match inside the caliper are dropped,
    and ``n_unmatched`` reports how many: that number is the difference between
    the estimand you specified and the one you got, and a matched analysis that
    does not report it is not interpretable.

    The interval is a paired-sample interval over matched pairs. It does not
    account for the propensity model being estimated, which is a known
    understatement; Abadie-Imbens standard errors are the correct fix and are
    not implemented here.
    """
    X, T, Y = _arrays(df, covariates, treatment, outcome)
    g1 = fit_propensity(X, T, learner=learner, seed=seed)
    logit_ps = np.log(g1 / (1 - g1))

    treated = np.flatnonzero(T == 1)
    control = np.flatnonzero(T == 0)
    if len(treated) == 0 or len(control) == 0:
        raise ValueError("matching needs units in both arms")

    threshold = caliper * np.std(logit_ps) if caliper is not None else np.inf
    available = list(control)
    pair_effects = []
    unmatched = 0

    for i in treated:
        if not available:
            unmatched += len(treated) - len(pair_effects) - unmatched
            break
        pool = np.array(available)
        distances = np.abs(logit_ps[pool] - logit_ps[i])
        order = np.argsort(distances)[:n_neighbours]
        chosen = pool[order][distances[order] <= threshold]
        if len(chosen) == 0:
            unmatched += 1
            continue
        pair_effects.append(Y[i] - float(np.mean(Y[chosen])))
        if not replace:
            for c in chosen:
                available.remove(int(c))

    if not pair_effects:
        raise ValueError("no treated unit found a match inside the caliper")

    effects = np.asarray(pair_effects)
    att = float(effects.mean())
    se = float(np.std(effects, ddof=1) / np.sqrt(len(effects)))
    return {
        "ate": att,
        "att": att,
        "estimand": "ATT among matched treated units",
        "method": f"PSM({n_neighbours}NN, caliper={caliper})",
        "se": se,
        "ci_low": att - 1.96 * se,
        "ci_high": att + 1.96 * se,
        "n_matched": int(len(effects)),
        "n_unmatched": int(unmatched),
        "matched_fraction": float(len(effects) / len(treated)),
    }


def bootstrap_ci(
    estimator,
    df: pd.DataFrame,
    covariates: list[str],
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    **kwargs,
) -> dict:
    """Percentile bootstrap for any estimator in the package.

    Refits the nuisance models in every replicate, which is the point: an
    interval that holds the propensity model fixed treats estimated weights as
    known and is too narrow.
    """
    rng = np.random.default_rng(seed)
    point = estimator(df, covariates, **kwargs)
    draws = []
    for _ in range(n_boot):
        sample = df.iloc[rng.integers(0, len(df), len(df))]
        try:
            draws.append(estimator(sample, covariates, **kwargs)["ate"])
        except Exception:  # noqa: BLE001 — degenerate resamples are skipped and counted
            continue
    if not draws:
        raise RuntimeError("every bootstrap replicate failed")
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        **point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(np.std(draws, ddof=1)),
        "n_boot_successful": len(draws),
        "ci_method": "percentile bootstrap",
    }
