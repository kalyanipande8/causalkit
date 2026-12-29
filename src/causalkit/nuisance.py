"""Pluggable nuisance learners and shared cross-fitting machinery.

v0.1 hard-coded logistic and linear regression for the nuisance models. That is
fine for interpretability but it makes every doubly-robust guarantee in the
package conditional on both nuisance models being approximately linear, which is
the one assumption the library exists to relax. This module makes the learner a
parameter.

``learner`` accepts:

- ``"linear"``   logistic + linear regression (v0.1 behaviour, the default, so
                 existing results do not silently change)
- ``"gbm"``      gradient boosting, the usual Super Learner stand-in
- ``"forest"``   random forests
- a ``(classifier, regressor)`` tuple of any scikit-learn-compatible estimators

Cross-fitting matters more as the learner gets more flexible: a gradient
boosting nuisance model fitted and evaluated on the same rows will overfit the
residuals that the influence function depends on, and the bias that follows does
not shrink with n. Every estimator here that uses a flexible learner cross-fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

EPS = 1e-3


def clip_propensity(p: np.ndarray, eps: float = EPS) -> np.ndarray:
    return np.clip(p, eps, 1 - eps)


LEARNERS: dict[str, Callable[[], tuple[Any, Any]]] = {
    "linear": lambda: (LogisticRegression(max_iter=1000), LinearRegression()),
    "gbm": lambda: (
        GradientBoostingClassifier(random_state=0),
        GradientBoostingRegressor(random_state=0),
    ),
    "forest": lambda: (
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0),
    ),
}


def resolve_learner(learner: str | tuple[Any, Any]) -> tuple[Any, Any]:
    """Return (classifier, regressor) prototypes for a learner specification."""
    if isinstance(learner, str):
        if learner not in LEARNERS:
            raise ValueError(
                f"unknown learner {learner!r}; choose from {sorted(LEARNERS)} "
                "or pass a (classifier, regressor) tuple"
            )
        return LEARNERS[learner]()
    try:
        classifier, regressor = learner
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "learner must be a name or a (classifier, regressor) tuple"
        ) from exc
    if not is_classifier(classifier):
        raise ValueError("the first element of the learner tuple must be a classifier")
    return classifier, regressor


@dataclass
class CrossFitted:
    """Out-of-fold nuisance predictions.

    g1   P(T=1 | X)
    q0   E[Y | T=0, X]
    q1   E[Y | T=1, X]
    """

    g1: np.ndarray
    q0: np.ndarray
    q1: np.ndarray

    def qA_at(self, T: np.ndarray) -> np.ndarray:
        return np.where(T == 1, self.q1, self.q0)


def cross_fit(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
    learner: str | tuple[Any, Any] = "linear",
    stratify: bool = True,
) -> CrossFitted:
    """Out-of-fold propensity and per-arm outcome predictions.

    Folds are stratified on treatment by default. With unstratified folds and an
    imbalanced treatment, a fold can contain too few treated units to fit the
    treated-arm outcome model, and the failure shows up as a quietly biased
    estimate rather than an error.
    """
    n = len(Y)
    g1 = np.zeros(n)
    q0 = np.zeros(n)
    q1 = np.zeros(n)

    splitter = (
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        if stratify
        else KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    )
    splits = splitter.split(X, T) if stratify else splitter.split(X)

    classifier, regressor = resolve_learner(learner)
    for train_idx, eval_idx in splits:
        X_tr, T_tr, Y_tr = X[train_idx], T[train_idx], Y[train_idx]
        if T_tr.sum() < 2 or (1 - T_tr).sum() < 2:
            raise ValueError(
                "a cross-fitting fold has fewer than two units in an arm; "
                "reduce n_splits or check treatment prevalence"
            )

        prop = clone(classifier).fit(X_tr, T_tr)
        g1[eval_idx] = clip_propensity(prop.predict_proba(X[eval_idx])[:, 1])

        m1 = clone(regressor).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
        m0 = clone(regressor).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
        q1[eval_idx] = m1.predict(X[eval_idx])
        q0[eval_idx] = m0.predict(X[eval_idx])

    return CrossFitted(g1=g1, q0=q0, q1=q1)


def fit_propensity(
    X: np.ndarray,
    T: np.ndarray,
    learner: str | tuple[Any, Any] = "linear",
    cross_fitted: bool = False,
    n_splits: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Propensity scores, in-sample by default or out-of-fold on request."""
    classifier, _ = resolve_learner(learner)
    if not cross_fitted:
        model = clone(classifier).fit(X, T)
        return clip_propensity(model.predict_proba(X)[:, 1])

    g1 = np.zeros(len(T))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, eval_idx in splitter.split(X, T):
        model = clone(classifier).fit(X[train_idx], T[train_idx])
        g1[eval_idx] = clip_propensity(model.predict_proba(X[eval_idx])[:, 1])
    return g1


def influence_ci(psi: np.ndarray, estimate: float, alpha: float = 0.05) -> dict[str, float]:
    """Wald interval from an influence-function sample."""
    from scipy import stats

    n = len(psi)
    se = float(np.sqrt(np.var(psi, ddof=1) / n))
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "se": se,
        "ci_low": estimate - z * se,
        "ci_high": estimate + z * se,
    }


def check_positivity(
    g1: np.ndarray,
    eps: float = EPS,
    extreme: float = 0.05,
    max_extreme: float = 0.50,
    raise_on_violation: bool = False,
) -> dict[str, float]:
    """Report how far the propensity distribution is from supporting both arms.

    Two quantities, because they catch different failures:

    ``share_extreme`` is the fraction outside ``[extreme, 1 - extreme]``, the
    conventional overlap check. ``share_at_bound`` is the fraction pinned
    exactly to the clipping bound, where the estimator is computing from the
    bound rather than from data.

    Calibration, measured on ``simulate_cohort``: ``share_extreme`` runs 0.00 at
    ``confound_strength=0.5`` to 0.48 at 4.0, so the default ``max_extreme`` of
    0.50 flags genuine breakdown rather than ordinary strong confounding. A
    flexible learner on a deterministic treatment produces ``share_extreme``
    above 0.9 while leaving ``share_at_bound`` near zero, which is why the
    bound-share alone is not a sufficient check.
    """
    at_low = float(np.mean(g1 <= eps * 1.001))
    at_high = float(np.mean(g1 >= 1 - eps * 1.001))
    share_extreme = float(np.mean((g1 < extreme) | (g1 > 1 - extreme)))
    report = {
        "share_extreme": share_extreme,
        "share_at_bound": at_low + at_high,
        "share_at_lower_bound": at_low,
        "share_at_upper_bound": at_high,
        "violates": bool(share_extreme > max_extreme),
    }
    if raise_on_violation and report["violates"]:
        raise ValueError(
            f"positivity violation: {share_extreme:.1%} of units have an estimated "
            f"propensity outside [{extreme}, {1 - extreme}]. For those units one "
            "of the two treatments is essentially never observed, so an estimate "
            "of the full-cohort effect would be extrapolation. Restrict to the "
            "region of common support, or use overlap_weight_estimate, which "
            "targets a population where both treatments occur."
        )
    return report
