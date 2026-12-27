"""Real implementations of IPTW, AIPW, and cross-fitted TMLE estimators for
the average treatment effect (ATE) on observational data.

All three estimators use the same nuisance-model building blocks:
  - a propensity model: P(T=1 | X)   (LogisticRegression)
  - an outcome model:   E[Y | T, X]  (LinearRegression, fit on each arm)

TMLE and AIPW both use K-fold cross-fitting (nuisance models are fit on
held-out folds) to avoid regularization/overfitting bias, per standard
practice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import KFold

EPS = 1e-3


def _clip(p):
    return np.clip(p, EPS, 1 - EPS)


def _fit_nuisance_fold(X_train, T_train, Y_train, X_eval):
    """Fit propensity + per-arm outcome models on train, predict on eval."""
    prop_model = LogisticRegression(max_iter=1000)
    prop_model.fit(X_train, T_train)
    g1 = _clip(prop_model.predict_proba(X_eval)[:, 1])

    treated_mask = T_train == 1
    control_mask = T_train == 0

    m1 = LinearRegression().fit(X_train[treated_mask], Y_train[treated_mask])
    m0 = LinearRegression().fit(X_train[control_mask], Y_train[control_mask])

    q1 = m1.predict(X_eval)
    q0 = m0.predict(X_eval)
    return g1, q0, q1


def _cross_fit(X, T, Y, n_splits=5, seed=0):
    """Returns out-of-fold propensity g1, and outcome predictions q0, q1 for
    every observation, each predicted by a model trained on the OTHER folds."""
    n = len(Y)
    g1 = np.zeros(n)
    q0 = np.zeros(n)
    q1 = np.zeros(n)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, eval_idx in kf.split(X):
        g1_f, q0_f, q1_f = _fit_nuisance_fold(
            X[train_idx], T[train_idx], Y[train_idx], X[eval_idx]
        )
        g1[eval_idx] = g1_f
        q0[eval_idx] = q0_f
        q1[eval_idx] = q1_f
    return g1, q0, q1


def ipw_estimate(df: pd.DataFrame, covariates: list[str], treatment="treatment", outcome="outcome") -> dict:
    """Inverse probability of treatment weighting (Horvitz-Thompson ATE)."""
    X = df[covariates].values
    T = df[treatment].values
    Y = df[outcome].values
    n = len(Y)

    prop_model = LogisticRegression(max_iter=1000)
    prop_model.fit(X, T)
    g1 = _clip(prop_model.predict_proba(X)[:, 1])

    w1 = T / g1
    w0 = (1 - T) / (1 - g1)
    ate = np.mean(w1 * Y) - np.mean(w0 * Y)

    # Analytic variance of the IPW ATE (sandwich-style), for a 95% CI.
    psi = w1 * Y - w0 * Y - ate
    var = np.var(psi, ddof=1) / n
    se = np.sqrt(var)
    ci_low, ci_high = ate - 1.96 * se, ate + 1.96 * se
    return {"ate": ate, "se": se, "ci_low": ci_low, "ci_high": ci_high, "method": "IPTW"}


def aipw_estimate(df: pd.DataFrame, covariates: list[str], treatment="treatment", outcome="outcome",
                   n_splits=5, seed=0) -> dict:
    """Augmented inverse propensity weighting (doubly robust), cross-fitted."""
    X = df[covariates].values
    T = df[treatment].values
    Y = df[outcome].values
    n = len(Y)

    g1, q0, q1 = _cross_fit(X, T, Y, n_splits=n_splits, seed=seed)

    psi = (q1 - q0) + T * (Y - q1) / g1 - (1 - T) * (Y - q0) / (1 - g1)
    ate = np.mean(psi)
    se = np.sqrt(np.var(psi, ddof=1) / n)
    ci_low, ci_high = ate - 1.96 * se, ate + 1.96 * se
    return {"ate": ate, "se": se, "ci_low": ci_low, "ci_high": ci_high, "method": "AIPW"}


def tmle_estimate(df: pd.DataFrame, covariates: list[str], treatment="treatment", outcome="outcome",
                   n_splits=5, seed=0) -> dict:
    """Cross-fitted Targeted Maximum Likelihood Estimation for the ATE.

    Initial outcome regressions q0, q1 (out-of-fold) are fit as in AIPW, then
    a 1-dimensional logistic "targeting" fluctuation is fit using the
    clever covariate H = T/g1 - (1-T)/(1-g1), on the logit scale, to debias
    the initial outcome model toward the true outcome mechanism.
    """
    X = df[covariates].values
    T = df[treatment].values
    Y = df[outcome].values
    n = len(Y)

    g1, q0, q1 = _cross_fit(X, T, Y, n_splits=n_splits, seed=seed)

    # Scale Y to [0,1] for the logistic fluctuation step (standard TMLE trick
    # for continuous bounded-range outcomes), then rescale back at the end.
    y_min, y_max = Y.min(), Y.max()
    span = (y_max - y_min) if y_max > y_min else 1.0

    def to01(v):
        return _clip((v - y_min) / span)

    def from01(v):
        return v * span + y_min

    Y01 = to01(Y)
    q0_01 = to01(q0)
    q1_01 = to01(q1)
    qA_01 = np.where(T == 1, q1_01, q0_01)

    H = T / g1 - (1 - T) / (1 - g1)

    # Logistic regression of observed Y01 on the clever covariate H, with
    # qA_01's logit as a fixed offset -> closed-form 1-parameter fluctuation.
    from scipy.optimize import minimize_scalar

    def logit(p):
        return np.log(p / (1 - p))

    def expit(x):
        return 1.0 / (1.0 + np.exp(-x))

    offset = logit(qA_01)

    def neg_loglik(eps):
        p = _clip(expit(offset + eps * H))
        return -np.mean(Y01 * np.log(p) + (1 - Y01) * np.log(1 - p))

    res = minimize_scalar(neg_loglik, bounds=(-10, 10), method="bounded")
    eps_hat = res.x

    H1 = 1.0 / g1
    H0 = -1.0 / (1 - g1)
    q1_star_01 = expit(logit(q1_01) + eps_hat * H1)
    q0_star_01 = expit(logit(q0_01) + eps_hat * H0)

    q1_star = from01(q1_star_01)
    q0_star = from01(q0_star_01)
    ate = np.mean(q1_star - q0_star)

    # Efficient-influence-function-based variance estimate.
    qA_star_01 = np.where(T == 1, q1_star_01, q0_star_01)
    eic = (H * (Y01 - qA_star_01)) * span + (q1_star - q0_star) - ate
    se = np.sqrt(np.var(eic, ddof=1) / n)
    ci_low, ci_high = ate - 1.96 * se, ate + 1.96 * se
    return {"ate": ate, "se": se, "ci_low": ci_low, "ci_high": ci_high, "method": "TMLE"}
