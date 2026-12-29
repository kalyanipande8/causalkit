"""causalkit: validate treatment-effect estimates on observational data.

Cross-fitted TMLE, AIPW, IPTW, DML, overlap weights, g-computation and
propensity score matching, with overlap and negative-control diagnostics and a
benchmark that scores every estimator against a known true effect.
"""

from .estimators import aipw_estimate, ipw_estimate, tmle_estimate
from .estimators_v2 import (
    bootstrap_ci,
    dml_estimate,
    gcomputation_estimate,
    hajek_ipw_estimate,
    overlap_weight_estimate,
    psm_estimate,
)
from .diagnostics import negative_control_diagnostic, overlap_diagnostic
from .nuisance import LEARNERS, check_positivity, cross_fit, fit_propensity, resolve_learner
from .simulate import simulate_binary_outcome_cohort, simulate_cohort

__all__ = [
    # estimators
    "ipw_estimate",
    "hajek_ipw_estimate",
    "aipw_estimate",
    "tmle_estimate",
    "dml_estimate",
    "gcomputation_estimate",
    "overlap_weight_estimate",
    "psm_estimate",
    "bootstrap_ci",
    # diagnostics
    "overlap_diagnostic",
    "negative_control_diagnostic",
    # simulation
    "simulate_cohort",
    "simulate_binary_outcome_cohort",
    # nuisance machinery
    "check_positivity",
    "cross_fit",
    "fit_propensity",
    "resolve_learner",
    "LEARNERS",
]

__version__ = "0.2.0"
