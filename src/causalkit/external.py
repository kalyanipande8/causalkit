"""Benchmark causalkit against DoWhy and EconML on cohorts with a known answer.

A from-scratch estimator library has one obligation before anyone should use it:
show that it agrees with the established implementations on data where the
answer is known, and say where it does not. This module runs causalkit's
estimators and the corresponding DoWhy and EconML estimators over the same
simulated cohorts and reports bias, RMSE and coverage side by side.

Both libraries are optional. If neither is installed the comparison degrades to
causalkit's own estimators with a note, rather than failing, because the package
must not require a heavy optional dependency to run its own tests.

    pip install "causalkit[benchmark]"
    python -m causalkit.external --reps 50
"""

from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd

from .estimators import aipw_estimate, ipw_estimate, tmle_estimate
from .estimators_v2 import dml_estimate, gcomputation_estimate, hajek_ipw_estimate
from .simulate import simulate_cohort

COVARIATES = [f"x{i}" for i in range(5)]


def _have(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


HAVE_DOWHY = _have("dowhy")
HAVE_ECONML = _have("econml")


# --------------------------------------------------------------------------
# External estimators, wrapped to causalkit's return shape
# --------------------------------------------------------------------------


def dowhy_backdoor_estimate(df: pd.DataFrame, covariates: list[str], **_: Any) -> dict:
    """DoWhy's propensity-score weighting via its identify/estimate API.

    DoWhy is used here the way its documentation recommends: build the model
    from a graph specification, identify the estimand, then estimate. That is
    slower than calling an estimator directly and is the point of the
    comparison, since the identification step is what DoWhy adds.
    """
    from dowhy import CausalModel

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CausalModel(
            data=df,
            treatment="treatment",
            outcome="outcome",
            common_causes=covariates,
        )
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.propensity_score_weighting",
            target_units="ate",
            method_params={"weighting_scheme": "ips_stabilized_weight"},
        )
    value = float(estimate.value)
    return {"ate": value, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
            "method": "DoWhy-PSW"}


def econml_linear_dml_estimate(df: pd.DataFrame, covariates: list[str], **_: Any) -> dict:
    """EconML's LinearDML, the reference implementation of the DML estimator."""
    from econml.dml import LinearDML
    from sklearn.linear_model import LinearRegression, LogisticRegression

    X = df[covariates].to_numpy(dtype=float)
    T = df["treatment"].to_numpy()
    Y = df["outcome"].to_numpy(dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = LinearDML(
            model_y=LinearRegression(),
            model_t=LogisticRegression(max_iter=1000),
            discrete_treatment=True,
            cv=5,
            random_state=0,
        )
        est.fit(Y, T, X=None, W=X)
        ate = float(est.ate())
        lo, hi = est.ate_interval(alpha=0.05)
    return {
        "ate": ate,
        "se": np.nan,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "method": "EconML-LinearDML",
    }


def econml_dr_estimate(df: pd.DataFrame, covariates: list[str], **_: Any) -> dict:
    """EconML's LinearDRLearner, the doubly robust counterpart to AIPW."""
    from econml.dr import LinearDRLearner
    from sklearn.linear_model import LinearRegression, LogisticRegression

    X = df[covariates].to_numpy(dtype=float)
    T = df["treatment"].to_numpy()
    Y = df["outcome"].to_numpy(dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = LinearDRLearner(
            model_propensity=LogisticRegression(max_iter=1000),
            model_regression=LinearRegression(),
            cv=5,
            random_state=0,
        )
        est.fit(Y, T, X=None, W=X)
        ate = float(est.ate(T0=0, T1=1))
        lo, hi = est.ate_interval(T0=0, T1=1, alpha=0.05)
    return {
        "ate": ate,
        "se": np.nan,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "method": "EconML-LinearDR",
    }


def available_estimators() -> dict[str, Callable[..., dict]]:
    """causalkit's estimators plus whichever external ones are installed."""
    estimators: dict[str, Callable[..., dict]] = {
        "causalkit IPTW (Horvitz-Thompson)": ipw_estimate,
        "causalkit IPTW (Hajek)": hajek_ipw_estimate,
        "causalkit AIPW": aipw_estimate,
        "causalkit TMLE": tmle_estimate,
        "causalkit DML-PLR": dml_estimate,
        "causalkit G-computation": gcomputation_estimate,
    }
    if HAVE_DOWHY:
        estimators["DoWhy PSW (stabilised)"] = dowhy_backdoor_estimate
    if HAVE_ECONML:
        estimators["EconML LinearDML"] = econml_linear_dml_estimate
        estimators["EconML LinearDR"] = econml_dr_estimate
    return estimators


def run_external_benchmark(
    n_reps: int = 25,
    n: int = 2000,
    confound_strength: float = 1.5,
    true_ate: float = 2.0,
    base_seed: int = 5000,
    heterogeneity_strength: float = 0.5,
) -> pd.DataFrame:
    """Run every available estimator over the same cohorts and score them."""
    estimators = available_estimators()
    if not (HAVE_DOWHY or HAVE_ECONML):
        warnings.warn(
            "Neither DoWhy nor EconML is installed; this runs causalkit against "
            "itself only. Install with: pip install 'causalkit[benchmark]'",
            stacklevel=2,
        )

    records: dict[str, list[tuple[float, bool]]] = {name: [] for name in estimators}
    failures: dict[str, int] = {name: 0 for name in estimators}

    for rep in range(n_reps):
        df = simulate_cohort(
            n=n,
            true_ate=true_ate,
            confound_strength=confound_strength,
            heterogeneity_strength=heterogeneity_strength,
            seed=base_seed + rep,
        )
        for name, fn in estimators.items():
            try:
                result = fn(df, COVARIATES)
            except Exception:  # noqa: BLE001 — a failing estimator is reported, not fatal
                failures[name] += 1
                continue
            covered = bool(
                np.isfinite(result.get("ci_low", np.nan))
                and result["ci_low"] <= true_ate <= result["ci_high"]
            )
            records[name].append((result["ate"], covered))

    rows = []
    for name, values in records.items():
        if not values:
            rows.append({"estimator": name, "n_successful": 0, "failures": failures[name]})
            continue
        estimates = np.array([v[0] for v in values])
        covered = np.array([v[1] for v in values])
        rows.append(
            {
                "estimator": name,
                "n_successful": len(values),
                "failures": failures[name],
                "mean_estimate": float(estimates.mean()),
                "bias": float(estimates.mean() - true_ate),
                "rmse": float(np.sqrt(np.mean((estimates - true_ate) ** 2))),
                "sd": float(estimates.std(ddof=1)) if len(estimates) > 1 else np.nan,
                "coverage_95": float(covered.mean()),
            }
        )
    out = pd.DataFrame(rows).sort_values("rmse", na_position="last").reset_index(drop=True)
    out.attrs["true_ate"] = true_ate
    out.attrs["n"] = n
    out.attrs["confound_strength"] = confound_strength
    out.attrs["n_reps"] = n_reps
    return out


def main() -> None:
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--confound-strength", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=Path("results/external_benchmark.csv"))
    args = ap.parse_args()

    print(f"DoWhy installed: {HAVE_DOWHY}   EconML installed: {HAVE_ECONML}")
    table = run_external_benchmark(
        n_reps=args.reps, n=args.n, confound_strength=args.confound_strength
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(
        f"\nTrue ATE 2.0, n={args.n}, confound_strength={args.confound_strength}, "
        f"{args.reps} replicates\n"
    )
    print(table.round(4).to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
