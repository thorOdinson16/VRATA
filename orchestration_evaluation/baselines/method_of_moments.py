"""
orchestration_evaluation/baselines/method_of_moments.py

Baseline 4: Single-round method-of-moments.

Unlike the MPC loop (driver.py) or the DP baseline, this is NOT iterative
-- one pass over the fleet-aggregated mean/variance of the (pooled)
observed data gives beta and eta directly via the Weibull
coefficient-of-variation relationship. This matches the proposal's
"single-round secure method-of-moments" comparison point (Section 3,
Research Gap): cheap, single MPC round if secured, but expected to be
LESS accurate than exact censored MLE, especially with heavy censoring
-- because this simple version ignores censoring entirely (naive MoM
has no clean closed form for right-censored data), which is exactly the
accuracy gap the proposal wants to quantify against the MLE approach.

CAVEAT: for a fair comparison you'd want a censoring-aware method-of-
moments estimator (e.g. via Kaplan-Meier moments), which is more
involved. This naive version (ignoring censoring, treating all
observations as if failures) is the standard "cheap baseline" version
and is expected to be visibly worse than driver.py's result --that gap
IS the point of this baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import gamma
from scipy.optimize import brentq

DATA_DIR = Path("data/processed")
OPERATORS = ["a", "b", "c"]


def cv_equation(beta: float, target_cv2: float) -> float:
    """
    Coefficient-of-variation-squared as a function of beta, minus the
    observed (sample) CV^2. Root of this gives the method-of-moments beta.

    CV^2(beta) = Gamma(1 + 2/beta) / Gamma(1 + 1/beta)^2 - 1
    """
    cv2 = gamma(1 + 2.0 / beta) / gamma(1 + 1.0 / beta) ** 2 - 1
    return cv2 - target_cv2


def fit_mom(T: np.ndarray) -> tuple[float, float]:
    """
    Naive method-of-moments Weibull fit. Treats ALL observations as if
    uncensored (see module docstring caveat).
    """
    mean_T = T.mean()
    var_T = T.var(ddof=1)
    target_cv2 = var_T / (mean_T ** 2)

    # Solve for beta via bisection on the CV^2 relationship.
    beta = brentq(cv_equation, 0.1, 100.0, args=(target_cv2,))
    eta = mean_T / gamma(1 + 1.0 / beta)
    return beta, eta


def run(pooled: bool = True, verbose: bool = True) -> tuple[float, float]:
    all_T = []
    for name in OPERATORS:
        df = pd.read_parquet(DATA_DIR / f"operator_{name}_survival.parquet")
        all_T.append(df["T"].to_numpy())

    T = np.concatenate(all_T)
    beta, eta = fit_mom(T)

    if verbose:
        print(f"n={len(T)} (censoring ignored -- see module docstring caveat)")
        print(f"Method-of-moments: beta={beta:.6f} eta={eta:.6f}")

    return beta, eta


if __name__ == "__main__":
    beta, eta = run()
    print()
    print("(compare to fleet-wide MPC result: beta=16.011445 eta=9771.684924)")