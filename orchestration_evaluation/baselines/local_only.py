"""
orchestration_evaluation/baselines/local_only.py

Baseline 1: Local-only estimation.

Each operator fits its OWN Weibull MLE independently, using only its own
data -- no aggregation, no collaboration, no MPC. This is the "do nothing"
baseline: what each operator gets if it never collaborates with anyone.

Expected to be noticeably less accurate / higher-variance than the
fleet-wide MPC result (16.011445, 9771.684924), since each operator only
has n=20 observations vs the pooled n=60. That accuracy gap IS the point
of this baseline -- it's what VRATA is meant to improve on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize

DATA_DIR = Path("data/processed")
OPERATORS = ["a", "b", "c"]


def neg_log_lik(params: np.ndarray, T: np.ndarray, delta: np.ndarray) -> float:
    beta, eta = params
    if beta <= 0 or eta <= 0:
        return 1e10
    ll = 0.0
    for t, d in zip(T, delta):
        if d == 1:
            ll += np.log(beta / eta) + (beta - 1) * np.log(t / eta) - (t / eta) ** beta
        else:
            ll += -((t / eta) ** beta)
    return -ll


def fit_local(T: np.ndarray, delta: np.ndarray) -> tuple[float, float, bool]:
    res = minimize(neg_log_lik, x0=[1.0, T.mean()], args=(T, delta), method="Nelder-Mead")
    beta, eta = res.x
    return beta, eta, res.success


def run(verbose: bool = True) -> dict[str, tuple[float, float, bool]]:
    results = {}
    for name in OPERATORS:
        df = pd.read_parquet(DATA_DIR / f"operator_{name}_survival.parquet")
        T = df["T"].to_numpy()
        delta = df["delta"].to_numpy()
        beta, eta, converged = fit_local(T, delta)
        results[name] = (beta, eta, converged)
        if verbose:
            print(f"Operator_{name.upper()}: beta={beta:.6f} eta={eta:.6f} converged={converged}")
    return results


if __name__ == "__main__":
    results = run()
    print()
    print("(compare each of these to the fleet-wide MPC result: beta=16.011445 eta=9771.684924)")