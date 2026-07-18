"""
orchestration_evaluation/driver.py

Phase 1: plaintext orchestration loop for fleet-wide Weibull MLE.

Runs the Newton-Raphson loop using:
  - Person 3's compute_local_contribution() per operator per iteration
  - a PLAINTEXT aggregator (aggregate_contributions) standing in for
    Person 2's real MPC aggregator (SecureAggregator)

Score function uses the eta-normalized formulation matching
compute_local_contribution()'s S1_x/S2_x (see score_function_approx.py's
derivation): f(beta) = n_f/beta + S3 - n_f*(ln(eta) + S2_x/S1_x)

NOTE: this is deliberately NOT using score_function_aggregated.py's
formula -- that one expects raw-t-based S1/S2 with no ln(eta) term,
and is NOT compatible with compute_local_contribution()'s output.
Mixing the two silently produces a wrong (but plausible-looking) beta.

Validated (2026-07-16) against an independently-computed centralized
MLE over all 3 operators pooled:
    beta = 16.011445, eta = 9771.684924
Converges to beta=16.011445, eta=9771.684899 in 8 iterations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from numerical_methods.mpc_bridge.local_contributions import (
    compute_local_contribution,
    aggregate_contributions,
    LocalContribution,
)

DATA_DIR = Path("data/processed")
OPERATORS = ["a", "b", "c"]

BETA_INIT = 1.0
ETA_INIT = 9205.7333
MAX_ITER = 50
TOL_BETA = 1e-6
TOL_ETA = 1e-4
H = 1e-5


def load_operator_data() -> list[tuple[np.ndarray, np.ndarray]]:
    """Load (time, event) arrays for each operator from Person 1's parquet output."""
    datasets = []
    for name in OPERATORS:
        df = pd.read_parquet(DATA_DIR / f"operator_{name}_survival.parquet")
        datasets.append((df["T"].to_numpy(), df["delta"].to_numpy()))
    return datasets


def aggregate_fleet_contribution(
    datasets: list[tuple[np.ndarray, np.ndarray]],
    beta: float,
    eta: float,
) -> LocalContribution:
    """
    Compute each operator's local contribution and combine into a fleet-wide sum.

    This is the ONLY function that needs to change for Phase 3 --
    swap aggregate_contributions() for mpc_infrastructure.bridge.aggregator.
    SecureAggregator.aggregate() once Person 2's known bugs are fixed.
    """
    contributions = [
        compute_local_contribution(time, event, beta, eta)
        for time, event in datasets
    ]
    return aggregate_contributions(contributions)


def score(fleet: LocalContribution, beta: float, eta: float) -> float:
    """Censored-Weibull score function, eta-normalized (x = t/eta) form."""
    return (fleet.n_f / beta) + fleet.S3 - fleet.n_f * (
        np.log(eta) + fleet.S2_x / fleet.S1_x
    )


def newton_step(
    datasets: list[tuple[np.ndarray, np.ndarray]],
    beta: float,
    eta: float,
) -> tuple[float, float, LocalContribution]:
    """One Newton-Raphson step. Returns (beta_new, eta_new, fleet_at_current_point)."""
    fleet = aggregate_fleet_contribution(datasets, beta, eta)
    f0 = score(fleet, beta, eta)

    fleet_plus = aggregate_fleet_contribution(datasets, beta + H, eta)
    f_plus = score(fleet_plus, beta + H, eta)

    fleet_minus = aggregate_fleet_contribution(datasets, beta - H, eta)
    f_minus = score(fleet_minus, beta - H, eta)

    f_prime = (f_plus - f_minus) / (2 * H)

    beta_new = beta - f0 / f_prime
    eta_new = eta * (fleet.S1_x / fleet.n_f) ** (1.0 / beta)

    return beta_new, eta_new, fleet


def run(verbose: bool = True) -> tuple[float, float, int]:
    """Run the full Newton-Raphson loop to convergence. Returns (beta, eta, n_iterations)."""
    datasets = load_operator_data()
    beta, eta = BETA_INIT, ETA_INIT

    for i in range(MAX_ITER):
        beta_new, eta_new, fleet = newton_step(datasets, beta, eta)

        if verbose:
            print(f"iter {i}: beta={beta_new:.6f} eta={eta_new:.6f} n_f={fleet.n_f}")

        converged = abs(beta_new - beta) < TOL_BETA and abs(eta_new - eta) < TOL_ETA
        beta, eta = beta_new, eta_new

        if converged:
            return beta, eta, i + 1

    raise RuntimeError(f"Did not converge within {MAX_ITER} iterations")


if __name__ == "__main__":
    beta, eta, n_iter = run()
    print()
    print(f"FINAL: beta={beta:.6f} eta={eta:.6f} (converged in {n_iter} iterations)")
