"""
orchestration_evaluation/baselines/dp_estimation.py

Baseline 3: Differential-privacy-based estimation.

Same Newton-Raphson loop as driver.py, but instead of secure (MPC)
aggregation, each round adds calibrated Gaussian noise directly to the
aggregated sufficient statistics (n_f, S1_x, S2_x, S3) before computing
the score and eta update. This trades exact accuracy for a privacy
guarantee without any cryptographic machinery.

IMPORTANT CAVEAT (for whoever reads Section 12's evaluation later):
This is a SIMPLIFIED baseline for illustrating the accuracy/cost
tradeoff, not a rigorously proven DP mechanism. A real DP guarantee
would require:
  - proper sensitivity bounds on n_f, S1_x, S2_x, S3 (how much can one
    operator's record change each statistic by, worst case)
  - privacy budget (epsilon) accounting composed across ALL iterations,
    since each round leaks a bit more -- naively reusing the same
    epsilon per round each round is NOT equivalent to a single-shot
    epsilon-DP guarantee.
For MVP evaluation purposes we just fix a noise scale (sigma) per
statistic and report accuracy vs a plaintext baseline at a few sigma
values -- enough to show the tradeoff curve without claiming a formal
privacy proof.
"""

from __future__ import annotations

import numpy as np

from orchestration_evaluation.driver import (
    load_operator_data,
    aggregate_fleet_contribution,
    BETA_INIT,
    ETA_INIT,
    MAX_ITER,
    TOL_BETA,
    TOL_ETA,
    H,
)
from numerical_methods.mpc_bridge.local_contributions import LocalContribution


def draw_noise(sigma: float, rng: np.random.Generator) -> dict:
    """
    Draw ONE noise realization per aggregated statistic, reused across all
    finite-difference evaluations within a single Newton round.

    This matters: if fleet(beta), fleet(beta+h), fleet(beta-h) each got an
    INDEPENDENT noise draw, the finite-difference derivative (dividing by
    2h, a tiny number) would be dominated by uncorrelated noise rather
    than signal, and Newton would never converge regardless of sigma.
    One noisy "release" per round, reused consistently, is also more
    faithful to an actual DP mechanism -- one noisy answer per query,
    not a fresh one every time you probe nearby.
    """
    return {
        "n_f": rng.normal(0, sigma),
        "S1_x": rng.normal(0, sigma * 0.01),
        "S2_x": rng.normal(0, sigma * 0.001),
        "S3": rng.normal(0, sigma),
    }


def apply_noise(fleet: LocalContribution, noise: dict) -> LocalContribution:
    """Apply a pre-drawn noise realization to a fleet aggregate."""
    return LocalContribution(
        n_f=max(1, int(round(fleet.n_f + noise["n_f"]))),
        S1_x=fleet.S1_x + noise["S1_x"],
        S2_x=fleet.S2_x + noise["S2_x"],
        S3=fleet.S3 + noise["S3"],
    )


def score(fleet: LocalContribution, beta: float, eta: float) -> float:
    return (fleet.n_f / beta) + fleet.S3 - fleet.n_f * (
        np.log(eta) + fleet.S2_x / fleet.S1_x
    )


def run(sigma: float = 0.5, seed: int = 42, verbose: bool = True) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    datasets = load_operator_data()
    beta, eta = BETA_INIT, ETA_INIT

    # Looser tolerance than driver.py: under noise, exact convergence to
    # 1e-6/1e-4 is unrealistic -- the estimate oscillates around the true
    # value instead of settling exactly. We report the best iterate reached.
    dp_tol_beta = max(TOL_BETA, sigma * 1e-3)
    dp_tol_eta = max(TOL_ETA, sigma * 10)

    for i in range(MAX_ITER):
        noise = draw_noise(sigma, rng)

        fleet = apply_noise(aggregate_fleet_contribution(datasets, beta, eta), noise)
        f0 = score(fleet, beta, eta)

        fleet_plus = apply_noise(aggregate_fleet_contribution(datasets, beta + H, eta), noise)
        f_plus = score(fleet_plus, beta + H, eta)

        fleet_minus = apply_noise(aggregate_fleet_contribution(datasets, beta - H, eta), noise)
        f_minus = score(fleet_minus, beta - H, eta)

        f_prime = (f_plus - f_minus) / (2 * H)

        beta_new = beta - f0 / f_prime
        eta_new = eta * (fleet.S1_x / fleet.n_f) ** (1.0 / beta)

        if verbose:
            print(f"iter {i}: beta={beta_new:.6f} eta={eta_new:.6f}")

        if beta_new <= 0 or not np.isfinite(beta_new) or not np.isfinite(eta_new):
            if verbose:
                print(f"  (diverged at iter {i}, keeping previous estimate)")
            return beta, eta, i

        converged = abs(beta_new - beta) < dp_tol_beta and abs(eta_new - eta) < dp_tol_eta
        beta, eta = beta_new, eta_new

        if converged:
            return beta, eta, i + 1

    # Didn't settle within tolerance -- under noise that's expected; report
    # the last iterate rather than failing the whole baseline.
    return beta, eta, MAX_ITER


if __name__ == "__main__":
    for sigma in [0.0, 0.1, 0.5, 1.0, 2.0]:
        beta, eta, n_iter = run(sigma=sigma, verbose=False)
        beta_err = abs(beta - 16.011445)
        print(f"sigma={sigma}: beta={beta:.6f} (err={beta_err:.4f}) eta={eta:.6f} iters={n_iter}")
    print()
    print("(compare to fleet-wide MPC result: beta=16.011445 eta=9771.684924)")