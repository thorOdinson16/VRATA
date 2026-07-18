"""
orchestration_evaluation/driver_mpc.py

Phase 3: same orchestration loop as driver.py, but aggregation goes
through real MP-SPDZ (via mpc_adapter.RealMPCAggregator) instead of
plaintext aggregate_contributions().

Validated (2026-07-17): converges to beta=16.011091, eta=9771.683954
in 9 iterations, 2.19s -- vs driver.py's plaintext beta=16.011445,
eta=9771.684899. Error ~0.002%, fully explained by sfix quantization.

REQUIRES: an installed and built MP-SPDZ at mpc_infrastructure.config.
settings.MP_SPDZ_ROOT (default ~/MP-SPDZ), with the mascot protocol
built (Scripts/mascot.sh must exist).
"""

from __future__ import annotations

import time
import numpy as np

from orchestration_evaluation.driver import (
    load_operator_data,
    BETA_INIT,
    ETA_INIT,
    MAX_ITER,
    TOL_ETA,
)
from orchestration_evaluation.mpc_adapter import RealMPCAggregator
from numerical_methods.mpc_bridge.local_contributions import compute_local_contribution

# NOTE: deliberately NOT using driver.py's H=1e-5. MP-SPDZ's sfix has
# ~1e-5 fixed-point quantization noise (confirmed empirically: S2_x
# came back 0.476013 vs true 0.476000). A finite-difference step the
# same size as that noise floor makes the derivative estimate
# dominated by quantization error rather than signal -- this caused
# real divergence (beta went negative around iteration 48) before this
# fix. H_MPC is 3 orders of magnitude above the noise floor.
H_MPC = 1e-2

# Similarly, driver.py's TOL_BETA=1e-6 is unrealistic once sfix
# quantization is in the loop -- beta settles into oscillating between
# two adjacent fixed-point levels (observed: 16.011091 / 16.011117, a
# gap of ~2.6e-5) and will never satisfy a 1e-6 tolerance. Loosen to
# match the observed noise floor, with headroom.
TOL_BETA_MPC = 1e-4
TOL_ETA_MPC = TOL_ETA


def score(fleet, beta: float, eta: float) -> float:
    return (fleet.n_f / beta) + fleet.S3 - fleet.n_f * (
        np.log(eta) + fleet.S2_x / fleet.S1_x
    )


def run(verbose: bool = True) -> dict:
    """
    Run the MPC-backed Newton-Raphson loop to convergence.

    Returns a dict with beta, eta, n_iter, elapsed_seconds,
    mpc_calls, total_data_sent_mb -- enough for the evaluation harness
    to report accuracy, runtime, and communication cost in one place.
    """
    datasets = load_operator_data()
    aggregator = RealMPCAggregator()  # compiles once here

    beta, eta = BETA_INIT, ETA_INIT
    start = time.time()

    for i in range(MAX_ITER):
        contribs = [compute_local_contribution(t, e, beta, eta) for t, e in datasets]
        fleet = aggregator.aggregate(contribs)
        f0 = score(fleet, beta, eta)

        contribs_plus = [compute_local_contribution(t, e, beta + H_MPC, eta) for t, e in datasets]
        fleet_plus = aggregator.aggregate(contribs_plus)
        f_plus = score(fleet_plus, beta + H_MPC, eta)

        contribs_minus = [compute_local_contribution(t, e, beta - H_MPC, eta) for t, e in datasets]
        fleet_minus = aggregator.aggregate(contribs_minus)
        f_minus = score(fleet_minus, beta - H_MPC, eta)

        f_prime = (f_plus - f_minus) / (2 * H_MPC)

        beta_new = beta - f0 / f_prime
        eta_new = eta * (fleet.S1_x / fleet.n_f) ** (1.0 / beta)

        if verbose:
            print(f"iter {i}: beta={beta_new:.6f} eta={eta_new:.6f}")

        converged = abs(beta_new - beta) < TOL_BETA_MPC and abs(eta_new - eta) < TOL_ETA_MPC
        beta, eta = beta_new, eta_new

        if converged:
            elapsed = time.time() - start
            return {
                "beta": beta,
                "eta": eta,
                "n_iter": i + 1,
                "elapsed_seconds": elapsed,
                "mpc_calls": aggregator.call_count,
                "total_data_sent_mb": aggregator.total_data_sent_mb,
            }

    raise RuntimeError(f"Did not converge within {MAX_ITER} iterations")


if __name__ == "__main__":
    result = run()
    print()
    print(
        f"FINAL: beta={result['beta']:.6f} eta={result['eta']:.6f} "
        f"(converged in {result['n_iter']} iterations, {result['elapsed_seconds']:.2f}s, "
        f"{result['mpc_calls']} MPC calls, {result['total_data_sent_mb']:.4f} MB total)"
    )
    print("(compare to driver.py's plaintext result: beta=16.011445 eta=9771.684899)")