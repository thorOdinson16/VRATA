"""
orchestration_evaluation/driver_mpc_docker.py

Phase 4: identical Newton-Raphson loop to driver_mpc.py, with
DockerMPCAggregator (docker_mpc_adapter.py) in place of
RealMPCAggregator (mpc_adapter.py) -- i.e. the same real MASCOT
protocol, but the three parties are network-separated containers
instead of three subprocesses sharing one machine's Player-Data/
folder. See docker_mpc_adapter.py's module docstring for what that
buys you and docker/README.md for the full Phase 4 writeup.

Only line that differs from driver_mpc.py: which aggregator class gets
constructed. H_MPC/TOL_BETA_MPC are reused as-is -- same sfix
quantization floor applies regardless of how the three parties are
deployed, since it comes from MP-SPDZ's fixed-point arithmetic, not
from process/container topology.

STATUS: not yet run end-to-end -- see docker_mpc_adapter.py docstring.
Expect this to be slower per iteration than driver_mpc.py (container
startup + Docker Compose overhead per aggregate() call, on top of
MASCOT's own cost); that overhead is itself a data point worth
reporting, not just a cost to minimize.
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
from orchestration_evaluation.docker_mpc_adapter import DockerMPCAggregator
from orchestration_evaluation.driver_mpc import H_MPC, TOL_BETA_MPC
from numerical_methods.mpc_bridge.local_contributions import compute_local_contribution

TOL_ETA_MPC = TOL_ETA


def score(fleet, beta: float, eta: float) -> float:
    return (fleet.n_f / beta) + fleet.S3 - fleet.n_f * (
        np.log(eta) + fleet.S2_x / fleet.S1_x
    )


def run(verbose: bool = True) -> dict:
    """
    Same loop as driver_mpc.run(), backed by DockerMPCAggregator.
    Returns the same result dict shape so results/run_all.py can add
    this as a fifth row without changes to its comparison logic.
    """
    datasets = load_operator_data()
    aggregator = DockerMPCAggregator()  # builds the party image once here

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
    print("(compare to driver_mpc.py's single-machine result: beta=16.011091 eta=9771.683954)")