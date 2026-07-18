"""
orchestration_evaluation/baselines/federated_avg.py

Baseline 2: Federated averaging.

Each operator fits its own local Weibull MLE independently (same as
local_only.py), then the fleet-wide estimate is just the plain average
of the 3 local (beta, eta) pairs. No secure aggregation of sufficient
statistics, no iteration across operators, no MPC.

This is the standard "FedAvg"-style baseline: cheap, no privacy
machinery needed beyond each operator revealing its own final fitted
parameters (not raw data) -- but statistically weaker than pooling
sufficient statistics directly, since it's an average of point
estimates rather than a joint MLE fit.
"""

from __future__ import annotations

from orchestration_evaluation.baselines.local_only import run as run_local_only


def run(verbose: bool = True) -> tuple[float, float]:
    local_results = run_local_only(verbose=False)

    betas = [beta for beta, eta, converged in local_results.values()]
    etas = [eta for beta, eta, converged in local_results.values()]

    beta_avg = sum(betas) / len(betas)
    eta_avg = sum(etas) / len(etas)

    if verbose:
        for name, (beta, eta, converged) in local_results.items():
            print(f"Operator_{name.upper()}: beta={beta:.6f} eta={eta:.6f}")
        print()
        print(f"FEDERATED AVERAGE: beta={beta_avg:.6f} eta={eta_avg:.6f}")

    return beta_avg, eta_avg


if __name__ == "__main__":
    beta_avg, eta_avg = run()
    print()
    print("(compare to fleet-wide MPC result: beta=16.011445 eta=9771.684924)")