"""
test_newton_raphson_with_approximation.py

Step 5 acceptance test: runs the full Newton-Raphson solver using the
approximated ln(x)/x^beta (score_function_approx.py) instead of exact
numpy math, and compares the converged beta/eta against the existing
validated centralized result in ground_truth_manifest.json.

This is the number that answers: "how much accuracy does the MPC
approximation cost us, end to end?"
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.approximations.ln_approx import fit_ln_approx
from numerical_methods.approximations.exp_approx import fit_exp_approx
from numerical_methods.mpc_bridge.score_function_approx import compute_score_function_approx

MAX_RELATIVE_ERROR = 0.001


def newton_raphson_beta_approx(failure_times, censored_times, eta, ln_coeffs, exp_coeffs,
                                beta_init=1.0, tol=1e-6, max_iter=50, h=1e-2, verbose=False):
    beta = beta_init

    for i in range(max_iter):
        f_beta, _ = compute_score_function_approx(beta, failure_times, censored_times, eta, ln_coeffs, exp_coeffs)
        f_plus, _ = compute_score_function_approx(beta + h, failure_times, censored_times, eta, ln_coeffs, exp_coeffs)
        f_minus, _ = compute_score_function_approx(beta - h, failure_times, censored_times, eta, ln_coeffs, exp_coeffs)
        f_prime = (f_plus - f_minus) / (2 * h)

        if verbose:
            print(f"    iter {i}: beta={beta:.4f}  f={f_beta:.4f}  f'={f_prime:.4f}")

        beta_new = beta - f_beta / f_prime
        if abs(beta_new - beta) < tol:
            return beta_new, i + 1
        beta = beta_new
        if beta <= 0:
            raise ValueError(f"diverged: beta non-positive at iteration {i}")

    raise RuntimeError(f"did not converge within {max_iter} iterations")


if __name__ == "__main__":
    ln_coeffs = fit_ln_approx()
    exp_coeffs = fit_exp_approx()

    ground_truth = {
        "Operator_A": {"beta": 12.72728846, "eta": 9755.4499, "file": "data/processed/operator_a_survival.parquet"},
        "Operator_B": {"beta": 24.7582534, "eta": 9625.1445, "file": "data/processed/operator_b_survival.parquet"},
        "Operator_C": {"beta": 17.68554532, "eta": 9851.5676, "file": "data/processed/operator_c_survival.parquet"},
    }

    print(f"{'Operator':<12} {'beta_exact':>12} {'beta_approx':>12} {'rel_err':>10} {'status':>8}")
    print("-" * 60)

    for op, gt in ground_truth.items():
        df = pd.read_parquet(gt["file"])
        failure_times = df.loc[df["delta"] == 1, "T"].to_numpy()
        censored_times = df.loc[df["delta"] == 0, "T"].to_numpy()

        print(f"\n{op}:")
        beta_approx, n_iter = newton_raphson_beta_approx(
            failure_times, censored_times, gt["eta"], ln_coeffs, exp_coeffs, verbose=True
        )

        rel_err = abs(beta_approx - gt["beta"]) / gt["beta"]
        status = "OK" if rel_err < MAX_RELATIVE_ERROR else "FAIL"

        print(f"{op:<12} {gt['beta']:>12.6f} {beta_approx:>12.6f} {rel_err:>10.2e} {status:>8}")