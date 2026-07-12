"""
test_score_function_approx_shape.py

Re-verifies the corrected compute_score_function_approx (x=t/eta
reformulation) against the exact compute_score_function, across the
full beta range Newton-Raphson traverses. The previous version of this
test exposed a constant 119.4 offset caused by an incorrect formula
(not an approximation error) -- this run confirms the fix.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.solver.score_function import compute_score_function
from numerical_methods.approximations.ln_approx import fit_ln_approx
from numerical_methods.approximations.exp_approx import fit_exp_approx
from numerical_methods.mpc_bridge.score_function_approx import compute_score_function_approx

if __name__ == "__main__":
    ln_coeffs = fit_ln_approx()
    exp_coeffs = fit_exp_approx()

    df = pd.read_parquet("data/processed/operator_a_survival.parquet")
    failure_times = df.loc[df["delta"] == 1, "T"].to_numpy()
    censored_times = df.loc[df["delta"] == 0, "T"].to_numpy()
    eta = 9755.4499

    print(f"{'beta':>8} {'f_exact':>14} {'f_approx':>14} {'abs_diff':>12}")
    for beta in [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.0, 12.73, 14.0, 16.0, 20.0]:
        f_exact, _ = compute_score_function(beta, failure_times, censored_times)
        f_approx, _ = compute_score_function_approx(beta, failure_times, censored_times, eta, ln_coeffs, exp_coeffs)
        print(f"{beta:>8.2f} {f_exact:>14.4f} {f_approx:>14.4f} {abs(f_exact - f_approx):>12.6f}")