"""
test_S1_S2_isolation.py

Isolates whether S1 or S2 (or both) carry the constant offset seen in
test_score_function_approx_shape.py. Compares exact vs approximated S1/S2
directly, at a single beta, to localize the bug before further guessing.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.approximations.ln_approx import fit_ln_approx
from numerical_methods.approximations.exp_approx import fit_exp_approx
from numerical_methods.approximations.x_pow_beta_approx import x_pow_beta_approx
from numerical_methods.approximations.ln_approx import ln_approx

if __name__ == "__main__":
    ln_coeffs = fit_ln_approx()
    exp_coeffs = fit_exp_approx()

    df = pd.read_parquet("data/processed/operator_a_survival.parquet")
    failure_times = df.loc[df["delta"] == 1, "T"].to_numpy()
    censored_times = df.loc[df["delta"] == 0, "T"].to_numpy()
    eta = 9755.4499
    beta = 12.73

    all_times = np.concatenate([failure_times, censored_times])
    x = all_times / eta

    print(f"x range: [{x.min():.4f}, {x.max():.4f}]")

    x_beta_exact = np.power(x, beta)
    x_beta_approx = x_pow_beta_approx(x, beta, ln_coeffs, exp_coeffs)

    log_x_exact = np.log(x)
    log_x_approx = ln_approx(x, ln_coeffs)

    S1_exact = float(np.sum(x_beta_exact))
    S1_approx = float(np.sum(x_beta_approx))

    S2_exact = float(np.sum(x_beta_exact * log_x_exact))
    S2_approx = float(np.sum(x_beta_approx * log_x_approx))

    print(f"\nS1_exact  = {S1_exact:.6f}")
    print(f"S1_approx = {S1_approx:.6f}")
    print(f"S1 diff   = {S1_exact - S1_approx:.6f}")

    print(f"\nS2_exact  = {S2_exact:.6f}")
    print(f"S2_approx = {S2_approx:.6f}")
    print(f"S2 diff   = {S2_exact - S2_approx:.6f}")

    print(f"\nn_f * (S2_exact/S1_exact)   = {13 * (S2_exact/S1_exact):.6f}")
    print(f"n_f * (S2_approx/S1_approx) = {13 * (S2_approx/S1_approx):.6f}")