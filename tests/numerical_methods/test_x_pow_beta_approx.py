"""
test_x_pow_beta_approx.py

Validates the composite x^beta approximation (exp(beta*ln(x))) against
np.power(x, beta), over the real domain: x in [0.8813, 1.1485],
beta in [0.5, 30.0] (padded manifest range).
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.approximations.ln_approx import fit_ln_approx
from numerical_methods.approximations.exp_approx import fit_exp_approx
from numerical_methods.approximations.x_pow_beta_approx import x_pow_beta_approx

if __name__ == "__main__":
    ln_coeffs = fit_ln_approx()
    exp_coeffs = fit_exp_approx()

    x_test = np.linspace(0.8813, 1.1485, 500)
    beta_test = np.linspace(0.5, 30.0, 500)

    X, B = np.meshgrid(x_test, beta_test)

    y_exact = np.power(X, B)
    y_approx = x_pow_beta_approx(X, B, ln_coeffs, exp_coeffs)

    abs_err = np.abs(y_exact - y_approx)
    rel_err = abs_err / np.abs(y_exact)

    worst_idx = np.unravel_index(np.argmax(abs_err), abs_err.shape)
    worst_rel_idx = np.unravel_index(np.argmax(rel_err), rel_err.shape)

    print(f"x^beta approximation validation over x in [0.8813, 1.1485], beta in [0.5, 30.0]:")
    print(f"  max absolute error: {abs_err.max():.3e}  (at x={X[worst_idx]:.4f}, beta={B[worst_idx]:.2f})")
    print(f"  mean absolute error: {abs_err.mean():.3e}")
    print(f"  max relative error: {rel_err.max():.3e}  (at x={X[worst_rel_idx]:.4f}, beta={B[worst_rel_idx]:.2f})")