"""
test_exp_approx_standalone.py

Validates exp_approx.py in isolation (not composed with ln_approx),
to determine whether Step 4's failure is from exp_approx itself or
from error amplification through composition with ln_approx.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.approximations.exp_approx import fit_exp_approx, exp_approx, EXP_APPROX_DOMAIN

if __name__ == "__main__":
    coeffs = fit_exp_approx()

    z_test = np.linspace(EXP_APPROX_DOMAIN[0], EXP_APPROX_DOMAIN[1], 100000)
    y_exact = np.exp(z_test)
    y_approx = exp_approx(z_test, coeffs)

    abs_err = np.abs(y_exact - y_approx)
    rel_err = abs_err / np.abs(y_exact)

    worst_idx = np.argmax(abs_err)
    worst_rel_idx = np.argmax(rel_err)

    print(f"exp() standalone validation over domain {EXP_APPROX_DOMAIN}:")
    print(f"  max absolute error: {abs_err.max():.3e}  (at z={z_test[worst_idx]:.4f}, exact={y_exact[worst_idx]:.4f})")
    print(f"  max relative error: {rel_err.max():.3e}  (at z={z_test[worst_rel_idx]:.4f})")