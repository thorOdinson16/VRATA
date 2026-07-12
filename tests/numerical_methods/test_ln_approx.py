"""
test_ln_approx.py

Validates ln_approx.py against np.log() over:
1. The exact domain observed in real operator data (Step 3 acceptance test)
2. A padded margin around it (robustness check)

Reports max absolute error and where in the domain it occurs. Relative
error is not used as the primary metric here because ln(x) crosses zero
at x=1, which sits inside this domain -- relative error is undefined/
unstable near that crossing regardless of approximation quality.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.approximations.ln_approx import fit_ln_approx, ln_approx, LN_APPROX_DOMAIN

if __name__ == "__main__":
    coeffs = fit_ln_approx()
    print(f"Fitted coefficients (degree {len(coeffs)-1}, highest first):")
    print(f"  {coeffs}")
    print()

    # Real observed domain from check_ln_domain.py
    real_domain = (0.8813, 1.1485)
    x_test = np.linspace(real_domain[0], real_domain[1], 100000)

    y_exact = np.log(x_test)
    y_approx = ln_approx(x_test, coeffs)

    abs_err = np.abs(y_exact - y_approx)
    worst_idx = np.argmax(abs_err)

    print(f"Validation over real observed domain {real_domain}:")
    print(f"  max absolute error: {abs_err.max():.3e}  (at x={x_test[worst_idx]:.4f})")
    print(f"  mean absolute error: {abs_err.mean():.3e}")

    # Relative error only where |ln(x)| is not near zero (x outside [0.99, 1.01])
    safe_mask = np.abs(x_test - 1.0) > 0.01
    rel_err_safe = abs_err[safe_mask] / np.abs(y_exact[safe_mask])
    print(f"  max relative error (excluding |x-1|<0.01 neighborhood): {rel_err_safe.max():.3e}")
    print()

    # Padded domain (fit domain itself)
    x_pad = np.linspace(LN_APPROX_DOMAIN[0], LN_APPROX_DOMAIN[1], 100000)
    y_exact_pad = np.log(x_pad)
    y_approx_pad = ln_approx(x_pad, coeffs)
    abs_err_pad = np.abs(y_exact_pad - y_approx_pad)

    print(f"Validation over fitted domain {LN_APPROX_DOMAIN}:")
    print(f"  max absolute error: {abs_err_pad.max():.3e}")