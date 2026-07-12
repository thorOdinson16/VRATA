"""
check_exp_domain.py

x^beta is computed as exp(beta * ln(x)). The exp() approximation's domain
depends on the product beta * ln(x), not on x alone. This script determines
that domain using:
  - the real x = t/eta range confirmed in check_ln_domain.py (0.8813, 1.1485)
  - the real beta range already converged in ground_truth_manifest.json
    (Operator_A: 12.73, Operator_B: 24.76, Operator_C: 17.69)
"""

import numpy as np

# From check_ln_domain.py
X_MIN, X_MAX = 0.8813, 1.1485

# From ground_truth_manifest.json (converged beta values), padded generously
# since Newton-Raphson will pass through intermediate beta values before
# converging, not just the final ones.
BETA_MIN, BETA_MAX = 0.5, 30.0

if __name__ == "__main__":
    ln_x_min = np.log(X_MIN)
    ln_x_max = np.log(X_MAX)
    print(f"ln(x) range: [{ln_x_min:.6f}, {ln_x_max:.6f}]")

    # exponent = beta * ln(x). Since ln(x) can be negative or positive,
    # and beta is always positive, the extremes occur at the beta/ln(x) corners.
    corners = [
        BETA_MIN * ln_x_min, BETA_MIN * ln_x_max,
        BETA_MAX * ln_x_min, BETA_MAX * ln_x_max,
    ]
    print(f"exponent = beta * ln(x) range: [{min(corners):.6f}, {max(corners):.6f}]")