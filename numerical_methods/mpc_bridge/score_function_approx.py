"""
score_function_approx.py

Reimplements the score function using the approximated ln(x) and x^beta,
correctly reformulated in terms of x = t/eta so the approximations
(fit over the favorable domain x in [0.85, 1.20]) can be used validly.

Derivation (t = eta * x):
    S1 = sum(t^beta) = eta^beta * sum(x^beta) = eta^beta * S1_x
    S2 = sum(t^beta * ln(t)) = eta^beta * ln(eta) * S1_x + eta^beta * S2_x

    S2/S1 = ln(eta) + S2_x/S1_x     <- eta^beta cancels exactly

    f(beta) = n_f/beta + S3 - n_f * (ln(eta) + S2_x/S1_x)

S1_x = sum(x^beta), S2_x = sum(x^beta * ln(x)) -- both computed using the
approximated ln_approx/x_pow_beta_approx over the validated x-domain.
S3 = sum(ln(t)) over failures -- computed exactly (raw log of hours,
not part of the MPC-approximated path per the original design).
ln(eta) -- computed exactly; eta is a public revealed scalar each round,
cheap to log exactly even inside MP-SPDZ.
"""

import numpy as np

from numerical_methods.approximations.ln_approx import ln_approx
from numerical_methods.approximations.x_pow_beta_approx import x_pow_beta_approx


def compute_score_function_approx(beta, failure_times, censored_times, eta, ln_coeffs, exp_coeffs):
    """
    Score function f(beta), reformulated in terms of x = t/eta so the
    ln(x)/x^beta approximations operate on their validated domain.

    Returns
    -------
    f_beta : float
    sums   : dict with S1_x, S2_x, S3, n_f (for diagnostics/testing)
    """
    all_times = np.concatenate([failure_times, censored_times])
    n_f = len(failure_times)

    x = all_times / eta
    x_beta = x_pow_beta_approx(x, beta, ln_coeffs, exp_coeffs)
    log_x = ln_approx(x, ln_coeffs)

    S1_x = float(np.sum(x_beta))
    S2_x = float(np.sum(x_beta * log_x))
    S3 = float(np.sum(np.log(failure_times)))  # exact, matches original formula

    f_beta = (n_f / beta) + S3 - n_f * (np.log(eta) + S2_x / S1_x)

    return f_beta, {"S1_x": S1_x, "S2_x": S2_x, "S3": S3, "n_f": n_f}