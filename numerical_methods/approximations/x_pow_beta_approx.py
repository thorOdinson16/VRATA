"""
x_pow_beta_approx.py

Computes x^beta = exp(beta * ln(x)) using the polynomial approximations
of ln() and exp() from ln_approx.py and exp_approx.py. This is the
composite approximation actually used inside the Newton-Raphson update
(replaces np.power(x, beta) / x ** beta everywhere in the MPC path).
"""

import numpy as np

from numerical_methods.approximations.ln_approx import fit_ln_approx, ln_approx
from numerical_methods.approximations.exp_approx import fit_exp_approx, exp_approx


def x_pow_beta_approx(x, beta, ln_coeffs=None, exp_coeffs=None):
    """
    Approximate x^beta via exp(beta * ln_approx(x)).

    Parameters
    ----------
    x, beta : float or array
    ln_coeffs, exp_coeffs : cached polynomial coefficients. Fit fresh if None
        -- callers doing repeated evaluation should fit once and pass coeffs.
    """
    if ln_coeffs is None:
        ln_coeffs = fit_ln_approx()
    if exp_coeffs is None:
        exp_coeffs = fit_exp_approx()

    ln_x = ln_approx(x, ln_coeffs)
    return exp_approx(beta * ln_x, exp_coeffs)