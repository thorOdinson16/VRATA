"""
ln_approx.py

Polynomial approximation of ln(x), valid over x in [0.85, 1.20] --
the domain confirmed by check_ln_domain.py to cover all real operator
data (actual observed range: [0.8813, 1.1485], padded for margin).

This approximation is designed to be portable to MP-SPDZ: a fixed-degree
polynomial evaluated via Horner's method uses only add/multiply, both
native secret-shared operations. No native log() dependency.
"""

import numpy as np

LN_APPROX_DOMAIN = (0.85, 1.20)
LN_APPROX_DEGREE = 4

# Coefficients highest-degree first, fit once via fit_ln_approx() below.
# Filled in after fitting -- see fit_ln_approx.py output.
LN_APPROX_COEFFS = None


def fit_ln_approx(domain=LN_APPROX_DOMAIN, degree=LN_APPROX_DEGREE, n_samples=10000):
    """
    Fit a degree-N polynomial to ln(x) over the given domain via least
    squares on a dense grid. Returns coefficients highest-degree first,
    compatible with np.polyval and with Horner's-method evaluation in MP-SPDZ.
    """
    x_grid = np.linspace(domain[0], domain[1], n_samples)
    y_grid = np.log(x_grid)
    coeffs = np.polyfit(x_grid, y_grid, degree)
    return coeffs


def ln_approx(x, coeffs=None):
    """
    Evaluate the polynomial approximation of ln(x).

    Parameters
    ----------
    x : float or array
    coeffs : polynomial coefficients (highest degree first). If None,
             fits fresh via fit_ln_approx() -- callers should cache
             coeffs and pass them explicitly for repeated use.
    """
    if coeffs is None:
        coeffs = fit_ln_approx()
    return np.polyval(coeffs, x)