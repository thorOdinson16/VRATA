"""
exp_approx.py

Polynomial approximation of exp(z), valid over z in [-4.0, 4.5] -- the
domain confirmed by check_exp_domain.py to cover beta * ln(x) for all
real operator data and the realistic beta range seen during Newton-Raphson
convergence (actual observed range: [-3.7907, 4.1537], padded for margin).

Used to compute x^beta = exp(beta * ln(x)), reusing ln_approx.py's ln(x)
approximation. Like ln_approx.py, this uses only a fixed-degree polynomial
evaluated via Horner's method -- add/multiply only, portable to MP-SPDZ.
"""

import numpy as np

EXP_APPROX_DOMAIN = (-4.0, 4.5)
EXP_APPROX_DEGREE = 12


def fit_exp_approx(domain=EXP_APPROX_DOMAIN, degree=EXP_APPROX_DEGREE, n_samples=10000):
    """
    Fit a degree-N polynomial to exp(z) over the given domain via least
    squares on a dense grid. Returns coefficients highest-degree first.
    """
    z_grid = np.linspace(domain[0], domain[1], n_samples)
    y_grid = np.exp(z_grid)
    coeffs = np.polyfit(z_grid, y_grid, degree)
    return coeffs


def exp_approx(z, coeffs=None):
    """
    Evaluate the polynomial approximation of exp(z).

    Parameters
    ----------
    z : float or array
    coeffs : polynomial coefficients (highest degree first). If None,
             fits fresh via fit_exp_approx() -- callers should cache
             coeffs and pass them explicitly for repeated use.
    """
    if coeffs is None:
        coeffs = fit_exp_approx()
    return np.polyval(coeffs, z)