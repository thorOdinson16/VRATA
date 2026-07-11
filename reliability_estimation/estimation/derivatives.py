"""
derivatives.py
Phase 5 — Analytical Derivatives of the Weibull Log-Likelihood
================================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This is arguably the most important mathematical module.

Its job is NOT optimisation.  Its job is NOT iteration.
Its job is:

    **evaluate derivatives accurately.**

    • It does NOT read parquet files.
    • It does NOT know about CARE, operators, or reports.
    • It does NOT know about JSON, SciPy, Newton, or MPC.
    • It receives a LikelihoodContext and returns derivatives.

Responsibilities — exactly five:

    1. Gradient       ∇ℓ(β, η)
    2. Exact Hessian  H(β, η) = ∇²ℓ(β, η)
    3. Observed Fisher Information  I(θ) = −H(θ)
    4. Covariance     Cov(θ̂) = I⁻¹
    5. Condition diagnostics: determinant, eigenvalues, conditioning

Nothing else.  No optimisation.  No iteration.  No convergence.

Mathematical Derivation
───────────────────────
The Weibull log-likelihood for right-censored data is:

    ℓ(β, η) = r·ln(β) − r·β·ln(η) + (β−1)·Σ_{δ=1} ln(tᵢ) − Σ xᵢ^β

where xᵢ = tᵢ/η.

GRADIENT  ∇ℓ = (∂ℓ/∂β, ∂ℓ/∂η)
───────────────────────────────
    ∂ℓ/∂β = r/β + Σ_{δ=1} ln(tᵢ) − r·ln(η) − Σ xᵢ^β · ln(xᵢ)

    ∂ℓ/∂η = (β/η)·(Σ xᵢ^β − r)

HESSIAN  H = ∇²ℓ
─────────────────
    ∂²ℓ/∂β²    = −r/β² − Σ xᵢ^β · [ln(xᵢ)]²

    ∂²ℓ/∂β∂η   = (1/η)·(Σ xᵢ^β + β·Σ xᵢ^β·ln(xᵢ) − r)

    ∂²ℓ/∂η²    = (β/η²)·(r − (1+β)·Σ xᵢ^β)

All sums use the sufficient statistics precomputed in LikelihoodContext:
    sum_x_beta       = Σ xᵢ^β
    sum_x_beta_log_x = Σ xᵢ^β · ln(xᵢ)
    sum_x_beta_log_x2 = Σ xᵢ^β · [ln(xᵢ)]²
    sum_failure_log_times = Σ_{δ=1} ln(tᵢ)

Public API  (5 functions — everything else is private)
──────────────────────────────────────────────────────
    gradient(ctx)                → NDArray[np.float64], shape (2,)
    hessian(ctx)                 → NDArray[np.float64], shape (2, 2)
    observed_information(ctx)    → NDArray[np.float64], shape (2, 2)
    covariance(ctx)              → NDArray[np.float64] | None
    derivatives(ctx)             → DerivativeResult

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 5.2.0
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from . import config
from .models import DerivativeResult, LikelihoodContext


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — INPUT VALIDATION                                         ║
# ║                                                                         ║
# ║  Lightweight guards.  Full dataset validation is the responsibility    ║
# ║  of validation.py which runs before this module is ever invoked.       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_context(ctx: LikelihoodContext) -> None:
    """Validate that the context is usable for derivative computation.

    Raises
    ------
    ValueError
        If the context parameters are non-positive or data is empty.
    """
    if ctx.beta <= 0:
        raise ValueError(
            f"derivatives: beta must be positive; got {ctx.beta:.8e}."
        )
    if ctx.eta <= 0:
        raise ValueError(
            f"derivatives: eta must be positive; got {ctx.eta:.8e}."
        )
    if ctx.n == 0:
        raise ValueError(
            "derivatives: context has n = 0 observations."
        )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — GRADIENT  ∇ℓ(β, η)                                       ║
# ║                                                                         ║
# ║  All computation is SCALAR arithmetic on cached sufficient statistics. ║
# ║  No array operations.  No redundant computation.                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _gradient_beta(ctx: LikelihoodContext) -> float:
    """Partial derivative ∂ℓ/∂β.

    Formula:
        ∂ℓ/∂β = r/β + Σ_{δ=1} ln(tᵢ) − r·ln(η) − Σ xᵢ^β · ln(xᵢ)

    Uses cached:  r, beta, log_eta, sum_failure_log_times, sum_x_beta_log_x
    """
    return (
        ctx.r / ctx.beta
        + ctx.sum_failure_log_times
        - ctx.r * ctx.log_eta
        - ctx.sum_x_beta_log_x
    )


def _gradient_eta(ctx: LikelihoodContext) -> float:
    """Partial derivative ∂ℓ/∂η.

    Formula:
        ∂ℓ/∂η = (β/η)·(Σ xᵢ^β − r)

    Uses cached:  beta, eta, sum_x_beta, r
    """
    return (ctx.beta / ctx.eta) * (ctx.sum_x_beta - ctx.r)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — HESSIAN  ∇²ℓ(β, η)                                       ║
# ║                                                                         ║
# ║  At a true MLE, the Hessian should be negative definite.               ║
# ║  The Hessian is always symmetric:  ∂²ℓ/∂β∂η = ∂²ℓ/∂η∂β.             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _hessian_bb(ctx: LikelihoodContext) -> float:
    """Second partial ∂²ℓ/∂β².

    Formula:
        ∂²ℓ/∂β² = −r/β² − Σ xᵢ^β · [ln(xᵢ)]²

    Uses cached:  r, beta, sum_x_beta_log_x2
    """
    return -(ctx.r / (ctx.beta ** 2)) - ctx.sum_x_beta_log_x2


def _hessian_be(ctx: LikelihoodContext) -> float:
    """Mixed partial ∂²ℓ/∂β∂η.

    Formula:
        ∂²ℓ/∂β∂η = (1/η)·(Σ xᵢ^β + β·Σ xᵢ^β·ln(xᵢ) − r)

    Uses cached:  eta, sum_x_beta, beta, sum_x_beta_log_x, r
    """
    return (1.0 / ctx.eta) * (
        ctx.sum_x_beta
        + ctx.beta * ctx.sum_x_beta_log_x
        - ctx.r
    )


def _hessian_ee(ctx: LikelihoodContext) -> float:
    """Second partial ∂²ℓ/∂η².

    Formula:
        ∂²ℓ/∂η² = (β/η²)·(r − (1+β)·Σ xᵢ^β)

    Uses cached:  beta, eta, r, sum_x_beta
    """
    return (ctx.beta / (ctx.eta ** 2)) * (
        ctx.r - (1.0 + ctx.beta) * ctx.sum_x_beta
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — OBSERVED FISHER INFORMATION & COVARIANCE                  ║
# ║                                                                         ║
# ║  I(θ) = −H(θ)         Observed Fisher information matrix              ║
# ║  Cov(θ̂) = I(θ̂)⁻¹     Estimated covariance of the MLE                ║
# ║                                                                         ║
# ║  Covariance is computed only when I is positive definite (equivalently ║
# ║  when H is negative definite at the MLE).                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _compute_covariance(
    hess: NDArray[np.float64],
) -> tuple[Optional[NDArray[np.float64]], Optional[tuple[float, float]]]:
    """Compute covariance matrix and standard errors from the Hessian.

    Parameters
    ----------
    hess : NDArray[np.float64]
        Hessian matrix H(θ̂), shape (2, 2).

    Returns
    -------
    covariance : NDArray[np.float64] | None
        Cov(θ̂) = [−H]⁻¹ if H is negative definite; None otherwise.
    standard_errors : tuple[float, float] | None
        (SE_β, SE_η) = sqrt(diag(Cov)); None if Cov is unavailable.

    Notes
    -----
    The observed Fisher information is I = −H.  For a valid MLE, I
    must be positive definite (i.e., H must be negative definite).

    We check positive definiteness of I via eigenvalues before
    attempting inversion.  This avoids ``np.linalg.inv`` on a
    singular or indefinite matrix.

    A research-grade implementation should NEVER rely blindly on
    scipy's ``hess_inv`` from L-BFGS-B — that is a low-rank
    approximation.  Instead, we compute the exact Hessian from
    analytical derivatives and invert it.
    """
    information = -hess

    # ── Check positive definiteness of I ──────────────────────────────────
    eigenvalues = np.linalg.eigvalsh(information)
    if not np.all(eigenvalues > 0):
        return None, None

    # ── Check conditioning ────────────────────────────────────────────────
    cond = float(np.linalg.cond(information))
    if cond > 1e14:
        # Near-singular: inversion would amplify numerical noise
        return None, None

    # ── Invert I → Cov ────────────────────────────────────────────────────
    try:
        cov = np.linalg.inv(information)
    except np.linalg.LinAlgError:
        return None, None

    # ── Verify covariance is well-formed ──────────────────────────────────
    var_beta = float(cov[0, 0])
    var_eta = float(cov[1, 1])

    if var_beta <= 0 or var_eta <= 0:
        return None, None

    se_beta = math.sqrt(var_beta)
    se_eta = math.sqrt(var_eta)

    return cov, (se_beta, se_eta)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PUBLIC API                                                             ║
# ║                                                                         ║
# ║  Five functions.  Everything else is private.                           ║
# ║                                                                         ║
# ║  Why one combined function (derivatives())?                             ║
# ║  Because Newton, SciPy, diagnostics, and confidence intervals all     ║
# ║  require almost identical intermediate quantities.  Better to compute  ║
# ║  once and package into a single DerivativeResult.                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def gradient(ctx: LikelihoodContext) -> NDArray[np.float64]:
    """Compute the gradient vector ∇ℓ(β, η).

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics.

    Returns
    -------
    NDArray[np.float64]
        Gradient vector [∂ℓ/∂β, ∂ℓ/∂η], shape (2,).

    Notes
    -----
    This function performs NO array operations — only scalar arithmetic
    on the cached sufficient statistics in ``ctx``.

    At the MLE, the gradient should be approximately zero:
        ||∇ℓ(θ̂)||₂ < GRADIENT_TOL
    """
    _validate_context(ctx)
    return np.array(
        [_gradient_beta(ctx), _gradient_eta(ctx)],
        dtype=np.float64,
    )


def hessian(ctx: LikelihoodContext) -> NDArray[np.float64]:
    """Compute the Hessian matrix ∇²ℓ(β, η).

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics.

    Returns
    -------
    NDArray[np.float64]
        Symmetric Hessian matrix, shape (2, 2):
            [[∂²ℓ/∂β²,    ∂²ℓ/∂β∂η],
             [∂²ℓ/∂η∂β,   ∂²ℓ/∂η²]]

    Notes
    -----
    At a true maximum, the Hessian is negative definite.  If it is
    not, the solver may have converged to a saddle point or boundary.

    The Hessian is always symmetric by Schwarz's theorem since the
    Weibull log-likelihood has continuous second partial derivatives
    for all β > 0, η > 0.
    """
    _validate_context(ctx)

    h_bb = _hessian_bb(ctx)
    h_be = _hessian_be(ctx)
    h_ee = _hessian_ee(ctx)

    return np.array(
        [[h_bb, h_be],
         [h_be, h_ee]],  # symmetric: H[1,0] = H[0,1]
        dtype=np.float64,
    )


def observed_information(ctx: LikelihoodContext) -> NDArray[np.float64]:
    """Compute the observed Fisher information matrix I(θ) = −H(θ).

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics.

    Returns
    -------
    NDArray[np.float64]
        Observed information matrix, shape (2, 2).
        At the MLE, this should be positive definite.

    Notes
    -----
    The observed Fisher information is the negative Hessian of the
    log-likelihood evaluated at the data.  It measures the curvature
    of the log-likelihood surface and determines the precision of
    the MLE estimates.

    Distinction from expected Fisher information:
        • I_obs(θ) = −∇²ℓ(θ)           (data-dependent, used here)
        • I_exp(θ) = −E[∇²ℓ(θ)]        (expectation over data)

    For the Weibull distribution, closed-form expressions exist for
    both, but I_obs is preferred for inference because it captures
    the information actually contained in the observed data.
    """
    return -hessian(ctx)


def covariance(ctx: LikelihoodContext) -> Optional[NDArray[np.float64]]:
    """Compute the estimated covariance matrix Cov(θ̂) = [−H(θ̂)]⁻¹.

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics, typically evaluated at
        the MLE (θ̂ = (β̂, η̂)).

    Returns
    -------
    NDArray[np.float64] | None
        Covariance matrix, shape (2, 2).  None if the Hessian is
        singular, not negative definite, or too ill-conditioned
        for reliable inversion.

    Notes
    -----
    This function is primarily used at the MLE to compute standard
    errors and Wald confidence intervals.  If called at a non-optimal
    point, the returned covariance has no statistical interpretation.
    """
    hess = hessian(ctx)
    cov, _ = _compute_covariance(hess)
    return cov


def derivatives(ctx: LikelihoodContext) -> DerivativeResult:
    """Compute ALL derivative quantities: gradient, Hessian, and covariance.

    This is the **primary entry point** for modules that need complete
    derivative information.  It delegates to the public functions
    gradient(), hessian(), and covariance() to ensure single source
    of truth and avoid code duplication.

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics.

    Returns
    -------
    DerivativeResult
        Contains:
            gradient       — ∇ℓ(β, η), shape (2,)
            hessian        — ∇²ℓ(β, η), shape (2, 2)
            covariance     — Cov(θ̂) = [−H]⁻¹ or None
            standard_errors — (SE_β, SE_η) or None
            beta, eta      — parameters (audit trail)

    Architectural Note
    ──────────────────
    This function is NOT a standalone calculator. It is a **coordinator**
    that calls the three public functions and assembles their results.
    If you need only the gradient, call gradient().
    If you need only the Hessian, call hessian().
    This function calls all three, making it suitable for pipelines
    that need complete information.

    Examples
    --------
    >>> ctx = build_context(dataset, beta=2.5, eta=9300.0)
    >>> d = derivatives(ctx)
    >>> print(f"||∇ℓ||₂ = {np.linalg.norm(d.gradient):.2e}")
    >>> if d.covariance is not None:
    ...     print(f"SE(β) = {d.standard_errors[0]:.4f}")
    """
    _validate_context(ctx)

    # ── Call public functions (single source of truth) ───────────────────
    grad = gradient(ctx)
    hess = hessian(ctx)
    cov = covariance(ctx)

    # ── Compute standard errors from covariance ──────────────────────────
    se = None
    if cov is not None:
        se_beta = float(np.sqrt(cov[0, 0]))
        se_eta = float(np.sqrt(cov[1, 1]))
        se = (se_beta, se_eta)

    return DerivativeResult(
        gradient=grad,
        hessian=hess,
        covariance=cov,
        standard_errors=se,
        beta=ctx.beta,
        eta=ctx.eta,
    )
