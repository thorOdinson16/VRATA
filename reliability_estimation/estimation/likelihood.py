"""
likelihood.py
Phase 5 — Weibull Log-Likelihood Evaluator
=============================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This module is **NOT** an optimiser.  It is **NOT** a solver.
It is **only** a mathematical evaluator.

Think: ``scipy.optimize._objective``.

    • It does NOT read parquet files.
    • It does NOT know about CARE, operators, or reports.
    • It does NOT know about JSON, SciPy, Newton, or MPC.
    • It receives a SurvivalDataset + (β, η) and returns a number.

Mathematical Foundation
───────────────────────
The two-parameter Weibull distribution for right-censored data has
log-likelihood:

    ℓ(β, η | t, δ) = failure_term + survival_term

where:

    failure_term  =  r·ln(β)  −  r·β·ln(η)  +  (β−1)·Σ_{δᵢ=1} ln(tᵢ)

    survival_term =  −Σᵢ₌₁ⁿ (tᵢ / η)^β

Decomposition rationale:
    • failure_term captures the contribution of uncensored observations
      through the Weibull PDF.
    • survival_term captures the contribution of all observations
      through the Weibull survival function S(t) = exp(−(t/η)^β).
    • Together:  ℓ = failure_term + survival_term.

LikelihoodContext Integration
─────────────────────────────
This module operates on a ``LikelihoodContext`` which precomputes all
sufficient statistics (log_time, failure_mask, x_beta, sum_x_beta,
etc.).  The context is created ONCE per (dataset, β, η) and shared
with derivatives.py and diagnostics.py — no redundant computation.

Public API  (4 functions — everything else is private)
──────────────────────────────────────────────────────
    build_context(dataset, beta, eta)             → LikelihoodContext
    log_likelihood(dataset, beta, eta)            → LikelihoodResult
    log_likelihood_from_context(ctx)              → LikelihoodResult
    negative_log_likelihood(dataset, beta, eta)   → float

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 5.2.0
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import config
from .models import LikelihoodContext, LikelihoodResult, SurvivalDataset


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PRIVATE — INPUT VALIDATION                                            ║
# ║                                                                         ║
# ║  Lightweight guards executed on every call.  These are NOT the full    ║
# ║  dataset validation (that's validation.py's job); they are fast        ║
# ║  parameter-level sanity checks that prevent meaningless evaluations.   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_inputs(
    dataset: SurvivalDataset,
    beta: float,
    eta: float,
) -> None:
    """Lightweight input validation for likelihood evaluation.

    Raises
    ------
    ValueError
        If any input is fundamentally invalid.

    Notes
    -----
    Full dataset validation is the responsibility of
    ``validation.validate_dataset()``, which runs once before
    optimisation.  This function only checks the bare minimum
    needed to guarantee that the likelihood computation returns
    a finite number (or raises an interpretable error).
    """
    if beta <= 0:
        raise ValueError(
            f"likelihood: beta must be positive; got {beta:.8e}."
        )
    if eta <= 0:
        raise ValueError(
            f"likelihood: eta must be positive; got {eta:.8e}."
        )
    if dataset.n == 0:
        raise ValueError(
            "likelihood: dataset is empty (n = 0).  "
            "Cannot evaluate log-likelihood on zero observations."
        )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PRIVATE — LOG-LIKELIHOOD COMPUTATION FROM CONTEXT                     ║
# ║                                                                         ║
# ║  These functions read precomputed sufficient statistics from a         ║
# ║  LikelihoodContext and produce the failure/survival decomposition.     ║
# ║  No array operations are performed — only scalar arithmetic on         ║
# ║  cached sums.                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _failure_term_from_context(ctx: LikelihoodContext) -> float:
    """Compute the failure (density) contribution from cached statistics.

    Mathematically:

        failure_term = r·ln(β) − r·β·ln(η) + (β−1)·Σ_{δᵢ=1} ln(tᵢ)

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics.

    Returns
    -------
    float
        The failure term.  Returns 0.0 if r = 0.
    """
    if ctx.r == 0:
        return 0.0

    return (
        ctx.r * ctx.log_beta
        - ctx.r * ctx.beta * ctx.log_eta
        + (ctx.beta - 1.0) * ctx.sum_failure_log_times
    )


def _survival_term_from_context(ctx: LikelihoodContext) -> float:
    """Compute the survival-function contribution from cached statistics.

    Mathematically:

        survival_term = −Σᵢ₌₁ⁿ (tᵢ / η)^β = −sum_x_beta

    Always ≤ 0.

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics.

    Returns
    -------
    float
        The survival term (always ≤ 0).
    """
    return -ctx.sum_x_beta


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PUBLIC API                                                             ║
# ║                                                                         ║
# ║  Four functions.  Everything else is private.                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_context(
    dataset: SurvivalDataset,
    beta: float,
    eta: float,
) -> LikelihoodContext:
    """Create a LikelihoodContext with all sufficient statistics precomputed.

    This is the **canonical entry point** for creating a context.
    The context can then be passed to ``log_likelihood_from_context()``,
    ``derivatives.gradient()``, ``derivatives.hessian()``, etc.

    Parameters
    ----------
    dataset : SurvivalDataset
        Right-censored survival data.
    beta : float
        Weibull shape parameter β > 0.
    eta : float
        Weibull scale parameter η > 0 (hours).

    Returns
    -------
    LikelihoodContext
        Frozen object with all cached arrays and scalar sums.

    Raises
    ------
    ValueError
        If beta ≤ 0, eta ≤ 0, or dataset is empty.
    """
    _validate_inputs(dataset, beta, eta)
    return LikelihoodContext.from_dataset(dataset, beta, eta)


def log_likelihood_from_context(ctx: LikelihoodContext) -> LikelihoodResult:
    """Evaluate the Weibull log-likelihood from a precomputed context.

    This is the **fast path** — no array operations are performed.
    All computation uses the scalar sufficient statistics cached in
    the context.

    Parameters
    ----------
    ctx : LikelihoodContext
        Precomputed sufficient statistics for a specific (dataset, β, η).

    Returns
    -------
    LikelihoodResult
        Structured result with decomposed failure and survival terms.

    Notes
    -----
    This function is called by both the direct ``log_likelihood()`` API
    and by the solver modules.  Solvers create a context once per
    iteration and pass it to both this function and ``derivatives.py``,
    ensuring mathematical consistency and zero redundant computation.
    """
    failure_term = _failure_term_from_context(ctx)
    survival_term = _survival_term_from_context(ctx)
    total = failure_term + survival_term

    return LikelihoodResult(
        log_likelihood=total,
        failure_term=failure_term,
        survival_term=survival_term,
        n=ctx.n,
        r=ctx.r,
        beta=ctx.beta,
        eta=ctx.eta,
    )


def log_likelihood(
    dataset: SurvivalDataset,
    beta: float,
    eta: float,
) -> LikelihoodResult:
    """Evaluate the two-parameter Weibull log-likelihood.

    Computes:

        ℓ(β, η | t, δ) = failure_term + survival_term

    and returns a structured LikelihoodResult with the full
    decomposition for diagnostic transparency.

    Parameters
    ----------
    dataset : SurvivalDataset
        Right-censored survival data containing time (t) and
        event (δ) arrays.
    beta : float
        Weibull shape parameter β.  Must be strictly positive.
    eta : float
        Weibull scale parameter η (characteristic life, hours).
        Must be strictly positive.

    Returns
    -------
    LikelihoodResult
        Structured result with fields:
            log_likelihood   — ℓ(β, η)
            failure_term     — density contribution
            survival_term    — survival-function contribution (≤ 0)
            n                — total observations
            r                — number of uncensored failures

    Raises
    ------
    ValueError
        If beta ≤ 0, eta ≤ 0, or the dataset is empty.

    Examples
    --------
    >>> result = log_likelihood(dataset, beta=2.5, eta=9300.0)
    >>> print(f"ℓ = {result.log_likelihood:.4f}")
    >>> print(f"  failure:  {result.failure_term:.4f}")
    >>> print(f"  survival: {result.survival_term:.4f}")

    Notes
    -----
    This function is called hundreds of times during optimisation.
    Internally it creates a LikelihoodContext and evaluates from it.
    If you need both likelihood AND derivatives at the same (β, η),
    create the context once with ``build_context()`` and pass it to
    both ``log_likelihood_from_context()`` and ``derivatives.gradient()``.

    Derivation
    ^^^^^^^^^^
    For observations (tᵢ, δᵢ), i = 1, …, n:

        L(β, η) = Πᵢ [f(tᵢ)]^δᵢ · [S(tᵢ)]^(1−δᵢ)

    Taking logarithms and using:

        ln f(t) = ln(β) − β·ln(η) + (β−1)·ln(t) − (t/η)^β
        ln S(t) = −(t/η)^β

    we obtain:

        ℓ = Σ_{δᵢ=1} [ln(β) − β·ln(η) + (β−1)·ln(tᵢ)]
            − Σᵢ (tᵢ/η)^β

    which decomposes into failure_term + survival_term.
    """
    ctx = build_context(dataset, beta, eta)
    return log_likelihood_from_context(ctx)


def negative_log_likelihood(
    dataset: SurvivalDataset,
    beta: float,
    eta: float,
) -> float:
    """Evaluate the NEGATIVE Weibull log-likelihood for minimisation.

    Returns:  −ℓ(β, η)

    This is a convenience wrapper for optimisers that **minimise**
    an objective function (e.g., SciPy's ``minimize``).  The value
    is the exact negation of ``log_likelihood()``.

    Parameters
    ----------
    dataset : SurvivalDataset
        Right-censored survival data.
    beta : float
        Weibull shape parameter β > 0.
    eta : float
        Weibull scale parameter η > 0.

    Returns
    -------
    float
        −ℓ(β, η).  A scalar suitable for passing directly to a
        minimisation routine.

    Raises
    ------
    ValueError
        If beta ≤ 0, eta ≤ 0, or the dataset is empty.

    Notes
    -----
    This function does NOT return a LikelihoodResult — it returns
    a bare float.  If you need the decomposition, call
    ``log_likelihood()`` and negate manually.
    """
    result = log_likelihood(dataset, beta, eta)
    return -result.log_likelihood
