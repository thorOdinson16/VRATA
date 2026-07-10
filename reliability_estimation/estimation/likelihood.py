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

Numerical Stability
───────────────────
Every operation uses safe primitives:

    _safe_log(x)          np.log(max(x, MIN_LOG_ARGUMENT))
    _safe_power(t, η, β)  exp(clip(β·ln(t/η), ±MAX_EXPONENT))

These prevent:
    • log(0) = −inf  → clipped to log(1e-300) ≈ −690.78
    • (t/η)^β overflow when β is large  → exponent clamped to ±700
    • NaN propagation from underflow in subnormal territory

Public API  (2 functions — everything else is private)
──────────────────────────────────────────────────────
    log_likelihood(dataset, beta, eta)            → LikelihoodResult
    negative_log_likelihood(dataset, beta, eta)   → float

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 5.1.0
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import config
from .models import LikelihoodResult, SurvivalDataset


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PRIVATE — NUMERICAL PRIMITIVES                                        ║
# ║                                                                         ║
# ║  Every arithmetic operation in this module flows through these guards.  ║
# ║  Direct calls to np.log() or np.power() are FORBIDDEN below this       ║
# ║  section.                                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _safe_log(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically safe element-wise natural logarithm.

    Clips all arguments to a floor of ``config.MIN_LOG_ARGUMENT``
    before computing ``np.log()``, preventing −inf from entering
    the log-likelihood sum.

    When STRICT_MODE is enabled, raises ValueError for invalid
    (negative or NaN) inputs instead of silently clipping.

    Parameters
    ----------
    x : NDArray[np.float64]
        Input array.  May contain zeros or very small values.

    Returns
    -------
    NDArray[np.float64]
        ln(max(x, MIN_LOG_ARGUMENT)) for each element.
        Worst-case value: ln(1e-300) ≈ −690.78.

    Raises
    ------
    ValueError
        If STRICT_MODE is True and x contains negative or NaN values.

    Notes
    -----
    ``config.MIN_LOG_ARGUMENT = 1e-300`` is safely above the
    subnormal boundary (~5e-324) and guarantees a finite result.
    """
    if config.STRICT_MODE:
        invalid_mask = np.isnan(x) | (x < 0.0)
        if np.any(invalid_mask):
            bad_values = x[invalid_mask][:5]  # Show first 5 invalid values
            raise ValueError(
                f"STRICT_MODE: _safe_log received invalid values "
                f"(negative or NaN): {bad_values}. "
                f"All lifetimes must be positive."
            )
    
    return np.log(np.maximum(x, config.MIN_LOG_ARGUMENT))


def _safe_log_scalar(x: float) -> float:
    """Scalar version of _safe_log for single values.

    Parameters
    ----------
    x : float
        Scalar input.

    Returns
    -------
    float
        ln(max(x, MIN_LOG_ARGUMENT)).

    Raises
    ------
    ValueError
        If STRICT_MODE is True and x is negative or NaN.
    """
    import math
    if config.STRICT_MODE:
        if math.isnan(x) or x < 0.0:
            raise ValueError(
                f"STRICT_MODE: _safe_log_scalar received invalid value "
                f"(negative or NaN): {x}. "
                f"All values must be positive."
            )
    return math.log(max(x, config.MIN_LOG_ARGUMENT))


def _safe_power(
    time: NDArray[np.float64],
    eta: float,
    beta: float,
) -> tuple[NDArray[np.float64], bool]:
    """Numerically safe computation of (t / η)^β via log-space.

    Instead of the direct (and overflow-prone) computation::

        result = (time / eta) ** beta

    we compute in log-space::

        result = exp(β · ln(t / η))

    and clamp the exponent to ``[-MAX_EXPONENT, +MAX_EXPONENT]``
    to prevent float64 overflow/underflow.

    Parameters
    ----------
    time : NDArray[np.float64]
        Observed lifetimes t_i, shape (n,).  All must be positive.
    eta : float
        Weibull scale parameter η.  Must be positive.
    beta : float
        Weibull shape parameter β.  Must be positive.

    Returns
    -------
    tuple[NDArray[np.float64], bool]
        (result, overflow_detected) where:
            result: (t_i / η)^β for each element, guaranteed finite.
            overflow_detected: True if any exponent was clipped.

    Notes
    -----
    Worst-case clamping: if β = 20 and t/η = 10, the exponent is
    β·ln(10) = 46.05 — well within the safe range.  Clamping only
    activates for pathological inputs outside the config bounds.
    """
    log_ratio = _safe_log(time) - _safe_log_scalar(eta)
    exponent = beta * log_ratio
    exponent_clamped = np.clip(exponent, -config.MAX_EXPONENT, config.MAX_EXPONENT)
    
    # Detect if any clipping occurred
    overflow_detected = np.any(exponent != exponent_clamped)
    
    return np.exp(exponent_clamped), bool(overflow_detected)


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

    In STRICT_MODE, raises ValueError for mathematically invalid inputs
    (negative lifetimes, NaN values). In normal mode, logs warnings but
    allows processing.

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
    
    # STRICT_MODE: reject invalid lifetimes immediately
    if config.STRICT_MODE:
        invalid_lifetimes = np.where((dataset.time < 0.0) | np.isnan(dataset.time))[0]
        if len(invalid_lifetimes) > 0:
            bad_sample = invalid_lifetimes[:3]
            raise ValueError(
                f"STRICT_MODE: dataset contains {len(invalid_lifetimes)} "
                f"invalid lifetime(s) (negative or NaN) at indices {bad_sample}. "
                f"Sample values: {dataset.time[bad_sample]}."
            )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PRIVATE — LOG-LIKELIHOOD COMPONENTS                                   ║
# ║                                                                         ║
# ║  The Weibull log-likelihood is decomposed into exactly two terms:      ║
# ║                                                                         ║
# ║    failure_term  — contribution from uncensored observations (PDF)     ║
# ║    survival_term — contribution from all observations (survival fn)    ║
# ║                                                                         ║
# ║  ℓ(β, η) = failure_term + survival_term                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _compute_failure_term(
    time: NDArray[np.float64],
    event: NDArray[np.int8],
    beta: float,
    eta: float,
) -> float:
    """Compute the failure (density) contribution to the log-likelihood.

    Mathematically:

        failure_term = r·ln(β) − r·β·ln(η) + (β−1)·Σ_{δᵢ=1} ln(tᵢ)

    where r = Σδᵢ is the number of uncensored failures.

    Parameters
    ----------
    time : NDArray[np.float64]
        Observed lifetimes, shape (n,).
    event : NDArray[np.int8]
        Censoring indicators (1 = failure, 0 = censored), shape (n,).
    beta : float
        Weibull shape parameter β > 0.
    eta : float
        Weibull scale parameter η > 0.

    Returns
    -------
    float
        The failure term.  Returns 0.0 if there are no failures (r = 0).

    Notes
    -----
    When r = 0, the failure term is identically zero.  This is
    mathematically correct: with no uncensored observations, the
    Weibull density contributes nothing to the likelihood.
    """
    # Mask: only uncensored failures contribute
    failure_mask = event == 1
    r = int(np.sum(failure_mask))

    if r == 0:
        return 0.0

    # r · ln(β) − r · β · ln(η)
    term_1 = r * _safe_log_scalar(beta)
    term_2 = -r * beta * _safe_log_scalar(eta)

    # (β − 1) · Σ_{δᵢ=1} ln(tᵢ)
    log_failure_times = _safe_log(time[failure_mask])
    term_3 = (beta - 1.0) * float(np.sum(log_failure_times))

    return term_1 + term_2 + term_3


def _compute_survival_term(
    time: NDArray[np.float64],
    beta: float,
    eta: float,
) -> tuple[float, bool]:
    """Compute the survival-function contribution to the log-likelihood.

    Mathematically:

        survival_term = −Σᵢ₌₁ⁿ (tᵢ / η)^β

    This term is always non-positive (≤ 0) because (t/η)^β ≥ 0.

    Parameters
    ----------
    time : NDArray[np.float64]
        Observed lifetimes, shape (n,).
    beta : float
        Weibull shape parameter β > 0.
    eta : float
        Weibull scale parameter η > 0.

    Returns
    -------
    tuple[float, bool]
        (survival_term, overflow_detected) where:
            survival_term: always ≤ 0.
            overflow_detected: True if exponent clamping occurred.

    Notes
    -----
    ALL observations (both failures and censored) contribute to
    the survival term.  This is because the Weibull likelihood
    includes S(tᵢ) for every observation:

        L ∝ Π f(tᵢ)^δᵢ · S(tᵢ)^(1−δᵢ)
          = Π [f(tᵢ)/S(tᵢ)]^δᵢ · S(tᵢ)
          = Π h(tᵢ)^δᵢ · S(tᵢ)

    The S(tᵢ) = exp(−(tᵢ/η)^β) factor applies to every observation.
    """
    power_terms, overflow_detected = _safe_power(time, eta, beta)
    return -float(np.sum(power_terms)), overflow_detected


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PUBLIC API                                                             ║
# ║                                                                         ║
# ║  Exactly two functions.  Everything else is private.                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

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
            beta             — shape parameter (for diagnostics)
            eta              — scale parameter (for diagnostics)

    Raises
    ------
    ValueError
        If beta ≤ 0, eta ≤ 0, the dataset is empty, or STRICT_MODE
        rejects the inputs.

    Examples
    --------
    >>> result = log_likelihood(dataset, beta=2.5, eta=9300.0)
    >>> print(f"ℓ = {result.log_likelihood:.4f}")
    >>> print(f"  failure:  {result.failure_term:.4f}")
    >>> print(f"  survival: {result.survival_term:.4f}")

    Notes
    -----
    This function is called hundreds of times during optimisation.
    Input validation is deliberately lightweight — full dataset
    validation is the responsibility of ``validation.validate_dataset()``,
    which runs once before the optimisation loop.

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
    # ── Lightweight validation ────────────────────────────────────────────
    _validate_inputs(dataset, beta, eta)

    # ── Compute decomposed terms ──────────────────────────────────────────
    failure_term = _compute_failure_term(
        dataset.time, dataset.event, beta, eta,
    )
    survival_term, overflow_detected = _compute_survival_term(
        dataset.time, beta, eta,
    )

    # ── Assemble result ───────────────────────────────────────────────────
    total = failure_term + survival_term

    return LikelihoodResult(
        log_likelihood=total,
        failure_term=failure_term,
        survival_term=survival_term,
        n=dataset.n,
        r=dataset.r,
        beta=beta,
        eta=eta,
    )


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

    The function evaluates the full likelihood internally (not
    just negating a cached value), ensuring that the result is
    always consistent even if called independently of
    ``log_likelihood()``.
    """
    result = log_likelihood(dataset, beta, eta)
    return -result.log_likelihood
