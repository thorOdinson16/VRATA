"""
diagnostics.py
Phase 5 — Numerical, Statistical & Optimization Diagnostics (Research-Grade v1.0.0)
=====================================================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This module answers exactly one question:

    "How good was the optimization?"

It never answers:

    "How do we optimize?"

Given an already-computed optimization state — a Hessian, a covariance matrix,
a log-likelihood, a parameter trajectory — this module MEASURES it.  It never
CHANGES it.

Responsibility chain
---------------------
    Likelihood
        │
        ▼
    Derivatives           (gradient, Hessian, raw covariance)
        │
        ▼
    SciPy / Newton Solver  (search, accept, iterate)
        │
        ▼
    SolverResult
        │
        ▼
    diagnostics.py          ← YOU ARE HERE
        │
        ▼
    Research metrics · Statistical metrics · Optimization metrics
    Numerical health · Reproducibility · Agreement · Paper figures

This module NEVER contains:
    ✗ Optimization / iteration / search direction logic
    ✗ Likelihood computation
    ✗ Gradient or Hessian computation (only measurement of an existing one)
    ✗ Newton updates, line search, or trust-region logic
    ✗ Parameter estimation
    ✗ Data loading or file I/O
    ✗ Visualization or report generation

Architecture
------------
    Imports
    Constants
    Diagnostic Dataclasses
    Numerical Diagnostics
    Hessian Diagnostics
    Covariance Diagnostics
    Optimization Diagnostics
    Statistical Diagnostics
    Agreement Diagnostics
    Reproducibility Diagnostics
    DiagnosticEngine        ← the ONLY public interface
    Helper Functions
    Public API

Public API
----------
``DiagnosticEngine`` is the sole public entry point.  Everything else in this
module — every free function outside a dataclass — is private (leading
underscore) and considered an implementation detail.  Downstream modules
(``newton_solver.py``, ``scipy_solver.py``, a future MPC solver, ``report.py``)
should never import a private helper directly; they call
``DiagnosticEngine.<method>()``.

Exposed methods, matching the eleven originally specified plus two narrowly-
scoped extensions (flagged ``[EXT]`` — see the class docstring for rationale):

    DiagnosticEngine.gradient_norm()
    DiagnosticEngine.step_norm()
    DiagnosticEngine.relative_ll_change()
    DiagnosticEngine.relative_parameter_change()
    DiagnosticEngine.diagnose_hessian()
    DiagnosticEngine.compute_covariance()
    DiagnosticEngine.compute_standard_errors()
    DiagnosticEngine.compute_confidence_intervals()
    DiagnosticEngine.compute_information_criteria()
    DiagnosticEngine.compare_solvers()
    DiagnosticEngine.reproducibility_metadata()
    DiagnosticEngine.optimization_diagnostics()      [EXT]
    DiagnosticEngine.likelihood_ratio_test()         [EXT]

Example
-------
>>> from . import diagnostics
>>> hd = diagnostics.DiagnosticEngine.diagnose_hessian(H)
>>> if hd.is_ill_conditioned:
...     log.warning("cond(H) = %.2e", hd.condition_number)
>>> cd = diagnostics.DiagnosticEngine.compute_covariance(H, cov)
>>> sd = diagnostics.DiagnosticEngine.compute_information_criteria(ll, dataset)
>>> print(f"AIC={sd.aic:.2f}  BIC={sd.bic:.2f}")

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 1.0.0
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, norm

from . import config
from .models import SolverResult, SurvivalDataset

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

_EPS: float = 1e-12
"""Numerical sentinel preventing division-by-zero throughout this module."""

_HASH_TRUNCATION_LENGTH: int = 16
"""SHA-256 hex digests are truncated to this length for readable manifests."""

_DEFAULT_PARAMETER_COUNT: int = 2
"""Weibull (β, η) is a two-parameter model; overridable for future models."""


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC DATACLASSES
# ═══════════════════════════════════════════════════════════════════════════════
#
# Every DiagnosticEngine method returns one of these typed artefacts instead
# of a dict.  This gives IDE autocompletion, static type-checking, and a
# stable schema that report.py / manifest.py can serialize without guessing
# key names.
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class HessianDiagnostics:
    """
    Full quality report for a Hessian matrix at one (β, η) point.

    Fields
    ------
    condition_number     : σ_max / σ_min.  Large values ⇒ near-singular direction.
    determinant          : det(H).  Near zero ⇒ near-singular.
    minimum_eigenvalue   : smallest eigenvalue of H.
    maximum_eigenvalue   : largest eigenvalue of H.
    symmetry_error       : max |H − Hᵀ|.  Should be ≈ 0 by Schwarz's theorem.
    is_negative_definite : True iff all eigenvalues < 0 (required at a true
                            maximum of the log-likelihood).
    is_positive_definite : True iff all eigenvalues > 0 (indicates the solver
                            is sitting at a minimum, not a maximum — a red flag).
    is_singular           : True iff |det(H)| is below the singularity threshold.
    is_ill_conditioned     : True iff condition_number exceeds the configured
                            threshold.
    is_symmetric           : True iff symmetry_error is below tolerance.
    rank                  : Numerical rank of H.
    spectral_radius        : max(|eigenvalues|).
    reciprocal_condition   : 1 / condition_number, bounded in [0, 1]; stable
                            even when condition_number → ∞.
    """
    condition_number:     float
    determinant:           float
    minimum_eigenvalue:    float
    maximum_eigenvalue:    float
    symmetry_error:        float
    is_negative_definite:  bool
    is_positive_definite:  bool
    is_singular:            bool
    is_ill_conditioned:     bool
    is_symmetric:           bool
    rank:                   int
    spectral_radius:        float
    reciprocal_condition:   float


@dataclass(frozen=True)
class CovarianceDiagnostics:
    """
    Full quality report for an estimated covariance matrix Cov(θ̂).

    Fields
    ------
    covariance_matrix     : Cov(θ̂) = [−H]⁻¹, or None if not estimable.
    correlation_matrix     : Normalised covariance; diagonal is exactly 1.0.
    standard_errors        : (SE_β, SE_η) = sqrt(diag(Cov)), or None.
    parameter_correlation  : Pearson correlation ρ(β̂, η̂), or None.
                              [Extension beyond the original five-field spec —
                              a single reusable scalar Springer reviewers ask
                              for directly; see module docstring.]
    variance_inflation     : (VIF_β, VIF_η); for a two-parameter model both
                              equal 1 / (1 − ρ²).  [Same extension as above.]
    positive_definite       : True iff Cov(θ̂) was independently re-verified
                              (via eigenvalues) to be positive definite.
    condition_number         : cond(H).  Identical to cond(Cov) since matrix
                              inversion preserves the condition number
                              exactly; reported once here for convenience so
                              callers need not separately call
                              ``diagnose_hessian``.
    """
    covariance_matrix:     Optional[NDArray[np.float64]]
    correlation_matrix:     Optional[NDArray[np.float64]]
    standard_errors:        Optional[tuple[float, float]]
    parameter_correlation:  Optional[float]
    variance_inflation:     Optional[tuple[float, float]]
    positive_definite:      bool
    condition_number:       float


@dataclass(frozen=True)
class ConfidenceIntervals:
    """
    Wald confidence intervals for (β̂, η̂).

    [Addition beyond the original spec: the spec calls for a
    ``compute_confidence_intervals()`` method but does not name a return
    type; a typed dataclass is used here rather than a bare tuple, in
    keeping with the module's own "dataclasses instead of dicts" principle.]
    """
    beta_lower:        float
    beta_upper:        float
    eta_lower:          float
    eta_upper:          float
    confidence_level:    float
    z_score:             float


@dataclass(frozen=True)
class OptimizationDiagnostics:
    """
    Solver-independent optimization-quality report.

    Deliberately contains nothing SciPy-specific or Newton-specific, so the
    identical dataclass is produced by ``scipy_solver.py``, ``newton_solver.py``,
    and any future MPC solver.  ``termination_reason`` is typed as ``str``
    (the ``.value`` of whichever enum a given solver uses, or a raw SciPy
    message) precisely so this module never has to import a solver-specific
    enum — which would invert the dependency direction of the pipeline.
    """
    iterations:                  int
    function_evaluations:         int
    gradient_norm:                 float
    step_norm:                     float
    relative_ll_change:            float
    relative_parameter_change:     float
    termination_reason:            str
    runtime:                       float
    converged:                     bool


@dataclass(frozen=True)
class StatisticalDiagnostics:
    """
    Everything a reliability paper's results table needs.

    Fields
    ------
    log_likelihood   : ℓ(θ̂) at the reported optimum.
    aic              : Akaike Information Criterion  = 2k − 2ℓ.
    bic              : Bayesian Information Criterion = k·ln(n) − 2ℓ.
    aicc             : Small-sample-corrected AIC (returns +inf when
                        n − k − 1 ≤ 0, i.e. undefined for the given sample size).
    deviance          : −2ℓ.  The building block for likelihood-ratio tests;
                        NOT a saturated-model residual deviance, since a
                        saturated-model log-likelihood is model-specific and
                        outside this module's scope.
    censoring_rate     : Fraction of observations that are right-censored.
    sample_size         : n, total number of observations.
    failure_count        : Number of observed (uncensored) failures.
    parameter_count       : k, number of free parameters (2 for Weibull β, η).
    """
    log_likelihood:    float
    aic:                float
    bic:                float
    aicc:               float
    deviance:            float
    censoring_rate:      float
    sample_size:         int
    failure_count:        int
    parameter_count:      int


@dataclass(frozen=True)
class AgreementDiagnostics:
    """
    Cross-solver agreement report (e.g. Newton vs. SciPy), reusable by any
    future third solver (Phase 9 / MPC) since it operates only on the
    canonical ``SolverResult`` contract, never on solver-internal state.

    Fields
    ------
    beta_difference        : |β̂_a − β̂_b|
    eta_difference           : |η̂_a − η̂_b|
    ll_difference             : |ℓ_a − ℓ_b|
    gradient_difference        : |‖∇ℓ_a‖ − ‖∇ℓ_b‖|, or None if either
                                solver did not report a gradient norm.
    covariance_difference       : ‖Cov_a − Cov_b‖_F (Frobenius norm), or
                                None if either covariance is unavailable.
    agreement                    : True iff both beta_difference and
                                eta_difference are below `tolerance`.
    tolerance                    : The threshold used to compute `agreement`.
    """
    beta_difference:        float
    eta_difference:          float
    ll_difference:            float
    gradient_difference:      Optional[float]
    covariance_difference:     Optional[float]
    agreement:                 bool
    tolerance:                  float


@dataclass(frozen=True)
class ReproducibilityMetadata:
    """
    Full computational-context snapshot for a Springer/SCOPUS appendix.

    Fields
    ------
    python_version, numpy_version, scipy_version : interpreter/library versions.
    dataset_hash, config_hash                     : SHA-256 fingerprints (see
                                                    module constant
                                                    ``_HASH_TRUNCATION_LENGTH``).
    git_commit                                     : short commit hash, or None
                                                    if not run inside a git
                                                    repository / git unavailable.
    timestamp                                       : UTC ISO-8601 generation time.
    hostname, platform                               : machine identification.
    solver_version                                   : caller-supplied label
                                                    (e.g. "NewtonRaphson-v2.0.0").
    """
    python_version:    str
    numpy_version:      str
    scipy_version:       str
    dataset_hash:         str
    config_hash:           str
    git_commit:             Optional[str]
    timestamp:               str
    hostname:                 str
    platform:                  str
    solver_version:             str


# ═══════════════════════════════════════════════════════════════════════════════
# NUMERICAL DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════

def _as_float_array(x) -> NDArray[np.float64]:
    """Coerce a scalar, list, or ndarray into a 1-D float64 ndarray."""
    return np.asarray(x, dtype=np.float64)


def _gradient_norm(gradient: NDArray[np.float64]) -> float:
    """‖∇ℓ‖₂ — convergence criterion 1."""
    return float(np.linalg.norm(_as_float_array(gradient)))


def _step_norm(step: NDArray[np.float64]) -> float:
    """‖step‖₂ — convergence criterion 2.  Identical formula to gradient_norm,
    kept as a separate function because the two quantities are semantically
    distinct diagnostics even though the arithmetic coincides."""
    return float(np.linalg.norm(_as_float_array(step)))


def _relative_ll_change(ll_new: float, ll_old: float) -> float:
    """|Δℓ| / (|ℓ_old| + ε) — convergence criterion 3."""
    return float(abs(ll_new - ll_old) / (abs(ll_old) + _EPS))


def _relative_parameter_change(
    beta_new: float, eta_new: float,
    beta_old: float, eta_old: float,
) -> float:
    """max(|Δβ|/|β|, |Δη|/|η|) — convergence criterion 4."""
    d_beta = abs(beta_new - beta_old) / (abs(beta_old) + _EPS)
    d_eta = abs(eta_new - eta_old) / (abs(eta_old) + _EPS)
    return float(max(d_beta, d_eta))


def _euclidean_distance(a, b) -> float:
    """Generic L2 distance between two vectors of equal shape."""
    return float(np.linalg.norm(_as_float_array(a) - _as_float_array(b)))


def _parameter_distance(beta1: float, eta1: float, beta2: float, eta2: float) -> float:
    """Euclidean distance in raw (β, η) parameter space between two points."""
    return _euclidean_distance([beta1, eta1], [beta2, eta2])


# ═══════════════════════════════════════════════════════════════════════════════
# HESSIAN DIAGNOSTICS  (private — call via DiagnosticEngine.diagnose_hessian)
# ═══════════════════════════════════════════════════════════════════════════════
#
# ALL Hessian-quality logic lives here.  No solver module should compute a
# condition number, determinant, or eigenvalue directly — every such
# computation is routed through this section via DiagnosticEngine.
# ═══════════════════════════════════════════════════════════════════════════════

def _hessian_symmetry_error(H: NDArray[np.float64]) -> float:
    """max |H − Hᵀ|.  Should be ≈ 0 by Schwarz's theorem for a true Hessian."""
    return float(np.max(np.abs(H - H.T)))


def _hessian_is_symmetric(H: NDArray[np.float64], tol: float) -> bool:
    return _hessian_symmetry_error(H) < tol


def _hessian_determinant(H: NDArray[np.float64]) -> float:
    return float(np.linalg.det(H))


def _hessian_condition_number(H: NDArray[np.float64]) -> float:
    """σ_max / σ_min via np.linalg.cond.  Returns +inf on non-finite input
    rather than letting numpy raise, since 'the Hessian blew up' is itself
    a valid — and important — diagnostic outcome."""
    if not np.all(np.isfinite(H)):
        return float("inf")
    return float(np.linalg.cond(H))


def _hessian_eigenvalues(H: NDArray[np.float64]) -> NDArray[np.float64]:
    """Eigenvalues of a (presumed symmetric) Hessian via eigvalsh, ascending.
    Returns [nan, nan] if the decomposition fails rather than propagating
    a LinAlgError into the caller's control flow."""
    try:
        return np.linalg.eigvalsh(H)
    except np.linalg.LinAlgError:
        return np.array([float("nan"), float("nan")])


def _hessian_spectral_radius(H: NDArray[np.float64]) -> float:
    eigvals = _hessian_eigenvalues(H)
    if np.any(np.isnan(eigvals)):
        return float("nan")
    return float(np.max(np.abs(eigvals)))


def _hessian_rank(H: NDArray[np.float64]) -> int:
    return int(np.linalg.matrix_rank(H))


def _hessian_reciprocal_condition(H: NDArray[np.float64]) -> float:
    """1 / cond(H), bounded in [0, 1].  Preferred over raw condition_number
    for tables/plots since it stays finite even as cond(H) → ∞."""
    cond = _hessian_condition_number(H)
    if not np.isfinite(cond) or cond <= 0.0:
        return 0.0
    return float(1.0 / cond)


def _hessian_is_negative_definite(eigvals: NDArray[np.float64]) -> bool:
    if np.any(np.isnan(eigvals)):
        return False
    return bool(np.all(eigvals < 0))


def _hessian_is_positive_definite(eigvals: NDArray[np.float64]) -> bool:
    if np.any(np.isnan(eigvals)):
        return False
    return bool(np.all(eigvals > 0))


def _diagnose_hessian(
    H: NDArray[np.float64],
    symmetry_tol: float,
    condition_threshold: float,
    singularity_threshold: float,
) -> HessianDiagnostics:
    """Assemble the full HessianDiagnostics report for one Hessian matrix."""
    sym_err = _hessian_symmetry_error(H)
    is_sym = _hessian_is_symmetric(H, symmetry_tol)
    det = _hessian_determinant(H)
    cond = _hessian_condition_number(H)
    eigvals = _hessian_eigenvalues(H)

    has_valid_eigvals = not np.any(np.isnan(eigvals))
    min_eig = float(np.min(eigvals)) if has_valid_eigvals else float("nan")
    max_eig = float(np.max(eigvals)) if has_valid_eigvals else float("nan")

    diag = HessianDiagnostics(
        condition_number=cond,
        determinant=det,
        minimum_eigenvalue=min_eig,
        maximum_eigenvalue=max_eig,
        symmetry_error=sym_err,
        is_negative_definite=_hessian_is_negative_definite(eigvals),
        is_positive_definite=_hessian_is_positive_definite(eigvals),
        is_singular=abs(det) < singularity_threshold,
        is_ill_conditioned=cond > condition_threshold,
        is_symmetric=is_sym,
        rank=_hessian_rank(H),
        spectral_radius=_hessian_spectral_radius(H),
        reciprocal_condition=_hessian_reciprocal_condition(H),
    )

    if diag.is_singular or diag.is_ill_conditioned:
        log.debug(
            "Hessian diagnosis: cond=%.3e det=%.3e singular=%s ill_cond=%s",
            diag.condition_number, diag.determinant,
            diag.is_singular, diag.is_ill_conditioned,
        )

    return diag


# ═══════════════════════════════════════════════════════════════════════════════
# COVARIANCE DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════
#
# This section MEASURES an already-computed covariance matrix.  It does NOT
# invert the Hessian — that inversion is owned by derivatives.py (single
# source of truth for Cov(θ̂) = [−H]⁻¹, per its own module contract) and is
# passed in here already computed.  Measuring vs. computing is the entire
# distinction this module exists to enforce; see the "Rectifications" note
# accompanying this deliverable for why the direction of this dependency
# matters for the pipeline's import order.
# ═══════════════════════════════════════════════════════════════════════════════

def _covariance_standard_errors(
    cov: Optional[NDArray[np.float64]],
) -> Optional[tuple[float, float]]:
    if cov is None:
        return None
    se_beta = float(np.sqrt(max(cov[0, 0], 0.0)))
    se_eta = float(np.sqrt(max(cov[1, 1], 0.0)))
    return se_beta, se_eta


def _covariance_correlation_matrix(
    cov: Optional[NDArray[np.float64]],
) -> Optional[NDArray[np.float64]]:
    if cov is None:
        return None
    d = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    outer = np.outer(d, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(outer > _EPS, cov / outer, np.nan)
    np.fill_diagonal(corr, 1.0)
    return corr


def _covariance_parameter_correlation(
    cov: Optional[NDArray[np.float64]],
) -> Optional[float]:
    """Pearson correlation ρ(β̂, η̂) read directly off the covariance matrix."""
    if cov is None:
        return None
    denom = math.sqrt(max(cov[0, 0], 0.0) * max(cov[1, 1], 0.0))
    if denom < _EPS:
        return None
    return float(cov[0, 1] / denom)


def _covariance_variance_inflation(
    cov: Optional[NDArray[np.float64]],
) -> Optional[tuple[float, float]]:
    """VIF = 1 / (1 − ρ²).  For a strictly two-parameter model both
    parameters share the same VIF value; both are returned for a uniform
    API shape with future higher-dimensional models."""
    r = _covariance_parameter_correlation(cov)
    if r is None:
        return None
    denom = 1.0 - r ** 2
    if denom < _EPS:
        return (float("inf"), float("inf"))
    vif = float(1.0 / denom)
    return (vif, vif)


def _confidence_interval_pair(estimate: float, se: float, z: float) -> tuple[float, float]:
    return (float(estimate - z * se), float(estimate + z * se))


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Solver-independent.  Reads only scalars and vectors that any gradient-based
# solver (SciPy, Newton, future MPC) already has in hand — no dependency on
# any solver's internal state class.
# ═══════════════════════════════════════════════════════════════════════════════

def _build_optimization_diagnostics(
    iterations: int,
    function_evaluations: int,
    gradient: NDArray[np.float64],
    step: Optional[NDArray[np.float64]],
    log_likelihood_new: float,
    log_likelihood_old: Optional[float],
    beta_new: float,
    eta_new: float,
    beta_old: Optional[float],
    eta_old: Optional[float],
    termination_reason: str,
    runtime: float,
    converged: bool,
) -> OptimizationDiagnostics:
    g_norm = _gradient_norm(gradient)
    s_norm = _step_norm(step) if step is not None else 0.0
    rel_ll = (
        _relative_ll_change(log_likelihood_new, log_likelihood_old)
        if log_likelihood_old is not None else 0.0
    )
    rel_p = (
        _relative_parameter_change(beta_new, eta_new, beta_old, eta_old)
        if beta_old is not None and eta_old is not None else 0.0
    )
    return OptimizationDiagnostics(
        iterations=iterations,
        function_evaluations=function_evaluations,
        gradient_norm=g_norm,
        step_norm=s_norm,
        relative_ll_change=rel_ll,
        relative_parameter_change=rel_p,
        termination_reason=termination_reason,
        runtime=runtime,
        converged=converged,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICAL DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════

def _aic(log_likelihood: float, k: int) -> float:
    """Akaike Information Criterion: AIC = 2k − 2ℓ."""
    return float(2 * k - 2 * log_likelihood)


def _bic(log_likelihood: float, k: int, n: int) -> float:
    """Bayesian Information Criterion: BIC = k·ln(n) − 2ℓ."""
    if n <= 0:
        return float("nan")
    return float(k * math.log(n) - 2 * log_likelihood)


def _aicc(log_likelihood: float, k: int, n: int) -> float:
    """Small-sample-corrected AIC.  Undefined (returns +inf) when
    n − k − 1 ≤ 0, i.e. too few observations relative to parameters."""
    aic = _aic(log_likelihood, k)
    denom = n - k - 1
    if denom <= 0:
        return float("inf")
    return float(aic + (2 * k * (k + 1)) / denom)


def _deviance(log_likelihood: float) -> float:
    """−2ℓ.  The raw building block for likelihood-ratio tests."""
    return float(-2.0 * log_likelihood)


def _censoring_rate(dataset: SurvivalDataset) -> tuple[float, int, int]:
    """Returns (censoring_rate, sample_size, failure_count)."""
    delta = np.asarray(dataset.delta)
    n = int(delta.shape[0])
    failures = int(np.sum(delta))
    rate = float(1.0 - failures / n) if n > 0 else float("nan")
    return rate, n, failures


def _likelihood_ratio_statistic(ll_full: float, ll_reduced: float) -> float:
    """LR = −2(ℓ_reduced − ℓ_full) ≥ 0 for a properly nested reduced model."""
    return float(max(0.0, -2.0 * (ll_reduced - ll_full)))


def _likelihood_ratio_pvalue(statistic: float, df: int) -> float:
    if df <= 0:
        return float("nan")
    return float(chi2.sf(statistic, df))


# ═══════════════════════════════════════════════════════════════════════════════
# AGREEMENT DIAGNOSTICS  (private — call via DiagnosticEngine.compare_solvers)
# ═══════════════════════════════════════════════════════════════════════════════

def _agreement_flag(beta_diff: float, eta_diff: float, tolerance: float) -> bool:
    return bool(beta_diff < tolerance and eta_diff < tolerance)


def _compare_solver_results(
    result_a: SolverResult,
    result_b: SolverResult,
    tolerance: float,
) -> AgreementDiagnostics:
    beta_diff = abs(result_a.estimate.beta - result_b.estimate.beta)
    eta_diff = abs(result_a.estimate.eta - result_b.estimate.eta)
    ll_diff = abs(result_a.log_likelihood - result_b.log_likelihood)

    grad_a = result_a.optimization.gradient_norm
    grad_b = result_b.optimization.gradient_norm
    gradient_diff = (
        abs(grad_a - grad_b)
        if grad_a is not None and grad_b is not None else None
    )

    cov_diff = None
    if result_a.inverse_hessian is not None and result_b.inverse_hessian is not None:
        cov_diff = float(np.linalg.norm(result_a.inverse_hessian - result_b.inverse_hessian))

    agreement = _agreement_flag(beta_diff, eta_diff, tolerance)

    if not agreement:
        log.warning(
            "Solver disagreement detected: Δβ=%.4e  Δη=%.4e  ΔLL=%.4e  (tol=%.4e)",
            beta_diff, eta_diff, ll_diff, tolerance,
        )

    return AgreementDiagnostics(
        beta_difference=beta_diff,
        eta_difference=eta_diff,
        ll_difference=ll_diff,
        gradient_difference=gradient_diff,
        covariance_difference=cov_diff,
        agreement=agreement,
        tolerance=tolerance,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# REPRODUCIBILITY DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════

def _dataset_hash(dataset: SurvivalDataset) -> str:
    """SHA-256 prefix of (T, δ) byte content."""
    h = hashlib.sha256()
    h.update(np.asarray(dataset.T).tobytes())
    h.update(np.asarray(dataset.delta).tobytes())
    return h.hexdigest()[:_HASH_TRUNCATION_LENGTH]


def _config_hash() -> str:
    """SHA-256 prefix of config.py source text.  Falls back to hashing the
    module's public attribute values if source introspection is unavailable
    (e.g. a frozen/compiled deployment)."""
    try:
        src = inspect.getsource(config)
    except (OSError, TypeError):
        src = repr(sorted(
            (k, v) for k, v in vars(config).items() if not k.startswith("_")
        ))
    return hashlib.sha256(src.encode()).hexdigest()[:_HASH_TRUNCATION_LENGTH]


def _git_commit() -> Optional[str]:
    """Short git commit hash, or None outside a repository / without git."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        commit = out.stdout.strip()
        return commit or None
    except (subprocess.SubprocessError, OSError):
        return None


def _hostname() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return "unknown"


def _platform_string() -> str:
    try:
        return platform.platform()
    except Exception:  # noqa: BLE001 — platform info must never raise
        return "unknown"


def _scipy_version() -> str:
    try:
        import scipy as _scipy
        return _scipy.__version__
    except ImportError:
        return "not_installed"


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC ENGINE  — the only public interface
# ═══════════════════════════════════════════════════════════════════════════════

class DiagnosticEngine:
    """
    Centralised computation of every diagnostic quantity in the pipeline.

    Every number that characterises solver health — a gradient norm, a
    condition number, an AIC, a cross-solver disagreement — passes through
    a method on this class.  No other module should call ``np.linalg.cond``,
    ``np.linalg.eigvalsh``, or compute an information criterion directly.

    Design note on the two ``[EXT]`` methods
    -----------------------------------------
    The originating specification enumerates eleven public methods.  Two
    more are exposed here, each filling a gap between a dataclass the spec
    itself defines and the eleven-method list that would otherwise leave
    that dataclass unreachable:

    - ``optimization_diagnostics()`` — the spec defines an
      ``OptimizationDiagnostics`` dataclass and states it must be
      "solver-independent" and "shared by SciPy, Newton, future MPC," but
      no method assembles it. Without this method, every solver would
      re-implement the same packaging logic, defeating the module's
      purpose.
    - ``likelihood_ratio_test()`` — the spec explicitly lists "Likelihood
      Ratio" under Statistical Diagnostics ("Everything needed by a
      reliability paper... These belong here. Not in solver."), but no
      method exposes it.

    Both are additive only; no method from the original eleven was renamed,
    removed, or altered in behaviour.
    """

    # ─────────────────────────────────────────────────────────────────────
    # Numerical diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def gradient_norm(gradient: NDArray[np.float64]) -> float:
        """‖∇ℓ‖₂."""
        return _gradient_norm(gradient)

    @staticmethod
    def step_norm(step: NDArray[np.float64]) -> float:
        """‖step‖₂."""
        return _step_norm(step)

    @staticmethod
    def relative_ll_change(ll_new: float, ll_old: float) -> float:
        """|Δℓ| / (|ℓ_old| + ε)."""
        return _relative_ll_change(ll_new, ll_old)

    @staticmethod
    def relative_parameter_change(
        beta_new: float, eta_new: float,
        beta_old: float, eta_old: float,
    ) -> float:
        """max(|Δβ|/|β|, |Δη|/|η|)."""
        return _relative_parameter_change(beta_new, eta_new, beta_old, eta_old)

    # ─────────────────────────────────────────────────────────────────────
    # Hessian diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def diagnose_hessian(
        hessian: NDArray[np.float64],
        *,
        symmetry_tol: Optional[float] = None,
        condition_threshold: Optional[float] = None,
        singularity_threshold: Optional[float] = None,
    ) -> HessianDiagnostics:
        """
        Full Hessian quality report: symmetry, determinant, condition
        number, eigenvalues, definiteness, rank, spectral radius.

        Thresholds default to ``config.HESSIAN_SYMMETRY_TOL``,
        ``config.HESSIAN_CONDITION_THRESHOLD``, and
        ``config.HESSIAN_SINGULARITY_THRESHOLD`` respectively, but may be
        overridden — e.g. by a unit test exercising a specific edge case.
        """
        sym_tol = symmetry_tol if symmetry_tol is not None else config.HESSIAN_SYMMETRY_TOL
        cond_thr = (
            condition_threshold if condition_threshold is not None
            else config.HESSIAN_CONDITION_THRESHOLD
        )
        sing_thr = (
            singularity_threshold if singularity_threshold is not None
            else config.HESSIAN_SINGULARITY_THRESHOLD
        )
        return _diagnose_hessian(hessian, sym_tol, cond_thr, sing_thr)

    # ─────────────────────────────────────────────────────────────────────
    # Covariance diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_covariance(
        hessian: NDArray[np.float64],
        covariance: Optional[NDArray[np.float64]],
    ) -> CovarianceDiagnostics:
        """
        Diagnose an already-computed covariance matrix.

        Parameters
        ----------
        hessian    : The Hessian the covariance was derived from — used
                     only to report ``condition_number`` (identical to
                     cond(Cov), since matrix inversion preserves condition
                     number exactly).
        covariance : Cov(θ̂) = [−H]⁻¹, typically from
                     ``derivatives.covariance(ctx)``.  May be None if the
                     Hessian was not negative definite at that point — this
                     method degrades gracefully rather than raising.

        Notes
        -----
        This method does NOT invert the Hessian.  That inversion is
        ``derivatives.py``'s responsibility (single source of truth for
        Cov(θ̂), per its own module contract).  This method only measures
        the result: correlation structure, positive-definiteness
        (independently re-verified via eigenvalues, never assumed from the
        caller), standard errors, and variance inflation.
        """
        cond = _hessian_condition_number(hessian)

        if covariance is None:
            return CovarianceDiagnostics(
                covariance_matrix=None,
                correlation_matrix=None,
                standard_errors=None,
                parameter_correlation=None,
                variance_inflation=None,
                positive_definite=False,
                condition_number=cond,
            )

        try:
            eigvals = np.linalg.eigvalsh(covariance)
            positive_definite = bool(np.all(eigvals > 0))
        except np.linalg.LinAlgError:
            positive_definite = False

        return CovarianceDiagnostics(
            covariance_matrix=covariance,
            correlation_matrix=_covariance_correlation_matrix(covariance),
            standard_errors=_covariance_standard_errors(covariance),
            parameter_correlation=_covariance_parameter_correlation(covariance),
            variance_inflation=_covariance_variance_inflation(covariance),
            positive_definite=positive_definite,
            condition_number=cond,
        )

    @staticmethod
    def compute_standard_errors(
        covariance: Optional[NDArray[np.float64]],
    ) -> Optional[tuple[float, float]]:
        """(SE_β, SE_η) = sqrt(diag(Cov)).  Lightweight accessor for callers
        that already have Cov and want SE without a full diagnostics report."""
        return _covariance_standard_errors(covariance)

    @staticmethod
    def compute_confidence_intervals(
        beta: float,
        eta: float,
        standard_errors: Optional[tuple[float, float]],
        z: Optional[float] = None,
    ) -> Optional[ConfidenceIntervals]:
        """
        Wald confidence intervals: θ̂ ± z · SE(θ̂).

        Returns None if ``standard_errors`` is None (i.e. covariance was not
        estimable).  ``z`` defaults to ``config.DEFAULT_Z_SCORE``.
        """
        if standard_errors is None:
            return None
        z_score = z if z is not None else config.DEFAULT_Z_SCORE
        se_beta, se_eta = standard_errors
        beta_lo, beta_hi = _confidence_interval_pair(beta, se_beta, z_score)
        eta_lo, eta_hi = _confidence_interval_pair(eta, se_eta, z_score)
        confidence_level = float(2.0 * norm.cdf(z_score) - 1.0)
        return ConfidenceIntervals(
            beta_lower=beta_lo,
            beta_upper=beta_hi,
            eta_lower=eta_lo,
            eta_upper=eta_hi,
            confidence_level=confidence_level,
            z_score=z_score,
        )

    # ─────────────────────────────────────────────────────────────────────
    # Optimization diagnostics  [EXT — see class docstring]
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def optimization_diagnostics(
        *,
        iterations: int,
        function_evaluations: int,
        gradient: NDArray[np.float64],
        step: Optional[NDArray[np.float64]] = None,
        log_likelihood_new: float,
        log_likelihood_old: Optional[float] = None,
        beta_new: float,
        eta_new: float,
        beta_old: Optional[float] = None,
        eta_old: Optional[float] = None,
        termination_reason: str,
        runtime: float,
        converged: bool,
    ) -> OptimizationDiagnostics:
        """
        Assemble a solver-independent ``OptimizationDiagnostics`` report.

        All arguments are keyword-only to prevent positional-argument
        transposition bugs (e.g. swapping ``beta_new``/``eta_new``), which
        is especially important given how many same-typed floats this
        signature accepts.
        """
        return _build_optimization_diagnostics(
            iterations=iterations,
            function_evaluations=function_evaluations,
            gradient=gradient,
            step=step,
            log_likelihood_new=log_likelihood_new,
            log_likelihood_old=log_likelihood_old,
            beta_new=beta_new,
            eta_new=eta_new,
            beta_old=beta_old,
            eta_old=eta_old,
            termination_reason=termination_reason,
            runtime=runtime,
            converged=converged,
        )

    # ─────────────────────────────────────────────────────────────────────
    # Statistical diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_information_criteria(
        log_likelihood: float,
        dataset: SurvivalDataset,
        parameter_count: int = _DEFAULT_PARAMETER_COUNT,
    ) -> StatisticalDiagnostics:
        """
        Full statistical report: AIC, BIC, AICc, deviance, censoring rate,
        sample size, failure count — everything a results table needs.
        """
        rate, n, failures = _censoring_rate(dataset)
        return StatisticalDiagnostics(
            log_likelihood=log_likelihood,
            aic=_aic(log_likelihood, parameter_count),
            bic=_bic(log_likelihood, parameter_count, n),
            aicc=_aicc(log_likelihood, parameter_count, n),
            deviance=_deviance(log_likelihood),
            censoring_rate=rate,
            sample_size=n,
            failure_count=failures,
            parameter_count=parameter_count,
        )

    @staticmethod
    def likelihood_ratio_test(
        log_likelihood_full: float,
        log_likelihood_reduced: float,
        degrees_of_freedom: int,
    ) -> tuple[float, float]:
        """
        Likelihood-ratio test between a full and a nested reduced model.

        [EXT — see class docstring]

        Returns
        -------
        (statistic, p_value) : LR = −2(ℓ_reduced − ℓ_full), and the
        corresponding upper-tail χ² p-value at ``degrees_of_freedom``.

        Example
        -------
        Comparing a fitted Weibull (k=2) against an exponential restriction
        (β fixed at 1, k=1): degrees_of_freedom = 2 − 1 = 1.
        """
        statistic = _likelihood_ratio_statistic(log_likelihood_full, log_likelihood_reduced)
        p_value = _likelihood_ratio_pvalue(statistic, degrees_of_freedom)
        return statistic, p_value

    # ─────────────────────────────────────────────────────────────────────
    # Agreement diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def compare_solvers(
        result_a: SolverResult,
        result_b: SolverResult,
        tolerance: Optional[float] = None,
    ) -> AgreementDiagnostics:
        """
        Cross-solver agreement check (e.g. Newton vs. SciPy).

        Operates purely on the canonical ``SolverResult`` contract, so it
        is reusable for any pair of solvers — including a future MPC
        solver — without this module knowing anything about how either
        solver works internally.  ``tolerance`` defaults to
        ``config.AGREEMENT_TOL``.
        """
        tol = tolerance if tolerance is not None else config.AGREEMENT_TOL
        return _compare_solver_results(result_a, result_b, tol)

    # ─────────────────────────────────────────────────────────────────────
    # Reproducibility diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def reproducibility_metadata(
        dataset: SurvivalDataset,
        solver_version: str = "unknown",
    ) -> ReproducibilityMetadata:
        """
        Capture the full computational context for a Springer appendix:
        interpreter/library versions, dataset and config fingerprints, git
        commit, host, and generation timestamp.
        """
        return ReproducibilityMetadata(
            python_version=sys.version,
            numpy_version=np.__version__,
            scipy_version=_scipy_version(),
            dataset_hash=_dataset_hash(dataset),
            config_hash=_config_hash(),
            git_commit=_git_commit(),
            timestamp=datetime.now(timezone.utc).isoformat(),
            hostname=_hostname(),
            platform=_platform_string(),
            solver_version=solver_version,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "HessianDiagnostics",
    "CovarianceDiagnostics",
    "ConfidenceIntervals",
    "OptimizationDiagnostics",
    "StatisticalDiagnostics",
    "AgreementDiagnostics",
    "ReproducibilityMetadata",
    "DiagnosticEngine",
]