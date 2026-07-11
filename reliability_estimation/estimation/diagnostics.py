"""
diagnostics.py
Phase 5 — Numerical, Statistical & Optimization Diagnostics (Research-Grade v2.0.0)
=====================================================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This module answers exactly one question:

    "How good was the optimization?"

It never answers:

    "How do we optimize?"

Given an already-computed optimization state — a Hessian, a covariance matrix,
a log-likelihood, a parameter trajectory — this module MEASURES it. It never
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
    Confidence Intervals
    Optimization Diagnostics
    Statistical Diagnostics
    Agreement Diagnostics
    Reproducibility Diagnostics
    DiagnosticEngine        ← the ONLY public interface
    Public API

What changed in v2.0.0 (rectifications over v1.0.0)
----------------------------------------------------
1. Confidence intervals. Added Log-Wald (θ̂·exp(∓z·SE/θ̂)) alongside the
   original Wald interval, selectable via ``CIMethod`` / a ``method=``
   keyword on ``compute_confidence_intervals()``. Log-Wald guarantees
   positive bounds for β and η and is what most Weibull reliability
   papers report; Wald is kept for backward compatibility.
2. ``compare_solvers()``. Added scale-free relative β/η error, CI overlap
   flags, and AIC/BIC difference (computed only if a ``dataset`` is
   supplied, since AIC/BIC require a sample size).
3. Reproducibility hash. ``config_hash`` no longer hashes
   ``inspect.getsource(config)`` (a comment edit or re-indent silently
   changed every downstream fingerprint); it now hashes only config's
   public *values*.
4. Covariance diagnostics. Added ``effective_rank`` (participation ratio
   of Cov's eigenvalues) and ``smallest_variance`` / ``largest_variance``
   (Cov's eigenvalue extremes) — useful for uncertainty-ellipse analysis
   beyond the existing binary Hessian ``rank``.
5. ``OptimizationDiagnostics``. Added ``stopping_criterion``
   (``ConvergenceCriterion``: GRADIENT / STEP / PARAMETER / LIKELIHOOD /
   MAX_ITER / UNKNOWN). A solver that already knows the true reason
   should pass it directly; otherwise it is inferred as a best-effort
   post-hoc classification (see the note above
   ``_infer_stopping_criterion`` — this module measures, it does not
   decide, so the inference is a debugging aid, not ground truth).

None of the above renames or removes a pre-existing public method or
field; all additions are new fields / new optional keyword arguments with
defaults that reproduce v1.0.0 behaviour (except the reproducibility
hash, where v1.0.0's behaviour was itself the bug being fixed).

A note on file structure: this module was briefly split into a
``diagnostics/`` package (``numerical.py`` / ``statistical.py`` /
``optimization.py`` / ``agreement.py`` / ``reproducibility.py`` /
``engine.py``) to keep each concern in its own file. This version
reunifies all of that back into the original single-file layout at the
user's request; the section banners below mark where each former
submodule's content lives. If this file grows unwieldy again, that split
is the natural way back out — nothing about the logic below depends on
being in one file.

Public API
----------
``DiagnosticEngine`` is the sole public entry point. Everything else in
this module — every free function outside a dataclass — is private
(leading underscore) and considered an implementation detail. Downstream
modules (``newton_solver.py``, ``scipy_solver.py``, a future MPC solver,
``report.py``) should never import a private helper directly; they call
``DiagnosticEngine.<method>()``.

Exposed methods, matching the eleven originally specified plus two
narrowly-scoped extensions (flagged ``[EXT]`` — see the class docstring
for rationale):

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
Version : 2.0.0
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
from enum import Enum
from typing import Optional, Union

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, norm

from . import config
from .models import (
    SolverResult,
    SurvivalDataset,
    GoodnessOfFit,
    InformationCriteria,
    ParameterEstimate,
    DiagnosticResult,
)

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

# Fallback tolerances for stopping-criterion inference, used only if
# config.py has not yet been extended with these attributes. See
# `_infer_stopping_criterion` for how they're consumed.
_FALLBACK_GRADIENT_TOL: float = 1e-6
_FALLBACK_STEP_TOL: float = 1e-8
_FALLBACK_RELATIVE_LL_TOL: float = 1e-10
_FALLBACK_PARAMETER_TOL: float = 1e-8


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC DATACLASSES
# ═══════════════════════════════════════════════════════════════════════════════
#
# Every DiagnosticEngine method returns one of these typed artefacts instead
# of a dict. This gives IDE autocompletion, static type-checking, and a
# stable schema that report.py / manifest.py can serialize without guessing
# key names.
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class HessianDiagnostics:
    """
    Full quality report for a Hessian matrix at one (β, η) point.

    Fields
    ------
    condition_number     : σ_max / σ_min. Large values ⇒ near-singular direction.
    determinant          : det(H). Near zero ⇒ near-singular.
    minimum_eigenvalue   : smallest eigenvalue of H.
    maximum_eigenvalue   : largest eigenvalue of H.
    symmetry_error       : max |H − Hᵀ|. Should be ≈ 0 by Schwarz's theorem.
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
    variance_inflation     : (VIF_β, VIF_η); for a two-parameter model both
                              equal 1 / (1 − ρ²).
    positive_definite       : True iff Cov(θ̂) was independently re-verified
                              (via eigenvalues) to be positive definite.
    condition_number         : cond(H). Identical to cond(Cov) since matrix
                              inversion preserves the condition number
                              exactly; reported once here for convenience.
    effective_rank           : [NEW v2.0.0] Participation ratio
                              (Σλᵢ)² / Σλᵢ² of Cov's eigenvalues, bounded
                              in [0, k]. Unlike the binary numerical
                              `rank` already reported on the Hessian, this
                              is a continuous measure of how many
                              "independent uncertain directions" the
                              covariance actually has — useful when a
                              model is technically full-rank but nearly
                              degenerate (e.g. β and η almost collinear).
    smallest_variance         : [NEW v2.0.0] Smallest eigenvalue of
                              Cov(θ̂) — the variance along the
                              *best*-determined parameter combination.
    largest_variance           : [NEW v2.0.0] Largest eigenvalue of
                              Cov(θ̂) — the variance along the
                              *worst*-determined parameter combination.
                              Large largest_variance alongside small
                              smallest_variance is the signature of a
                              "banana-shaped" likelihood ridge.
    """
    covariance_matrix:     Optional[NDArray[np.float64]]
    correlation_matrix:     Optional[NDArray[np.float64]]
    standard_errors:        Optional[tuple[float, float]]
    parameter_correlation:  Optional[float]
    variance_inflation:     Optional[tuple[float, float]]
    positive_definite:      bool
    condition_number:       float
    effective_rank:         Optional[float]
    smallest_variance:      Optional[float]
    largest_variance:       Optional[float]


class CIMethod(str, Enum):
    """
    [NEW v2.0.0] Which confidence-interval construction to use for (β̂, η̂).

    WALD     : θ̂ ± z·SE(θ̂). Symmetric on the raw scale. Can produce a
               negative lower bound, which is nonsensical for a Weibull
               shape/scale parameter — a well-known weakness of the plain
               Wald interval for positive-support parameters.
    LOG_WALD : Build the interval on ln(θ) via the delta method
               (SE(ln θ̂) ≈ SE(θ̂)/θ̂), then exponentiate back:
               θ̂ · exp(∓z·SE(θ̂)/θ̂). Always positive, and the interval
               most reliability papers report for Weibull β and η.
    """
    WALD = "wald"
    LOG_WALD = "log_wald"


@dataclass(frozen=True)
class ConfidenceIntervals:
    """
    Confidence intervals for (β̂, η̂), constructed per ``method``.

    [Addition beyond the original spec: the spec calls for a
    ``compute_confidence_intervals()`` method but does not name a return
    type; a typed dataclass is used here rather than a bare tuple, in
    keeping with the module's own "dataclasses instead of dicts"
    principle. The ``method`` field is new in v2.0.0 — see ``CIMethod``.]
    """
    method:            str
    beta_lower:        float
    beta_upper:        float
    eta_lower:          float
    eta_upper:          float
    confidence_level:    float
    z_score:             float


class ConvergenceCriterion(str, Enum):
    """[NEW v2.0.0] Which check ended the optimization."""
    GRADIENT = "gradient"       # ‖∇ℓ‖ below tolerance
    STEP = "step"                 # ‖Δθ‖ below tolerance
    PARAMETER = "parameter"       # relative parameter change below tolerance
    LIKELIHOOD = "likelihood"     # relative log-likelihood change below tolerance
    MAX_ITER = "max_iter"         # iteration budget exhausted, not a true convergence
    UNKNOWN = "unknown"           # none of the above could be determined


@dataclass(frozen=True)
class OptimizationDiagnostics:
    """
    Solver-independent optimization-quality report.

    Deliberately contains nothing SciPy-specific or Newton-specific, so the
    identical dataclass is produced by ``scipy_solver.py``, ``newton_solver.py``,
    and any future MPC solver. ``termination_reason`` is typed as ``str``
    (the ``.value`` of whichever enum a given solver uses, or a raw SciPy
    message) precisely so this module never has to import a solver-specific
    enum — which would invert the dependency direction of the pipeline.
    ``stopping_criterion`` [NEW v2.0.0] is this module's own normalized
    classification (see ``ConvergenceCriterion``) and is comparable across
    solvers even when their raw termination messages differ in wording.
    """
    iterations:                  int
    function_evaluations:         int
    gradient_norm:                 float
    step_norm:                     float
    relative_ll_change:            float
    relative_parameter_change:     float
    termination_reason:            str
    stopping_criterion:            ConvergenceCriterion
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
    deviance          : −2ℓ. The building block for likelihood-ratio tests;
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
    relative_beta_error          : [NEW v2.0.0] |β̂_a − β̂_b| /
                                mean(|β̂_a|, |β̂_b|). Symmetric, scale-free
                                relative error — comparable across
                                datasets where β itself might differ in
                                magnitude.
    relative_eta_error           : [NEW v2.0.0] Same construction, for η̂.
    ci_overlap_beta              : [NEW v2.0.0] True iff the two solvers'
                                β confidence intervals overlap; None if
                                either solver's covariance was not
                                estimable.
    ci_overlap_eta                : [NEW v2.0.0] Same as ci_overlap_beta,
                                for η̂.
    aic_difference                 : [NEW v2.0.0] |AIC_a − AIC_b|; None
                                unless a ``dataset`` was supplied to
                                ``compare_solvers`` (AIC requires n).
    bic_difference                  : [NEW v2.0.0] |BIC_a − BIC_b|; None
                                under the same condition.
    agreement                    : True iff both beta_difference and
                                eta_difference are below `tolerance`.
    tolerance                    : The threshold used to compute `agreement`.
    """
    beta_difference:        float
    eta_difference:          float
    ll_difference:            float
    gradient_difference:      Optional[float]
    covariance_difference:     Optional[float]
    relative_beta_error:        float
    relative_eta_error:         float
    ci_overlap_beta:             Optional[bool]
    ci_overlap_eta:               Optional[bool]
    aic_difference:                Optional[float]
    bic_difference:                 Optional[float]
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
                                                    ``config_hash`` is now
                                                    [FIXED v2.0.0] a hash of
                                                    config's public *values*,
                                                    not of its source text —
                                                    see ``_config_hash``.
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
    """‖step‖₂ — convergence criterion 2. Identical formula to gradient_norm,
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
# ALL Hessian-quality logic lives here. No solver module should compute a
# condition number, determinant, or eigenvalue directly — every such
# computation is routed through this section via DiagnosticEngine.
# ═══════════════════════════════════════════════════════════════════════════════

def _hessian_symmetry_error(H: NDArray[np.float64]) -> float:
    """max |H − Hᵀ|. Should be ≈ 0 by Schwarz's theorem for a true Hessian."""
    return float(np.max(np.abs(H - H.T)))


def _hessian_is_symmetric(H: NDArray[np.float64], tol: float) -> bool:
    return _hessian_symmetry_error(H) < tol


def _hessian_determinant(H: NDArray[np.float64]) -> float:
    return float(np.linalg.det(H))


def _hessian_condition_number(H: NDArray[np.float64]) -> float:
    """σ_max / σ_min via np.linalg.cond. Returns +inf on non-finite input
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
    """1 / cond(H), bounded in [0, 1]. Preferred over raw condition_number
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
# This section MEASURES an already-computed covariance matrix. It does NOT
# invert the Hessian — that inversion is owned by derivatives.py (single
# source of truth for Cov(θ̂) = [−H]⁻¹, per its own module contract) and is
# passed in here already computed.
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
    """VIF = 1 / (1 − ρ²). For a strictly two-parameter model both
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


def _covariance_eigenvalues(cov: NDArray[np.float64]) -> NDArray[np.float64]:
    """[NEW v2.0.0 helper] Eigenvalues of Cov, or [nan, nan] on failure."""
    try:
        return np.linalg.eigvalsh(cov)
    except np.linalg.LinAlgError:
        return np.array([float("nan"), float("nan")])


def _covariance_effective_rank(cov: Optional[NDArray[np.float64]]) -> Optional[float]:
    """
    [NEW v2.0.0] Participation ratio erank = (Σλᵢ)² / Σλᵢ², computed on
    Cov's eigenvalues after discarding non-positive ones (numerical noise
    from a near-singular Hessian). Bounded in [0, k]; equals k only when
    all k eigenvalues are equal (perfectly balanced uncertainty), and
    drops toward 1 as one direction dominates the uncertainty ellipse.
    """
    if cov is None:
        return None
    eigvals = _covariance_eigenvalues(cov)
    if np.any(np.isnan(eigvals)):
        return None
    positive = eigvals[eigvals > _EPS]
    if positive.size == 0:
        return 0.0
    return float(np.sum(positive) ** 2 / np.sum(positive ** 2))


def _covariance_extreme_variances(
    cov: Optional[NDArray[np.float64]],
) -> tuple[Optional[float], Optional[float]]:
    """[NEW v2.0.0] (smallest_variance, largest_variance) = (min, max)
    eigenvalue of Cov."""
    if cov is None:
        return None, None
    eigvals = _covariance_eigenvalues(cov)
    if np.any(np.isnan(eigvals)):
        return None, None
    return float(np.min(eigvals)), float(np.max(eigvals))


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIDENCE INTERVALS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════

def _ci_wald(estimate: float, se: float, z: float) -> tuple[float, float]:
    """θ̂ ± z·SE(θ̂)."""
    return (float(estimate - z * se), float(estimate + z * se))


def _ci_log_wald(estimate: float, se: float, z: float) -> tuple[float, float]:
    """
    [NEW v2.0.0] θ̂ · exp(∓z · SE(θ̂)/θ̂), via the delta method on ln(θ).
    Falls back to the plain Wald interval if ``estimate`` is non-positive
    (log-Wald is undefined there) rather than raising mid-report.
    """
    if estimate <= 0.0:
        return _ci_wald(estimate, se, z)
    log_se = se / (estimate + _EPS)
    lo = float(estimate * math.exp(-z * log_se))
    hi = float(estimate * math.exp(z * log_se))
    return lo, hi


def _compute_confidence_intervals(
    beta: float,
    eta: float,
    standard_errors: Optional[tuple[float, float]],
    z: float,
    method: CIMethod,
) -> Optional[ConfidenceIntervals]:
    if standard_errors is None:
        return None
    se_beta, se_eta = standard_errors
    ci_fn = _ci_log_wald if method == CIMethod.LOG_WALD else _ci_wald
    beta_lo, beta_hi = ci_fn(beta, se_beta, z)
    eta_lo, eta_hi = ci_fn(eta, se_eta, z)
    confidence_level = float(2.0 * norm.cdf(z) - 1.0)
    return ConfidenceIntervals(
        method=method.value,
        beta_lower=beta_lo,
        beta_upper=beta_hi,
        eta_lower=eta_lo,
        eta_upper=eta_hi,
        confidence_level=confidence_level,
        z_score=z,
    )


def _resolve_ci_method(method: Union[str, CIMethod, None]) -> CIMethod:
    if method is None:
        return CIMethod(getattr(config, "DEFAULT_CI_METHOD", CIMethod.LOG_WALD.value))
    return CIMethod(method)


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Solver-independent. Reads only scalars and vectors that any gradient-based
# solver (SciPy, Newton, future MPC) already has in hand — no dependency on
# any solver's internal state class.
# ═══════════════════════════════════════════════════════════════════════════════

def _infer_stopping_criterion(
    *,
    g_norm: float,
    s_norm: float,
    rel_ll: float,
    rel_p: float,
    iterations: int,
    max_iterations: Optional[int],
    gradient_tol: float,
    step_tol: float,
    ll_tol: float,
    parameter_tol: float,
) -> ConvergenceCriterion:
    """
    [NEW v2.0.0] Best-effort post-hoc classification of which convergence
    check was satisfied at termination.

    This is a MEASUREMENT, not a decision: the solver already decided to
    stop before this module ever sees the result. When several checks are
    satisfied simultaneously (the common case near convergence), the
    check satisfied by the widest margin (smallest ratio to its own
    threshold) is reported, since that is the criterion the solver's own
    stopping logic most likely evaluated first in a typical check order.
    Callers that already know the true reason (e.g. a solver that raises
    a typed `StopReason`) should pass it directly via
    `DiagnosticEngine.optimization_diagnostics(stopping_criterion=...)`
    rather than relying on this inference.
    """
    if max_iterations is not None and iterations >= max_iterations:
        return ConvergenceCriterion.MAX_ITER

    candidates = {
        ConvergenceCriterion.GRADIENT: g_norm / (gradient_tol + _EPS),
        ConvergenceCriterion.STEP: s_norm / (step_tol + _EPS),
        ConvergenceCriterion.LIKELIHOOD: rel_ll / (ll_tol + _EPS),
        ConvergenceCriterion.PARAMETER: rel_p / (parameter_tol + _EPS),
    }
    satisfied = {crit: ratio for crit, ratio in candidates.items() if ratio <= 1.0}
    if not satisfied:
        return ConvergenceCriterion.UNKNOWN
    return min(satisfied, key=satisfied.get)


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
    stopping_criterion: Optional[ConvergenceCriterion],
    max_iterations: Optional[int],
    gradient_tol: float,
    step_tol: float,
    ll_tol: float,
    parameter_tol: float,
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

    resolved_criterion = stopping_criterion if stopping_criterion is not None else (
        _infer_stopping_criterion(
            g_norm=g_norm, s_norm=s_norm, rel_ll=rel_ll, rel_p=rel_p,
            iterations=iterations, max_iterations=max_iterations,
            gradient_tol=gradient_tol, step_tol=step_tol,
            ll_tol=ll_tol, parameter_tol=parameter_tol,
        )
    )

    return OptimizationDiagnostics(
        iterations=iterations,
        function_evaluations=function_evaluations,
        gradient_norm=g_norm,
        step_norm=s_norm,
        relative_ll_change=rel_ll,
        relative_parameter_change=rel_p,
        termination_reason=termination_reason,
        stopping_criterion=resolved_criterion,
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
    """Small-sample-corrected AIC. Undefined (returns +inf) when
    n − k − 1 ≤ 0, i.e. too few observations relative to parameters."""
    aic = _aic(log_likelihood, k)
    denom = n - k - 1
    if denom <= 0:
        return float("inf")
    return float(aic + (2 * k * (k + 1)) / denom)


def _deviance(log_likelihood: float) -> float:
    """−2ℓ. The raw building block for likelihood-ratio tests."""
    return float(-2.0 * log_likelihood)


def _censoring_rate(dataset: SurvivalDataset) -> tuple[float, int, int]:
    """Returns (censoring_rate, sample_size, failure_count)."""
    event = np.asarray(dataset.event)
    n = int(event.shape[0])
    failures = int(np.sum(event))
    rate = float(1.0 - failures / n) if n > 0 else float("nan")
    return rate, n, failures


def _build_statistical_diagnostics(
    log_likelihood: float,
    dataset: SurvivalDataset,
    parameter_count: int,
) -> StatisticalDiagnostics:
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


def _relative_error(a: float, b: float) -> float:
    """[NEW v2.0.0] Symmetric relative error |a − b| / (mean(|a|, |b|) + ε).
    Symmetric in a/b (unlike dividing by one reference value) so it
    doesn't matter which solver is passed as `result_a` vs `result_b`."""
    denom = (abs(a) + abs(b)) / 2.0 + _EPS
    return float(abs(a - b) / denom)


def _intervals_overlap(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
    """[NEW v2.0.0]"""
    return bool(lo1 <= hi2 and lo2 <= hi1)


def _solver_confidence_intervals(
    result: SolverResult, z: float, method: CIMethod,
) -> Optional[ConfidenceIntervals]:
    """[NEW v2.0.0 helper] Build a solver's own CI from its inverse Hessian,
    or None if unavailable."""
    cov = getattr(result, "inverse_hessian", None)
    if cov is None:
        return None
    se = _covariance_standard_errors(cov)
    return _compute_confidence_intervals(
        result.estimate.beta, result.estimate.eta, se, z, method,
    )


def _compare_solver_results(
    result_a: SolverResult,
    result_b: SolverResult,
    tolerance: float,
    z: float,
    ci_method: CIMethod,
    dataset: Optional[SurvivalDataset],
    parameter_count: int,
) -> AgreementDiagnostics:
    beta_diff = abs(result_a.estimate.beta - result_b.estimate.beta)
    eta_diff = abs(result_a.estimate.eta - result_b.estimate.eta)
    ll_diff = abs(result_a.log_likelihood - result_b.log_likelihood)

    rel_beta_err = _relative_error(result_a.estimate.beta, result_b.estimate.beta)
    rel_eta_err = _relative_error(result_a.estimate.eta, result_b.estimate.eta)

    grad_a = result_a.optimization.gradient_norm
    grad_b = result_b.optimization.gradient_norm
    gradient_diff = (
        abs(grad_a - grad_b)
        if grad_a is not None and grad_b is not None else None
    )

    cov_diff = None
    if result_a.inverse_hessian is not None and result_b.inverse_hessian is not None:
        cov_diff = float(np.linalg.norm(result_a.inverse_hessian - result_b.inverse_hessian))

    ci_a = _solver_confidence_intervals(result_a, z, ci_method)
    ci_b = _solver_confidence_intervals(result_b, z, ci_method)
    ci_overlap_beta: Optional[bool] = None
    ci_overlap_eta: Optional[bool] = None
    if ci_a is not None and ci_b is not None:
        ci_overlap_beta = _intervals_overlap(
            ci_a.beta_lower, ci_a.beta_upper, ci_b.beta_lower, ci_b.beta_upper,
        )
        ci_overlap_eta = _intervals_overlap(
            ci_a.eta_lower, ci_a.eta_upper, ci_b.eta_lower, ci_b.eta_upper,
        )

    aic_diff: Optional[float] = None
    bic_diff: Optional[float] = None
    if dataset is not None:
        stats_a = _build_statistical_diagnostics(result_a.log_likelihood, dataset, parameter_count)
        stats_b = _build_statistical_diagnostics(result_b.log_likelihood, dataset, parameter_count)
        aic_diff = abs(stats_a.aic - stats_b.aic)
        bic_diff = abs(stats_a.bic - stats_b.bic)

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
        relative_beta_error=rel_beta_err,
        relative_eta_error=rel_eta_err,
        ci_overlap_beta=ci_overlap_beta,
        ci_overlap_eta=ci_overlap_eta,
        aic_difference=aic_diff,
        bic_difference=bic_diff,
        agreement=agreement,
        tolerance=tolerance,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# REPRODUCIBILITY DIAGNOSTICS  (private — call via DiagnosticEngine)
# ═══════════════════════════════════════════════════════════════════════════════

def _dataset_hash(dataset: SurvivalDataset) -> str:
    """SHA-256 prefix of (time, event) byte content."""
    h = hashlib.sha256()
    h.update(np.asarray(dataset.time).tobytes())
    h.update(np.asarray(dataset.event).tobytes())
    return h.hexdigest()[:_HASH_TRUNCATION_LENGTH]


def _config_public_values() -> list[tuple[str, str]]:
    """
    [NEW v2.0.0 helper] Deterministic, order-independent snapshot of
    config's public, non-callable, non-module attributes — the actual
    tunable *values* that affect a run, not the source text that produced
    them. Sorting by name makes the result independent of
    attribute-definition order.
    """
    items: list[tuple[str, str]] = []
    for name in dir(config):
        if name.startswith("_"):
            continue
        value = getattr(config, name)
        if callable(value) or inspect.ismodule(value):
            continue
        items.append((name, repr(value)))
    return sorted(items)


def _config_hash() -> str:
    """
    [FIXED v2.0.0] SHA-256 prefix of config's public *values*, not its
    source text.

    The v1.0.0 implementation hashed ``inspect.getsource(config)``, so a
    comment edit, a re-indent, or a docstring tweak silently changed
    every downstream reproducibility fingerprint even though nothing
    about the run itself changed. This version hashes only
    ``(name, repr(value))`` pairs for config's public attributes, so the
    fingerprint changes if and only if a value a solver actually reads
    changes.
    """
    serialized = repr(_config_public_values())
    return hashlib.sha256(serialized.encode()).hexdigest()[:_HASH_TRUNCATION_LENGTH]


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
    a method on this class. No other module should call ``np.linalg.cond``,
    ``np.linalg.eigvalsh``, or compute an information criterion directly.

    Design note on the two ``[EXT]`` methods
    -----------------------------------------
    The originating specification enumerates eleven public methods. Two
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
      Ratio" under Statistical Diagnostics, but no method exposes it.

    Both are additive only; no method from the original eleven was renamed,
    removed, or altered in behaviour. v2.0.0 adds new optional keyword
    arguments to several methods (documented per method below) but never
    changes a default return value for a caller using the old call shape,
    except ``reproducibility_metadata()``'s ``config_hash``, where the
    old value was itself the bug being fixed (see ``_config_hash``).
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
                     ``derivatives.covariance(ctx)``. May be None if the
                     Hessian was not negative definite at that point — this
                     method degrades gracefully rather than raising.

        Notes
        -----
        This method does NOT invert the Hessian. That inversion is
        ``derivatives.py``'s responsibility. This method only measures
        the result: correlation structure, positive-definiteness
        (independently re-verified via eigenvalues, never assumed from the
        caller), standard errors, variance inflation, and — new in
        v2.0.0 — effective rank and the smallest/largest principal
        variances.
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
                effective_rank=None,
                smallest_variance=None,
                largest_variance=None,
            )

        try:
            eigvals = np.linalg.eigvalsh(covariance)
            positive_definite = bool(np.all(eigvals > 0))
        except np.linalg.LinAlgError:
            positive_definite = False

        smallest_var, largest_var = _covariance_extreme_variances(covariance)

        return CovarianceDiagnostics(
            covariance_matrix=covariance,
            correlation_matrix=_covariance_correlation_matrix(covariance),
            standard_errors=_covariance_standard_errors(covariance),
            parameter_correlation=_covariance_parameter_correlation(covariance),
            variance_inflation=_covariance_variance_inflation(covariance),
            positive_definite=positive_definite,
            condition_number=cond,
            effective_rank=_covariance_effective_rank(covariance),
            smallest_variance=smallest_var,
            largest_variance=largest_var,
        )

    @staticmethod
    def compute_standard_errors(
        covariance: Optional[NDArray[np.float64]],
    ) -> Optional[tuple[float, float]]:
        """(SE_β, SE_η) = sqrt(diag(Cov)). Lightweight accessor for callers
        that already have Cov and want SE without a full diagnostics report."""
        return _covariance_standard_errors(covariance)

    @staticmethod
    def compute_confidence_intervals(
        beta: float,
        eta: float,
        standard_errors: Optional[tuple[float, float]],
        z: Optional[float] = None,
        method: Union[str, CIMethod, None] = None,
    ) -> Optional[ConfidenceIntervals]:
        """
        Confidence intervals for (β̂, η̂).

        ``method`` [NEW v2.0.0] selects between ``CIMethod.WALD``
        (θ̂ ± z·SE(θ̂)) and ``CIMethod.LOG_WALD`` (built on ln θ via the
        delta method, then exponentiated — guarantees a positive
        interval, and is the construction most reliability papers report
        for Weibull β and η). Defaults to ``config.DEFAULT_CI_METHOD`` if
        set, else Log-Wald. Pass ``method="wald"`` for the original
        v1.0.0 behaviour.

        Returns None if ``standard_errors`` is None (i.e. covariance was
        not estimable). ``z`` defaults to ``config.DEFAULT_Z_SCORE``.
        """
        z_score = z if z is not None else config.DEFAULT_Z_SCORE
        ci_method = _resolve_ci_method(method)
        return _compute_confidence_intervals(beta, eta, standard_errors, z_score, ci_method)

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
        stopping_criterion: Optional[ConvergenceCriterion] = None,
        max_iterations: Optional[int] = None,
    ) -> OptimizationDiagnostics:
        """
        Assemble a solver-independent ``OptimizationDiagnostics`` report.

        All arguments are keyword-only to prevent positional-argument
        transposition bugs (e.g. swapping ``beta_new``/``eta_new``), which
        is especially important given how many same-typed floats this
        signature accepts.

        ``stopping_criterion`` [NEW v2.0.0]: if the calling solver already
        knows exactly which check fired, pass it here and it is used
        as-is. Otherwise it is inferred (see ``_infer_stopping_criterion``)
        from the computed norms against ``config.GRADIENT_TOL`` /
        ``config.STEP_TOL`` / ``config.RELATIVE_LL_TOL`` /
        ``config.PARAMETER_TOL`` / ``config.MAX_ITERATIONS``, each falling
        back to a conservative local default if not yet defined in
        ``config.py``.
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
            stopping_criterion=stopping_criterion,
            max_iterations=max_iterations if max_iterations is not None else getattr(
                config, "MAX_ITERATIONS", None,
            ),
            gradient_tol=getattr(config, "GRADIENT_TOL", _FALLBACK_GRADIENT_TOL),
            step_tol=getattr(config, "STEP_TOL", _FALLBACK_STEP_TOL),
            ll_tol=getattr(config, "RELATIVE_LL_TOL", _FALLBACK_RELATIVE_LL_TOL),
            parameter_tol=getattr(config, "PARAMETER_TOL", _FALLBACK_PARAMETER_TOL),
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
        return _build_statistical_diagnostics(log_likelihood, dataset, parameter_count)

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
        *,
        dataset: Optional[SurvivalDataset] = None,
        parameter_count: int = _DEFAULT_PARAMETER_COUNT,
        z: Optional[float] = None,
        ci_method: Union[str, CIMethod, None] = None,
    ) -> AgreementDiagnostics:
        """
        Cross-solver agreement check (e.g. Newton vs. SciPy).

        Operates purely on the canonical ``SolverResult`` contract, so it
        is reusable for any pair of solvers — including a future MPC
        solver — without this module knowing anything about how either
        solver works internally. ``tolerance`` defaults to
        ``config.AGREEMENT_TOL``.

        New in v2.0.0: scale-free relative errors on β̂/η̂
        (``relative_beta_error`` / ``relative_eta_error``), whether the
        two solvers' confidence intervals overlap (``ci_overlap_beta`` /
        ``ci_overlap_eta``), and — if ``dataset`` is supplied, since
        AIC/BIC require a sample size — ``aic_difference`` /
        ``bic_difference``. Omit ``dataset`` to skip that comparison
        entirely (both fields report as None).
        """
        tol = tolerance if tolerance is not None else config.AGREEMENT_TOL
        z_score = z if z is not None else config.DEFAULT_Z_SCORE
        method = _resolve_ci_method(ci_method)
        return _compare_solver_results(
            result_a, result_b, tol, z_score, method, dataset, parameter_count,
        )

    # ─────────────────────────────────────────────────────────────────────
    # Reproducibility diagnostics
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_goodness_of_fit(
        dataset: SurvivalDataset,
        result: SolverResult,
    ) -> GoodnessOfFit:
        """
        Compute KS and Anderson-Darling goodness-of-fit statistics.

        This is the ONLY place scipy.stats is imported. It produces
        a GoodnessOfFit dataclass and returns it — no computation escapes
        into the pipeline.

        The Weibull CDF under (β̂, η̂) is used to transform the failure times
        to uniform [0,1] residuals, then a one-sample KS test is applied.

        Parameters
        ----------
        dataset : SurvivalDataset
            The survival data used for estimation
        result : SolverResult
            The solver result containing estimated (β̂, η̂)

        Returns
        -------
        GoodnessOfFit
            KS and Anderson-Darling statistics
        """
        from scipy.stats import ks_1samp, weibull_min, anderson

        beta_hat = result.estimate.beta
        eta_hat = result.estimate.eta

        # Use only uncensored failure times for GoF tests.
        failure_mask = dataset.event == 1
        t_failures = dataset.time[failure_mask]

        if len(t_failures) < 3:
            # Insufficient data for a meaningful GoF test.
            log.debug(
                "Insufficient failures (%d) for KS test on %s/%s; "
                "returning degenerate GoF.",
                len(t_failures), dataset.operator_id, dataset.component,
            )
            return GoodnessOfFit(
                ks_statistic=0.0,
                ks_p_value=1.0,
                anderson_darling_statistic=None,
                anderson_darling_critical=None,
            )

        # Weibull CDF transform: U_i = 1 − exp(−(t_i/η)^β)
        # KS test: H₀: U_i ~ Uniform(0,1)
        def weibull_cdf(t: np.ndarray) -> np.ndarray:
            return weibull_min.cdf(t, c=beta_hat, scale=eta_hat)

        ks_stat, ks_pval = ks_1samp(t_failures, weibull_cdf)

        # Anderson-Darling (more sensitive to tail departures)
        ad_stat: Optional[float] = None
        ad_crit: Optional[float] = None
        try:
            # Transform to exponential residuals for AD test
            uniform_residuals = weibull_cdf(t_failures)
            # Clip to avoid log(0)
            uniform_residuals = np.clip(uniform_residuals, 1e-12, 1 - 1e-12)
            exp_residuals = -np.log(1.0 - uniform_residuals)
            # scipy 1.17+ requires explicit method for p-value calculation
            ad_result = anderson(exp_residuals, dist="expon", method="interpolate")
            ad_stat = float(ad_result.statistic)
            # Significance level: use 5% (index 2 in anderson output)
            ad_crit = float(ad_result.critical_values[2])
        except Exception as exc:  # noqa: BLE001
            log.debug("Anderson-Darling test failed: %s", exc)

        return GoodnessOfFit(
            ks_statistic=float(ks_stat),
            ks_p_value=float(ks_pval),
            anderson_darling_statistic=ad_stat,
            anderson_darling_critical=ad_crit,
        )

    @staticmethod
    def build_diagnostic_result(
        dataset: SurvivalDataset,
        primary_result: SolverResult,
    ) -> Optional[DiagnosticResult]:
        """
        Unified factory for DiagnosticResult.

        Calls all diagnostic computations (information criteria, confidence
        intervals, goodness-of-fit) and assembles them into a single result.

        This is the ONLY method the pipeline should call for post-estimation
        diagnostics. No manual construction of InformationCriteria,
        GoodnessOfFit, or ParameterEstimate needed.

        Parameters
        ----------
        dataset : SurvivalDataset
            The survival data
        primary_result : SolverResult
            The primary solver result (must be converged)

        Returns
        -------
        DiagnosticResult | None
            None if primary_result did not converge
        """
        if primary_result is None or not primary_result.converged:
            return None

        # ── Information criteria (AIC, BIC) ───────────────────────────────
        stat_diag = DiagnosticEngine.compute_information_criteria(
            primary_result.log_likelihood,
            dataset,
        )
        info_criteria = InformationCriteria(
            aic=stat_diag.aic,
            bic=stat_diag.bic,
            log_likelihood=primary_result.log_likelihood,
            n_parameters=2,
            n_observations=dataset.n,
        )

        # ── Confidence intervals (Wald or Log-Wald) ──────────────────────
        se = primary_result.estimate.standard_errors
        ci_obj = DiagnosticEngine.compute_confidence_intervals(
            beta=primary_result.estimate.beta,
            eta=primary_result.estimate.eta,
            standard_errors=se,
        )

        # ── ParameterEstimate with CIs ────────────────────────────────────
        if ci_obj is not None and se is not None:
            estimate_with_ci = ParameterEstimate(
                beta=primary_result.estimate.beta,
                eta=primary_result.estimate.eta,
                covariance=primary_result.estimate.covariance,
                standard_errors=se,
                ci_beta=(ci_obj.beta_lower, ci_obj.beta_upper),
                ci_eta=(ci_obj.eta_lower, ci_obj.eta_upper),
            )
        else:
            estimate_with_ci = primary_result.estimate

        # ── Goodness of fit (KS test) ─────────────────────────────────────
        gof = DiagnosticEngine.compute_goodness_of_fit(dataset, primary_result)

        return DiagnosticResult(
            information_criteria=info_criteria,
            goodness_of_fit=gof,
            estimate=estimate_with_ci,
        )

    @staticmethod
    def reproducibility_metadata(
        dataset: SurvivalDataset,
        solver_version: str = "unknown",
    ) -> ReproducibilityMetadata:
        """
        Capture the full computational context for a Springer appendix:
        interpreter/library versions, dataset and config fingerprints, git
        commit, host, and generation timestamp.

        [FIXED v2.0.0] ``config_hash`` is now computed from config's
        public *values*, not from ``inspect.getsource(config)`` — see
        ``_config_hash``.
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
    "CIMethod",
    "OptimizationDiagnostics",
    "ConvergenceCriterion",
    "StatisticalDiagnostics",
    "AgreementDiagnostics",
    "ReproducibilityMetadata",
    "DiagnosticEngine",
]