"""
newton_solver.py
Phase 5 — Newton-Raphson Weibull MLE Solver (Research-Grade v2.0.0)
====================================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This module is the plaintext reference implementation for the downstream
Secure Multi-Party Computation (SMPC) port (Person 3 / MP-SPDZ).

Every numerical constant is sourced from config.  Every structural decision
(direction method, termination reason, step metrics) is a typed artefact,
not a string or a magic number.

Mathematical model
------------------
Maximise the censored Weibull log-likelihood:

    ℓ(β, η) = Σᵢ δᵢ [ log β − β log η + (β−1) log Tᵢ ]
              − Σᵢ (Tᵢ/η)^β

Solver strategy
---------------
  1. Compute exact analytical gradient ∇ℓ and Hessian H (derivatives.py).
  2. Diagnose H: symmetry, determinant, condition number, eigenvalues.
  3. Compute search direction via one of three methods:
       Newton     :  solve (−H)p = ∇ℓ
       Grad ascent:  p = ∇ℓ / ‖∇ℓ‖  (fallback when H is ill-conditioned)
  4. Globalize with three-level Armijo backtracking.
  5. Accept step; record full diagnostics in SolverState.
  6. Check five convergence criteria; record which triggered.
  7. Return SolverResult with full diagnostics.
  8. Pipeline owns: restart logic, comparison with other solvers, reproducibility metadata.

Author  : Abhi (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 2.0.0
"""

from __future__ import annotations

import hashlib
import logging
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import numpy as np

from . import config, derivatives, likelihood
from .models import (
    OptimizationMetadata,
    OptimizationTraceEntry,
    ParameterEstimate,
    SolverName,
    SolverResult,
    SurvivalDataset,
    DirectionMethod,
    TerminationReason,
    HessianDiagnostics,
    StepAcceptanceMetrics,
    SolverState,
)
from .objective import ObjectiveEvaluator, ObjectiveContext, NumericalOverflowError

log = logging.getLogger(__name__)

# ── Numerical sentinel ────────────────────────────────────────────────────────
_EPS: float = 1e-12   # prevents division-by-zero throughout


# ═══════════════════════════════════════════════════════════════════════════════
# INTERNAL DATACLASSES  — Now in models.py
# ═══════════════════════════════════════════════════════════════════════════════
# The following were moved to models.py for reusability:
#   • DirectionMethod  (Enum)
#   • TerminationReason (Enum)
#   • ObjectiveContext
#   • SolverState
#   • HessianDiagnostics
#   • StepAcceptanceMetrics

# Remaining internal classes live below.


# ═══════════════════════════════════════════════════════════════════════════════
# INTERNAL DATACLASSES  — Priorities 3, 6, 9
# ═══════════════════════════════════════════════════════════════════════════════
# NOTE: HessianDiagnostics, StepAcceptanceMetrics, ObjectiveContext, SolverState
# are now defined in models.py. Below we keep only LineSearchResult (solver-internal).

@dataclass
class LineSearchResult:
    """Complete result of one ArmijoLineSearch call.  Priorities 4, 9."""
    accepted:              bool
    alpha_final:           float
    beta_new:              float
    eta_new:               float
    ll_new:                float
    context_new:           Any
    gradient_new:          Optional[np.ndarray]
    hessian_new:           Optional[np.ndarray]
    n_iterations:          int
    predicted_improvement: float
    actual_improvement:    float
    acceptance_ratio:      float
    step_length:           float
    direction_method:      DirectionMethod


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM EXCEPTIONS & OBJECTIVE EVALUATOR
# ═══════════════════════════════════════════════════════════════════════════════
# NOTE: NumericalOverflowError and ObjectiveEvaluator are now imported from
# objective.py (shared between scipy_solver and newton_solver).
# See imports at top of file: from .objective import ...

# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC ENGINE  — Priority 13
# ═══════════════════════════════════════════════════════════════════════════════

class DiagnosticEngine:
    """
    Centralised computation of all diagnostic quantities.  Priority 13.

    Every number in the solver that characterises solver health passes
    through here.  Eliminates redundant, scattered calls to norm(),
    covariance(), eigvalsh(), etc.
    """

    @staticmethod
    def gradient_norm(grad: np.ndarray) -> float:
        return float(np.linalg.norm(grad))

    @staticmethod
    def step_norm(step: np.ndarray) -> float:
        return float(np.linalg.norm(step))

    @staticmethod
    def relative_ll_improvement(ll_new: float, ll_old: float) -> float:
        """Relative improvement in ℓ — convergence criterion 3."""
        return abs(ll_new - ll_old) / (abs(ll_old) + _EPS)

    @staticmethod
    def relative_param_change(
        beta_new: float, eta_new: float,
        beta_old: float, eta_old: float,
    ) -> float:
        """max(|Δβ|/|β|, |Δη|/|η|) — convergence criterion 4."""
        d_beta = abs(beta_new - beta_old) / (abs(beta_old) + _EPS)
        d_eta  = abs(eta_new  - eta_old)  / (abs(eta_old)  + _EPS)
        return float(max(d_beta, d_eta))

    @staticmethod
    def covariance(raw_context: Any) -> Optional[np.ndarray]:
        return derivatives.covariance(raw_context)

    @staticmethod
    def standard_errors(cov: np.ndarray) -> tuple[float, float]:
        se_beta = float(np.sqrt(max(cov[0, 0], 0.0)))
        se_eta  = float(np.sqrt(max(cov[1, 1], 0.0)))
        return se_beta, se_eta

    @staticmethod
    def hessian_diagnostics(H: np.ndarray) -> HessianDiagnostics:
        """
        Full Hessian quality report.  Priority 3.

        Checks
        ------
        1. Symmetry  — max element of |H − Hᵀ|.
        2. Determinant — scalar; near-zero flags near-singularity.
        3. Condition number — σ_max / σ_min via np.linalg.cond.
        4. Eigenvalues — must all be negative for ℓ to be concave at this point.
        """
        sym_err = float(np.max(np.abs(H - H.T)))
        is_sym  = sym_err < config.HESSIAN_SYMMETRY_TOL
        det     = float(np.linalg.det(H))

        if np.all(np.isfinite(H)):
            cond = float(np.linalg.cond(H))
        else:
            cond = np.inf

        try:
            eigvals = np.linalg.eigvalsh(H)
            min_eig = float(eigvals.min())
            max_eig = float(eigvals.max())
        except np.linalg.LinAlgError:
            min_eig = max_eig = float("nan")

        is_neg_def  = (not np.isnan(min_eig)) and (min_eig < 0) and (max_eig < 0)
        is_ill_cond = cond > config.HESSIAN_CONDITION_THRESHOLD
        is_singular = abs(det) < config.HESSIAN_SINGULARITY_THRESHOLD

        return HessianDiagnostics(
            is_symmetric=is_sym,
            symmetry_error=sym_err,
            determinant=det,
            condition_number=cond,
            min_eigenvalue=min_eig,
            max_eigenvalue=max_eig,
            is_negative_definite=is_neg_def,
            is_ill_conditioned=is_ill_cond,
            is_singular=is_singular,
        )

    @staticmethod
    def dataset_hash(dataset: SurvivalDataset) -> str:
        """SHA-256 prefix of (T, δ) byte content — Priority 14."""
        h = hashlib.sha256()
        h.update(np.asarray(dataset.T).tobytes())
        h.update(np.asarray(dataset.delta).tobytes())
        return h.hexdigest()[:16]

    @staticmethod
    def config_hash() -> str:
        """SHA-256 prefix of config.py source text — Priority 14."""
        src = inspect.getsource(config)
        return hashlib.sha256(src.encode()).hexdigest()[:16]

    @staticmethod
    def reproducibility_metadata(dataset: SurvivalDataset) -> dict:
        """
        Capture the full computational context for the Springer appendix.
        Priority 14.
        """
        try:
            import scipy as _scipy
            scipy_ver = _scipy.__version__
        except ImportError:
            scipy_ver = "not_installed"

        return {
            "python_version" : sys.version,
            "numpy_version"  : np.__version__,
            "scipy_version"  : scipy_ver,
            "generated_at"   : datetime.now(timezone.utc).isoformat(),
            "dataset_hash"   : DiagnosticEngine.dataset_hash(dataset),
            "config_hash"    : DiagnosticEngine.config_hash(),
            "solver"         : "NewtonRaphson-v2.0.0",
        }


# ═══════════════════════════════════════════════════════════════════════════════
# LINE SEARCH STRATEGY  — Priority 7
# ═══════════════════════════════════════════════════════════════════════════════

class LineSearchStrategy(ABC):
    """
    Abstract base for all line-search strategies.  Priority 7.

    Concrete implementations can be swapped at construction time:
        Current  : ArmijoLineSearch
        Future   : StrongWolfeLineSearch, GoldsteinLineSearch, TrustRegionStep

    No solver code changes are needed to swap the strategy.
    """

    @abstractmethod
    def search(
        self,
        evaluator:               ObjectiveEvaluator,
        state:                   SolverState,
        direction:               np.ndarray,
        directional_derivative:  float,
        initial_alpha:           float = 1.0,
    ) -> LineSearchResult:
        """
        Find an acceptable step length along `direction`.

        Parameters
        ----------
        evaluator              : Shared objective evaluator — no raw calls to
                                 likelihood/derivatives inside this method.
        state                  : Current solver state.
        direction              : Search direction p (shape (2,)).
        directional_derivative : ∇ℓᵀ p; must be positive for an ascent direction.
        initial_alpha          : Starting step length (1.0 for Newton; smaller
                                 for damped restart).

        Returns
        -------
        LineSearchResult  — accepted flag + full diagnostics.
        """


class ArmijoLineSearch(LineSearchStrategy):
    """
    Backtracking line search satisfying the Armijo (sufficient-increase) condition:

        ℓ(x + αp) ≥ ℓ(x) + c · α · ∇ℓᵀp

    All numerical constants sourced from config — Priority 1 (no magic numbers).
    """

    def __init__(
        self,
        c:         Optional[float] = None,
        reduction: Optional[float] = None,
        max_iter:  Optional[int]   = None,
    ) -> None:
        # Defaults from config; constructor allows override for unit tests
        self.c         = c         if c         is not None else config.ARMIJO_C
        self.reduction = reduction if reduction is not None else config.LINESEARCH_REDUCTION
        self.max_iter  = max_iter  if max_iter  is not None else config.MAX_LINESEARCH_ITERATIONS

    def search(
        self,
        evaluator:              ObjectiveEvaluator,
        state:                  SolverState,
        direction:              np.ndarray,
        directional_derivative: float,
        initial_alpha:          float = 1.0,
    ) -> LineSearchResult:
        """Execute Armijo backtracking and return a LineSearchResult."""
        alpha      = initial_alpha
        ll_current = state.log_likelihood
        n_iter     = 0

        for n_iter in range(1, self.max_iter + 1):
            beta_new = state.beta + alpha * direction[0]
            eta_new  = state.eta  + alpha * direction[1]

            # ── Bound enforcement — Priority 1 ────────────────────────────────
            in_bounds = (
                config.BETA_MIN <= beta_new <= config.BETA_MAX and
                config.ETA_MIN  <= eta_new  <= config.ETA_MAX
            )
            if not in_bounds:
                alpha *= self.reduction
                continue

            try:
                obj_new = evaluator.evaluate(
                    beta_new, eta_new,
                    compute_grad=True,
                    compute_hess=True,
                )
            except NumericalOverflowError:
                alpha *= self.reduction
                continue

            ll_new    = obj_new.log_likelihood
            predicted = self.c * alpha * directional_derivative
            actual    = ll_new - ll_current
            ratio     = actual / (predicted + _EPS)
            step_len  = float(np.linalg.norm(alpha * direction))

            # ── Armijo condition ──────────────────────────────────────────────
            if ll_new >= ll_current + predicted:
                return LineSearchResult(
                    accepted=True,
                    alpha_final=alpha,
                    beta_new=beta_new,
                    eta_new=eta_new,
                    ll_new=ll_new,
                    context_new=obj_new.raw_context,
                    gradient_new=obj_new.gradient,
                    hessian_new=obj_new.hessian,
                    n_iterations=n_iter,
                    predicted_improvement=predicted,
                    actual_improvement=actual,
                    acceptance_ratio=ratio,
                    step_length=step_len,
                    direction_method=DirectionMethod.NEWTON,  # overwritten by caller
                )

            alpha *= self.reduction

        # All bisections exhausted
        return LineSearchResult(
            accepted=False,
            alpha_final=alpha,
            beta_new=state.beta,
            eta_new=state.eta,
            ll_new=ll_current,
            context_new=state.raw_context,
            gradient_new=state.gradient,
            hessian_new=state.hessian,
            n_iterations=n_iter,
            predicted_improvement=self.c * alpha * directional_derivative,
            actual_improvement=0.0,
            acceptance_ratio=0.0,
            step_length=0.0,
            direction_method=DirectionMethod.NEWTON,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# NEWTON SOLVER  — Core (Priorities 1-15, Architecture)
# ═══════════════════════════════════════════════════════════════════════════════

class NewtonSolver:
    """
    Newton-Raphson optimizer with multi-level globalization for Weibull MLE.

    Globalization levels (Priority 4)
    ----------------------------------
    Level 1: Newton direction + Armijo line search             (α₀ = 1.0)
    Level 2: Damped Newton + Armijo                            (α₀ = DAMPED_NEWTON_INITIAL_ALPHA)
    Level 3: Gradient-ascent direction + Armijo                (α₀ = 1.0)

    Convergence criteria (Priority 5)  — first satisfied terminates the loop
    ----------------------------------
    1. ‖∇ℓ‖ < GRADIENT_TOL
    2. ‖step‖ < STEP_SIZE_MIN
    3. |Δℓ| / |ℓ| < LL_REL_TOL
    4. max(|Δβ|/|β|, |Δη|/|η|) < PARAM_REL_TOL
    5. iteration ≥ MAX_ITERATIONS

    The reason that triggered is stored in SolverState.termination_reason
    and surfaced in OptimizationMetadata.exit_message.
    """

    def __init__(
        self,
        line_search: Optional[LineSearchStrategy] = None,
    ) -> None:
        self._line_search:  LineSearchStrategy     = line_search or ArmijoLineSearch()
        self._evaluator:    Optional[ObjectiveEvaluator] = None

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC ENTRY POINT
    # ─────────────────────────────────────────────────────────────────────────

    def fit(self, dataset: SurvivalDataset) -> SolverResult:
        """
        Execute the full Newton-Raphson optimization.

        Parameters
        ----------
        dataset : SurvivalDataset from Phase 4.

        Returns
        -------
        SolverResult — canonical contract shared with the SciPy solver.
        """
        run_start      = time.perf_counter()
        self._evaluator = ObjectiveEvaluator(dataset)
        trace: list[OptimizationTraceEntry] = []

        # ── 1. Initialize ─────────────────────────────────────────────────────
        state = self._initialize(dataset)

        # ── 2. Optimize ───────────────────────────────────────────────────────
        state, trace = self._run_optimization(state, run_start, trace)

        # ── 3. Finalize ───────────────────────────────────────────────────────
        state = self._finalize(state)

        # ── 4. Build result ───────────────────────────────────────────────────
        return self._build_result(state, dataset, run_start, trace)

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: STEP 1  —  INITIALIZE
    # ─────────────────────────────────────────────────────────────────────────

    def _initialize(self, dataset: SurvivalDataset) -> SolverState:
        """
        Build the initial SolverState from config initial values.

        Initial guess:
            β₀ = config.INITIAL_BETA          (typically 1.0; exponential prior)
            η₀ = dataset.resolve_initial_eta() (typically median(T))
        """
        beta_0 = config.INITIAL_BETA
        eta_0  = dataset.resolve_initial_eta()

        log.info("Initializing Newton solver: β₀=%.4f  η₀=%.4f", beta_0, eta_0)

        obj  = self._evaluator.evaluate(beta_0, eta_0)
        grad = obj.gradient

        return SolverState(
            beta=beta_0,
            eta=eta_0,
            log_likelihood=obj.log_likelihood,
            gradient=grad,
            hessian=obj.hessian,
            raw_context=obj.raw_context,
            iteration=0,
            step_size=0.0,
            gradient_norm=DiagnosticEngine.gradient_norm(grad),
            n_function_evals=self._evaluator.n_evaluations,
            elapsed_time=0.0,
            direction_method=DirectionMethod.NEWTON,
            termination_reason=None,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: OPTIMIZATION LOOP  (shared by first run + restart)
    # ─────────────────────────────────────────────────────────────────────────

    def _run_optimization(
        self,
        state:     SolverState,
        run_start: float,
        trace:     list[OptimizationTraceEntry],
    ) -> tuple[SolverState, list[OptimizationTraceEntry]]:
        """
        Main Newton iteration loop.

        Separated from fit() so the restart path can reuse the same logic
        without code duplication.
        """
        for iteration in range(config.MAX_ITERATIONS):
            # Update mutable iteration-level metadata on state
            state.iteration        = iteration
            state.elapsed_time     = time.perf_counter() - run_start
            state.n_function_evals = self._evaluator.n_evaluations

            # ── Record trace (Priority 10) ────────────────────────────────────
            if config.ENABLE_OPTIMIZATION_TRACE:
                trace.append(self._build_trace_entry(state))

            # ── Pre-step convergence check (gradient only) ────────────────────
            reason = self._check_convergence(state, None, None, None, pre_step=True)
            if reason is not None:
                state.termination_reason = reason
                break

            # ── Compute search direction (Priority 3) ─────────────────────────
            direction, hdiag, dir_method = self._compute_direction(state)
            state.hessian_diagnostics    = hdiag

            # ── Three-level globalization (Priority 4) ────────────────────────
            prev_beta  = state.beta
            prev_eta   = state.eta
            prev_ll    = state.log_likelihood

            ls = self._line_search_with_fallback(state, direction, dir_method)

            if not ls.accepted:
                state.termination_reason = TerminationReason.LINESEARCH_FAILURE
                log.warning(
                    "Iter %3d: All three globalization levels exhausted.  "
                    "Terminating.",
                    iteration,
                )
                break

            # ── Accept step (Priority 9) ──────────────────────────────────────
            state = self._accept_step(state, ls)

            # ── Post-step convergence check (all criteria) ────────────────────
            reason = self._check_convergence(
                state,
                prev_ll=prev_ll,
                prev_params=np.array([prev_beta, prev_eta]),
                step_size=ls.step_length,
                pre_step=False,
            )
            if reason is not None:
                state.termination_reason = reason
                # Record final state in trace before exit
                state.elapsed_time     = time.perf_counter() - run_start
                state.n_function_evals = self._evaluator.n_evaluations
                if config.ENABLE_OPTIMIZATION_TRACE:
                    trace.append(self._build_trace_entry(state))
                break

        else:
            # for-else: loop exhausted without break → max iterations
            if state.termination_reason is None:
                state.termination_reason = TerminationReason.MAX_ITERATIONS
                log.warning(
                    "Maximum iterations (%d) reached without convergence.",
                    config.MAX_ITERATIONS,
                )

        return state, trace

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: STEP 2  —  COMPUTE DIRECTION
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_direction(
        self,
        state: SolverState,
    ) -> tuple[np.ndarray, HessianDiagnostics, DirectionMethod]:
        """
        Compute the search direction with full Hessian quality verification.
        Priority 3.

        Decision tree
        -------------
        1. Diagnose H.
        2. If H is singular or ill-conditioned → gradient ascent immediately.
        3. Solve (−H)p = ∇ℓ with np.linalg.solve (never inv()).
        4. Verify ∇ℓᵀp > 0 (ascent direction).
        5. If not → gradient ascent.

        Returns
        -------
        direction  : np.ndarray (2,)
        hdiag      : HessianDiagnostics
        dir_method : DirectionMethod
        """
        H  = state.hessian
        g  = state.gradient
        gn = state.gradient_norm

        hdiag = DiagnosticEngine.hessian_diagnostics(H)

        log.debug(
            "Hessian @ iter %d: cond=%.2e  det=%.4e  "
            "neg_def=%s  ill_cond=%s  singular=%s",
            state.iteration,
            hdiag.condition_number, hdiag.determinant,
            hdiag.is_negative_definite, hdiag.is_ill_conditioned, hdiag.is_singular,
        )

        # ── Quality gate ──────────────────────────────────────────────────────
        if hdiag.is_singular or hdiag.is_ill_conditioned:
            label = "singular" if hdiag.is_singular else "ill-conditioned"
            log.warning(
                "Iter %d: Hessian is %s (cond=%.2e, det=%.4e). "
                "Falling back to gradient ascent.",
                state.iteration, label,
                hdiag.condition_number, hdiag.determinant,
            )
            return g / (gn + _EPS), hdiag, DirectionMethod.GRADIENT_ASCENT

        # ── Newton solve: (−H) p = g  ─────────────────────────────────────────
        try:
            p = np.linalg.solve(-H, g)
        except np.linalg.LinAlgError as exc:
            log.warning(
                "Iter %d: np.linalg.solve failed (%s). "
                "Falling back to gradient ascent.",
                state.iteration, exc,
            )
            return g / (gn + _EPS), hdiag, DirectionMethod.GRADIENT_ASCENT

        # ── Ascent-direction verification ─────────────────────────────────────
        dd = float(np.dot(g, p))
        if dd <= 0.0:
            log.warning(
                "Iter %d: Newton direction is not an ascent direction "
                "(∇ℓᵀp = %.4e ≤ 0).  Hessian may not be negative-definite here. "
                "Falling back to gradient ascent.",
                state.iteration, dd,
            )
            return g / (gn + _EPS), hdiag, DirectionMethod.GRADIENT_ASCENT

        return p, hdiag, DirectionMethod.NEWTON

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: STEP 3  —  THREE-LEVEL GLOBALIZATION
    # ─────────────────────────────────────────────────────────────────────────

    def _line_search_with_fallback(
        self,
        state:      SolverState,
        direction:  np.ndarray,
        dir_method: DirectionMethod,
    ) -> LineSearchResult:
        """
        Three-level globalization cascade.  Priority 4.

        Level 1  Newton direction       + Armijo   (α₀ = 1.0)
        Level 2  Damped Newton          + Armijo   (α₀ = DAMPED_NEWTON_INITIAL_ALPHA)
        Level 3  Gradient-ascent dir.   + Armijo   (α₀ = 1.0)

        Level 2 is only attempted when a true Newton direction was computed;
        gradient-ascent directions skip directly from Level 1 to Level 3.
        """
        dd = float(np.dot(state.gradient, direction))

        # ── Level 1: Standard Armijo ──────────────────────────────────────────
        ls = self._line_search.search(
            self._evaluator, state, direction, dd, initial_alpha=1.0
        )
        if ls.accepted:
            ls.direction_method = dir_method
            log.debug("L1 (Armijo) accepted at iter %d  α=%.4e.", state.iteration, ls.alpha_final)
            return ls

        # ── Level 2: Damped Newton ────────────────────────────────────────────
        if dir_method == DirectionMethod.NEWTON:
            log.warning(
                "Iter %d: Level 1 failed. Attempting damped Newton "
                "(α₀=%.4e).",
                state.iteration, config.DAMPED_NEWTON_INITIAL_ALPHA,
            )
            ls = self._line_search.search(
                self._evaluator, state, direction, dd,
                initial_alpha=config.DAMPED_NEWTON_INITIAL_ALPHA,
            )
            if ls.accepted:
                ls.direction_method = DirectionMethod.DAMPED_NEWTON
                log.info(
                    "Iter %d: Damped Newton accepted at α=%.4e.",
                    state.iteration, ls.alpha_final,
                )
                return ls

        # ── Level 3: Gradient-ascent fallback ────────────────────────────────
        log.warning(
            "Iter %d: Level 2 failed. Attempting gradient-ascent fallback.",
            state.iteration,
        )
        grad_dir = state.gradient / (state.gradient_norm + _EPS)
        grad_dd  = float(np.dot(state.gradient, grad_dir))   # always > 0

        ls = self._line_search.search(
            self._evaluator, state, grad_dir, grad_dd, initial_alpha=1.0
        )
        ls.direction_method = DirectionMethod.GRADIENT_ASCENT

        if ls.accepted:
            log.info(
                "Iter %d: Gradient-ascent fallback accepted at α=%.4e.",
                state.iteration, ls.alpha_final,
            )
        else:
            log.error(
                "Iter %d: All three globalization levels exhausted.",
                state.iteration,
            )

        return ls

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: STEP 4  —  ACCEPT STEP
    # ─────────────────────────────────────────────────────────────────────────

    def _accept_step(
        self,
        state: SolverState,
        ls:    LineSearchResult,
    ) -> SolverState:
        """
        Transition to a new SolverState after a successful line-search step.
        Builds complete StepAcceptanceMetrics for every accepted step.  Priority 9.
        """
        acceptance = StepAcceptanceMetrics(
            predicted_improvement=ls.predicted_improvement,
            actual_improvement=ls.actual_improvement,
            acceptance_ratio=ls.acceptance_ratio,
            step_length=ls.step_length,
            n_armijo_iterations=ls.n_iterations,
            alpha_final=ls.alpha_final,
            direction_method=ls.direction_method,
            accepted=ls.accepted,
        )

        new_grad = ls.gradient_new if ls.gradient_new is not None else state.gradient

        return SolverState(
            beta=ls.beta_new,
            eta=ls.eta_new,
            log_likelihood=ls.ll_new,
            gradient=new_grad,
            hessian=ls.hessian_new if ls.hessian_new is not None else state.hessian,
            raw_context=ls.context_new,
            iteration=state.iteration + 1,
            step_size=ls.step_length,
            gradient_norm=DiagnosticEngine.gradient_norm(new_grad),
            n_function_evals=self._evaluator.n_evaluations,
            elapsed_time=state.elapsed_time,
            direction_method=ls.direction_method,
            termination_reason=None,
            acceptance_metrics=acceptance,
            hessian_diagnostics=state.hessian_diagnostics,
            is_restart=state.is_restart,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: STEP 5  —  CHECK CONVERGENCE
    # ─────────────────────────────────────────────────────────────────────────

    def _check_convergence(
        self,
        state:       SolverState,
        prev_ll:     Optional[float],
        prev_params: Optional[np.ndarray],
        step_size:   Optional[float],
        pre_step:    bool = False,
    ) -> Optional[TerminationReason]:
        """
        Multi-criterion convergence test.  Priority 5.

        Criteria evaluated in order; the first to fire is returned.
        Logs WHICH criterion fired at INFO level (useful for paper reporting).

        Pre-step (before computing direction):
            Criterion 1 only (gradient norm).
        Post-step (after accepting step):
            Criteria 2-4 also evaluated.
        """
        # ── Criterion 1: Gradient norm ────────────────────────────────────────
        if state.gradient_norm < config.GRADIENT_TOL:
            log.info(
                "Convergence [Criterion 1 — Gradient]: "
                "‖∇ℓ‖ = %.4e < GRADIENT_TOL = %.4e  "
                "at iter %d.",
                state.gradient_norm, config.GRADIENT_TOL, state.iteration,
            )
            return TerminationReason.GRADIENT_CONVERGENCE

        if pre_step:
            return None  # remaining criteria require step data

        # ── Criterion 2: Step norm ────────────────────────────────────────────
        if step_size is not None and step_size < config.STEP_SIZE_MIN:
            log.info(
                "Convergence [Criterion 2 — Step]: "
                "‖step‖ = %.4e < STEP_SIZE_MIN = %.4e  "
                "at iter %d.",
                step_size, config.STEP_SIZE_MIN, state.iteration,
            )
            return TerminationReason.STEP_CONVERGENCE

        # ── Criterion 3: Relative LL improvement ──────────────────────────────
        if prev_ll is not None:
            rel_ll = DiagnosticEngine.relative_ll_improvement(state.log_likelihood, prev_ll)
            if rel_ll < config.LL_REL_TOL:
                log.info(
                    "Convergence [Criterion 3 — Likelihood]: "
                    "|Δℓ|/|ℓ| = %.4e < LL_REL_TOL = %.4e  "
                    "at iter %d.",
                    rel_ll, config.LL_REL_TOL, state.iteration,
                )
                return TerminationReason.LIKELIHOOD_CONVERGENCE

        # ── Criterion 4: Relative parameter change ────────────────────────────
        if prev_params is not None:
            rel_p = DiagnosticEngine.relative_param_change(
                state.beta, state.eta, prev_params[0], prev_params[1]
            )
            if rel_p < config.PARAM_REL_TOL:
                log.info(
                    "Convergence [Criterion 4 — Parameters]: "
                    "max_rel_Δθ = %.4e < PARAM_REL_TOL = %.4e  "
                    "at iter %d.",
                    rel_p, config.PARAM_REL_TOL, state.iteration,
                )
                return TerminationReason.PARAMETER_CONVERGENCE

        return None

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: FINALIZE
    # ─────────────────────────────────────────────────────────────────────────

    def _finalize(self, state: SolverState) -> SolverState:
        """
        One clean evaluation at the final (β, η) to compute covariance and SE.

        Avoids using a context object left over from a failed line-search
        bisection, which could be at a different point than state.beta/eta.
        """
        final_obj = self._evaluator.evaluate(
            state.beta, state.eta, compute_grad=True, compute_hess=True
        )
        cov = DiagnosticEngine.covariance(final_obj.raw_context)

        state.raw_context    = final_obj.raw_context
        state.hessian        = final_obj.hessian
        state.gradient       = final_obj.gradient
        state.gradient_norm  = DiagnosticEngine.gradient_norm(final_obj.gradient)
        state.log_likelihood = final_obj.log_likelihood
        state.covariance     = cov
        state.n_function_evals = self._evaluator.n_evaluations
        return state

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: BUILD RESULT
    # ─────────────────────────────────────────────────────────────────────────

    def _build_result(
        self,
        state:     SolverState,
        dataset:   SurvivalDataset,
        run_start: float,
        trace:     list[OptimizationTraceEntry],
    ) -> SolverResult:
        """
        Assemble the canonical SolverResult contract.

        Also runs:
        - SciPy agreement check (Priority 15)
        - Reproducibility metadata (Priority 14)
        """
        runtime = time.perf_counter() - run_start
        cov     = state.covariance
        se      = DiagnosticEngine.standard_errors(cov) if cov is not None else None

        estimate = ParameterEstimate(
            beta=state.beta, eta=state.eta,
            covariance=cov, standard_errors=se,
        )
        if se is not None:
            estimate = estimate.with_confidence_intervals(z=config.DEFAULT_Z_SCORE)

        term_value = (
            state.termination_reason.value
            if state.termination_reason else TerminationReason.MAX_ITERATIONS.value
        )
        converged = state.termination_reason in {
            TerminationReason.GRADIENT_CONVERGENCE,
            TerminationReason.STEP_CONVERGENCE,
            TerminationReason.LIKELIHOOD_CONVERGENCE,
            TerminationReason.PARAMETER_CONVERGENCE,
        }

        meta = OptimizationMetadata(
            solver_name=SolverName.NEWTON,
            converged=converged,
            iterations=state.iteration,
            runtime_seconds=runtime,
            gradient_norm=state.gradient_norm,
            exit_message=term_value,
            trace=trace,
        )

        result = SolverResult(
            estimate=estimate,
            optimization=meta,
            log_likelihood=state.log_likelihood,
            inverse_hessian=cov,
        )

        # NOTE: Agreement checking and reproducibility metadata are
        # pipeline's responsibility, not the solver's.
        # The pipeline will:
        #   - Call both SciPySolver and NewtonSolver
        #   - Compare results if needed (pipeline owns ENABLE_SCIPY_AGREEMENT_CHECK)
        #   - Attach reproducibility metadata (dataset_hash, config_hash, versions)
        # This ensures solvers are independent and reusable.

        log.info(
            "Newton solver DONE | β=%.6f  η=%.6f  LL=%.6f | "
            "iters=%d  evals=%d  runtime=%.3fs | reason: %s",
            state.beta, state.eta, state.log_likelihood,
            state.iteration, state.n_function_evals, runtime,
            term_value,
        )
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # PRIVATE: HELPERS
    # ─────────────────────────────────────────────────────────────────────────

    def _build_trace_entry(self, state: SolverState) -> OptimizationTraceEntry:
        """
        Build one trace row with extended diagnostics.  Priority 10.

        Note: the base OptimizationTraceEntry in models.py carries only
        (iteration, beta, eta, log_likelihood, gradient_norm, step_size).
        Extended fields are computed here and will be incorporated once
        models.py is updated (see Priority Tracker below).
        """
        # Extended values are available; stored in state for future models.py update.
        # hd  = state.hessian_diagnostics
        # acc = state.acceptance_metrics
        # Extra: state.n_function_evals, state.elapsed_time,
        #        hd.condition_number if hd else nan,
        #        acc.n_armijo_iterations if acc else 0,
        #        state.direction_method.value,
        #        acc.accepted if acc else True

        return OptimizationTraceEntry(
            iteration=state.iteration,
            beta=state.beta,
            eta=state.eta,
            log_likelihood=state.log_likelihood,
            gradient_norm=state.gradient_norm,
            step_size=state.step_size,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL CONVENIENCE FUNCTION  (backward-compatible)
# ═══════════════════════════════════════════════════════════════════════════════

def fit(dataset: SurvivalDataset) -> SolverResult:
    """
    Convenience wrapper: instantiate NewtonSolver with defaults and call fit().

    Maintains backward compatibility with callers using the v1 pattern:
        from . import newton_solver
        result = newton_solver.fit(dataset)
    """
    return NewtonSolver().fit(dataset)