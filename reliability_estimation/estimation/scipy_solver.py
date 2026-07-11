"""
scipy_solver.py
Phase 5 — SciPy-Based Weibull MLE Solver
==========================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This file contains **almost no mathematics**.

It is a thin orchestration layer that:

    1. Creates the initial guess.
    2. Builds objective and gradient callbacks.
    3. Calls SciPy's ``minimize()``.
    4. Computes exact covariance from analytical Hessian.
    5. Converts ``OptimizeResult`` → ``SolverResult``.
    6. Validates the result before returning.

The actual Weibull mathematics live in:
    • likelihood.py   — log-likelihood evaluation
    • derivatives.py  — gradient, Hessian, Fisher information

Neither SciPy's objective function nor its gradient callback
contains a single Weibull equation.  They delegate entirely to
the mathematical modules via LikelihoodContext.

Design Decisions
────────────────
    • Class-based (SciPySolver) — configuration stored once,
      callbacks are private methods, trace recording is clean.
    • Combined objective + gradient — SciPy's L-BFGS-B calls both
      at each iteration; computing from a single LikelihoodContext
      avoids creating it twice.  Uses ``jac=True`` protocol.
    • Context caching — if SciPy calls objective and gradient
      separately (fallback methods), the context is cached for the
      current (β, η) pair to avoid redundant precomputation.
    • Exact covariance — NEVER relies on SciPy's ``hess_inv``
      (which is a low-rank L-BFGS approximation).  Instead,
      computes the exact Hessian from derivatives.py at the optimum
      and inverts the observed Fisher information.
    • Trace recording — every iteration produces an
      OptimizationTraceEntry for convergence analysis and
      Newton vs SciPy comparison.

    • It does NOT contain Weibull equations.
    • It does NOT read parquet files.
    • It does NOT know about CARE or MPC.
    • It does NOT know about Newton.

Public API
──────────
    SciPySolver(dataset).fit()    → SolverResult
    fit_dataset(dataset)          → SolverResult   (convenience)

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 5.2.0
"""

from __future__ import annotations

import time as time_module
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, OptimizeResult

from . import config
from . import derivatives as deriv_module
from .likelihood import build_context, log_likelihood_from_context
from .diagnostics import DiagnosticEngine
from .models import (
    LikelihoodContext,
    OptimizationMetadata,
    OptimizationTraceEntry,
    ParameterEstimate,
    SolverName,
    SolverResult,
    SurvivalDataset,
)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  ObjectiveEvaluator  — Issue 7                                          ║
# ║                                                                         ║
# ║  Encapsulates objective + gradient computation with trace recording.   ║
# ║  Decouples evaluation logic from solver orchestration.                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class ObjectiveEvaluator:
    """Compute objective and gradient from a shared LikelihoodContext.

    This class handles the computational core of SciPy's callback,
    including trace recording. It is separate from SciPySolver so that
    multiple solvers (SciPy, Newton, MPC) can reuse the same
    evaluation protocol.

    Design
    ──────
    The evaluator maintains a context cache to avoid rebuilding
    the LikelihoodContext when SciPy calls objective and gradient
    with the same parameters (in a single iteration).
    """

    def __init__(self, dataset: SurvivalDataset) -> None:
        self._dataset = dataset
        self._trace: list[OptimizationTraceEntry] = []
        self._prev_params: NDArray[np.float64] | None = None
        self._eval_count: int = 0

        # Context cache
        self._cached_ctx: LikelihoodContext | None = None
        self._cached_params: tuple[float, float] | None = None

    def _get_context(self, beta: float, eta: float) -> LikelihoodContext:
        """Get or create cached LikelihoodContext."""
        params = (beta, eta)
        if self._cached_params == params and self._cached_ctx is not None:
            return self._cached_ctx
        ctx = build_context(self._dataset, beta, eta)
        self._cached_ctx = ctx
        self._cached_params = params
        return ctx

    def evaluate(
        self,
        params: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Evaluate objective and gradient. Returns (−ℓ, −∇ℓ) for SciPy.

        Parameters
        ----------
        params : NDArray[np.float64]
            Parameter vector [β, η].

        Returns
        -------
        f_neg : float
            Negative log-likelihood.
        grad_neg : NDArray[np.float64]
            Negative gradient, shape (2,).
        """
        beta, eta = float(params[0]), float(params[1])
        beta = max(beta, config.BETA_MIN)
        eta = max(eta, config.ETA_MIN)

        ctx = self._get_context(beta, eta)
        ll_result = log_likelihood_from_context(ctx)
        grad = deriv_module.gradient(ctx)
        grad_norm = float(np.linalg.norm(grad))

        # ── Record trace ──────────────────────────────────────────────────
        if config.ENABLE_OPTIMIZATION_TRACE:
            step_size = 0.0
            if self._prev_params is not None:
                step_size = float(np.linalg.norm(params - self._prev_params))

            self._trace.append(OptimizationTraceEntry(
                iteration=len(self._trace),
                beta=beta,
                eta=eta,
                log_likelihood=ll_result.log_likelihood,
                gradient_norm=grad_norm,
                step_size=step_size,
            ))

        self._prev_params = params.copy()
        self._eval_count += 1

        return -ll_result.log_likelihood, -grad

    def get_trace(self) -> list[OptimizationTraceEntry]:
        """Return the optimization trace."""
        return list(self._trace)

    def reset(self) -> None:
        """Reset for a new optimization run."""
        self._trace = []
        self._prev_params = None
        self._eval_count = 0
        self._cached_ctx = None
        self._cached_params = None


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SolverResultBuilder  — Issue 8                                         ║
# ║                                                                         ║
# ║  Constructs SolverResult from SciPy's OptimizeResult.                   ║
# ║  Reusable by NewtonSolver, MPC, or any future solver.                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class SolverResultBuilder:
    """Build a SolverResult from optimization outputs.

    This class decouples result assembly from solver-specific logic.
    Both SciPySolver and NewtonSolver can use the same builder,
    reducing code duplication and ensuring consistent result structure.
    """

    def __init__(self, dataset: SurvivalDataset) -> None:
        self._dataset = dataset

    def build(
        self,
        beta_hat: float,
        eta_hat: float,
        scipy_result: OptimizeResult | None = None,
        trace: list[OptimizationTraceEntry] | None = None,
        elapsed: float = 0.0,
        solver_name: SolverName = SolverName.SCIPY,
        exception_message: str | None = None,
        warnings: list[str] | None = None,
    ) -> SolverResult:
        """Build SolverResult with all required fields.

        Parameters
        ----------
        beta_hat : float
            Estimated shape parameter (or initial guess if optimization failed).
        eta_hat : float
            Estimated scale parameter (or initial guess if optimization failed).
        scipy_result : OptimizeResult | None
            SciPy's raw result (used for success status, message, iterations).
            If None, the solver either failed or uses a different backend.
        trace : list[OptimizationTraceEntry] | None
            Optimization trace from evaluator.
        elapsed : float
            Wall-clock runtime in seconds.
        solver_name : SolverName
            Which solver produced this result.
        exception_message : str | None
            If provided, overrides the exit message with error information.
        warnings : list[str] | None
            Additional warnings to attach (e.g., boundary proximity warnings).

        Returns
        -------
        SolverResult
            Fully constructed result with exact Hessian-based covariance.
        """
        # ── Evaluate derivatives at optimum ───────────────────────────────
        ctx = build_context(self._dataset, beta_hat, eta_hat)
        deriv = deriv_module.derivatives(ctx)
        cov = deriv.covariance
        se = deriv.standard_errors

        # ── Final gradient norm ───────────────────────────────────────────
        final_grad_norm = float(np.linalg.norm(deriv.gradient))
        if scipy_result is not None and scipy_result.jac is not None:
            # SciPy's jac is −∇ℓ, so norm is same
            final_grad_norm = float(np.linalg.norm(scipy_result.jac))

        # ── ParameterEstimate ─────────────────────────────────────────────
        estimate = ParameterEstimate(
            beta=beta_hat,
            eta=eta_hat,
            covariance=cov,
            standard_errors=se,
        )

        # ── OptimizationMetadata ──────────────────────────────────────────
        converged = False
        iterations = 0
        exit_message = ""
        
        if exception_message is not None:
            # Exception occurred during optimization
            exit_message = exception_message
            converged = False
        elif scipy_result is not None:
            converged = bool(scipy_result.success)
            iterations = int(scipy_result.nit)
            exit_message = str(scipy_result.message)
        else:
            # No scipy_result and no exception (future: different solver)
            exit_message = "Optimization completed (backend unknown)"

        trace_to_use = trace if trace is not None else []
        optimization = OptimizationMetadata(
            solver_name=solver_name,
            converged=converged,
            iterations=iterations,
            runtime_seconds=elapsed,
            gradient_norm=final_grad_norm,
            exit_message=exit_message,
            trace=trace_to_use,
        )

        # ── Compute log-likelihood at optimum ─────────────────────────────
        ll_result = log_likelihood_from_context(ctx)

        # ── Hessian diagnostics (Issue #4) ────────────────────────────────
        hessian_diag = None
        if deriv.hessian is not None:
            try:
                hessian_diag = DiagnosticEngine.diagnose_hessian(deriv.hessian)
            except Exception:  # noqa: BLE001
                # Hessian diagnostics failed; leave as None
                pass

        # ── SolverResult ──────────────────────────────────────────────────
        return SolverResult(
            estimate=estimate,
            optimization=optimization,
            log_likelihood=ll_result.log_likelihood,
            inverse_hessian=cov,  # Covariance = inverse Fisher = inverse(-H)
            warnings=warnings,
            diagnostics=hessian_diag,
        )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  SciPySolver                                                            ║
# ║                                                                         ║
# ║  Class-based solver.  Configuration stored once.  Callbacks private.   ║
# ║  Trace recording built-in.                                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class SciPySolver:
    """SciPy-based bounded MLE solver for the two-parameter Weibull model.

    This solver uses ``scipy.optimize.minimize`` with the method
    specified by ``config.DEFAULT_SCIPY_METHOD`` (default: ``'L-BFGS-B'``).

    The solver contains NO Weibull mathematics.  All objective and
    gradient evaluations delegate to ``likelihood.py`` and
    ``derivatives.py`` via a shared ``LikelihoodContext``.

    Parameters
    ----------
    dataset : SurvivalDataset
        The survival data to fit.  Must have already passed
        ``validation.validate_dataset()``.

    Examples
    --------
    >>> from estimation.validation import validate_dataset
    >>> from estimation.scipy_solver import SciPySolver
    >>>
    >>> result = validate_dataset(dataset)
    >>> assert result.passed
    >>> solver = SciPySolver(dataset)
    >>> solution = solver.fit()
    >>> print(f"β̂ = {solution.beta:.4f}, η̂ = {solution.eta:.2f}")
    """

    def __init__(self, dataset: SurvivalDataset) -> None:
        self._dataset = dataset
        self._evaluator = ObjectiveEvaluator(dataset)
        self._builder = SolverResultBuilder(dataset)


    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def fit(self) -> SolverResult:
        """Run bounded Weibull MLE optimisation via SciPy.

        Orchestrates the complete optimization pipeline:
            1. Compute initial guess
            2. Call scipy.optimize.minimize
            3. Build result using SolverResultBuilder
            4. Validate and return

        Returns
        -------
        SolverResult
            Complete optimization result with exact covariance.
        """
        # ── Initial guess ─────────────────────────────────────────────────
        beta0 = config.INITIAL_BETA
        eta0 = self._dataset.resolve_initial_eta()
        x0 = np.array([beta0, eta0], dtype=np.float64)

        # ── Parameter bounds ──────────────────────────────────────────────
        bounds = [
            (config.BETA_MIN, config.BETA_MAX),
            (config.ETA_MIN, config.ETA_MAX),
        ]

        # ── SciPy options ─────────────────────────────────────────────────
        # NOTE: L-BFGS-B does NOT support 'disp' parameter (removed in scipy 1.17+)
        options: dict[str, Any] = {
            "maxiter": config.MAX_ITERATIONS,
            "ftol": config.ABS_TOL,
            "gtol": config.GRADIENT_TOL,
        }

        # ── Reset evaluator ──────────────────────────────────────────────
        self._evaluator.reset()

        # ── Run SciPy ─────────────────────────────────────────────────────
        start_time = time_module.perf_counter()
        scipy_result = None
        exception_message = None

        try:
            scipy_result = minimize(
                fun=self._evaluator.evaluate,
                x0=x0,
                method=config.DEFAULT_SCIPY_METHOD,
                jac=True,
                bounds=bounds,
                options=options,
            )
        except Exception as exc:
            # SciPy failed (e.g., invalid bounds, callback error).
            # Capture the error and return a failure result.
            exception_message = f"SciPy {config.DEFAULT_SCIPY_METHOD} raised: {type(exc).__name__}: {str(exc)}"

        elapsed = time_module.perf_counter() - start_time

        # ── Build result ──────────────────────────────────────────────────
        # If scipy failed with an exception, use initial guess as "best effort"
        if scipy_result is not None:
            beta_hat = float(scipy_result.x[0])
            eta_hat = float(scipy_result.x[1])
        else:
            beta_hat = x0[0]
            eta_hat = x0[1]

        # ── Boundary proximity detection (Issue #3) ──────────────────────
        # Check if parameters are suspiciously close to bounds (potential clipping)
        warnings: list[str] = []
        proximity_check = {
            'beta': (beta_hat, config.BETA_MIN, config.BETA_MAX),
            'eta': (eta_hat, config.ETA_MIN, config.ETA_MAX),
        }
        
        for param_name, (value, min_bound, max_bound) in proximity_check.items():
            width = max_bound - min_bound
            tolerance = width * 0.02  # 2% of bound width
            
            if (value - min_bound) < tolerance:
                warnings.append(
                    f"{param_name} near lower bound ({min_bound}): "
                    f"value={value:.6f}. May indicate boundary constraint."
                )
            elif (max_bound - value) < tolerance:
                warnings.append(
                    f"{param_name} near upper bound ({max_bound}): "
                    f"value={value:.6f}. May indicate boundary constraint."
                )

        result = self._builder.build(
            beta_hat=beta_hat,
            eta_hat=eta_hat,
            scipy_result=scipy_result,
            trace=self._evaluator.get_trace(),
            elapsed=elapsed,
            solver_name=SolverName.SCIPY,
            exception_message=exception_message,
            warnings=warnings if warnings else None,
        )

        # NOTE: Validation is the responsibility of the calling pipeline.
        # This solver returns a SolverResult; the pipeline layer decides
        # whether to accept or reject it based on the validation rules.
        # See mle_pipeline.py for validation logic.

        return result


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  CONVENIENCE FUNCTION                                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def fit_dataset(dataset: SurvivalDataset) -> SolverResult:
    """One-shot convenience: create a SciPySolver and run fit().

    Parameters
    ----------
    dataset : SurvivalDataset
        The survival data to fit.

    Returns
    -------
    SolverResult
        Complete optimisation result.

    Examples
    --------
    >>> from estimation.scipy_solver import fit_dataset
    >>> result = fit_dataset(dataset)
    >>> print(f"β̂ = {result.beta:.4f}")
    """
    solver = SciPySolver(dataset)
    return solver.fit()
