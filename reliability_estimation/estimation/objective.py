"""
objective.py
Shared objective function evaluator for both SciPy and Newton solvers

This module provides a unified interface for evaluating the Weibull log-likelihood,
gradient, and Hessian. Both SciPy and Newton solvers use this same evaluator
to ensure identical numerical paths and prevent divergence.

Single Responsibility Principle
--------------------------------
ObjectiveEvaluator owns ONLY:
  • Context caching by (β, η)
  • Likelihood, gradient, Hessian evaluation
  • Overflow/underflow protection
  • Cumulative evaluation count (for diagnostics)

NOT owned by ObjectiveEvaluator:
  • Validation (pipeline's job)
  • Trace recording (solver's job, but uses evaluator)
  • Direction computation (solver's job)
  • Globalization (solver's job)
  • Diagnostics interpretation (diagnostics.py's job)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from . import config, derivatives, likelihood
from .models import SurvivalDataset


@dataclass
class ObjectiveContext:
    """
    Complete evaluation result at a single (β, η) point.
    
    build_context() is called exactly once per (β, η); all requested
    quantities (LL, grad, Hess) are derived from the same context object.
    This struct is shared between Newton and SciPy paths.
    """
    beta: float
    eta: float
    raw_context: Any                           # opaque LikelihoodContext
    log_likelihood: float
    gradient: Optional[NDArray[np.float64]]    # ∇ℓ
    hessian: Optional[NDArray[np.float64]]     # H


class NumericalOverflowError(RuntimeError):
    """
    Raised when a non-finite value is detected in objective or derivatives.
    
    Separates legitimate convergence failures from floating-point disasters
    so that callers can decide whether to restart or abort.
    """


class ObjectiveEvaluator:
    """
    Unified objective function evaluator for SciPy and Newton solvers.
    
    Design contract
    ---------------
    • build_context() called EXACTLY ONCE per (β, η) pair
    • All {LL, ∇ℓ, H} derived from same context (no recomputation)
    • Shared between SciPy and Newton: identical numerical path
    • Overflow-safe parameter clamping BEFORE evaluation
    • Raises NumericalOverflowError on non-finite output
    • Tracks cumulative evaluation count for diagnostics
    """

    def __init__(self, dataset: SurvivalDataset) -> None:
        self.dataset = dataset
        self.n_evaluations = 0

    def evaluate(
        self,
        beta: float,
        eta: float,
        compute_grad: bool = True,
        compute_hess: bool = True,
    ) -> ObjectiveContext:
        """
        Evaluate ℓ(β, η) and requested derivatives at one point.
        
        Parameters
        ----------
        beta, eta : float
            Weibull shape and scale parameters
        compute_grad : bool
            Whether to compute ∇ℓ
        compute_hess : bool
            Whether to compute H
            
        Returns
        -------
        ObjectiveContext
            Evaluation result with all computed quantities
            
        Raises
        ------
        NumericalOverflowError
            If any computed quantity is non-finite
        """
        # ── Overflow-safe clamping ───────────────────────────────────────
        eps = 1e-12
        beta = float(np.clip(beta, config.BETA_MIN + eps, config.BETA_MAX - eps))
        eta = float(np.clip(eta, config.ETA_MIN + eps, config.ETA_MAX - eps))

        self.n_evaluations += 1

        # ── Single context build (never repeated for same β, η) ───────────
        ctx = likelihood.build_context(self.dataset, beta, eta)
        ll_result = likelihood.log_likelihood_from_context(ctx)
        ll = ll_result.log_likelihood

        if not np.isfinite(ll):
            raise NumericalOverflowError(
                f"Non-finite log-likelihood ({ll}) at β={beta:.6f}, η={eta:.6f}. "
                "Check for extreme exposure values or overly wide parameter bounds."
            )

        grad = hess = None

        if compute_grad:
            grad = derivatives.gradient(ctx)
            if not np.all(np.isfinite(grad)):
                raise NumericalOverflowError(
                    f"Non-finite gradient {grad} at β={beta:.6f}, η={eta:.6f}."
                )

        if compute_hess:
            hess = derivatives.hessian(ctx)
            if not np.all(np.isfinite(hess)):
                raise NumericalOverflowError(
                    f"Non-finite Hessian at β={beta:.6f}, η={eta:.6f}."
                )

        return ObjectiveContext(
            beta=beta,
            eta=eta,
            raw_context=ctx,
            log_likelihood=ll,
            gradient=grad,
            hessian=hess,
        )

    def evaluate_ll_and_grad(self, params: NDArray[np.float64]) -> tuple[float, NDArray]:
        """
        Combined objective + gradient for SciPy's jac=True protocol.
        
        Returns (−ℓ, −∇ℓ) for minimization.
        """
        beta, eta = float(params[0]), float(params[1])
        ctx_result = self.evaluate(beta, eta, compute_grad=True, compute_hess=False)
        return -ctx_result.log_likelihood, -ctx_result.gradient
