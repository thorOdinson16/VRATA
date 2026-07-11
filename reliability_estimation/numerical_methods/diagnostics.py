"""
diagnostics.py
Diagnostic analysis of Hessian matrix and convergence properties

This module handles all diagnostic computations that analyze the optimization
problem structure and solution quality. It is kept separate from derivatives.py
(which computes pure mathematics) to maintain single responsibility principle.

Key responsibility: Given a DerivativeResult, compute diagnostic quantities
like eigenvalues, condition number, definiteness checks, etc.
"""

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import Optional, Tuple

from reliability_estimation.estimation.models import DerivativeResult


@dataclass
class DiagnosticResult:
    """
    Diagnostic analysis of Hessian matrix at parameter estimate.
    
    These computations analyze the optimization landscape but don't affect
    the derivative or parameter estimates. They're useful for:
    - Assessing convergence quality (condition number)
    - Checking curvature definiteness (is_negative_definite, is_positive_definite)
    - Understanding parameter correlations (determinant, eigenvalues)
    
    Attributes:
        eigenvalues: NDArray[float64], shape (2,)
            Eigenvalues of Hessian matrix (or -Hessian if requested)
            
        determinant: float
            det(H) = λ₁ × λ₂
            
        condition_number: float
            κ(H) = |λ_max| / |λ_min|
            Large κ → poor conditioning → parameters correlated
            
        is_negative_definite: bool
            True if all eigenvalues < 0 (H is NegDef)
            For log-likelihood, this means solution is local maximum
            
        is_positive_definite: bool
            True if all eigenvalues > 0 (-H is PosDef = I is PosDef)
            Confirms Fisher information is positive definite
            
        observed_information: NDArray[float64], shape (2,2)
            Observed Fisher information I(θ̂) = −H(θ̂)
            Used for standard error/confidence interval computation
    """
    eigenvalues: NDArray
    determinant: float
    condition_number: float
    is_negative_definite: bool
    is_positive_definite: bool
    observed_information: NDArray
    
    def __repr__(self) -> str:
        """Human-readable diagnostic summary."""
        def_str = "NegDef" if self.is_negative_definite else ("PosDef" if self.is_positive_definite else "Indefinite")
        return (f"DiagnosticResult(\n"
                f"  eigenvalues: {self.eigenvalues},\n"
                f"  κ(H): {self.condition_number:.4e},\n"
                f"  definiteness: {def_str}\n"
                f")")


def diagnostics(deriv_result: DerivativeResult) -> DiagnosticResult:
    """
    Compute diagnostic analysis of Hessian matrix.
    
    This is the primary API for diagnostic computations. Given a DerivativeResult
    containing the Hessian and covariance, this function:
    1. Computes eigenvalues of Hessian
    2. Checks if Hessian is negative definite (required for MLE maximum)
    3. Computes condition number (κ = max|λ|/min|λ|)
    4. Computes observed Fisher information I = -H
    5. Returns packaged DiagnosticResult
    
    Args:
        deriv_result: DerivativeResult from derivatives.derivatives(ctx)
        
    Returns:
        DiagnosticResult with all diagnostic quantities
        
    Raises:
        ValueError: If Hessian is not square or symmetric
        
    Example:
        >>> from reliability_estimation.numerical_methods import derivatives
        >>> deriv = derivatives.derivatives(ctx)
        >>> diag = diagnostics(deriv)
        >>> if diag.is_negative_definite:
        ...     print(f"Convergence to maximum confirmed")
        ...     print(f"Condition number: {diag.condition_number:.2e}")
    """
    hessian = deriv_result.hessian
    
    # ── Validation ────────────────────────────────────────────────────────
    if hessian.shape != (2, 2):
        raise ValueError(f"Expected Hessian shape (2,2), got {hessian.shape}")
    
    # Check symmetry
    if not np.allclose(hessian, hessian.T, rtol=1e-10, atol=1e-14):
        raise ValueError("Hessian is not symmetric")
    
    # ── Eigenvalue decomposition ──────────────────────────────────────────
    eigenvalues, _ = np.linalg.eigh(hessian)  # eigh for symmetric matrices
    
    # ── Definiteness checks ───────────────────────────────────────────────
    # For a symmetric 2×2 matrix:
    # - NegDef:  both eigenvalues < 0
    # - PosDef:  both eigenvalues > 0
    # - Indefinite: mixed signs
    
    # For MLE, we want Hessian to be negative definite (local max of log-likelihood)
    # This means -Hessian is positive definite (observed Fisher information)
    
    eps_eigenvalue = 1e-10  # Tolerance for "zero" eigenvalues
    
    is_negative_definite = np.all(eigenvalues < -eps_eigenvalue)
    is_positive_definite = np.all(eigenvalues > eps_eigenvalue)
    
    # ── Determinant ───────────────────────────────────────────────────────
    determinant = float(np.prod(eigenvalues))
    
    # ── Condition number ──────────────────────────────────────────────────
    # κ(H) = |λ_max| / |λ_min|
    # Large κ → poor conditioning → parameters correlated
    # Small κ → well-conditioned → orthogonal parameters
    
    abs_eigenvalues = np.abs(eigenvalues)
    min_abs_eig = np.min(abs_eigenvalues)
    
    if min_abs_eig < eps_eigenvalue:
        # Numerically singular or near-singular
        condition_number = np.inf
    else:
        condition_number = float(np.max(abs_eigenvalues) / min_abs_eig)
    
    # ── Observed Fisher Information ──────────────────────────────────────
    # I(θ̂) = -H(θ̂) at the optimum
    # This is used to compute standard errors and confidence intervals
    # SE = sqrt(diag(I⁻¹))
    
    observed_information = -hessian
    
    # ── Assemble result ───────────────────────────────────────────────────
    return DiagnosticResult(
        eigenvalues=eigenvalues,
        determinant=determinant,
        condition_number=condition_number,
        is_negative_definite=is_negative_definite,
        is_positive_definite=is_positive_definite,
        observed_information=observed_information,
    )


def eigenvalue_analysis(diag_result: DiagnosticResult) -> str:
    """
    Create human-readable summary of eigenvalue decomposition.
    
    Useful for diagnostics output and debugging.
    
    Args:
        diag_result: DiagnosticResult from diagnostics()
        
    Returns:
        Formatted string with eigenvalue analysis
    """
    eigs = diag_result.eigenvalues
    lines = [
        "=" * 70,
        "EIGENVALUE ANALYSIS OF HESSIAN",
        "=" * 70,
        f"λ₁ = {eigs[0]:15.6e}  (larger in magnitude)",
        f"λ₂ = {eigs[1]:15.6e}  (smaller in magnitude)",
        "",
        f"Determinant (product): {diag_result.determinant:15.6e}",
        f"Condition number:      {diag_result.condition_number:15.6e}",
        "",
    ]
    
    if diag_result.is_negative_definite:
        lines.append("✓ NEGATIVE DEFINITE: All eigenvalues < 0")
        lines.append("  → Hessian indicates local maximum (correct for MLE)")
        lines.append("  → Convergence confirmed to critical point")
    elif diag_result.is_positive_definite:
        lines.append("✗ POSITIVE DEFINITE: All eigenvalues > 0")
        lines.append("  → Hessian indicates local minimum (not for MLE!)")
        lines.append("  → Algorithm may have converged to wrong critical point")
    else:
        lines.append("✗ INDEFINITE: Mixed sign eigenvalues")
        lines.append("  → Hessian is saddle point (neither max nor min)")
        lines.append("  → Not a true critical point of log-likelihood")
    
    lines.append("")
    if diag_result.condition_number < 10:
        lines.append("✓ Well-conditioned (κ < 10): Parameters roughly independent")
    elif diag_result.condition_number < 100:
        lines.append("⚠ Moderately conditioned (κ ≈ 10-100): Some parameter correlation")
    elif diag_result.condition_number < 1000:
        lines.append("⚠ Poorly conditioned (κ ≈ 100-1000): High parameter correlation")
    else:
        lines.append("✗ Very poorly conditioned (κ > 1000): Severe correlation")
    
    lines.append("=" * 70)
    
    return "\n".join(lines)


def verify_convergence(diag_result: DiagnosticResult, 
                      tolerance: float = 1e-6) -> Tuple[bool, str]:
    """
    Verify that convergence reached a true MLE critical point.
    
    Returns True only if:
    1. Hessian is negative definite (local maximum)
    2. Condition number is reasonable (< 1e6)
    
    Args:
        diag_result: DiagnosticResult from diagnostics()
        tolerance: Threshold for condition number (default 1e6)
        
    Returns:
        (is_valid, reason_string) tuple
    """
    reasons = []
    
    if not diag_result.is_negative_definite:
        reasons.append("Hessian is not negative definite")
    
    if diag_result.condition_number > tolerance:
        reasons.append(f"Condition number {diag_result.condition_number:.2e} exceeds {tolerance:.2e}")
    
    if diag_result.determinant <= 0:
        reasons.append("Determinant ≤ 0 (not invertible)")
    
    is_valid = len(reasons) == 0
    reason_str = "; ".join(reasons) if reasons else "All convergence checks passed"
    
    return is_valid, reason_str


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC ENGINE  — Priority 13
# ═══════════════════════════════════════════════════════════════════════════════

class DiagnosticEngine:
    """
    Centralised computation of all diagnostic quantities for solvers.  Priority 13.

    Every number in the solver that characterises solver health passes
    through here.  Eliminates redundant, scattered calls to norm(),
    covariance(), eigvalsh(), etc.

    This class is designed to be used by both scipy_solver and newton_solver
    to ensure consistent diagnostics across all solvers.
    """

    @staticmethod
    def gradient_norm(grad: np.ndarray) -> float:
        """Euclidean norm of gradient vector."""
        return float(np.linalg.norm(grad))

    @staticmethod
    def step_norm(step: np.ndarray) -> float:
        """Euclidean norm of step vector."""
        return float(np.linalg.norm(step))

    @staticmethod
    def relative_ll_improvement(ll_new: float, ll_old: float) -> float:
        """Relative improvement in ℓ — convergence criterion 3."""
        eps = 1e-12
        return abs(ll_new - ll_old) / (abs(ll_old) + eps)

    @staticmethod
    def relative_param_change(
        beta_new: float, eta_new: float,
        beta_old: float, eta_old: float,
    ) -> float:
        """max(|Δβ|/|β|, |Δη|/|η|) — convergence criterion 4."""
        eps = 1e-12
        d_beta = abs(beta_new - beta_old) / (abs(beta_old) + eps)
        d_eta  = abs(eta_new  - eta_old)  / (abs(eta_old)  + eps)
        return float(max(d_beta, d_eta))

    @staticmethod
    def covariance(raw_context) -> Optional[np.ndarray]:
        """Compute covariance from raw context (imports at use-time to avoid circular deps)."""
        from reliability_estimation.estimation import derivatives
        return derivatives.covariance(raw_context)

    @staticmethod
    def standard_errors(cov: np.ndarray) -> tuple[float, float]:
        """Standard errors from covariance diagonal."""
        se_beta = float(np.sqrt(max(cov[0, 0], 0.0)))
        se_eta  = float(np.sqrt(max(cov[1, 1], 0.0)))
        return se_beta, se_eta

    @staticmethod
    def hessian_diagnostics(H: np.ndarray):
        """
        Full Hessian quality report.  Priority 3.

        Checks
        ------
        1. Symmetry  — max element of |H − Hᵀ|.
        2. Determinant — scalar; near-zero flags near-singularity.
        3. Condition number — σ_max / σ_min via np.linalg.cond.
        4. Eigenvalues — must all be negative for ℓ to be concave at this point.
        """
        from reliability_estimation.estimation.config import (
            HESSIAN_SYMMETRY_TOL, HESSIAN_CONDITION_THRESHOLD, HESSIAN_SINGULARITY_THRESHOLD
        )
        from reliability_estimation.estimation.models import HessianDiagnostics

        sym_err = float(np.max(np.abs(H - H.T)))
        is_sym  = sym_err < HESSIAN_SYMMETRY_TOL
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
        is_ill_cond = cond > HESSIAN_CONDITION_THRESHOLD
        is_singular = abs(det) < HESSIAN_SINGULARITY_THRESHOLD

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
    def dataset_hash(dataset) -> str:
        """SHA-256 prefix of (T, δ) byte content — Priority 14."""
        import hashlib
        h = hashlib.sha256()
        h.update(np.asarray(dataset.T).tobytes())
        h.update(np.asarray(dataset.delta).tobytes())
        return h.hexdigest()[:16]

    @staticmethod
    def config_hash() -> str:
        """SHA-256 prefix of config.py source text — Priority 14."""
        import hashlib
        import inspect
        from reliability_estimation.estimation import config
        src = inspect.getsource(config)
        return hashlib.sha256(src.encode()).hexdigest()[:16]

    @staticmethod
    def reproducibility_metadata(dataset) -> dict:
        """
        Capture the full computational context for the Springer appendix.
        Priority 14.
        """
        import sys
        from datetime import datetime, timezone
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

