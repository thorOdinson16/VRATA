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
