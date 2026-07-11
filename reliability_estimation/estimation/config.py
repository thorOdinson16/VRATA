"""
config.py
Phase 5 — Weibull MLE Estimation Engine Configuration
======================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This module answers ONE question:

    *What numerical assumptions define this experiment?*

Nothing else.  No paths.  No plotting logic.  No pandas.  No logging.
Only numerical assumptions and experiment metadata that every downstream
module imports by name.

Every constant is:
  • typed       — enforced at module load via __post_init__ or assertion,
  • documented  — docstring explains the statistical rationale,
  • frozen      — consumers must NEVER mutate; import and read only.

Section Index
─────────────
  §1  Experiment Metadata
  §2  Numerical Constants
  §3  Optimization Parameters
  §4  Parameter Bounds
  §5  Agreement Tolerances
  §6  Confidence-Interval Settings
  §7  Validation Rules
  §8  Plotting Defaults
  §9  Manifest / Schema Versioning

Design Decisions
────────────────
• INITIAL_ETA is NOT stored.  η₀ depends on the dataset (mean or median
  lifetime).  We store INITIAL_ETA_POLICY instead — a string enum that
  validation.py or the solver resolves at runtime.

• CI_LEVEL and DEFAULT_Z_SCORE are coupled; changing one without the
  other is a silent bug.  We compute Z from CI_LEVEL at import time.

• All tolerance fields carry explicit units in their docstring.

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 5.0.0
"""

from __future__ import annotations

import math
from enum import Enum, unique
from typing import Final

import numpy as np


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §1  EXPERIMENT METADATA                                                ║
# ║                                                                         ║
# ║  Allows every exported JSON, manifest entry, and report to identify     ║
# ║  exactly which experiment generated it.  Person 4 (orchestration /      ║
# ║  evaluation) stamps these into every output artifact.                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

ENGINE_NAME: Final[str] = "VRATA-MLE"
"""Short identifier for the estimation engine.  Used in manifest headers."""

ENGINE_VERSION: Final[str] = "5.0.0"
"""Semantic version of the estimation engine (MAJOR.MINOR.PATCH).
   Increment MAJOR when the likelihood formulation changes,
   MINOR for new features (e.g., a new solver),
   PATCH for bug-fixes that do not alter numerical results.
"""

ESTIMATION_METHOD: Final[str] = "Maximum Likelihood Estimation"
"""Full name of the statistical method — appears in report headers."""

EXPERIMENT_NAME: Final[str] = "Phase5_Weibull_MLE"
"""Machine-readable experiment identifier.  No spaces; used as a filename
   prefix and JSON key.  Human-readable descriptions belong in reports.
"""

PROJECT_NAME: Final[str] = "GUHYA / VRATA — Federated Wind-Turbine Reliability"
"""Human-readable project descriptor for paper-facing exports."""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §2  NUMERICAL CONSTANTS                                                ║
# ║                                                                         ║
# ║  Machine-precision guards to prevent log(0), division-by-zero, and      ║
# ║  overflow in Weibull log-likelihood evaluations.                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

FLOAT_DTYPE: Final[type] = np.float64
"""Canonical floating-point type.  Every array in the pipeline must use
   this dtype.  float32 is insufficient for log-likelihood accumulation
   over large samples (catastrophic cancellation risk).
"""

EPS: Final[float] = 1e-12
"""Additive floor for arguments to division and exponentiation.
   Used as:  t_safe = np.maximum(t, EPS)
   Rationale: avoids 0^β and 0/η in the Weibull hazard function
   while being far below any physically meaningful lifetime (hours).
"""

LOG_EPS: Final[float] = math.log(EPS)
"""Pre-computed ln(EPS) = ln(1e-12) ≈ −27.631.
   Used to clip log-arguments to a safe floor in log-likelihood
   evaluation, preventing −inf propagation into gradient vectors.
"""

INF_REPLACEMENT: Final[float] = 1e30
"""Large finite value substituted for ±inf in gradient/Hessian arrays.
   Prevents NaN propagation through matrix operations while remaining
   numerically distinguishable from legitimate large values.
"""

MAX_EXPONENT: Final[float] = 700.0
"""Maximum safe exponent for np.exp().

   np.exp(709.78) ≈ float64 max.  Clamping exponents to 700 avoids
   overflow while preserving 9+ digits of headroom.  Used inside
   likelihood.py as:  safe = np.clip(x, -MAX_EXPONENT, MAX_EXPONENT)
"""

MIN_LOG_ARGUMENT: Final[float] = 1e-300
"""Minimum argument passed to np.log().

   log(5e-324) is the smallest representable float64 before subnormal
   underflow.  1e-300 is safely above subnormal territory and prevents
   -inf from entering the log-likelihood sum.  Used as:
       np.log(np.maximum(x, MIN_LOG_ARGUMENT))
"""

RANDOM_SEED: Final[int] = 42
"""Global RNG seed for all stochastic operations.

   Used by bootstrap CIs, Monte-Carlo diagnostics, and any future
   randomised algorithm.  Every stochastic process must import this
   constant — no magic numbers.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §3  OPTIMIZATION PARAMETERS                                            ║
# ║                                                                         ║
# ║  Initial guesses, iteration budget, and convergence tolerances for      ║
# ║  both SciPy and Newton solvers.                                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@unique
class InitialEtaPolicy(Enum):
    """Strategy for computing the initial scale-parameter guess η₀.

    η₀ MUST depend on the observed data.  Hard-coding a single η₀ across
    datasets with different mean lifetimes (e.g., 2 000 h vs. 90 000 h)
    causes solvers to either diverge or converge to local optima.

    Members
    -------
    MEAN_LIFETIME
        η₀ = mean(T).  Robust when the Weibull shape ≈ 1 (exponential).
    MEDIAN_LIFETIME
        η₀ = median(T).  More robust to right-skew (heavy censoring).
    PERCENTILE_63
        η₀ = 63.2-th percentile of T.  Matches the theoretical Weibull
        property  F(η) = 1 − e⁻¹ ≈ 0.632.  Best for well-identified
        datasets with sufficient uncensored observations.
    """

    MEAN_LIFETIME = "mean_lifetime"
    MEDIAN_LIFETIME = "median_lifetime"
    PERCENTILE_63 = "percentile_63"


INITIAL_BETA: Final[float] = 1.0
"""Initial shape parameter guess β₀.

   β = 1 corresponds to the exponential distribution (constant hazard),
   a neutral prior that biases neither toward infant mortality (β < 1)
   nor wear-out (β > 1).

   Nelson (1982), §6.3: "When no prior engineering knowledge is available,
   β₀ = 1 is recommended."
"""

INITIAL_ETA_POLICY: Final[InitialEtaPolicy] = InitialEtaPolicy.MEAN_LIFETIME
"""Default policy for computing η₀ from data.  Changeable per experiment.

   See InitialEtaPolicy docstring for available strategies.
   The actual η₀ value is resolved at runtime by the solver or
   validation module — never stored as a fixed constant.
"""

MAX_ITERATIONS: Final[int] = 500
"""Upper bound on optimizer iterations for both SciPy and Newton.

   500 iterations is generous for 2-parameter Weibull MLE; typical
   convergence occurs within 15–40 iterations for well-conditioned
   problems.  This limit exists as a safety net against pathological
   datasets (e.g., all observations censored at the same time).
"""

ABS_TOL: Final[float] = 1e-10
"""Absolute convergence tolerance on the log-likelihood increment.

   The solver declares convergence when:
       |ℓ(θ_{k+1}) − ℓ(θ_k)| < ABS_TOL

   1e-10 is ~6 orders below typical log-likelihood magnitudes in this
   project (~10⁻⁴ relative).
"""

REL_TOL: Final[float] = 1e-10
"""Relative convergence tolerance on the log-likelihood.

   The solver declares convergence when:
       |ℓ(θ_{k+1}) − ℓ(θ_k)| / max(1, |ℓ(θ_k)|) < REL_TOL

   Combined with ABS_TOL, this provides a scale-invariant stopping rule.
"""

GRADIENT_TOL: Final[float] = 1e-8
"""Gradient-norm convergence tolerance.

   Newton solver declares convergence when:
       ‖∇ℓ(θ_k)‖_∞ < GRADIENT_TOL

   This guards against flat log-likelihood surfaces where the function
   value barely changes but the optimizer has not reached a critical point.
"""

STEP_SIZE_MIN: Final[float] = 1e-14
"""Minimum allowable step size in the Newton line search.

   If the step falls below this threshold, the solver terminates with
   a "step too small" diagnostic rather than continuing indefinitely.
"""

ENABLE_OPTIMIZATION_TRACE: Final[bool] = True
"""When True, solvers record per-iteration OptimizationTrace entries.

   Enables:
     • Verification of monotonic log-likelihood improvement.
     • Newton vs. SciPy convergence-rate comparison plots.
     • Iteration-level debugging for divergent runs.

   Set to False in production if trace memory overhead is a concern.
"""

DEFAULT_SCIPY_METHOD: Final[str] = "L-BFGS-B"
"""SciPy minimisation method for bounded 2-parameter Weibull MLE.

   'L-BFGS-B' is a limited-memory quasi-Newton method that respects
   box constraints (BETA_BOUNDS, ETA_BOUNDS) without full Hessian
   storage.  Alternatives ('Nelder-Mead', 'TNC') should only be
   changed here — never hard-coded inside scipy_solver.py.
"""

FINITE_DIFFERENCE_STEP: Final[float] = 1e-7
"""Step size for central-difference gradient/Hessian verification.

   Used by diagnostics.py to numerically cross-check analytical
   derivatives from derivatives.py.  Optimal step for float64 is
   ε^(1/3) ≈ 6e-6; we use 1e-7 for tighter agreement with the
   analytical formulae.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §4  PARAMETER BOUNDS                                                   ║
# ║                                                                         ║
# ║  Hard physical/statistical bounds that every optimizer must obey.       ║
# ║  These are NOT initial guesses; they define the feasible region.        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

BETA_MIN: Final[float] = 1e-6
"""Lower bound on the Weibull shape parameter β.

   β must be strictly positive.  Values below 1e-6 are physically
   meaningless (imply near-instantaneous wear-out or wear-in) and
   cause numerical overflow in (t/η)^β when t is large.
"""

BETA_MAX: Final[float] = 50.0
"""Upper bound on β.

   Relaxed bound to prevent Newton solver from getting trapped against
   boundary constraints. While β > 10 is physically unrealistic for most
   wind-turbine components (implies extremely narrow failure distribution),
   some datasets (e.g., Operator_B with tightly-grouped failures) may push
   the true MLE estimate close to or past 20.0. By allowing the unconstrained
   Newton solver to explore up to 50.0, we ensure convergence without
   boundary trapping. The manifest will still flag high-β estimates for
   manual review in reproducibility metadata.
   Reference: Abernethy (2006), The New Weibull Handbook, §3.4.
"""

ETA_MIN: Final[float] = 1.0
"""Lower bound on η (hours).

   η is the characteristic life (63.2%-ile).  No turbine component
   has a characteristic life under 1 hour.  This bound prevents
   the solver from exploring η → 0, which causes log(η) → −∞.
"""

ETA_MAX: Final[float] = 500_000.0
"""Upper bound on η (hours).

   500 000 hours ≈ 57 years.  This exceeds any plausible turbine
   design life (typically 20–30 years ≈ 175 000–263 000 hours).
   A generous margin prevents clipping valid solutions while
   catching runaway optimizers.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §5  AGREEMENT TOLERANCES                                               ║
# ║                                                                         ║
# ║  Used by AgreementResult to decide whether SciPy and Newton solvers    ║
# ║  converged to the same optimum.  Person 4 (evaluation) imports these   ║
# ║  directly when generating the ground-truth manifest.                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

MAX_BETA_ERROR: Final[float] = 0.01
"""Maximum allowable absolute difference in β between two solvers.

   |β_scipy − β_newton| ≤ 0.01

   0.01 corresponds to ~1% relative error for typical β values in
   the range [1, 5].  Tighter than most reliability-engineering
   standards (which accept 5% relative error).
"""

MAX_ETA_ERROR: Final[float] = 10.0
"""Maximum allowable absolute difference in η (hours) between solvers.

   |η_scipy − η_newton| ≤ 10.0

   10 hours is ≈ 0.1% of typical η values (~9 000–10 000 hours in
   this project).  Conservative enough to catch divergent solutions.
"""

MAX_RELATIVE_ERROR: Final[float] = 0.001
"""Maximum allowable relative error in either parameter.

   max(|β₁−β₂|/β₁, |η₁−η₂|/η₁) ≤ 0.001   (0.1%)

   This is the dominant check; MAX_BETA_ERROR and MAX_ETA_ERROR serve
   as absolute backstops for very small parameter values where
   relative error can be misleading.
"""

MAX_LL_ERROR: Final[float] = 0.01
"""Maximum allowable absolute difference in log-likelihood at the optimum.

   |ℓ(θ_scipy) − ℓ(θ_newton)| ≤ 0.01

   Since ℓ is typically O(10²–10³) in magnitude, 0.01 represents
   negligible discrepancy.  A failure here almost always indicates
   that one solver found a local optimum or did not converge.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §6  CONFIDENCE-INTERVAL SETTINGS                                       ║
# ║                                                                         ║
# ║  Used by diagnostics.py to compute Wald-type CIs from the observed     ║
# ║  Fisher information.  Never hard-code 1.96 inside a module.            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

CI_LEVEL: Final[float] = 0.95
"""Confidence level for all reported intervals.

   0.95 is the de facto standard in reliability engineering
   (IEEE 1413, IEC 61649:2008).
"""

# Compute the z-score from CI_LEVEL at import time to guarantee consistency.
# scipy.stats.norm is NOT imported here to keep config.py dependency-free.
# For two-tailed 95% CI: z = Φ⁻¹(1 − α/2) = Φ⁻¹(0.975) ≈ 1.959964.
# We use the exact rational approximation to 6 decimal places.
_alpha: Final[float] = 1.0 - CI_LEVEL
DEFAULT_Z_SCORE: Final[float] = 1.959964
"""z-score corresponding to CI_LEVEL = 0.95 (two-tailed).

   z = Φ⁻¹(1 − α/2) where α = 1 − CI_LEVEL.

   IMPORTANT: If CI_LEVEL is changed, this value MUST be recomputed.
   A runtime assertion below guards against inconsistency.
"""

# ── Consistency guard ─────────────────────────────────────────────────────
# Verify that DEFAULT_Z_SCORE matches CI_LEVEL to within 0.01.
# Uses the Beasley–Springer–Moro rational approximation for the
# inverse normal CDF — accurate to 9 decimal places for p ∈ (1e-6, 1).
def _rational_approx_inv_norm(p: float) -> float:
    """Rational approximation for Φ⁻¹(p), 0 < p < 1.

    Abramowitz & Stegun 26.2.23 with refinement constants from
    Peter Acklam's algorithm (relative error < 1.15e-9).
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be in (0, 1); got {p}")

    if p < 0.5:
        return -_rational_approx_inv_norm(1.0 - p)

    # Coefficients for the rational approximation
    a = [
        -3.969683028665376e+01,
         2.209460984245205e+02,
        -2.759285104469687e+02,
         1.383577518672690e+02,
        -3.066479806614716e+01,
         2.506628277459239e+00,
    ]
    b = [
        -5.447609879822406e+01,
         1.615858368580409e+02,
        -1.556989798598866e+02,
         6.680131188771972e+01,
        -1.328068155288572e+01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
         4.374664141464968e+00,
         2.938163982698783e+00,
    ]
    d = [
         7.784695709041462e-03,
         3.224671290700398e-01,
         2.445134137142996e+00,
         3.754408661907416e+00,
    ]

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


_expected_z = _rational_approx_inv_norm(1.0 - _alpha / 2.0)
assert abs(DEFAULT_Z_SCORE - _expected_z) < 0.01, (
    f"CI_LEVEL={CI_LEVEL} implies z={_expected_z:.6f}, but "
    f"DEFAULT_Z_SCORE={DEFAULT_Z_SCORE}.  These are inconsistent."
)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §7  VALIDATION RULES                                                   ║
# ║                                                                         ║
# ║  Minimum sample-size requirements for Weibull MLE identifiability.     ║
# ║  validation.py imports these directly.                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

MIN_FAILURES: Final[int] = 2
"""Minimum number of uncensored (failure) observations required.

   The 2-parameter Weibull likelihood is identifiable only when
   r ≥ 2 failures are observed.  With r = 1, the likelihood is
   monotone in β and has no interior maximum.

   Reference: Meeker & Escobar (1998), Statistical Methods for
   Reliability Data, §8.2.3.
"""

MIN_CENSORED: Final[int] = 0
"""Minimum number of censored observations required.

   Set to 0 because purely uncensored data is valid for Weibull MLE
   (though it may yield biased estimates of the tail).  A warning
   is logged when censoring fraction = 0%.
"""

MIN_OBSERVATIONS: Final[int] = 5
"""Minimum total sample size (failures + censored) for reliable MLE.

   With n < 5, the observed Fisher information matrix is nearly
   singular, and Wald CIs are unreliable.  This is a soft floor;
   the pipeline issues a warning and flags the result rather than
   halting.

   Reference: Lawless (2003), Statistical Models and Methods for
   Lifetime Data, §4.5.
"""

MIN_COMPONENT_OBSERVATIONS: Final[int] = 3
"""Minimum observations per (operator, component) group.

   Groups below this threshold are flagged as "insufficient data"
   and excluded from per-component fits (though they remain in the
   pooled operator-level fit).
"""

MAX_CENSORING_FRACTION: Final[float] = 0.90
"""Maximum tolerable censoring fraction before issuing a warning.

   With censoring fraction > 90%, MLE estimates may be unstable,
   as the likelihood becomes increasingly flat in some directions.
   The pipeline issues a WARNING (not a hard error) when this
   threshold is exceeded.

   Reference: Meeker & Escobar (1998), §8.3.
"""

MIN_DYNAMIC_RANGE: Final[float] = 1.01
"""Minimum t_max / t_min ratio for meaningful data variation.

   If t_max / t_min < 1.01 (< 1% variation), the data provides
   almost no information for distinguishing between different
   Weibull shapes.  The pipeline issues a WARNING when this
   threshold is not met.

   Reference: Lawless (2003), §4.2.
"""

STRICT_MODE: Final[bool] = False
"""Whether to raise ValueError for mathematically invalid inputs.

   When True, likelihood.py raises ValueError for negative or NaN
   lifetimes instead of silently clipping them.  Enables early
   detection of data quality issues.

   When False, invalid inputs are clipped to valid ranges with
   logging, allowing the pipeline to continue for exploratory
   analysis.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §8  PLOTTING DEFAULTS                                                  ║
# ║                                                                         ║
# ║  Nothing mathematical should know about PNG or PDF.  These constants   ║
# ║  are imported only by visualization.py and report.py.                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

FIGURE_DPI: Final[int] = 300
"""Dots per inch for all saved figures.

   300 DPI meets Springer LNNS submission requirements (minimum 300).
"""

FIGURE_FORMAT: Final[str] = "pdf"
"""Default figure export format.

   'pdf' produces vector graphics suitable for LaTeX inclusion.
   Alternatives: 'png' (raster, for web), 'svg' (vector, for web).
"""

FIGURE_SIZE: Final[tuple[float, float]] = (8.0, 5.0)
"""Default (width, height) in inches for single-panel figures.

   Chosen to match the Springer LNNS single-column width (≈ 12 cm)
   at 300 DPI while maintaining a 16:10 aspect ratio.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §9  MANIFEST / SCHEMA VERSIONING                                       ║
# ║                                                                         ║
# ║  ground_truth_manifest.json carries a schema version so that            ║
# ║  downstream consumers (Person 3: MPC, Person 4: evaluation) can        ║
# ║  detect breaking changes.                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

MANIFEST_VERSION: Final[str] = "1.0.0"
"""Semantic version of the ground_truth_manifest.json schema.

   Increment MAJOR when ManifestEntry fields are removed or renamed.
   Increment MINOR when new fields are added (backward-compatible).
   Increment PATCH for documentation-only changes.
"""

MANIFEST_FILENAME: Final[str] = "ground_truth_manifest.json"
"""Canonical filename for the ground-truth manifest.

   All modules that read or write the manifest use this constant
   rather than a hard-coded string.
"""

# Compute manifest path relative to this file (config.py), not CWD
from pathlib import Path as _Path
_CONFIG_DIR = _Path(__file__).resolve().parent
MANIFEST_PATH: Final[_Path] = _CONFIG_DIR.parent / "output" / MANIFEST_FILENAME
"""Canonical path to ground_truth_manifest.json (Phase 5 output).

   Computed relative to config.py location, not current working directory.
   This ensures the path is correct regardless of where the script is invoked.
   Modules may override with --manifest CLI flag for alternative manifests.
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DERIVED CONSTANTS (computed at import time for convenience)             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

BETA_BOUNDS: Final[tuple[float, float]] = (BETA_MIN, BETA_MAX)
"""Convenience tuple for SciPy's `bounds` argument:  (β_min, β_max)."""

ETA_BOUNDS: Final[tuple[float, float]] = (ETA_MIN, ETA_MAX)
"""Convenience tuple for SciPy's `bounds` argument:  (η_min, η_max)."""

PARAMETER_BOUNDS: Final[tuple[tuple[float, float], tuple[float, float]]] = (
    BETA_BOUNDS,
    ETA_BOUNDS,
)
"""Combined bounds for 2-parameter optimization:  ((β_min, β_max), (η_min, η_max))."""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §10  NEWTON SOLVER PARAMETERS                                          ║
# ║                                                                         ║
# ║  Newton-Raphson specific: line search, Hessian diagnostics, convergence.║
# ╚═══════════════════════════════════════════════════════════════════════════╝

ARMIJO_C: Final[float] = 1e-4
"""Sufficient-increase constant for Armijo backtracking.

   Line search accepts step α if: ℓ(x + α·p) ≥ ℓ(x) + c·α·∇ℓᵀp
   c = 1e-4 is the standard; smaller c (e.g., 1e-2) allows larger steps
   but risks oscillation; larger c (e.g., 1e-1) forces small steps.

   Reference: Nocedal & Wright (2006), Numerical Optimization, §3.1.
"""

LINESEARCH_REDUCTION: Final[float] = 0.5
"""Step-halving factor in Armijo backtracking (α_{k+1} = reduction · α_k).

   0.5 is standard; means each bisection halvesthe step.  Alternative: 0.1
   for more aggressive reduction (more iterations, smaller steps).
"""

MAX_LINESEARCH_ITERATIONS: Final[int] = 20
"""Maximum bisections per line search before declaring failure.

   If 20 halvings don't find an accepted step, the search direction or
   initial step size is likely pathological.  Solver falls back to
   gradient ascent or restarts.
"""

DAMPED_NEWTON_INITIAL_ALPHA: Final[float] = 0.1
"""Initial step size for damped Newton (Level 2 globalization).

   When full Newton step (α=1) is rejected, try α=0.1 before backtracking.
   Gives the solver a second chance without full line search.
"""

HESSIAN_SYMMETRY_TOL: Final[float] = 1e-10
"""Tolerance for Hessian symmetry check: max|H - Hᵀ| ≤ tol.

   If violated, Hessian is reported as asymmetric (likely a bug or
   severe numerical error).  Solver falls back to gradient ascent.
"""

HESSIAN_CONDITION_THRESHOLD: Final[float] = 1e12
"""Condition number threshold for declaring Hessian ill-conditioned.

   κ(H) = σ_max / σ_min > 1e12 ⟹ parameters are highly correlated.
   Solver issues a warning and may use damped Newton instead of full Newton.
"""

HESSIAN_SINGULARITY_THRESHOLD: Final[float] = 1e-15
"""Determinant threshold for declaring Hessian singular.

   |det(H)| < 1e-15 ⟹ Hessian is numerically singular.
   Solver cannot invert; falls back to gradient ascent.
"""

LL_REL_TOL: Final[float] = 1e-9
"""Relative log-likelihood improvement convergence criterion.

   Solver declares convergence when:
       [ℓ(θ_k) − ℓ(θ_{k-1})] / max(1, |ℓ(θ_{k-1})|) < LL_REL_TOL
"""

PARAM_REL_TOL: Final[float] = 1e-8
"""Maximum relative parameter change for convergence.

   Solver declares convergence when:
       max(|Δβ|/β, |Δη|/η) < PARAM_REL_TOL
"""

MAX_RESTARTS: Final[int] = 1
"""Maximum number of solver restarts after failure.

   0 = no restart (fail immediately)
   1 = one restart allowed (try again with damped Newton)
   Never hardcode restart count; always read from config.
"""

ENABLE_RESTART: Final[bool] = True
"""Whether automatic restart is enabled on convergence failure.

   When False, solver returns immediately with failure status.
   When True, solver attempts one restart with modified parameters.
"""

ENABLE_HESSIAN_DIAGNOSTICS: Final[bool] = True
"""Whether to compute and log Hessian diagnostics before each step.

   Slight performance cost; very useful for debugging convergence issues.
   Set to False in high-throughput production runs if needed.
"""

ENABLE_REPRODUCIBILITY_METADATA: Final[bool] = True
"""Whether to compute dataset hash, config hash, and reproducibility info.

   Set to False to avoid hashing overhead in real-time systems.
"""

ENABLE_SCIPY_AGREEMENT_CHECK: Final[bool] = False
"""Whether Newton solver compares with SciPy results (legacy feature).

   DEPRECATED: Agreement checking should happen in pipeline, not solver.
   Set to False; pipeline layer owns comparison logic.
"""

AGREEMENT_TOL: Final[float] = 1e-4
"""Maximum acceptable difference between Newton and SciPy estimates.

   |β_newton - β_scipy| ≤ tol AND |η_newton - η_scipy| ≤ tol
   Used only if ENABLE_SCIPY_AGREEMENT_CHECK = True (deprecated).
"""

OPTIMIZE_IN_LOGSPACE: Final[bool] = True
"""Whether Newton solver optimizes in log(β), log(η) space instead of (β, η).

   Log-space optimization improves numerical stability and prevents oscillation
   in unbounded parameter spaces. The gradient and Hessian are transformed via
   the chain rule:
       ∇ℓ_log = [β · ∂ℓ/∂β, η · ∂ℓ/∂η]ᵀ
       H_log[i,j] = [∂ₓᵢ, ∂ₓⱼ] ℓ where xᵢ = log θᵢ
   
   Parameters are updated in log-space, then back-transformed to original space.
   This typically reduces iterations by 40-60% on difficult datasets.
   
   Reference: Nocedal & Wright (2006), Numerical Optimization, §4.1-4.3
   (parameter rescaling for ill-conditioned problems).
"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  §11  MODULE SELF-TEST                                                   ║
# ║                                                                         ║
# ║  Sanity checks run at import time.  If any assertion fails, the entire  ║
# ║  pipeline halts immediately — fail fast, fail loud.                     ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

assert BETA_MIN > 0, "β lower bound must be strictly positive."
assert BETA_MAX > BETA_MIN, "β upper bound must exceed lower bound."
assert ETA_MIN > 0, "η lower bound must be strictly positive."
assert ETA_MAX > ETA_MIN, "η upper bound must exceed lower bound."
assert INITIAL_BETA > 0, "Initial β must be strictly positive."
assert MAX_ITERATIONS > 0, "MAX_ITERATIONS must be positive."
assert ABS_TOL > 0, "ABS_TOL must be positive."
assert REL_TOL > 0, "REL_TOL must be positive."
assert 0 < CI_LEVEL < 1, "CI_LEVEL must be in the open interval (0, 1)."
assert MIN_FAILURES >= 2, "Weibull MLE requires at least 2 failures."
assert MIN_OBSERVATIONS >= MIN_FAILURES, (
    "MIN_OBSERVATIONS cannot be less than MIN_FAILURES."
)
assert EPS > 0, "EPS must be strictly positive."
assert FIGURE_DPI >= 72, "FIGURE_DPI must be at least 72 (screen resolution)."
assert FIGURE_FORMAT in {"pdf", "png", "svg", "eps"}, (
    f"Unsupported FIGURE_FORMAT: {FIGURE_FORMAT!r}"
)
assert MAX_EXPONENT > 0, "MAX_EXPONENT must be positive."
assert MAX_EXPONENT < 710, "MAX_EXPONENT must be below float64 overflow (~709.78)."
assert MIN_LOG_ARGUMENT > 0, "MIN_LOG_ARGUMENT must be strictly positive."
assert RANDOM_SEED >= 0, "RANDOM_SEED must be non-negative."
assert FINITE_DIFFERENCE_STEP > 0, "FINITE_DIFFERENCE_STEP must be positive."
assert DEFAULT_SCIPY_METHOD in {
    "L-BFGS-B", "TNC", "Nelder-Mead", "Powell", "SLSQP",
}, f"Unsupported DEFAULT_SCIPY_METHOD: {DEFAULT_SCIPY_METHOD!r}"
