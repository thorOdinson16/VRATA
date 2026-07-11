"""
models.py
Phase 5 — Canonical Dataclass Contracts for the MLE Pipeline
==============================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This is the **most important file** in Phase 5.

Every module communicates using these objects.  No dictionaries.
No tuples.  No bare ``(beta, eta)`` pairs.  Ever.

Communication Contract
──────────────────────
  validation.py   → SurvivalDataset  → returns ValidationResult
  likelihood.py   → SurvivalDataset  → returns LikelihoodResult
  derivatives.py  → SurvivalDataset  → returns DerivativeResult
  scipy_solver.py → SurvivalDataset  → returns SolverResult
  newton_solver.py→ SurvivalDataset  → returns SolverResult
  diagnostics.py  → SolverResult     → returns DiagnosticResult
  manifest.py     → FitResult        → returns ManifestEntry

Nothing outside models.py creates its own domain objects.

Architectural Refinements (v5.1)
────────────────────────────────
  P1  SolverResult split into ParameterEstimate + OptimizationMetadata
  P2  LikelihoodResult no longer stores β, η (caller knows θ)
  P3  DiagnosticResult decomposes into InformationCriteria + GoodnessOfFit
  P4  ValidationResult uses list[ValidationCheck] not dict[str, bool]
  P5  ManifestEntry is a pure serialisation object composing ParameterEstimate
  P6  ParameterEstimate is the single source of truth for β̂, η̂, cov, SE, CI

Why This Matters for Numerical Methods (MPC)
────────────────────────────────────
  Numerical Methods will later replace SolverResult with MPC-generated results.
  Nothing else changes — the interface contract is preserved.

Why This Matters for Orchestration & Evaluation (Evaluation)
──────────────────────────────────────────
  Orchestration & Evaluation only needs FitResult.  Everything required for plots,
  manifest, tables, and the paper already exists inside that object.

Target  : IDSCS 2026 / Springer LNNS
Version : 5.1.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from . import config

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  ENUMERATIONS                                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@unique
class SolverName(Enum):
    """Canonical solver identifiers used throughout the pipeline.

    Every solver module sets ``solver_name`` on its result to one of
    these values.  String comparisons are fragile; enums are not.
    """

    SCIPY = "scipy"
    NEWTON = "newton"
    MPC = "mpc"  # Reserved for the Numerical Methods module's MPC-based solver.

@unique
class TerminationReason(Enum):
    """Rich, machine-readable termination taxonomy.

    Replaces bare strings like "Maximum iterations" with typed, inspectable
    enum members. Invaluable when aggregating solver results across operators
    or when diagnosing convergence failures in the MPC audit.
    """
    GRADIENT_CONVERGENCE    = "gradient_norm < GRADIENT_TOL"
    STEP_CONVERGENCE        = "step_norm < STEP_SIZE_MIN"
    LIKELIHOOD_CONVERGENCE  = "relative_ll_improvement < LL_REL_TOL"
    PARAMETER_CONVERGENCE   = "max_relative_param_change < PARAM_REL_TOL"
    LINESEARCH_FAILURE      = "all_three_globalization_levels_exhausted"
    SINGULAR_HESSIAN        = "abs_det_hessian_below_singularity_threshold"
    ILL_CONDITIONED_HESSIAN = "hessian_condition_number_above_threshold"
    NUMERICAL_OVERFLOW      = "non_finite_value_in_objective_or_derivatives"
    PARAMETER_BOUND         = "parameters_clamped_at_boundary_after_overflow"
    MAX_ITERATIONS          = "maximum_iterations_reached_without_convergence"


@unique
class DirectionMethod(Enum):
    """Records which direction-computation method was used each iteration."""
    NEWTON          = "newton"           # full Newton: solve (−H)p = g
    DAMPED_NEWTON   = "damped_newton"    # Newton with reduced initial step
    GRADIENT_ASCENT = "gradient_ascent"  # g / ‖g‖  (Hessian fallback)


@unique
class ValidationStatus(Enum):
    """Outcome of a dataset validation check.

    PASS   — all checks satisfied; proceed to estimation.
    WARN   — soft violations (e.g., low sample size); proceed with caution.
    FAIL   — hard violations (e.g., zero failures); estimation is unsafe.
    """

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"

@unique
class ValidationSeverity(Enum):
    """Severity level for individual validation checks.

    Used by ValidationCheck to distinguish between informational
    messages, warnings, and hard errors.
    """

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

@unique
class AgreementStatus(Enum):
    """Cross-solver agreement status — disambiguates agreement computation outcomes.

    PASS        — Both solvers converged AND all agreement tolerances satisfied.
    FAIL        — Solvers disagree OR agreement tolerances violated.
    NOT_COMPUTED— One or both solvers failed; agreement cannot be assessed.

    This enum replaces the nullable boolean ``agreement_passed`` in AgreementResult,
    which was ambiguous: did ``None`` mean "not yet computed" or "computation failed"?

    Downstream consumers (manifest, report) can now distinguish:
      - Operator with valid, passed agreement (export to manifest)
      - Operator with computed but failed agreement (flag for review)
      - Operator where agreement was impossible (missing solver result)
    """
    PASS = "pass"
    FAIL = "fail"
    NOT_COMPUTED = "not_computed"

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  1 :  SurvivalDataset                                        ║
# ║                                                                         ║
# ║  The ONLY input object for every solver.                                ║
# ║  Wraps the raw (T, δ) vectors with mandatory context.                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class SurvivalDataset:
    """Immutable container for a right-censored Weibull survival sample.

    This object encapsulates the minimal sufficient statistics for
    2-parameter Weibull MLE:

        T  : observed lifetimes (hours), length n
        δ  : censoring indicators (1 = failure, 0 = right-censored)
        r  = Σδ_i  (number of failures)

    Every array is stored as a contiguous float64 / int8 NumPy vector.
    Frozen immutability guarantees that no pipeline step can accidentally
    mutate the data after construction.

    Attributes
    ----------
    name : str
        Human-readable dataset label (e.g., "Operator_A").
    operator_id : str
        Operator identifier matching the survival parquet schema.
    component : str
        Component type (e.g., "Gearbox", "Bearing", "pooled").
        Use "pooled" when all components for an operator are combined.
    time : NDArray[np.float64]
        Observed survival / censoring times T_i in hours, shape (n,).
    event : NDArray[np.int8]
        Censoring indicators δ_i ∈ {0, 1}, shape (n,).
    metadata : dict[str, Any]
        Extensible metadata bag for provenance, dataset version, etc.
        Future-proof: new fields can be added without breaking the
        dataclass signature.

    Derived Properties (computed, not stored)
    ------------------------------------------
    n : int — total observations
    r : int — number of uncensored failures
    censoring_fraction : float — proportion of censored observations
    """

    name: str
    operator_id: str
    component: str
    time: NDArray[np.float64]
    event: NDArray[np.int8]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate invariants at construction time.

        Checks
        ------
        1. ``time`` and ``event`` are 1-D NumPy arrays of equal length.
        2. All lifetimes are strictly positive.
        3. Event indicators are binary ∈ {0, 1}.
        4. Arrays use the canonical dtypes (float64, int8).
        """
        # ── Type coercion (defensive) ─────────────────────────────────────
        if not isinstance(self.time, np.ndarray):
            object.__setattr__(
                self, "time",
                np.asarray(self.time, dtype=config.FLOAT_DTYPE),
            )
        if not isinstance(self.event, np.ndarray):
            object.__setattr__(
                self, "event",
                np.asarray(self.event, dtype=np.int8),
            )

        # ── Dtype enforcement ─────────────────────────────────────────────
        if self.time.dtype != config.FLOAT_DTYPE:
            object.__setattr__(
                self, "time",
                self.time.astype(config.FLOAT_DTYPE, copy=False),
            )
        if self.event.dtype != np.int8:
            object.__setattr__(
                self, "event",
                self.event.astype(np.int8, copy=False),
            )

        # ── Make arrays read-only ─────────────────────────────────────────
        self.time.flags.writeable = False
        self.event.flags.writeable = False

        # ── Shape checks ─────────────────────────────────────────────────
        if self.time.ndim != 1:
            raise ValueError(
                f"SurvivalDataset.time must be 1-D; got shape {self.time.shape}."
            )
        if self.event.ndim != 1:
            raise ValueError(
                f"SurvivalDataset.event must be 1-D; got shape {self.event.shape}."
            )
        if self.time.shape[0] != self.event.shape[0]:
            raise ValueError(
                f"time and event must have equal length; "
                f"got {self.time.shape[0]} vs {self.event.shape[0]}."
            )

        # ── Value checks ─────────────────────────────────────────────────
        if self.time.shape[0] > 0:
            if np.any(self.time <= 0):
                n_neg = int(np.sum(self.time <= 0))
                raise ValueError(
                    f"All lifetimes must be strictly positive; "
                    f"found {n_neg} non-positive value(s)."
                )
            unique_events = set(np.unique(self.event))
            if not unique_events.issubset({0, 1}):
                raise ValueError(
                    f"Event indicators must be in {{0, 1}}; "
                    f"found values: {unique_events}."
                )

    # ── Derived properties ────────────────────────────────────────────────

    @property
    def n(self) -> int:
        """Total number of observations (failures + censored)."""
        return int(self.time.shape[0])

    @property
    def r(self) -> int:
        """Number of uncensored failure observations: r = Σδ_i."""
        return int(np.sum(self.event))

    @property
    def censoring_fraction(self) -> float:
        """Fraction of observations that are right-censored: (n − r) / n."""
        if self.n == 0:
            return 0.0
        return 1.0 - (self.r / self.n)

    @property
    def mean_lifetime(self) -> float:
        """Arithmetic mean of all observed times (hours)."""
        if self.n == 0:
            return 0.0
        return float(np.mean(self.time))

    @property
    def median_lifetime(self) -> float:
        """Median of all observed times (hours)."""
        if self.n == 0:
            return 0.0
        return float(np.median(self.time))

    @property
    def percentile_63(self) -> float:
        """63.2-th percentile of T — matches F(η) = 1 − e⁻¹ ≈ 0.632."""
        if self.n == 0:
            return 0.0
        return float(np.percentile(self.time, 63.2))

    def resolve_initial_eta(
        self,
        policy: config.InitialEtaPolicy | None = None,
    ) -> float:
        """Compute the initial η₀ guess according to the given policy.

        Parameters
        ----------
        policy : InitialEtaPolicy, optional
            Which strategy to use.  Defaults to ``config.INITIAL_ETA_POLICY``.

        Returns
        -------
        eta_0 : float
            Initial scale-parameter guess, guaranteed ∈ [ETA_MIN, ETA_MAX].
        """
        if policy is None:
            policy = config.INITIAL_ETA_POLICY

        if policy == config.InitialEtaPolicy.MEAN_LIFETIME:
            eta_0 = self.mean_lifetime
        elif policy == config.InitialEtaPolicy.MEDIAN_LIFETIME:
            eta_0 = self.median_lifetime
        elif policy == config.InitialEtaPolicy.PERCENTILE_63:
            eta_0 = self.percentile_63
        else:
            raise ValueError(f"Unknown InitialEtaPolicy: {policy!r}")

        # Clamp to feasible region
        return float(np.clip(eta_0, config.ETA_MIN, config.ETA_MAX))

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of this dataset.

        Used by report.py and manifest.py for provenance tracking.
        """
        return {
            "name": self.name,
            "operator_id": self.operator_id,
            "component": self.component,
            "n": self.n,
            "r": self.r,
            "censoring_fraction": round(self.censoring_fraction, 4),
            "mean_lifetime_hours": round(self.mean_lifetime, 2),
            "median_lifetime_hours": round(self.median_lifetime, 2),
            "t_min_hours": round(float(np.min(self.time)), 2) if self.n > 0 else None,
            "t_max_hours": round(float(np.max(self.time)), 2) if self.n > 0 else None,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"SurvivalDataset(name={self.name!r}, operator={self.operator_id!r}, "
            f"component={self.component!r}, n={self.n}, r={self.r}, "
            f"censoring={self.censoring_fraction:.1%})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  2 :  FitTask                                                ║
# ║                                                                         ║
# ║  Represents one optimization job dispatched by mle_pipeline.py.         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class FitTask:
    """A single MLE fitting task: one dataset × one solver configuration.

    ``build_fit_tasks()`` in mle_pipeline.py creates a list of FitTasks
    from the loaded survival datasets, enumerating (operator, component)
    combinations.  Each FitTask is then dispatched to the solver.

    Attributes
    ----------
    dataset : SurvivalDataset
        The survival data to fit.
    solver_name : SolverName
        Which solver to use.
    operator : str
        Operator identifier (redundant with dataset.operator_id but
        explicit for logging and manifest grouping).
    component : str
        Component identifier (redundant with dataset.component).
    task_id : str
        Unique identifier for this task, auto-generated if empty.
    """

    dataset: SurvivalDataset
    solver_name: SolverName
    operator: str
    component: str
    task_id: str = ""

    def __post_init__(self) -> None:
        if not self.task_id:
            object.__setattr__(
                self, "task_id",
                f"{self.operator}_{self.component}_{self.solver_name.value}",
            )

    def __repr__(self) -> str:
        return (
            f"FitTask(task_id={self.task_id!r}, solver={self.solver_name.value!r}, "
            f"n={self.dataset.n}, r={self.dataset.r})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  3 :  ValidationCheck   [P4 — structured check objects]       ║
# ║                                                                         ║
# ║  Individual validation check result.  Replaces dict[str, bool].         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """Result of a single validation check.

    Instead of a flat dict[str, bool], each check is a structured
    object with name, outcome, severity, and a human-readable message.
    This makes report generation trivial — report.py can iterate over
    checks and format them directly.

    Attributes
    ----------
    name : str
        Machine-readable check identifier (e.g., "min_failures").
    passed : bool
        Whether this check was satisfied.
    severity : ValidationSeverity
        INFO / WARNING / ERROR — determines pipeline behaviour.
    message : str
        Human-readable explanation of the check outcome.
    """

    name: str
    passed: bool
    severity: ValidationSeverity
    message: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity.value,
            "message": self.message,
        }

    def __repr__(self) -> str:
        icon = "PASS" if self.passed else "FAIL"
        return (
            f"ValidationCheck({self.name}: {icon} "
            f"[{self.severity.value}])"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  4 :  ValidationResult                                       ║
# ║                                                                         ║
# ║  Returned by validation.py after checking MLE identifiability.          ║
# ║  Now uses list[ValidationCheck] for structured reporting.  [P4]         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of pre-fit validation checks on a SurvivalDataset.

    Attributes
    ----------
    status : ValidationStatus
        PASS / WARN / FAIL — aggregate verdict.
    n_observations : int
        Total sample size.
    n_failures : int
        Number of uncensored failures.
    n_censored : int
        Number of right-censored observations.
    censoring_fraction : float
        (n − r) / n.
    checks : list[ValidationCheck]
        Structured list of individual check results.
    """

    status: ValidationStatus
    n_observations: int
    n_failures: int
    n_censored: int
    censoring_fraction: float
    checks: list[ValidationCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True if status is PASS or WARN (safe to proceed)."""
        return self.status in (ValidationStatus.PASS, ValidationStatus.WARN)

    @property
    def warnings(self) -> list[ValidationCheck]:
        """All checks with WARNING severity that failed."""
        return [
            c for c in self.checks
            if not c.passed and c.severity == ValidationSeverity.WARNING
        ]

    @property
    def errors(self) -> list[ValidationCheck]:
        """All checks with ERROR severity that failed."""
        return [
            c for c in self.checks
            if not c.passed and c.severity == ValidationSeverity.ERROR
        ]

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "status": self.status.value,
            "passed": self.passed,
            "n_observations": self.n_observations,
            "n_failures": self.n_failures,
            "n_censored": self.n_censored,
            "censoring_fraction": round(self.censoring_fraction, 4),
            "checks": [c.to_dict() for c in self.checks],
            "n_warnings": len(self.warnings),
            "n_errors": len(self.errors),
        }

    def __repr__(self) -> str:
        return (
            f"ValidationResult(status={self.status.value!r}, "
            f"n={self.n_observations}, r={self.n_failures}, "
            f"warnings={len(self.warnings)}, errors={len(self.errors)})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  5 :  LikelihoodContext                                      ║
# ║                                                                         ║
# ║  Precomputed sufficient statistics for a (dataset, β, η) triple.        ║
# ║  Created ONCE per parameter evaluation; shared by likelihood.py,       ║
# ║  derivatives.py, and diagnostics.py — no redundant computation.        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class LikelihoodContext:
    """Precomputed sufficient statistics for Weibull log-likelihood.

    Created once per (dataset, β, η) evaluation and passed unchanged to
    likelihood.py, derivatives.py, and diagnostics.py.  This eliminates
    all redundant computation across modules.

    Every mathematical quantity that appears in more than one formula
    is computed here exactly once:

        log_ratio_i     = ln(t_i / η)
        x_beta_i        = (t_i / η)^β = exp(β · log_ratio_i)
        x_beta_log_x_i  = x_beta_i · log_ratio_i
        x_beta_log_x2_i = x_beta_i · log_ratio_i²

    Scalar sums are the sufficient statistics that drive the entire
    MLE pipeline:

        Σ x^β         → survival term, ∂ℓ/∂η, ∂²ℓ/∂η²
        Σ x^β·ln(x)   → ∂ℓ/∂β, ∂²ℓ/∂β∂η
        Σ x^β·ln²(x)  → ∂²ℓ/∂β²
        Σ_{δ=1} ln(t)  → failure term, ∂ℓ/∂β

    Attributes
    ----------
    beta, eta : float
        Parameters at which statistics were computed.
    n, r : int
        Total observations and uncensored failure count.
    time, event : NDArray
        References to the dataset arrays (not copied).
    failure_mask : NDArray[np.bool_]
        Boolean mask δ_i == 1.
    log_time : NDArray[np.float64]
        ln(t_i) for all i, shape (n,).
    log_ratio : NDArray[np.float64]
        ln(t_i / η) for all i, shape (n,).
    x_beta : NDArray[np.float64]
        (t_i / η)^β for all i, shape (n,).
    x_beta_log_x : NDArray[np.float64]
        (t_i / η)^β · ln(t_i / η), shape (n,).
    x_beta_log_x2 : NDArray[np.float64]
        (t_i / η)^β · [ln(t_i / η)]², shape (n,).
    log_beta, log_eta : float
        ln(β), ln(η) — precomputed scalar logs.
    sum_failure_log_times : float
        Σ_{δ_i=1} ln(t_i).
    sum_x_beta : float
        Σ (t_i / η)^β.
    sum_x_beta_log_x : float
        Σ (t_i / η)^β · ln(t_i / η).
    sum_x_beta_log_x2 : float
        Σ (t_i / η)^β · [ln(t_i / η)]².
    """

    # ── Identity ──────────────────────────────────────────────────────────
    beta: float
    eta: float
    n: int
    r: int

    # ── Array references ──────────────────────────────────────────────────
    time: NDArray[np.float64]
    event: NDArray[np.int8]

    # ── Precomputed masks and logs (parameter-independent) ────────────────
    failure_mask: NDArray[np.bool_]
    log_time: NDArray[np.float64]

    # ── Parameter-dependent cached arrays ─────────────────────────────────
    log_ratio: NDArray[np.float64]
    x_beta: NDArray[np.float64]
    x_beta_log_x: NDArray[np.float64]
    x_beta_log_x2: NDArray[np.float64]

    # ── Precomputed scalars ───────────────────────────────────────────────
    log_beta: float
    log_eta: float
    sum_failure_log_times: float
    sum_x_beta: float
    sum_x_beta_log_x: float
    sum_x_beta_log_x2: float

    @classmethod
    def from_dataset(
        cls,
        dataset: SurvivalDataset,
        beta: float,
        eta: float,
    ) -> "LikelihoodContext":
        """Create a context with all sufficient statistics precomputed.

        Parameters
        ----------
        dataset : SurvivalDataset
            The survival data.
        beta : float
            Weibull shape parameter β > 0.
        eta : float
            Weibull scale parameter η > 0.

        Returns
        -------
        LikelihoodContext
            Frozen object with all cached arrays and scalar sums.

        Raises
        ------
        ValueError
            If beta ≤ 0 or eta ≤ 0.
        """
        if beta <= 0:
            raise ValueError(f"LikelihoodContext: beta must be > 0; got {beta}.")
        if eta <= 0:
            raise ValueError(f"LikelihoodContext: eta must be > 0; got {eta}.")

        time = dataset.time
        event = dataset.event
        n = dataset.n
        r = dataset.r

        # ── Parameter-independent quantities ──────────────────────────────
        failure_mask = (event == 1)
        log_time = np.log(np.maximum(time, config.MIN_LOG_ARGUMENT))

        # ── Parameter-dependent quantities ────────────────────────────────
        log_beta = math.log(max(beta, config.MIN_LOG_ARGUMENT))
        log_eta = math.log(max(eta, config.MIN_LOG_ARGUMENT))

        # ln(t_i / η) = ln(t_i) - ln(η)
        log_ratio = log_time - log_eta

        # (t_i / η)^β via log-space with exponent clamping
        exponent = beta * log_ratio
        exponent_safe = np.clip(
            exponent, -config.MAX_EXPONENT, config.MAX_EXPONENT,
        )
        x_beta = np.exp(exponent_safe)

        # Products: x^β · ln(x)  and  x^β · ln²(x)
        x_beta_log_x = x_beta * log_ratio
        x_beta_log_x2 = x_beta * log_ratio * log_ratio

        # ── Scalar sufficient statistics ──────────────────────────────────
        sum_failure_log_times = (
            float(np.sum(log_time[failure_mask])) if r > 0 else 0.0
        )
        sum_x_beta = float(np.sum(x_beta))
        sum_x_beta_log_x = float(np.sum(x_beta_log_x))
        sum_x_beta_log_x2 = float(np.sum(x_beta_log_x2))

        return cls(
            beta=beta, eta=eta, n=n, r=r,
            time=time, event=event,
            failure_mask=failure_mask, log_time=log_time,
            log_ratio=log_ratio, x_beta=x_beta,
            x_beta_log_x=x_beta_log_x, x_beta_log_x2=x_beta_log_x2,
            log_beta=log_beta, log_eta=log_eta,
            sum_failure_log_times=sum_failure_log_times,
            sum_x_beta=sum_x_beta,
            sum_x_beta_log_x=sum_x_beta_log_x,
            sum_x_beta_log_x2=sum_x_beta_log_x2,
        )

    def __repr__(self) -> str:
        return (
            f"LikelihoodContext(beta={self.beta:.6f}, eta={self.eta:.2f}, "
            f"n={self.n}, r={self.r}, "
            f"sum_xb={self.sum_x_beta:.4f})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  6 :  LikelihoodResult   [P2 — no β, η stored]               ║
# ║                                                                         ║
# ║  Returned by likelihood.py.  The caller already knows θ.                ║
# ║  Design note:  β and η are NOT stored here — likelihood.py evaluates   ║
# ║  ℓ(θ) but does not remember θ.  Storing them creates redundancy.       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class LikelihoodResult:
    """Decomposed Weibull log-likelihood evaluation.

    The two-parameter Weibull log-likelihood for right-censored data is:

        ℓ(β, η) = Σ_{i: δ_i=1} [ln(β) − β·ln(η) + (β−1)·ln(t_i)]
                  − Σ_{i=1}^{n} (t_i / η)^β

    This dataclass decomposes ℓ into its failure and survival contributions
    for diagnostic transparency and audit trail.

    Attributes
    ----------
    log_likelihood : float
        Total log-likelihood ℓ(β, η).
    failure_term : float
        Contribution from uncensored observations (first sum).
    survival_term : float
        Contribution from the survival function (second sum, always ≤ 0).
    n : int
        Total observations used in the evaluation.
    r : int
        Number of uncensored failures.
    beta : float
        Weibull shape parameter at which likelihood was evaluated.
        Stored for diagnostics, audit trail, and parameter tracking.
    eta : float
        Weibull scale parameter (hours) at which likelihood was evaluated.
        Stored for diagnostics, audit trail, and parameter tracking.
    """

    log_likelihood: float
    failure_term: float
    survival_term: float
    n: int
    r: int
    beta: float
    eta: float

    def __post_init__(self) -> None:
        # Verify decomposition consistency
        _reconstructed = self.failure_term + self.survival_term
        if abs(self.log_likelihood - _reconstructed) > 1e-6:
            raise ValueError(
                f"LikelihoodResult decomposition inconsistent: "
                f"l={self.log_likelihood:.8f} != "
                f"failure({self.failure_term:.8f}) + "
                f"survival({self.survival_term:.8f}) = "
                f"{_reconstructed:.8f}"
            )

    @property
    def negative_log_likelihood(self) -> float:
        """−ℓ(β, η) — convenience for minimisation routines."""
        return -self.log_likelihood

    def __repr__(self) -> str:
        return (
            f"LikelihoodResult(l={self.log_likelihood:.4f}, "
            f"n={self.n}, r={self.r}, β={self.beta:.4f}, η={self.eta:.1f})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7 :  DerivativeResult                                       ║
# ║                                                                         ║
# ║  The HEART of the optimiser.  Contains gradient, Hessian, observed     ║
# ║  Fisher information, covariance, and condition diagnostics.            ║
# ║  Every downstream consumer (Newton, SciPy, CIs) reads this object.    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class DerivativeResult:
    """First and second derivatives of the Weibull log-likelihood.

    This dataclass represents ONLY the mathematical derivatives:

        ∇ℓ(β, η)  = gradient  [shape (2,)]
        ∇²ℓ(β, η) = hessian   [shape (2, 2)]

    Also includes the estimated covariance Cov(θ̂) = [−H(θ̂)]⁻¹ when
    available.

    **IMPORTANT**: Diagnostic properties (eigenvalues, condition number,
    determinant, etc.) are NOT part of this dataclass.  They are computed
    on-demand by separate functions in a diagnostics module.

    This separation ensures:
    - Single responsibility: DerivativeResult ≈ "derivatives"
    - No code duplication: diagnostics.py computes diagnostic properties once
    - Clear architectural layers: Math → Information Geometry → Diagnostics

    Attributes
    ----------
    gradient : NDArray[np.float64]
        Gradient vector ∇ℓ(β, η), shape (2,).
    hessian : NDArray[np.float64]
        Hessian matrix ∇²ℓ(β, η), shape (2, 2).
    covariance : NDArray[np.float64] | None
        Estimated covariance matrix Cov(θ̂) = [−H(θ̂)]⁻¹.
        None if the Hessian is singular.
    standard_errors : tuple[float, float] | None
        (SE_β, SE_η) = sqrt(diag(covariance)).
        None if covariance is unavailable.
    beta : float
        Shape parameter at which derivatives were evaluated (audit trail).
    eta : float
        Scale parameter at which derivatives were evaluated (audit trail).
    """

    gradient: NDArray[np.float64]
    hessian: NDArray[np.float64]
    covariance: Optional[NDArray[np.float64]] = None
    standard_errors: Optional[tuple[float, float]] = None
    beta: float = 0.0
    eta: float = 0.0

    def __post_init__(self) -> None:
        # ── Shape validation ──────────────────────────────────────────────
        if self.gradient.shape != (2,):
            raise ValueError(
                f"Gradient must have shape (2,); got {self.gradient.shape}."
            )
        if self.hessian.shape != (2, 2):
            raise ValueError(
                f"Hessian must have shape (2, 2); got {self.hessian.shape}."
            )

        # ── Hessian symmetry ──────────────────────────────────────────────
        if abs(self.hessian[0, 1] - self.hessian[1, 0]) > 1e-10:
            raise ValueError(
                f"Hessian is not symmetric: "
                f"H[0,1]={self.hessian[0, 1]:.12f} != "
                f"H[1,0]={self.hessian[1, 0]:.12f}."
            )

        # ── Covariance shape check ────────────────────────────────────────
        if self.covariance is not None:
            if self.covariance.shape != (2, 2):
                raise ValueError(
                    f"Covariance must have shape (2, 2); "
                    f"got {self.covariance.shape}."
                )

    def __repr__(self) -> str:
        se_str = ""
        if self.standard_errors is not None:
            se_str = f", SE=({self.standard_errors[0]:.4f}, {self.standard_errors[1]:.2f})"
        grad_norm = float(np.linalg.norm(self.gradient))
        return (
            f"DerivativeResult(||∇ℓ||={grad_norm:.2e}, "
            f"β={self.beta:.4f}, η={self.eta:.2f}{se_str})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7 :  OptimizationTraceEntry                                 ║
# ║                                                                         ║
# ║  Per-iteration record for convergence analysis.                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class OptimizationTraceEntry:
    """A single iteration record in the optimization trace.

    Research papers increasingly value transparency in optimization.
    This trace enables:
      * Verification of monotonic log-likelihood improvement.
      * Newton vs. SciPy convergence-rate comparison plots.
      * Iteration-level debugging for divergent runs.

    Attributes
    ----------
    iteration : int
        0-indexed iteration number.
    beta : float
        Shape parameter at this iteration.
    eta : float
        Scale parameter at this iteration.
    log_likelihood : float
        Log-likelihood ℓ(β_k, η_k) at this iteration.
    gradient_norm : float
        ||∇ℓ|| at this iteration.
    step_size : float
        Norm of the parameter update ||θ_{k+1} − θ_k||.
        0.0 for the initial iterate.
    n_function_evaluations : int
        Cumulative function evaluation count up to this iteration.
    elapsed_time : float
        Elapsed wall-clock time (seconds) since solver start.
    condition_number : float
        Hessian condition number κ(H) at this iteration (optional).
    armijo_iterations : int
        Number of line search bisections performed.
    direction_method : str
        Which direction method was used: "newton", "damped_newton", "gradient_ascent".
    accepted : bool
        Whether the step was accepted (True) or rejected/backtracked (False).
    relative_ll_improvement : float
        Relative improvement in log-likelihood: (ℓ_k - ℓ_{k-1}) / max(1, |ℓ_{k-1}|).
    relative_parameter_change : float
        Maximum relative parameter change: max(|Δβ|/β, |Δη|/η).
    """

    iteration: int
    beta: float
    eta: float
    log_likelihood: float
    gradient_norm: float
    step_size: float
    n_function_evaluations: int = 0
    elapsed_time: float = 0.0
    condition_number: float = 0.0
    armijo_iterations: int = 0
    direction_method: str = "unknown"
    accepted: bool = True
    relative_ll_improvement: float = 0.0
    relative_parameter_change: float = 0.0

    def __post_init__(self) -> None:
        if self.iteration < 0:
            raise ValueError(
                f"Iteration index must be non-negative; got {self.iteration}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dictionary."""
        return {
            "iteration": self.iteration,
            "beta": round(self.beta, 8),
            "eta": round(self.eta, 4),
            "log_likelihood": round(self.log_likelihood, 8),
            "gradient_norm": round(self.gradient_norm, 10),
            "step_size": round(self.step_size, 10),
            "n_function_evaluations": self.n_function_evaluations,
            "elapsed_time": round(self.elapsed_time, 4),
            "condition_number": round(self.condition_number, 4) if self.condition_number > 0 else None,
            "armijo_iterations": self.armijo_iterations,
            "direction_method": self.direction_method,
            "accepted": self.accepted,
            "relative_ll_improvement": round(self.relative_ll_improvement, 10),
            "relative_parameter_change": round(self.relative_parameter_change, 10),
        }

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7a :  AgreementResult                                       ║
# ║                                                                         ║
# ║  Typed result from solver comparison (e.g., Newton vs SciPy).           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class AgreementResult:
    """Agreement/disagreement between two solver results (typically Newton vs SciPy).

    Attributes
    ----------
    beta_difference : float
        |β₁ - β₂|
    eta_difference : float
        |η₁ - η₂|
    ll_difference : float
        |ℓ₁ - ℓ₂|
    beta_rel_error : float
        |β₁ - β₂| / max(|β₁|, |β₂|)
    eta_rel_error : float
        |η₁ - η₂| / max(|η₁|, |η₂|)
    passed : bool
        Whether agreement is within specified tolerances.
    tolerance : float
        Threshold used for comparison.
    """
    beta_difference: float
    eta_difference: float
    ll_difference: float
    beta_rel_error: float
    eta_rel_error: float
    passed: bool
    tolerance: float


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7b :  ReproducibilityMetadata                               ║
# ║                                                                         ║
# ║  Reproducibility information for audit trails and verification.         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class ReproducibilityMetadata:
    """Reproducibility information for audit trails and verification.

    Attributes
    ----------
    dataset_hash : str
        SHA-256 hash of the survival data (time, event arrays).
    config_hash : str
        SHA-256 hash of all config.py parameters that affected this run.
    engine_version : str
        Version of the MLE engine (e.g., "5.0.0").
    python_version : str
        Python interpreter version.
    scipy_version : str
        SciPy version (if applicable).
    numpy_version : str
        NumPy version.
    execution_timestamp : str
        ISO 8601 timestamp of execution.
    """
    dataset_hash: str
    config_hash: str
    engine_version: str
    python_version: str
    scipy_version: Optional[str] = None
    numpy_version: Optional[str] = None
    execution_timestamp: Optional[str] = None


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7c :  HessianDiagnostics                                    ║
# ║                                                                         ║
# ║  Full quality report for the Hessian at one (β, η) point.               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class HessianDiagnostics:
    """Full quality report for the Hessian at one (β, η) point.

    Computed before every step so that poor conditioning is caught
    before it propagates into a NaN search direction.

    Attributes
    ----------
    is_symmetric : bool
        Whether H ≈ Hᵀ within tolerance
    symmetry_error : float
        max |H - Hᵀ| element
    determinant : float
        det(H)
    condition_number : float
        σ_max / σ_min
    minimum_eigenvalue : float
        Minimum eigenvalue of H
    maximum_eigenvalue : float
        Maximum eigenvalue of H
    is_negative_definite : bool
        All eigenvalues < 0 (required at a maximum of ℓ)
    is_positive_definite : bool
        All eigenvalues > 0
    is_ill_conditioned : bool
        cond(H) > config.HESSIAN_CONDITION_THRESHOLD
    is_singular : bool
        |det(H)| < config.HESSIAN_SINGULARITY_THRESHOLD
    rank : int
        Effective rank (eigenvalues significantly > 0)
    spectral_radius : float
        max(|eigenvalues|)
    reciprocal_condition : float
        σ_min / σ_max (inverse of condition number)
    """
    condition_number: float
    determinant: float
    minimum_eigenvalue: float
    maximum_eigenvalue: float
    symmetry_error: float
    is_negative_definite: bool
    is_positive_definite: bool
    is_singular: bool
    is_ill_conditioned: bool
    is_symmetric: bool
    rank: int
    spectral_radius: float
    reciprocal_condition: float


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7d :  StepAcceptanceMetrics                                 ║
# ║                                                                         ║
# ║  Per-step diagnostics for every accepted Newton step.                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class StepAcceptanceMetrics:
    """Per-step diagnostics recorded for every accepted Newton step.

    Attributes
    ----------
    predicted_improvement : float
        c · α · ∇ℓᵀp (Armijo RHS)
    actual_improvement : float
        ℓ(x_new) − ℓ(x)
    acceptance_ratio : float
        actual / predicted (> 1 → super-linear progress)
    step_length : float
        ‖α · p‖₂
    n_armijo_iterations : int
        Bisections consumed
    alpha_final : float
        Step size that satisfied Armijo
    direction_method : str
        Which direction was ultimately accepted
    accepted : bool
        True (always True if stored; False rows go to failure path)
    """
    predicted_improvement: float
    actual_improvement: float
    acceptance_ratio: float
    step_length: float
    n_armijo_iterations: int
    alpha_final: float
    direction_method: str
    accepted: bool


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7e :  ObjectiveContext                                      ║
# ║                                                                         ║
# ║  Complete evaluation result at a single (β, η) point.                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class ObjectiveContext:
    """Complete evaluation result at a single (β, η) point.

    build_context() is called exactly once per (β, η); all requested
    quantities (LL, grad, Hess) are derived from the same context object.
    This struct is shared between Newton and SciPy paths.

    Attributes
    ----------
    beta : float
        Shape parameter
    eta : float
        Scale parameter
    raw_context : Any
        Opaque LikelihoodContext from likelihood.build_context()
    log_likelihood : float
        ℓ(β, η)
    gradient : NDArray[np.float64] | None
        ∇ℓ(β, η)
    hessian : NDArray[np.float64] | None
        H(β, η)
    """
    beta: float
    eta: float
    raw_context: Any
    log_likelihood: float
    gradient: Optional[NDArray[np.float64]] = None
    hessian: Optional[NDArray[np.float64]] = None


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  7f :  SolverState                                           ║
# ║                                                                         ║
# ║  Complete solver state at one iteration.                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass
class SolverState:
    """Complete solver state at one iteration.

    Eliminates the (beta, eta, ll, ctx, trace) floating-variable anti-pattern.
    Every quantity the solver needs to decide its next action lives here.

    Attributes
    ----------
    beta : float
        Current shape parameter
    eta : float
        Current scale parameter
    log_likelihood : float
        ℓ(β, η) at current point
    gradient : NDArray[np.float64]
        ∇ℓ at current point
    hessian : NDArray[np.float64]
        H at current point
    raw_context : Any
        Opaque LikelihoodContext
    iteration : int
        Current iteration count
    step_size : float
        Norm of parameter change in this step
    gradient_norm : float
        ||∇ℓ||₂
    n_function_evals : int
        Cumulative function evaluations
    elapsed_time : float
        Wall-clock time in seconds
    direction_method : str
        Which direction method was used
    termination_reason : str | None
        If converged, which criterion triggered
    covariance : NDArray[np.float64] | None
        Estimated covariance (inverse Hessian)
    acceptance_metrics : StepAcceptanceMetrics | None
        Details of step acceptance
    hessian_diagnostics : HessianDiagnostics | None
        Hessian quality report
    is_restart : bool
        Whether this state is from a restart
    """
    beta: float
    eta: float
    log_likelihood: float
    gradient: NDArray[np.float64]
    hessian: NDArray[np.float64]
    raw_context: Any
    iteration: int
    step_size: float
    gradient_norm: float
    n_function_evals: int
    elapsed_time: float
    direction_method: str
    termination_reason: Optional[str]
    covariance: Optional[NDArray[np.float64]] = None
    acceptance_metrics: Optional[StepAcceptanceMetrics] = None
    hessian_diagnostics: Optional[HessianDiagnostics] = None
    is_restart: bool = False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  8 :  ParameterEstimate   [P6 — single source of truth]      ║
# ║                                                                         ║
# ║  The shared representation for β̂, η̂ and all derived uncertainty.       ║
# ║  SolverResult, DiagnosticResult, and ManifestEntry all compose this.    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class ParameterEstimate:
    """Point estimates and associated uncertainty for (β, η).

    This is the SINGLE object that carries Weibull parameters across
    the entire pipeline.  Instead of scattering β, η, SE, CI, and
    covariance across SolverResult, DiagnosticResult, and ManifestEntry,
    every module reads and writes the same ParameterEstimate.

    Attributes
    ----------
    beta : float
        Estimated Weibull shape parameter β̂.
    eta : float
        Estimated Weibull scale parameter η̂ (characteristic life, hours).
    covariance : NDArray[np.float64] | None
        Estimated covariance matrix of (β̂, η̂) from the observed
        Fisher information.  Shape (2, 2).  None if not computed
        (e.g., Hessian was singular).
    standard_errors : tuple[float, float] | None
        (SE_β, SE_η) — square roots of diag(covariance).
        None if covariance is unavailable.
    ci_beta : tuple[float, float] | None
        (lower, upper) Wald CI for β at config.CI_LEVEL.
        None if standard errors are unavailable.
    ci_eta : tuple[float, float] | None
        (lower, upper) Wald CI for η at config.CI_LEVEL.
        None if standard errors are unavailable.
    """

    beta: float
    eta: float
    covariance: Optional[NDArray[np.float64]] = None
    standard_errors: Optional[tuple[float, float]] = None
    ci_beta: Optional[tuple[float, float]] = None
    ci_eta: Optional[tuple[float, float]] = None

    def __post_init__(self) -> None:
        # ── Parameter positivity ──────────────────────────────────────────
        if self.beta <= 0:
            raise ValueError(
                f"ParameterEstimate.beta must be positive; got {self.beta}."
            )
        if self.eta <= 0:
            raise ValueError(
                f"ParameterEstimate.eta must be positive; got {self.eta}."
            )

        # ── Covariance shape ──────────────────────────────────────────────
        if self.covariance is not None:
            if self.covariance.shape != (2, 2):
                raise ValueError(
                    f"Covariance must have shape (2, 2); "
                    f"got {self.covariance.shape}."
                )

        # ── SE consistency ────────────────────────────────────────────────
        if self.standard_errors is not None:
            if len(self.standard_errors) != 2:
                raise ValueError(
                    f"standard_errors must have exactly 2 elements; "
                    f"got {len(self.standard_errors)}."
                )
            if any(se < 0 for se in self.standard_errors):
                raise ValueError(
                    f"Standard errors must be non-negative; "
                    f"got {self.standard_errors}."
                )

        # ── CI ordering ───────────────────────────────────────────────────
        if self.ci_beta is not None:
            if self.ci_beta[0] > self.ci_beta[1]:
                raise ValueError(
                    f"CI for beta is inverted: "
                    f"[{self.ci_beta[0]}, {self.ci_beta[1]}]."
                )
        if self.ci_eta is not None:
            if self.ci_eta[0] > self.ci_eta[1]:
                raise ValueError(
                    f"CI for eta is inverted: "
                    f"[{self.ci_eta[0]}, {self.ci_eta[1]}]."
                )

    @property
    def parameters(self) -> tuple[float, float]:
        """(β̂, η̂) as a tuple — convenience accessor."""
        return (self.beta, self.eta)

    @property
    def is_within_bounds(self) -> bool:
        """True if β̂ and η̂ lie within config bounds."""
        return (
            config.BETA_MIN <= self.beta <= config.BETA_MAX
            and config.ETA_MIN <= self.eta <= config.ETA_MAX
        )

    def check_boundary_proximity(self, tolerance_fraction: float = 0.01) -> dict[str, bool]:
        """Detect if parameters are suspiciously close to bounds (potential clipping).

        Parameters at or very near boundary constraints may indicate:
        - The true MLE is actually at the boundary (mathematically valid)
        - The solver hit the bound and stopped (clipping, biases the estimate)

        Parameters
        ----------
        tolerance_fraction : float
            Fraction of the (bound width) to use as proximity threshold.
            Default 0.01 = 1% of bound width. E.g., if BETA_MAX=50 and
            BETA_MIN=1e-6, the threshold is ~0.5, so any β in [49.5, 50.0]
            triggers a warning.

        Returns
        -------
        dict[str, bool]
            {
              'beta_near_min': bool,     # β within tolerance_fraction of BETA_MIN
              'beta_near_max': bool,     # β within tolerance_fraction of BETA_MAX
              'eta_near_min': bool,      # η within tolerance_fraction of ETA_MIN
              'eta_near_max': bool,      # η within tolerance_fraction of ETA_MAX
              'is_clipped': bool,        # True if any parameter near a bound
            }
        """
        beta_width = config.BETA_MAX - config.BETA_MIN
        eta_width = config.ETA_MAX - config.ETA_MIN

        beta_tol = beta_width * tolerance_fraction
        eta_tol = eta_width * tolerance_fraction

        beta_near_min = (self.beta - config.BETA_MIN) < beta_tol
        beta_near_max = (config.BETA_MAX - self.beta) < beta_tol
        eta_near_min = (self.eta - config.ETA_MIN) < eta_tol
        eta_near_max = (config.ETA_MAX - self.eta) < eta_tol

        is_clipped = beta_near_min or beta_near_max or eta_near_min or eta_near_max

        return {
            'beta_near_min': beta_near_min,
            'beta_near_max': beta_near_max,
            'eta_near_min': eta_near_min,
            'eta_near_max': eta_near_max,
            'is_clipped': is_clipped,
        }

    def with_confidence_intervals(
        self,
        z: float = config.DEFAULT_Z_SCORE,
    ) -> "ParameterEstimate":
        """Return a NEW ParameterEstimate with Wald CIs computed from SE.

        Parameters
        ----------
        z : float
            z-score for the confidence level.  Defaults to config.DEFAULT_Z_SCORE.

        Returns
        -------
        ParameterEstimate
            New instance with ci_beta and ci_eta populated.

        Raises
        ------
        ValueError
            If standard_errors are not available.
        """
        if self.standard_errors is None:
            raise ValueError(
                "Cannot compute CIs: standard_errors is None."
            )

        se_beta, se_eta = self.standard_errors
        ci_beta = (self.beta - z * se_beta, self.beta + z * se_beta)
        ci_eta = (self.eta - z * se_eta, self.eta + z * se_eta)

        return ParameterEstimate(
            beta=self.beta,
            eta=self.eta,
            covariance=self.covariance,
            standard_errors=self.standard_errors,
            ci_beta=ci_beta,
            ci_eta=ci_eta,
        )

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "beta": round(self.beta, 8),
            "eta": round(self.eta, 4),
            "standard_errors": (
                [round(se, 6) for se in self.standard_errors]
                if self.standard_errors is not None
                else None
            ),
            "ci_beta": (
                [round(v, 6) for v in self.ci_beta]
                if self.ci_beta is not None
                else None
            ),
            "ci_eta": (
                [round(v, 4) for v in self.ci_eta]
                if self.ci_eta is not None
                else None
            ),
            "within_bounds": self.is_within_bounds,
        }

    def __repr__(self) -> str:
        se_str = ""
        if self.standard_errors is not None:
            se_str = f", SE=({self.standard_errors[0]:.4f}, {self.standard_errors[1]:.2f})"
        return (
            f"ParameterEstimate(beta={self.beta:.6f}, "
            f"eta={self.eta:.2f}{se_str})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS  9 :  OptimizationMetadata   [P1 — split from SolverResult]  ║
# ║                                                                         ║
# ║  Everything about HOW the optimizer ran, not WHAT it found.             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class OptimizationMetadata:
    """Metadata about the optimisation process.

    Split from SolverResult [P1] to separate the numerical result
    (ParameterEstimate) from the computational process.  This object
    captures HOW the optimizer ran — not WHAT it found.

    Attributes
    ----------
    solver_name : SolverName
        Which solver produced this result.
    converged : bool
        Whether the solver satisfied convergence criteria.
    iterations : int
        Number of iterations performed.
    runtime_seconds : float
        Wall-clock time for the optimisation (seconds).
    gradient_norm : float
        ||∇ℓ(θ̂)|| at termination — should be near zero if converged.
    exit_message : str
        Human-readable solver termination reason.
    trace : list[OptimizationTraceEntry]
        Per-iteration optimisation history.  Empty if
        config.ENABLE_OPTIMIZATION_TRACE is False.
    """

    solver_name: SolverName
    converged: bool
    iterations: int
    runtime_seconds: float
    gradient_norm: float
    exit_message: str
    trace: list[OptimizationTraceEntry] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "solver": self.solver_name.value,
            "converged": self.converged,
            "iterations": self.iterations,
            "runtime_seconds": round(self.runtime_seconds, 4),
            "gradient_norm": round(self.gradient_norm, 10),
            "exit_message": self.exit_message,
            "trace_length": len(self.trace),
        }

    def __repr__(self) -> str:
        conv_str = "CONV" if self.converged else "FAIL"
        return (
            f"OptimizationMetadata({self.solver_name.value}: "
            f"{conv_str}, iters={self.iterations}, "
            f"||grad||={self.gradient_norm:.2e}, "
            f"t={self.runtime_seconds:.3f}s)"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 10 :  SolverResult   [P1 — now composes estimate + meta]     ║
# ║                                                                         ║
# ║  The HEART of the engine.  Every solver returns exactly this.           ║
# ║  Numerical Methods replaces this with MPC-generated results — nothing else      ║
# ║  in the pipeline changes.                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class SolverResult:
    """Result of a Weibull MLE optimisation run.

    Both SciPy and Newton solvers return this identical structure.
    This uniformity is what allows Numerical Methods (MPC) to swap in a
    privacy-preserving solver without modifying any downstream code.

    Split into two concerns [P1]:
      * estimate    — WHAT the optimizer found (ParameterEstimate)
      * optimization — HOW the optimizer ran (OptimizationMetadata)

    Attributes
    ----------
    estimate : ParameterEstimate
        Point estimates, covariance, SE, and CIs for (β̂, η̂).
    optimization : OptimizationMetadata
        Solver convergence info, runtime, trace.
    log_likelihood : float
        Log-likelihood at the optimum: ℓ(β̂, η̂).
    inverse_hessian : NDArray[np.float64] | None
        −[∇²ℓ]⁻¹ at the optimum.  Used for Wald CIs.
        None if the Hessian was singular.
    """

    estimate: ParameterEstimate
    optimization: OptimizationMetadata
    log_likelihood: float
    inverse_hessian: Optional[NDArray[np.float64]] = None
    agreement: Optional[AgreementResult] = None
    reproducibility: Optional[ReproducibilityMetadata] = None
    warnings: Optional[list[str]] = None
    diagnostics: Optional[HessianDiagnostics] = None

    def __post_init__(self) -> None:
        if self.inverse_hessian is not None:
            if self.inverse_hessian.shape != (2, 2):
                raise ValueError(
                    f"inverse_hessian must have shape (2, 2); "
                    f"got {self.inverse_hessian.shape}."
                )

    # ── Convenience delegates ─────────────────────────────────────────────
    # These exist so that consumers can write `result.beta` instead of
    # `result.estimate.beta`.  Read-only; the source of truth is always
    # the composed object.

    @property
    def beta(self) -> float:
        return self.estimate.beta

    @property
    def eta(self) -> float:
        return self.estimate.eta

    @property
    def converged(self) -> bool:
        return self.optimization.converged

    @property
    def solver_name(self) -> SolverName:
        return self.optimization.solver_name

    @property
    def iterations(self) -> int:
        return self.optimization.iterations

    @property
    def parameters(self) -> tuple[float, float]:
        return self.estimate.parameters

    @property
    def is_within_bounds(self) -> bool:
        return self.estimate.is_within_bounds

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        summary = {
            "estimate": self.estimate.summary_dict(),
            "optimization": self.optimization.summary_dict(),
            "log_likelihood": round(self.log_likelihood, 8),
        }
        # Add Hessian diagnostics if available (Issue #4)
        if self.diagnostics is not None:
            summary["hessian_diagnostics"] = {
                "is_symmetric": self.diagnostics.is_symmetric,
                "symmetry_error": round(float(self.diagnostics.symmetry_error), 10),
                "determinant": round(float(self.diagnostics.determinant), 8),
                "condition_number": round(float(self.diagnostics.condition_number), 4),
                "minimum_eigenvalue": round(float(self.diagnostics.minimum_eigenvalue), 8),
                "maximum_eigenvalue": round(float(self.diagnostics.maximum_eigenvalue), 8),
                "is_negative_definite": self.diagnostics.is_negative_definite,
                "is_positive_definite": self.diagnostics.is_positive_definite,
                "is_ill_conditioned": self.diagnostics.is_ill_conditioned,
                "is_singular": self.diagnostics.is_singular,
                "rank": int(self.diagnostics.rank),
                "spectral_radius": round(float(self.diagnostics.spectral_radius), 8),
                "reciprocal_condition": round(float(self.diagnostics.reciprocal_condition), 10),
            }
        return summary

    def __repr__(self) -> str:
        conv_str = "CONV" if self.converged else "FAIL"
        return (
            f"SolverResult({self.solver_name.value}: "
            f"beta={self.beta:.6f}, eta={self.eta:.2f}, "
            f"l={self.log_likelihood:.4f}, "
            f"{conv_str}, iters={self.iterations})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 11 :  AgreementResult                                        ║
# ║                                                                         ║
# ║  Quantifies whether SciPy and Newton found the same optimum.           ║
# ║  Orchestration & Evaluation uses this directly for the ground-truth manifest.             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class AgreementResult:
    """Cross-solver agreement metrics.

    Computed from two SolverResult objects (typically SciPy and Newton).
    The ``passed`` flag is the single binary decision consumed by
    downstream modules — if False, the component is flagged for
    manual review.

    Attributes
    ----------
    beta_difference : float
        |β_scipy − β_newton|.
    eta_difference : float
        |η_scipy − η_newton|.
    relative_beta_error : float
        |β₁ − β₂| / max(β₁, β₂).
    relative_eta_error : float
        |η₁ − η₂| / max(η₁, η₂).
    ll_difference : float
        |ℓ(θ_scipy) − ℓ(θ_newton)|.
    passed : bool
        True if ALL tolerances in config are satisfied.
    details : dict[str, bool]
        Per-check breakdown.
    """

    beta_difference: float
    eta_difference: float
    relative_beta_error: float
    relative_eta_error: float
    ll_difference: float
    passed: bool
    details: dict[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr_name in (
            "beta_difference", "eta_difference",
            "relative_beta_error", "relative_eta_error",
            "ll_difference",
        ):
            val = getattr(self, attr_name)
            if val < 0:
                raise ValueError(
                    f"AgreementResult.{attr_name} must be non-negative; got {val}."
                )

    @classmethod
    def from_solver_results(
        cls,
        result_a: SolverResult,
        result_b: SolverResult,
    ) -> "AgreementResult":
        """Construct from two SolverResult objects.

        Parameters
        ----------
        result_a, result_b : SolverResult
            Typically SciPy and Newton results for the same dataset.

        Returns
        -------
        AgreementResult with all metrics computed and ``passed`` set.
        """
        beta_diff = abs(result_a.beta - result_b.beta)
        eta_diff = abs(result_a.eta - result_b.eta)

        max_beta = max(result_a.beta, result_b.beta)
        max_eta = max(result_a.eta, result_b.eta)

        rel_beta = beta_diff / max_beta if max_beta > 0 else 0.0
        rel_eta = eta_diff / max_eta if max_eta > 0 else 0.0

        ll_diff = abs(result_a.log_likelihood - result_b.log_likelihood)

        check_beta_abs = beta_diff <= config.MAX_BETA_ERROR
        check_eta_abs = eta_diff <= config.MAX_ETA_ERROR
        check_relative = max(rel_beta, rel_eta) <= config.MAX_RELATIVE_ERROR
        check_ll = ll_diff <= config.MAX_LL_ERROR

        details = {
            "beta_absolute": check_beta_abs,
            "eta_absolute": check_eta_abs,
            "relative_error": check_relative,
            "log_likelihood": check_ll,
        }

        passed = all(details.values())

        return cls(
            beta_difference=beta_diff,
            eta_difference=eta_diff,
            relative_beta_error=rel_beta,
            relative_eta_error=rel_eta,
            ll_difference=ll_diff,
            passed=passed,
            details=details,
        )

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "passed": self.passed,
            "beta_difference": round(self.beta_difference, 8),
            "eta_difference": round(self.eta_difference, 4),
            "relative_beta_error": round(self.relative_beta_error, 8),
            "relative_eta_error": round(self.relative_eta_error, 8),
            "ll_difference": round(self.ll_difference, 8),
            "details": self.details,
        }

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"AgreementResult({status}, "
            f"d_beta={self.beta_difference:.6f}, "
            f"d_eta={self.eta_difference:.4f}, "
            f"d_ll={self.ll_difference:.6f})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 12 :  InformationCriteria   [P3 — decomposed diagnostics]    ║
# ║  DATACLASS 13 :  GoodnessOfFit         [P3]                             ║
# ║                                                                         ║
# ║  Three statistical domains split into composable sub-objects.           ║
# ║  DiagnosticResult now contains these instead of a flat field list.      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class InformationCriteria:
    """Model selection criteria computed from the log-likelihood.

    Attributes
    ----------
    aic : float
        Akaike Information Criterion:  AIC = −2ℓ + 2k  (k = 2).
    bic : float
        Bayesian Information Criterion:  BIC = −2ℓ + k·ln(n).
    log_likelihood : float
        ℓ(β̂, η̂) used in computation (for consistency check).
    n_parameters : int
        Number of estimated parameters (k = 2 for Weibull).
    n_observations : int
        Sample size (n, for BIC).
    """

    aic: float
    bic: float
    log_likelihood: float
    n_parameters: int = 2
    n_observations: int = 0

    def __post_init__(self) -> None:
        expected_aic = -2.0 * self.log_likelihood + 2.0 * self.n_parameters
        if abs(self.aic - expected_aic) > 0.01:
            raise ValueError(
                f"AIC inconsistency: stored {self.aic:.4f}, "
                f"expected -2l+2k = {expected_aic:.4f}."
            )

        if self.n_observations > 0:
            expected_bic = (
                -2.0 * self.log_likelihood
                + self.n_parameters * math.log(self.n_observations)
            )
            if abs(self.bic - expected_bic) > 0.01:
                raise ValueError(
                    f"BIC inconsistency: stored {self.bic:.4f}, "
                    f"expected -2l+k*ln(n) = {expected_bic:.4f}."
                )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "aic": round(self.aic, 4),
            "bic": round(self.bic, 4),
            "log_likelihood": round(self.log_likelihood, 8),
            "n_parameters": self.n_parameters,
            "n_observations": self.n_observations,
        }

    def __repr__(self) -> str:
        return f"InformationCriteria(AIC={self.aic:.2f}, BIC={self.bic:.2f})"

@dataclass(frozen=True, slots=True)
class GoodnessOfFit:
    """Goodness-of-fit test results for the Weibull model.

    Attributes
    ----------
    ks_statistic : float
        Kolmogorov-Smirnov test statistic D_n.
    ks_p_value : float
        p-value for the KS test (null: data ~ Weibull(β̂, η̂)).
    anderson_darling_statistic : float | None
        Anderson-Darling statistic A^2 (more powerful than KS for
        tail departures).  None if not computable.
    anderson_darling_critical : float | None
        Critical value at the CI_LEVEL significance level.
    qq_residuals : NDArray[np.float64] | None
        Ordered (theoretical, empirical) quantile pairs for QQ-plot.
        Shape (n, 2).  None if not computed.
    """

    ks_statistic: float
    ks_p_value: float
    anderson_darling_statistic: Optional[float] = None
    anderson_darling_critical: Optional[float] = None
    qq_residuals: Optional[NDArray[np.float64]] = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.ks_statistic <= 1.0):
            raise ValueError(
                f"KS statistic must be in [0, 1]; got {self.ks_statistic}."
            )
        if not (0.0 <= self.ks_p_value <= 1.0):
            raise ValueError(
                f"KS p-value must be in [0, 1]; got {self.ks_p_value}."
            )

    @property
    def ks_passed(self) -> bool:
        """True if KS p-value exceeds alpha = 1 - CI_LEVEL."""
        return self.ks_p_value > (1.0 - config.CI_LEVEL)

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary (omits qq_residuals array)."""
        return {
            "ks_statistic": round(self.ks_statistic, 6),
            "ks_p_value": round(self.ks_p_value, 6),
            "ks_passed": self.ks_passed,
            "anderson_darling_statistic": (
                round(self.anderson_darling_statistic, 6)
                if self.anderson_darling_statistic is not None
                else None
            ),
            "anderson_darling_critical": (
                round(self.anderson_darling_critical, 6)
                if self.anderson_darling_critical is not None
                else None
            ),
        }

    def __repr__(self) -> str:
        ks_str = "PASS" if self.ks_passed else "FAIL"
        return (
            f"GoodnessOfFit(KS={self.ks_statistic:.4f} [{ks_str}], "
            f"p={self.ks_p_value:.4f})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 14 :  DiagnosticResult   [P3 — composes sub-objects]         ║
# ║                                                                         ║
# ║  Everything computed AFTER optimisation for model adequacy assessment.  ║
# ║  CIs and SEs now live in ParameterEstimate [P6].                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class DiagnosticResult:
    """Post-estimation diagnostic statistics.

    Decomposed into three statistical domains [P3]:
      * information_criteria — AIC, BIC (model selection)
      * goodness_of_fit     — KS, Anderson-Darling, QQ (model adequacy)
      * estimate            — ParameterEstimate with CIs [P6]

    CIs and SEs are NOT duplicated here — they live in the
    ParameterEstimate, which is the single source of truth.

    Attributes
    ----------
    information_criteria : InformationCriteria
        AIC and BIC computed from the log-likelihood.
    goodness_of_fit : GoodnessOfFit
        KS, Anderson-Darling, and QQ residuals.
    estimate : ParameterEstimate
        Parameter estimates with CIs populated.
    """

    information_criteria: InformationCriteria
    goodness_of_fit: GoodnessOfFit
    estimate: ParameterEstimate

    @property
    def aic(self) -> float:
        return self.information_criteria.aic

    @property
    def bic(self) -> float:
        return self.information_criteria.bic

    @property
    def ks_passed(self) -> bool:
        return self.goodness_of_fit.ks_passed

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "information_criteria": self.information_criteria.summary_dict(),
            "goodness_of_fit": self.goodness_of_fit.summary_dict(),
            "estimate": self.estimate.summary_dict(),
        }

    def __repr__(self) -> str:
        ks_str = "PASS" if self.ks_passed else "FAIL"
        ci_str = ""
        if self.estimate.ci_beta is not None:
            ci_str = (
                f", CI_beta=[{self.estimate.ci_beta[0]:.4f}, "
                f"{self.estimate.ci_beta[1]:.4f}]"
            )
        return (
            f"DiagnosticResult(AIC={self.aic:.2f}, BIC={self.bic:.2f}, "
            f"KS [{ks_str}]{ci_str})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 15 :  FitResult                                              ║
# ║                                                                         ║
# ║  Combines EVERYTHING for one (operator, component) fit.                 ║
# ║  Orchestration & Evaluation only needs this object — nothing else.                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class FitResult:
    """Complete result of a dual-solver Weibull MLE fit.

    Instead of passing five separate objects (dataset, scipy_result,
    newton_result, agreement, diagnostics) through every downstream
    function, FitResult bundles them into a single immutable object.

    Attributes
    ----------
    dataset : SurvivalDataset
        The input data for this fit.
    validation : ValidationResult
        Pre-fit validation outcome.
    scipy_result : SolverResult | None
        SciPy solver result.  None if SciPy was not run or failed.
    newton_result : SolverResult | None
        Newton solver result.  None if Newton was not run or failed.
    agreement : AgreementResult | None
        Cross-solver agreement.  None if only one solver ran.
    diagnostics : DiagnosticResult | None
        Post-estimation diagnostics.  None if no solver converged.
    primary_solver : SolverName
        Which solver's result should be used as the "official" estimate.
        Defaults to SCIPY; falls back to NEWTON if SciPy did not converge.
    """

    dataset: SurvivalDataset
    validation: ValidationResult
    scipy_result: Optional[SolverResult]
    newton_result: Optional[SolverResult]
    agreement: Optional[AgreementResult]
    diagnostics: Optional[DiagnosticResult]
    primary_solver: SolverName = SolverName.SCIPY

    @property
    def primary_result(self) -> SolverResult | None:
        """Return the SolverResult designated as the primary estimate."""
        if self.primary_solver == SolverName.SCIPY:
            return self.scipy_result
        elif self.primary_solver == SolverName.NEWTON:
            return self.newton_result
        return None

    @property
    def converged(self) -> bool:
        """True if the primary solver converged."""
        result = self.primary_result
        return result is not None and result.converged

    @property
    def estimate(self) -> ParameterEstimate | None:
        """Primary ParameterEstimate, or None."""
        result = self.primary_result
        return result.estimate if result is not None else None

    @property
    def beta(self) -> float | None:
        """Primary beta estimate, or None."""
        est = self.estimate
        return est.beta if est is not None else None

    @property
    def eta(self) -> float | None:
        """Primary eta estimate, or None."""
        est = self.estimate
        return est.eta if est is not None else None

    @property
    def operator(self) -> str:
        """Operator identifier from the underlying dataset."""
        return self.dataset.operator_id

    @property
    def component(self) -> str:
        """Component identifier from the underlying dataset."""
        return self.dataset.component

    def summary_dict(self) -> dict[str, Any]:
        """Complete JSON-serialisable summary for manifest / report."""
        return {
            "operator": self.operator,
            "component": self.component,
            "dataset": self.dataset.summary_dict(),
            "validation": self.validation.summary_dict(),
            "scipy": (
                self.scipy_result.summary_dict()
                if self.scipy_result is not None
                else None
            ),
            "newton": (
                self.newton_result.summary_dict()
                if self.newton_result is not None
                else None
            ),
            "agreement": (
                self.agreement.summary_dict()
                if self.agreement is not None
                else None
            ),
            "diagnostics": (
                self.diagnostics.summary_dict()
                if self.diagnostics is not None
                else None
            ),
            "primary_solver": self.primary_solver.value,
            "converged": self.converged,
        }

    def __repr__(self) -> str:
        beta_str = f"{self.beta:.6f}" if self.beta is not None else "N/A"
        eta_str = f"{self.eta:.2f}" if self.eta is not None else "N/A"
        agree_str = (
            f", agreement={'PASS' if self.agreement.passed else 'FAIL'}"
            if self.agreement is not None
            else ""
        )
        return (
            f"FitResult({self.operator}/{self.component}: "
            f"beta={beta_str}, eta={eta_str}{agree_str})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 16 :  ManifestEntry   [P5 — pure serialisation object]       ║
# ║                                                                         ║
# ║  Composes ParameterEstimate instead of duplicating fields.  [P6]        ║
# ║  Only two entry points: from_fit_result() and to_dict().                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """A single row in the ground-truth manifest.

    Pure serialisation object [P5].  Instead of duplicating β, η, SE,
    CI across yet another dataclass, ManifestEntry composes the shared
    ParameterEstimate [P6].

    Only two entry points matter:
      * ``from_fit_result()``  — the canonical factory
      * ``to_dict()``          — JSON serialisation

    Produced by manifest.py from a FitResult.  The manifest is the
    authoritative record of estimated parameters — Numerical Methods (MPC)
    uses it as the comparison target, and Orchestration & Evaluation (evaluation)
    uses it for paper tables.

    Attributes
    ----------
    operator : str
        Operator identifier.
    component : str
        Component type.
    estimate : ParameterEstimate
        The shared parameter object — single source of truth for
        beta, eta, SE, CI, covariance.  No duplication.
    solver : str
        Name of the primary solver that produced the estimate.
    converged : bool
        Whether the primary solver converged.
    agreement_status : AgreementStatus
        Cross-solver agreement verdict (PASS, FAIL, or NOT_COMPUTED).
        Replaces nullable boolean to disambiguate "not computed" from "computed but failed".
    log_likelihood : float
        l(beta, eta) at the optimum.
    n_observations : int
        Sample size.
    n_failures : int
        Number of uncensored failures.
    diagnostics_summary : dict[str, Any]
        Serialised diagnostics (IC + GoF).  Avoids storing full
        DiagnosticResult while preserving all paper-facing metrics.
    metadata : dict[str, Any]
        Additional metadata (dataset provenance, engine version, etc.).
    """

    operator: str
    component: str
    estimate: ParameterEstimate
    solver: str
    converged: bool
    agreement_status: AgreementStatus
    log_likelihood: float
    n_observations: int
    n_failures: int
    diagnostics_summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fit_result(cls, fit: FitResult) -> "ManifestEntry":
        """Construct a ManifestEntry from a completed FitResult.

        This is the canonical factory — ensures all fields are populated
        consistently from a single source of truth.  No logic is
        duplicated between ManifestEntry and FitResult.
        """
        primary = fit.primary_result
        if primary is None:
            raise ValueError(
                f"Cannot create ManifestEntry: no primary solver result "
                f"for {fit.operator}/{fit.component}."
            )

        diag = fit.diagnostics
        agree = fit.agreement

        # Use the diagnostics estimate (with CIs) if available,
        # otherwise fall back to the solver estimate.
        estimate = diag.estimate if diag is not None else primary.estimate

        diagnostics_summary = diag.summary_dict() if diag is not None else {}

        # ── Add Hessian diagnostics from primary solver (Issue #4) ──────
        # Serialize Hessian diagnostics directly to avoid method call issues
        if primary.diagnostics is not None:
            diagnostics_summary["hessian_diagnostics"] = {
                "is_symmetric": primary.diagnostics.is_symmetric,
                "symmetry_error": round(float(primary.diagnostics.symmetry_error), 10),
                "determinant": round(float(primary.diagnostics.determinant), 8),
                "condition_number": round(float(primary.diagnostics.condition_number), 4),
                "minimum_eigenvalue": round(float(primary.diagnostics.minimum_eigenvalue), 8),
                "maximum_eigenvalue": round(float(primary.diagnostics.maximum_eigenvalue), 8),
                "is_negative_definite": primary.diagnostics.is_negative_definite,
                "is_positive_definite": primary.diagnostics.is_positive_definite,
                "is_ill_conditioned": primary.diagnostics.is_ill_conditioned,
                "is_singular": primary.diagnostics.is_singular,
                "rank": int(primary.diagnostics.rank),
                "spectral_radius": round(float(primary.diagnostics.spectral_radius), 8),
                "reciprocal_condition": round(float(primary.diagnostics.reciprocal_condition), 10),
            }

        # Determine agreement status:
        # - PASS if both solvers converged and agreement checks passed
        # - FAIL if both solvers converged but agreement checks failed
        # - NOT_COMPUTED if one or both solvers failed (agreement unreliable)
        if agree is None:
            # No agreement computed (one or both solvers failed)
            agreement_status = AgreementStatus.NOT_COMPUTED
        elif agree.passed:
            agreement_status = AgreementStatus.PASS
        else:
            agreement_status = AgreementStatus.FAIL

        return cls(
            operator=fit.operator,
            component=fit.component,
            estimate=estimate,
            solver=primary.solver_name.value,
            converged=primary.converged,
            agreement_status=agreement_status,
            log_likelihood=primary.log_likelihood,
            n_observations=fit.dataset.n,
            n_failures=fit.dataset.r,
            diagnostics_summary=diagnostics_summary,
            metadata={
                "engine": config.ENGINE_NAME,
                "engine_version": config.ENGINE_VERSION,
                "estimation_method": config.ESTIMATION_METHOD,
                "manifest_version": config.MANIFEST_VERSION,
                "primary_solver": primary.solver_name.value,
                **fit.dataset.metadata,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dictionary for the manifest file.

        This is the ONLY serialisation path.  Every field is derived
        from composed objects — no manual duplication.
        """
        return {
            "operator": self.operator,
            "component": self.component,
            "beta": round(self.estimate.beta, 8),
            "eta": round(self.estimate.eta, 4),
            "standard_errors": (
                [round(se, 6) for se in self.estimate.standard_errors]
                if self.estimate.standard_errors is not None
                else None
            ),
            "ci_beta": (
                [round(v, 6) for v in self.estimate.ci_beta]
                if self.estimate.ci_beta is not None
                else None
            ),
            "ci_eta": (
                [round(v, 4) for v in self.estimate.ci_eta]
                if self.estimate.ci_eta is not None
                else None
            ),
            "solver": self.solver,
            "converged": self.converged,
            "agreement_status": self.agreement_status.value,
            "log_likelihood": round(self.log_likelihood, 8),
            "n_observations": self.n_observations,
            "n_failures": self.n_failures,
            "diagnostics": self.diagnostics_summary,
            "metadata": self.metadata,
        }

    @property
    def beta(self) -> float:
        """Get beta from the composed estimate (for validation access)."""
        return self.estimate.beta

    @property
    def eta(self) -> float:
        """Get eta from the composed estimate (for validation access)."""
        return self.estimate.eta

    def __repr__(self) -> str:
        agree_str = (
            f", agree={self.agreement_status.value.upper()}"
            if self.agreement_status != AgreementStatus.NOT_COMPUTED
            else ""
        )
        return (
            f"ManifestEntry({self.operator}/{self.component}: "
            f"beta={self.estimate.beta:.6f}, eta={self.estimate.eta:.2f}, "
            f"solver={self.solver!r}{agree_str})"
        )

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATACLASS 17 :  PipelineSummary                                         ║
# ║                                                                         ║
# ║  Final pipeline-level statistics returned by mle_pipeline.run().        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Aggregate statistics for a complete MLE pipeline run.

    Returned by ``mle_pipeline.run_pipeline()`` as the top-level
    result object.

    Attributes
    ----------
    n_datasets : int
        Total number of survival datasets loaded.
    n_components : int
        Total number of (operator, component) groups fitted.
    n_operators : int
        Number of distinct operators.
    total_runtime_seconds : float
        Wall-clock time for the entire pipeline (seconds).
    n_success : int
        Fits where the primary solver converged AND agreement passed.
    n_failed : int
        Fits where the primary solver did NOT converge.
    n_warnings : int
        Fits that converged but raised validation or agreement warnings.
    fit_results : list[FitResult]
        Complete list of all FitResult objects.
    manifest_entries : list[ManifestEntry]
        Manifest entries for all successful fits.
    engine_name : str
        Engine identifier (from config).
    engine_version : str
        Engine version (from config).
    """

    n_datasets: int
    n_components: int
    n_operators: int
    total_runtime_seconds: float
    n_success: int
    n_failed: int
    n_warnings: int
    fit_results: list[FitResult] = field(default_factory=list)
    manifest_entries: list[ManifestEntry] = field(default_factory=list)
    engine_name: str = config.ENGINE_NAME
    engine_version: str = config.ENGINE_VERSION

    @property
    def success_rate(self) -> float:
        """Fraction of components that converged successfully."""
        if self.n_components == 0:
            return 0.0
        return self.n_success / self.n_components

    def summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable pipeline summary."""
        return {
            "engine": self.engine_name,
            "engine_version": self.engine_version,
            "n_datasets": self.n_datasets,
            "n_components": self.n_components,
            "n_operators": self.n_operators,
            "total_runtime_seconds": round(self.total_runtime_seconds, 2),
            "n_success": self.n_success,
            "n_failed": self.n_failed,
            "n_warnings": self.n_warnings,
            "success_rate": round(self.success_rate, 4),
        }

    def __repr__(self) -> str:
        return (
            f"PipelineSummary("
            f"{self.n_components} components, "
            f"{self.n_success} success, "
            f"{self.n_failed} failed, "
            f"{self.n_warnings} warnings, "
            f"runtime={self.total_runtime_seconds:.1f}s)"
        )

# ═════════════════════════════════════════════════════════════════════════════
# NOTE: A DUPLICATE LikelihoodContext definition was removed from this file.
# The CORRECT definition is at line ~513 (with full caching of sufficient
# statistics: beta, eta, log_ratio, x_beta, x_beta_log_x, etc.)
# This duplicate (which was incomplete with only time, event, failure_mask, 
# log_time, r, n) has been removed to resolve method resolution conflicts.
# ═════════════════════════════════════════════════════════════════════════════
