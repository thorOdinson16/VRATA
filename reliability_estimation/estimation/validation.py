"""
validation.py
Phase 5 — Mathematically Pure Dataset & Solver Validation
============================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

Philosophy
----------
This module answers **exactly one question**:

    *Can this dataset produce a statistically valid Weibull MLE?*

Nothing else.

    • It does NOT read parquet files.
    • It does NOT know about CARE, operators, or reports.
    • It does NOT know about JSON, SciPy, Newton, or MPC.
    • It receives a SurvivalDataset and produces deterministic output.

Everything after validation assumes the data is valid.
Therefore this module is the **gatekeeper**.

Validation Stages
─────────────────
  Stage 1 — Structural    Can the arrays even be used?
  Stage 2 — Physical      Does the data make physical sense?
  Stage 3 — Statistical   Can Weibull MLE actually be identified?
  Stage 4 — Numerical     Will optimisation remain stable?
  Stage 5 — Solver        Are solver outputs trustworthy?  (post-fit)

Stages 1–4 run as a pre-fit cascade: if Stage 1 produces any ERROR,
Stages 2–4 are skipped (fail-fast).

Stage 5 runs post-fit, after optimisation has returned a SolverResult.

Public API  (6 functions — everything else is private)
──────────────────────────────────────────────────────
  validate_dataset(dataset)             → ValidationResult
  validate_parameters(beta, eta)        → ValidationResult
  validate_solver_result(result)        → ValidationResult
  validate_covariance(covariance)       → ValidationResult
  validate_hessian(hessian)             → ValidationResult
  validate_trace(trace)                 → ValidationResult

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
Version : 5.1.0
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from . import config
from .models import (
    OptimizationTraceEntry,
    ParameterEstimate,
    SolverResult,
    SurvivalDataset,
    ValidationCheck,
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
)

if TYPE_CHECKING:
    pass  # future type-only imports


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PRIVATE HELPERS                                                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _check(
    name: str,
    passed: bool,
    severity: ValidationSeverity,
    message: str,
) -> ValidationCheck:
    """Convenience factory for a single ValidationCheck."""
    return ValidationCheck(
        name=name,
        passed=passed,
        severity=severity,
        message=message,
    )


def _has_error(checks: list[ValidationCheck]) -> bool:
    """True if any check has severity ERROR and did not pass."""
    return any(
        not c.passed and c.severity == ValidationSeverity.ERROR
        for c in checks
    )


def _aggregate_status(checks: list[ValidationCheck]) -> ValidationStatus:
    """Derive the aggregate ValidationStatus from a list of checks.

    Rules
    -----
      • Any failed ERROR   → FAIL
      • Any failed WARNING → WARN
      • Otherwise          → PASS
    """
    has_failed_error = any(
        not c.passed and c.severity == ValidationSeverity.ERROR
        for c in checks
    )
    has_failed_warning = any(
        not c.passed and c.severity == ValidationSeverity.WARNING
        for c in checks
    )

    if has_failed_error:
        return ValidationStatus.FAIL
    if has_failed_warning:
        return ValidationStatus.WARN
    return ValidationStatus.PASS


def _build_dataset_result(
    checks: list[ValidationCheck],
    dataset: SurvivalDataset,
) -> ValidationResult:
    """Assemble a ValidationResult from checks and a dataset."""
    n = dataset.n
    r = dataset.r

    return ValidationResult(
        status=_aggregate_status(checks),
        n_observations=n,
        n_failures=r,
        n_censored=n - r,
        censoring_fraction=dataset.censoring_fraction,
        checks=checks,
    )


def _build_generic_result(checks: list[ValidationCheck]) -> ValidationResult:
    """Assemble a ValidationResult with no dataset context.

    Used by validate_parameters, validate_covariance, etc. where
    we have no SurvivalDataset to reference.
    """
    return ValidationResult(
        status=_aggregate_status(checks),
        n_observations=0,
        n_failures=0,
        n_censored=0,
        censoring_fraction=0.0,
        checks=checks,
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 1 — STRUCTURAL VALIDATION                                       ║
# ║                                                                         ║
# ║  Is the dataset even usable?                                            ║
# ║  If this fails → stop immediately.  No point checking statistics on     ║
# ║  malformed arrays.                                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_dataset_not_none(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that the dataset object itself is not None."""
    passed = dataset is not None
    return _check(
        name="dataset_not_none",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message="Dataset is valid." if passed else "Dataset is None.",
    )


def _validate_arrays_exist(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Check that time and event arrays exist and are numpy arrays."""
    checks = []

    has_time = isinstance(dataset.time, np.ndarray)
    checks.append(_check(
        name="time_array_exists",
        passed=has_time,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Time array present, shape {dataset.time.shape}."
            if has_time
            else "Time array is missing or not a numpy array."
        ),
    ))

    has_event = isinstance(dataset.event, np.ndarray)
    checks.append(_check(
        name="event_array_exists",
        passed=has_event,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Event array present, shape {dataset.event.shape}."
            if has_event
            else "Event array is missing or not a numpy array."
        ),
    ))

    return checks


def _validate_array_shapes(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Check that time and event arrays are 1-D and length-matched."""
    checks = []

    time_1d = dataset.time.ndim == 1
    checks.append(_check(
        name="time_is_1d",
        passed=time_1d,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Time array is 1-D, length {len(dataset.time)}."
            if time_1d
            else f"Time array must be 1-D; got {dataset.time.ndim}-D."
        ),
    ))

    event_1d = dataset.event.ndim == 1
    checks.append(_check(
        name="event_is_1d",
        passed=event_1d,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Event array is 1-D, length {len(dataset.event)}."
            if event_1d
            else f"Event array must be 1-D; got {dataset.event.ndim}-D."
        ),
    ))

    if time_1d and event_1d:
        shape_match = len(dataset.time) == len(dataset.event)
        checks.append(_check(
            name="array_length_match",
            passed=shape_match,
            severity=ValidationSeverity.ERROR,
            message=(
                f"Array lengths match: n = {len(dataset.time)}."
                if shape_match
                else (
                    f"Array length mismatch: time has {len(dataset.time)} "
                    f"elements, event has {len(dataset.event)}."
                )
            ),
        ))

    return checks


def _validate_dtypes(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Check that arrays use canonical dtypes."""
    checks = []

    time_ok = dataset.time.dtype == config.FLOAT_DTYPE
    checks.append(_check(
        name="time_dtype",
        passed=time_ok,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Time dtype is {config.FLOAT_DTYPE.__name__}."
            if time_ok
            else (
                f"Time dtype must be {config.FLOAT_DTYPE.__name__}; "
                f"got {dataset.time.dtype}."
            )
        ),
    ))

    # Event array: int8 is canonical, but int16/int32/int64/bool are tolerable
    event_ok = np.issubdtype(dataset.event.dtype, np.integer)
    checks.append(_check(
        name="event_dtype",
        passed=event_ok,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Event dtype is {dataset.event.dtype} (integer family)."
            if event_ok
            else (
                f"Event dtype must be integer; "
                f"got {dataset.event.dtype}."
            )
        ),
    ))

    return checks


def _validate_non_empty(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that the dataset contains at least one observation."""
    n = dataset.n
    passed = n > 0
    return _check(
        name="non_empty",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Dataset contains {n} observation(s)."
            if passed
            else "Dataset is empty (n = 0)."
        ),
    )


def _validate_metadata(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that the dataset has non-empty name and operator_id."""
    has_name = bool(dataset.name and dataset.name.strip())
    has_operator = bool(dataset.operator_id and dataset.operator_id.strip())
    passed = has_name and has_operator
    return _check(
        name="metadata_present",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Dataset identified: name={dataset.name!r}, "
            f"operator={dataset.operator_id!r}."
            if passed
            else (
                f"Missing identification: name={dataset.name!r}, "
                f"operator={dataset.operator_id!r}.  "
                f"Provenance tracking may be incomplete."
            )
        ),
    )


def _stage_1_structural(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Run all Stage 1 (structural) validation checks.

    Returns
    -------
    list[ValidationCheck]
        Ordered list of structural checks.  If any ERROR occurs here,
        the caller should skip Stages 2–4.
    """
    checks: list[ValidationCheck] = []

    checks.append(_validate_dataset_not_none(dataset))
    if not checks[-1].passed:
        return checks  # Nothing else can be checked

    checks.extend(_validate_arrays_exist(dataset))
    if _has_error(checks):
        return checks

    checks.extend(_validate_array_shapes(dataset))
    if _has_error(checks):
        return checks

    checks.extend(_validate_dtypes(dataset))
    checks.append(_validate_non_empty(dataset))
    checks.append(_validate_metadata(dataset))

    return checks


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 2 — PHYSICAL VALIDATION                                         ║
# ║                                                                         ║
# ║  Does the data make physical sense?                                     ║
# ║  A turbine component cannot have negative lifetime.  A censoring       ║
# ║  indicator cannot be 7.                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_lifetimes_positive(dataset: SurvivalDataset) -> ValidationCheck:
    """All lifetimes must be strictly positive."""
    n_nonpositive = int(np.sum(dataset.time <= 0))
    passed = n_nonpositive == 0
    return _check(
        name="lifetimes_positive",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"All {dataset.n} lifetimes are strictly positive."
            if passed
            else (
                f"Found {n_nonpositive} non-positive lifetime(s).  "
                f"Weibull MLE requires t_i > 0 for all i."
            )
        ),
    )


def _validate_lifetimes_finite(dataset: SurvivalDataset) -> ValidationCheck:
    """All lifetimes must be finite (no NaN or inf)."""
    n_nan = int(np.sum(np.isnan(dataset.time)))
    n_inf = int(np.sum(np.isinf(dataset.time)))
    n_bad = n_nan + n_inf
    passed = n_bad == 0
    return _check(
        name="lifetimes_finite",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"All {dataset.n} lifetimes are finite."
            if passed
            else (
                f"Found {n_nan} NaN and {n_inf} inf value(s) in lifetime "
                f"array.  All entries must be finite for log-likelihood "
                f"evaluation."
            )
        ),
    )


def _validate_events_binary(dataset: SurvivalDataset) -> ValidationCheck:
    """Censoring indicators must be binary: δ_i ∈ {0, 1}."""
    unique_vals = set(np.unique(dataset.event).tolist())
    passed = unique_vals.issubset({0, 1})
    return _check(
        name="events_binary",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Event indicators are binary {{0, 1}}."
            if passed
            else (
                f"Event indicators must be in {{0, 1}}; "
                f"found values: {sorted(unique_vals)}.  "
                f"1 = failure, 0 = right-censored."
            )
        ),
    )


def _validate_lifetimes_reasonable(dataset: SurvivalDataset) -> ValidationCheck:
    """Check for unreasonably extreme lifetimes.

    Lifetimes exceeding ETA_MAX by a factor of 10× are physically
    implausible and may indicate data-entry errors or unit mismatches.
    """
    t_max = float(np.max(dataset.time))
    upper_bound = config.ETA_MAX * 10.0  # 5 000 000 hours ≈ 570 years
    passed = t_max <= upper_bound
    return _check(
        name="lifetimes_reasonable",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Maximum lifetime t_max = {t_max:,.1f} h is within "
            f"plausible range (< {upper_bound:,.0f} h)."
            if passed
            else (
                f"Maximum lifetime t_max = {t_max:,.1f} h exceeds "
                f"10 x ETA_MAX = {upper_bound:,.0f} h.  "
                f"Possible unit mismatch or data-entry error."
            )
        ),
    )


def _stage_2_physical(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Run all Stage 2 (physical) validation checks."""
    return [
        _validate_lifetimes_positive(dataset),
        _validate_lifetimes_finite(dataset),
        _validate_events_binary(dataset),
        _validate_lifetimes_reasonable(dataset),
    ]


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 3 — STATISTICAL VALIDATION                                      ║
# ║                                                                         ║
# ║  Can Weibull MLE actually be identified from this data?                 ║
# ║  These are the checks that distinguish "data exists" from "data is      ║
# ║  informative enough to estimate (β, η)".                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_sample_size(dataset: SurvivalDataset) -> ValidationCheck:
    """Total sample size must meet MIN_OBSERVATIONS."""
    n = dataset.n
    threshold = config.MIN_OBSERVATIONS
    passed = n >= threshold
    return _check(
        name="min_observations",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Sample size n = {n} meets minimum requirement "
            f"(>= {threshold})."
            if passed
            else (
                f"Sample size n = {n} is below the minimum "
                f"({threshold}).  With fewer than {threshold} "
                f"observations, the observed Fisher information is "
                f"nearly singular and Wald CIs are unreliable.  "
                f"Ref: Lawless (2003), §4.5."
            )
        ),
    )


def _validate_failure_count(dataset: SurvivalDataset) -> ValidationCheck:
    """Number of failures must meet MIN_FAILURES.

    The 2-parameter Weibull likelihood is identifiable only when
    r >= 2 failures are observed.  With r = 1, the likelihood is
    monotone in β and has no interior maximum.

    Reference: Meeker & Escobar (1998), §8.2.3.
    """
    r = dataset.r
    threshold = config.MIN_FAILURES
    passed = r >= threshold
    return _check(
        name="min_failures",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Failure count r = {r} meets minimum requirement "
            f"(>= {threshold})."
            if passed
            else (
                f"Failure count r = {r} is below the minimum "
                f"({threshold}).  The 2-parameter Weibull likelihood "
                f"requires at least {threshold} uncensored failures "
                f"to be identifiable.  "
                f"Ref: Meeker & Escobar (1998), §8.2.3."
            )
        ),
    )


def _validate_not_all_censored(dataset: SurvivalDataset) -> ValidationCheck:
    """Dataset must contain at least one failure (not 100% censored)."""
    r = dataset.r
    passed = r > 0
    return _check(
        name="not_all_censored",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Dataset contains {r} uncensored failure(s)."
            if passed
            else (
                "All observations are right-censored (r = 0).  "
                "The Weibull likelihood has no finite maximum when "
                "no failures are observed."
            )
        ),
    )


def _validate_censoring_fraction(dataset: SurvivalDataset) -> ValidationCheck:
    """Warn if censoring fraction is 0% or very high (> 90%).

    Zero censoring is valid but may yield biased tail estimates.
    Extreme censoring (> 90%) makes the MLE highly sensitive to
    the few observed failures.
    """
    cf = dataset.censoring_fraction

    if cf == 0.0:
        return _check(
            name="censoring_fraction",
            passed=False,
            severity=ValidationSeverity.WARNING,
            message=(
                "No censored observations (censoring fraction = 0%).  "
                "MLE is valid but tail behaviour may be poorly "
                "constrained.  Consider whether the study design "
                "should include censoring."
            ),
        )

    if cf > config.MAX_CENSORING_FRACTION:
        return _check(
            name="censoring_fraction",
            passed=False,
            severity=ValidationSeverity.WARNING,
            message=(
                f"Extreme censoring: {cf:.1%} of observations are "
                f"right-censored.  MLE estimates may be unstable "
                f"and confidence intervals may be wide.  Only "
                f"{dataset.r} failure(s) drive the shape estimate."
            ),
        )

    return _check(
        name="censoring_fraction",
        passed=True,
        severity=ValidationSeverity.INFO,
        message=f"Censoring fraction = {cf:.1%} is within normal range.",
    )


def _validate_variance(dataset: SurvivalDataset) -> ValidationCheck:
    """Lifetime variance must be strictly positive.

    If all observed lifetimes are identical, the Weibull MLE is
    undefined — the log-likelihood surface is degenerate.
    """
    var = float(np.var(dataset.time))
    passed = var > 0.0
    return _check(
        name="lifetime_variance",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Lifetime variance = {var:,.4f} (positive)."
            if passed
            else (
                "All observed lifetimes are identical (variance = 0).  "
                "The Weibull log-likelihood surface is degenerate; "
                "MLE is undefined."
            )
        ),
    )


def _validate_dynamic_range(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that lifetimes span a sufficient range for MLE stability.

    If t_max / t_min < MIN_DYNAMIC_RANGE, the data provides almost no
    information about the shape parameter β, and the Fisher information
    matrix may be near-singular.
    """
    t_min = float(np.min(dataset.time))
    t_max = float(np.max(dataset.time))
    ratio = t_max / t_min if t_min > 0 else float("inf")
    passed = ratio >= config.MIN_DYNAMIC_RANGE
    return _check(
        name="dynamic_range",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Dynamic range t_max/t_min = {ratio:.4f} "
            f"(range: [{t_min:,.2f}, {t_max:,.2f}] h)."
            if passed
            else (
                f"Insufficient dynamic range: t_max/t_min = {ratio:.4f}.  "
                f"Threshold is {config.MIN_DYNAMIC_RANGE}.  "
                f"All lifetimes are within {((1/config.MIN_DYNAMIC_RANGE - 1)*100):.1f}% of each other "
                f"([{t_min:,.2f}, {t_max:,.2f}] h).  "
                f"The shape parameter beta will be poorly determined."
            )
        ),
    )


def _validate_cross_field_consistency(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Validate cross-field consistency in SurvivalDataset.

    Checks that cached properties (r, n) match the actual data arrays,
    ensuring dataset integrity before likelihood evaluation.

    Returns
    -------
    list[ValidationCheck]
        List of checks (typically 1–2 items):
        - Consistency of n with len(dataset.time) and len(dataset.event)
        - Consistency of r with sum(dataset.event)
    """
    checks: list[ValidationCheck] = []

    # Check n matches array lengths
    actual_n = len(dataset.time)
    if dataset.n != actual_n:
        checks.append(_check(
            name="cross_field_n_consistency",
            passed=False,
            severity=ValidationSeverity.CRITICAL,
            message=(
                f"Dataset n mismatch: dataset.n = {dataset.n} but "
                f"len(dataset.time) = {actual_n}.  "
                f"This indicates data corruption or a construction error."
            ),
        ))
    else:
        checks.append(_check(
            name="cross_field_n_consistency",
            passed=True,
            severity=ValidationSeverity.INFO,
            message=f"Dataset n consistent: n = {dataset.n}.",
        ))

    # Check n matches event array length
    actual_event_len = len(dataset.event)
    if dataset.n != actual_event_len:
        checks.append(_check(
            name="cross_field_event_length",
            passed=False,
            severity=ValidationSeverity.CRITICAL,
            message=(
                f"Event array length mismatch: dataset.n = {dataset.n} but "
                f"len(dataset.event) = {actual_event_len}.  "
                f"Time and event arrays must have the same length."
            ),
        ))
    else:
        checks.append(_check(
            name="cross_field_event_length",
            passed=True,
            severity=ValidationSeverity.INFO,
            message=f"Event array length consistent: len(event) = {actual_event_len}.",
        ))

    # Check r matches sum of event
    actual_r = int(np.sum(dataset.event))
    if dataset.r != actual_r:
        checks.append(_check(
            name="cross_field_r_consistency",
            passed=False,
            severity=ValidationSeverity.CRITICAL,
            message=(
                f"Dataset r mismatch: dataset.r = {dataset.r} but "
                f"sum(dataset.event) = {actual_r}.  "
                f"This indicates failure count corruption or a construction error."
            ),
        ))
    else:
        checks.append(_check(
            name="cross_field_r_consistency",
            passed=True,
            severity=ValidationSeverity.INFO,
            message=f"Failure count r consistent: r = {dataset.r}.",
        ))

    return checks


def _stage_3_statistical(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Run all Stage 3 (statistical) validation checks."""
    return [
        _validate_sample_size(dataset),
        _validate_failure_count(dataset),
        _validate_not_all_censored(dataset),
        _validate_censoring_fraction(dataset),
        _validate_variance(dataset),
        _validate_dynamic_range(dataset),
    ]


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 4 — NUMERICAL VALIDATION                                        ║
# ║                                                                         ║
# ║  Will optimisation remain stable?                                       ║
# ║  These checks ensure that log-likelihood evaluation does not produce    ║
# ║  NaN, inf, or overflow.                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_initial_eta(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that the resolved initial η₀ lies within parameter bounds.

    The initial eta is computed from the data according to
    config.INITIAL_ETA_POLICY.  If it falls outside [ETA_MIN, ETA_MAX]
    after clamping, the solver may start far from the optimum.
    """
    raw_eta = dataset.resolve_initial_eta()

    # Check if clamping was necessary
    was_clamped = (
        raw_eta == config.ETA_MIN
        or raw_eta == config.ETA_MAX
    )
    within_bounds = config.ETA_MIN <= raw_eta <= config.ETA_MAX

    # If the value is within bounds and wasn't clamped to the extremes, pass
    if within_bounds and not was_clamped:
        return _check(
            name="initial_eta",
            passed=True,
            severity=ValidationSeverity.INFO,
            message=(
                f"Initial eta_0 = {raw_eta:,.2f} h is within bounds "
                f"[{config.ETA_MIN}, {config.ETA_MAX:,.0f}] "
                f"(policy: {config.INITIAL_ETA_POLICY.value})."
            ),
        )

    # Clamped to bounds — might still work but warrants warning
    return _check(
        name="initial_eta",
        passed=False,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Initial eta_0 was clamped to {raw_eta:,.2f} h.  "
            f"The {config.INITIAL_ETA_POLICY.value}-based estimate "
            f"fell outside [{config.ETA_MIN}, {config.ETA_MAX:,.0f}].  "
            f"Solver may converge slowly."
        ),
    )


def _validate_log_domain(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that all lifetimes are safely above the log-floor.

    ln(t) is required in the failure term of the Weibull
    log-likelihood.  If any t_i is below MIN_LOG_ARGUMENT,
    log evaluation would produce -inf.
    """
    t_min = float(np.min(dataset.time))
    passed = t_min > config.MIN_LOG_ARGUMENT
    return _check(
        name="log_domain_safe",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Minimum lifetime t_min = {t_min:.6e} is safely above "
            f"MIN_LOG_ARGUMENT = {config.MIN_LOG_ARGUMENT:.0e}."
            if passed
            else (
                f"Minimum lifetime t_min = {t_min:.6e} is at or below "
                f"MIN_LOG_ARGUMENT = {config.MIN_LOG_ARGUMENT:.0e}.  "
                f"Log-likelihood evaluation will produce -inf."
            )
        ),
    )


def _validate_overflow_risk(dataset: SurvivalDataset) -> ValidationCheck:
    """Check that (t_max / eta_min) ^ beta_max won't overflow.

    The survival term contains (t_i / η)^β.  At the worst-case corner
    of the parameter space, this exponent is:

        β_max · ln(t_max / η_min)

    If this exceeds MAX_EXPONENT, overflow will occur.
    """
    t_max = float(np.max(dataset.time))
    log_ratio = math.log(max(t_max / config.ETA_MIN, 1.0))
    worst_exponent = config.BETA_MAX * log_ratio
    passed = worst_exponent < config.MAX_EXPONENT

    return _check(
        name="overflow_safe",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Worst-case exponent beta_max * ln(t_max/eta_min) = "
            f"{worst_exponent:.1f} < MAX_EXPONENT = "
            f"{config.MAX_EXPONENT:.0f}.  No overflow risk."
            if passed
            else (
                f"Overflow risk: beta_max * ln(t_max/eta_min) = "
                f"{worst_exponent:.1f} exceeds MAX_EXPONENT = "
                f"{config.MAX_EXPONENT:.0f}.  The survival term "
                f"(t/eta)^beta may overflow at extreme parameter "
                f"values.  Safe-power clamping will engage."
            )
        ),
    )


def _validate_bounds_consistency(dataset: SurvivalDataset) -> ValidationCheck:
    """Sanity check: config parameter bounds are internally consistent.

    Verifies BETA_MIN < BETA_MAX and ETA_MIN < ETA_MAX at runtime
    (in addition to the import-time assertions in config.py).
    """
    beta_ok = config.BETA_MIN < config.BETA_MAX
    eta_ok = config.ETA_MIN < config.ETA_MAX
    passed = beta_ok and eta_ok
    return _check(
        name="bounds_consistent",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Parameter bounds consistent: "
            f"beta in [{config.BETA_MIN}, {config.BETA_MAX}], "
            f"eta in [{config.ETA_MIN}, {config.ETA_MAX:,.0f}]."
            if passed
            else (
                "Parameter bounds are inverted.  "
                "Check config.BETA_MIN/MAX and config.ETA_MIN/MAX."
            )
        ),
    )


def _stage_4_numerical(dataset: SurvivalDataset) -> list[ValidationCheck]:
    """Run all Stage 4 (numerical) validation checks."""
    return [
        _validate_initial_eta(dataset),
        _validate_log_domain(dataset),
        _validate_overflow_risk(dataset),
        _validate_bounds_consistency(dataset),
    ]


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 5 — SOLVER VALIDATION  (post-optimisation)                      ║
# ║                                                                         ║
# ║  These checks run AFTER a solver returns a SolverResult.               ║
# ║  They assess whether the result is numerically trustworthy.            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_convergence(result: SolverResult) -> ValidationCheck:
    """Check that the solver reported convergence."""
    passed = result.converged
    return _check(
        name="solver_converged",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Solver {result.solver_name.value} converged in "
            f"{result.iterations} iteration(s).  "
            f"Exit: {result.optimization.exit_message!r}."
            if passed
            else (
                f"Solver {result.solver_name.value} did NOT converge "
                f"after {result.iterations} iteration(s).  "
                f"Exit: {result.optimization.exit_message!r}."
            )
        ),
    )


def _validate_result_parameters(result: SolverResult) -> list[ValidationCheck]:
    """Check that estimated parameters are within config bounds."""
    checks = []

    beta_ok = config.BETA_MIN <= result.beta <= config.BETA_MAX
    checks.append(_check(
        name="beta_in_bounds",
        passed=beta_ok,
        severity=ValidationSeverity.ERROR,
        message=(
            f"beta = {result.beta:.6f} is within "
            f"[{config.BETA_MIN}, {config.BETA_MAX}]."
            if beta_ok
            else (
                f"beta = {result.beta:.6f} is outside "
                f"[{config.BETA_MIN}, {config.BETA_MAX}].  "
                f"Result may be unreliable."
            )
        ),
    ))

    eta_ok = config.ETA_MIN <= result.eta <= config.ETA_MAX
    checks.append(_check(
        name="eta_in_bounds",
        passed=eta_ok,
        severity=ValidationSeverity.ERROR,
        message=(
            f"eta = {result.eta:,.2f} is within "
            f"[{config.ETA_MIN}, {config.ETA_MAX:,.0f}]."
            if eta_ok
            else (
                f"eta = {result.eta:,.2f} is outside "
                f"[{config.ETA_MIN}, {config.ETA_MAX:,.0f}].  "
                f"Result may be unreliable."
            )
        ),
    ))

    return checks


def _validate_gradient_norm(result: SolverResult) -> ValidationCheck:
    """Check that the gradient norm at the optimum is acceptably small.

    At a true maximum, ||∇ℓ(θ̂)|| should be near zero.  A large
    residual gradient indicates premature termination.
    """
    gn = result.optimization.gradient_norm
    threshold = config.GRADIENT_TOL * 100  # lenient for post-hoc check
    passed = gn < threshold
    return _check(
        name="gradient_norm_small",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Gradient norm ||grad|| = {gn:.2e} at optimum "
            f"(threshold: {threshold:.2e})."
            if passed
            else (
                f"Large residual gradient: ||grad|| = {gn:.2e}.  "
                f"Expected < {threshold:.2e}.  The solver may not "
                f"have reached a true critical point."
            )
        ),
    )


def _validate_log_likelihood_finite(result: SolverResult) -> ValidationCheck:
    """Check that the log-likelihood at the optimum is finite."""
    ll = result.log_likelihood
    passed = math.isfinite(ll)
    return _check(
        name="log_likelihood_finite",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Log-likelihood l = {ll:.6f} is finite."
            if passed
            else (
                f"Log-likelihood is non-finite (l = {ll}).  "
                f"This indicates numerical failure during "
                f"optimisation (overflow, underflow, or NaN "
                f"propagation)."
            )
        ),
    )


def _stage_5_solver(result: SolverResult) -> list[ValidationCheck]:
    """Run all Stage 5 (solver) validation checks."""
    checks = []
    checks.append(_validate_convergence(result))
    checks.extend(_validate_result_parameters(result))
    checks.append(_validate_gradient_norm(result))
    checks.append(_validate_log_likelihood_finite(result))
    return checks


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  COVARIANCE VALIDATION                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_cov_shape(cov: NDArray) -> ValidationCheck:
    """Covariance matrix must be 2×2."""
    passed = cov.shape == (2, 2)
    return _check(
        name="covariance_shape",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            "Covariance matrix has correct shape (2, 2)."
            if passed
            else f"Covariance must be (2, 2); got {cov.shape}."
        ),
    )


def _validate_cov_finite(cov: NDArray) -> ValidationCheck:
    """Covariance matrix must contain only finite values."""
    n_bad = int(np.sum(~np.isfinite(cov)))
    passed = n_bad == 0
    return _check(
        name="covariance_finite",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            "All covariance elements are finite."
            if passed
            else f"Covariance contains {n_bad} non-finite element(s)."
        ),
    )


def _validate_cov_symmetric(cov: NDArray) -> ValidationCheck:
    """Covariance matrix must be symmetric."""
    off_diag_diff = abs(float(cov[0, 1] - cov[1, 0]))
    passed = off_diag_diff < 1e-10
    return _check(
        name="covariance_symmetric",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Covariance is symmetric (off-diagonal diff = {off_diag_diff:.2e})."
            if passed
            else (
                f"Covariance is not symmetric: "
                f"C[0,1] = {cov[0,1]:.8f}, C[1,0] = {cov[1,0]:.8f}."
            )
        ),
    )


def _validate_cov_positive_definite(cov: NDArray) -> ValidationCheck:
    """Covariance matrix must be positive semi-definite.

    A valid covariance matrix has all non-negative eigenvalues.
    Negative eigenvalues indicate that the observed information
    matrix was not positive definite at the optimum — a sign that
    the optimiser converged to a saddle point or boundary.
    """
    eigenvalues = np.linalg.eigvalsh(cov)
    min_eig = float(np.min(eigenvalues))
    passed = min_eig >= -1e-10  # allow tiny numerical noise
    return _check(
        name="covariance_positive_definite",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Covariance is positive semi-definite "
            f"(min eigenvalue = {min_eig:.6e})."
            if passed
            else (
                f"Covariance is NOT positive semi-definite: "
                f"min eigenvalue = {min_eig:.6e}.  "
                f"Standard errors and CIs are invalid."
            )
        ),
    )


def _validate_cov_variances_positive(cov: NDArray) -> ValidationCheck:
    """Diagonal elements (variances) must be positive."""
    var_beta = float(cov[0, 0])
    var_eta = float(cov[1, 1])
    passed = var_beta > 0 and var_eta > 0
    return _check(
        name="variances_positive",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Variances positive: Var(beta) = {var_beta:.6e}, "
            f"Var(eta) = {var_eta:.6e}."
            if passed
            else (
                f"Non-positive variance: Var(beta) = {var_beta:.6e}, "
                f"Var(eta) = {var_eta:.6e}.  Standard errors cannot "
                f"be computed."
            )
        ),
    )


def _validate_cov_condition_number(cov: NDArray) -> ValidationCheck:
    """Warn if the covariance matrix is near-singular.

    A condition number above 1e10 indicates that the Fisher
    information is nearly degenerate along some direction —
    one parameter is much more precisely determined than the other.
    """
    cond = float(np.linalg.cond(cov))
    threshold = 1e10
    passed = cond < threshold
    return _check(
        name="covariance_conditioning",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Covariance condition number = {cond:.2e} (well-conditioned)."
            if passed
            else (
                f"Covariance is near-singular: condition number = "
                f"{cond:.2e} (threshold: {threshold:.0e}).  "
                f"One parameter is much more precisely determined "
                f"than the other; CIs may be unreliable."
            )
        ),
    )


def _validate_cov_correlation(cov: NDArray) -> ValidationCheck:
    """Check that the implied correlation coefficient |ρ| < 1."""
    var_beta = float(cov[0, 0])
    var_eta = float(cov[1, 1])
    if var_beta <= 0 or var_eta <= 0:
        return _check(
            name="correlation_coefficient",
            passed=False,
            severity=ValidationSeverity.ERROR,
            message="Cannot compute correlation: non-positive variance(s).",
        )

    rho = float(cov[0, 1]) / math.sqrt(var_beta * var_eta)
    passed = abs(rho) < 1.0
    return _check(
        name="correlation_coefficient",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Parameter correlation rho = {rho:.4f} (|rho| < 1)."
            if passed
            else (
                f"Degenerate correlation: rho = {rho:.4f}.  "
                f"Parameters beta and eta are perfectly correlated."
            )
        ),
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  HESSIAN VALIDATION                                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_hess_shape(hessian: NDArray) -> ValidationCheck:
    """Hessian must be 2×2."""
    passed = hessian.shape == (2, 2)
    return _check(
        name="hessian_shape",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            "Hessian has correct shape (2, 2)."
            if passed
            else f"Hessian must be (2, 2); got {hessian.shape}."
        ),
    )


def _validate_hess_finite(hessian: NDArray) -> ValidationCheck:
    """Hessian must contain only finite values."""
    n_bad = int(np.sum(~np.isfinite(hessian)))
    passed = n_bad == 0
    return _check(
        name="hessian_finite",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            "All Hessian elements are finite."
            if passed
            else f"Hessian contains {n_bad} non-finite element(s)."
        ),
    )


def _validate_hess_symmetric(hessian: NDArray) -> ValidationCheck:
    """Hessian must be symmetric."""
    off_diag_diff = abs(float(hessian[0, 1] - hessian[1, 0]))
    passed = off_diag_diff < 1e-10
    return _check(
        name="hessian_symmetric",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Hessian is symmetric (off-diagonal diff = {off_diag_diff:.2e})."
            if passed
            else (
                f"Hessian is not symmetric: "
                f"H[0,1] = {hessian[0,1]:.8f}, "
                f"H[1,0] = {hessian[1,0]:.8f}."
            )
        ),
    )


def _validate_hess_negative_definite(hessian: NDArray) -> ValidationCheck:
    """At a maximum, the Hessian of the log-likelihood must be negative definite.

    If ∇²ℓ(θ̂) has any non-negative eigenvalue, the optimizer
    converged to a saddle point or minimum rather than a maximum.
    """
    eigenvalues = np.linalg.eigvalsh(hessian)
    max_eig = float(np.max(eigenvalues))
    passed = max_eig < 0
    return _check(
        name="hessian_negative_definite",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Hessian is negative definite "
            f"(max eigenvalue = {max_eig:.6e})."
            if passed
            else (
                f"Hessian is NOT negative definite: "
                f"max eigenvalue = {max_eig:.6e}.  "
                f"The optimiser may have converged to a saddle point."
            )
        ),
    )


def _validate_hess_condition(hessian: NDArray) -> ValidationCheck:
    """Warn if the Hessian is near-singular."""
    cond = float(np.linalg.cond(hessian))
    threshold = 1e12
    passed = cond < threshold
    return _check(
        name="hessian_conditioning",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Hessian condition number = {cond:.2e}."
            if passed
            else (
                f"Near-singular Hessian: condition number = {cond:.2e}.  "
                f"Inversion may amplify numerical errors."
            )
        ),
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TRACE VALIDATION                                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate_trace_non_empty(
    trace: list[OptimizationTraceEntry],
) -> ValidationCheck:
    """Trace must contain at least one entry."""
    passed = len(trace) > 0
    return _check(
        name="trace_non_empty",
        passed=passed,
        severity=ValidationSeverity.ERROR,
        message=(
            f"Optimization trace contains {len(trace)} entry/entries."
            if passed
            else "Optimization trace is empty."
        ),
    )


def _validate_trace_monotonic(
    trace: list[OptimizationTraceEntry],
) -> ValidationCheck:
    """Log-likelihood should be non-decreasing across iterations.

    Strictly, Newton's method with line search guarantees monotonic
    improvement.  Small violations (< ABS_TOL) may occur due to
    floating-point arithmetic and are tolerated.
    """
    if len(trace) < 2:
        return _check(
            name="trace_monotonic",
            passed=True,
            severity=ValidationSeverity.INFO,
            message="Single-entry trace; monotonicity trivially satisfied.",
        )

    violations = 0
    worst_decrease = 0.0
    for i in range(1, len(trace)):
        decrease = trace[i - 1].log_likelihood - trace[i].log_likelihood
        if decrease > config.ABS_TOL:
            violations += 1
            worst_decrease = max(worst_decrease, decrease)

    passed = violations == 0
    return _check(
        name="trace_monotonic",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"Log-likelihood is non-decreasing across "
            f"{len(trace)} iterations."
            if passed
            else (
                f"Log-likelihood decreased {violations} time(s) "
                f"across {len(trace)} iterations.  Worst decrease: "
                f"{worst_decrease:.6e}.  This may indicate step-size "
                f"issues in the line search."
            )
        ),
    )


def _validate_trace_bounds(
    trace: list[OptimizationTraceEntry],
) -> ValidationCheck:
    """Check that parameters remain within bounds throughout optimisation."""
    violations = 0
    for entry in trace:
        if not (config.BETA_MIN <= entry.beta <= config.BETA_MAX):
            violations += 1
        if not (config.ETA_MIN <= entry.eta <= config.ETA_MAX):
            violations += 1

    passed = violations == 0
    return _check(
        name="trace_parameters_in_bounds",
        passed=passed,
        severity=ValidationSeverity.WARNING,
        message=(
            f"All trace parameters stayed within bounds "
            f"across {len(trace)} iterations."
            if passed
            else (
                f"{violations} bound violation(s) detected in the "
                f"optimization trace.  The solver explored infeasible "
                f"regions."
            )
        ),
    )


def _validate_trace_oscillation(
    trace: list[OptimizationTraceEntry],
) -> ValidationCheck:
    """Detect oscillation patterns in parameter evolution (beta and eta).

    Oscillation is a sign of numerical instability or poor conditioning.
    Detects if parameters alternate between increasing and decreasing
    without monotonic progress toward a solution.

    Parameters
    ----------
    trace : list[OptimizationTraceEntry]
        Optimization history.

    Returns
    -------
    ValidationCheck
        WARNING if oscillation is detected (>30% of steps show reversals).
        PASS if evolution is relatively monotonic or converged.
    """
    if len(trace) < 4:
        return _check(
            name="trace_oscillation",
            passed=True,
            severity=ValidationSeverity.INFO,
            message=f"Trace too short ({len(trace)} iterations) for oscillation analysis.",
        )

    # Compute direction changes for beta and eta
    beta_vals = np.array([entry.beta for entry in trace])
    eta_vals = np.array([entry.eta for entry in trace])

    # Compute first differences (deltas)
    beta_deltas = np.diff(beta_vals)
    eta_deltas = np.diff(eta_vals)

    # Count sign reversals (direction changes)
    # A reversal occurs when delta changes sign from one step to the next
    beta_reversals = np.sum(np.diff(np.sign(beta_deltas)) != 0)
    eta_reversals = np.sum(np.diff(np.sign(eta_deltas)) != 0)

    total_reversals = beta_reversals + eta_reversals
    total_steps = len(beta_deltas) + len(eta_deltas)
    reversal_fraction = total_reversals / max(1, total_steps - 2)

    oscillation_threshold = 0.30  # More than 30% direction reversals = problematic
    has_oscillation = reversal_fraction > oscillation_threshold

    return _check(
        name="trace_oscillation",
        passed=not has_oscillation,
        severity=ValidationSeverity.WARNING if has_oscillation else ValidationSeverity.INFO,
        message=(
            f"Parameter evolution stable: {reversal_fraction:.1%} direction reversals."
            if not has_oscillation
            else (
                f"Oscillatory parameter evolution detected: {reversal_fraction:.1%} "
                f"direction reversals (threshold: {oscillation_threshold:.0%}).  "
                f"This may indicate convergence difficulty or near-singular Hessian.  "
                f"β reversals: {beta_reversals}, η reversals: {eta_reversals}."
            )
        ),
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PUBLIC API                                                             ║
# ║                                                                         ║
# ║  Six functions.  Everything else is private.                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def validate_dataset(dataset: SurvivalDataset) -> ValidationResult:
    """Pre-fit validation: can this dataset produce a valid Weibull MLE?

    Runs Stages 1–4 in cascade with early exit on CRITICAL or ERROR:
    
    - Stage 1 (structural): Checks array dimensions, dtypes, shapes.
    - Cross-field validation: Checks r == sum(event), n == len(time).
    - Stage 2 (physical): Checks value ranges, positivity constraints.
    - Stage 3 (statistical): Checks sample size, failure count, censoring.
    - Stage 4 (numerical): Checks parameter bounds, derivatives, stability.

    Any CRITICAL-level failure halts the cascade immediately.
    Any ERROR-level failure halts after the current stage.

    Parameters
    ----------
    dataset : SurvivalDataset
        The survival data to validate.

    Returns
    -------
    ValidationResult
        Aggregate verdict (PASS / WARN / FAIL) with structured
        checks accessible via ``result.checks``.

    Notes
    -----
    This function is **the gatekeeper**.  Every pipeline run starts
    with ``validate_dataset()`` — if the result is FAIL, the
    pipeline must not proceed to likelihood evaluation.

    Examples
    --------
    >>> result = validate_dataset(dataset)
    >>> if result.status == ValidationStatus.FAIL:
    ...     raise RuntimeError(f"Validation failed: {result.errors}")
    >>> # Safe to proceed to likelihood.log_likelihood(...)
    """
    checks: list[ValidationCheck] = []

    # Stage 1 — Structural (fail-fast)
    stage_1 = _stage_1_structural(dataset)
    checks.extend(stage_1)
    if _has_error(stage_1):
        return _build_dataset_result(checks, dataset)

    # Cross-field validation (must run early, before using cached properties)
    cross_field = _validate_cross_field_consistency(dataset)
    checks.extend(cross_field)
    if _has_error(cross_field):
        return _build_dataset_result(checks, dataset)

    # Stage 2 — Physical
    stage_2 = _stage_2_physical(dataset)
    checks.extend(stage_2)
    if _has_error(stage_2):
        return _build_dataset_result(checks, dataset)

    # Stage 3 — Statistical (fail-fast on ERROR)
    stage_3 = _stage_3_statistical(dataset)
    checks.extend(stage_3)
    if _has_error(stage_3):
        return _build_dataset_result(checks, dataset)

    # Stage 4 — Numerical (fail-fast on ERROR)
    stage_4 = _stage_4_numerical(dataset)
    checks.extend(stage_4)
    if _has_error(stage_4):
        return _build_dataset_result(checks, dataset)

    return _build_dataset_result(checks, dataset)


def validate_parameters(beta: float, eta: float) -> ValidationResult:
    """Parameter-space validation: are β and η within feasible bounds?

    This is a lightweight check used during and after optimisation
    to verify that parameter values remain in the admissible region
    defined by config.

    Parameters
    ----------
    beta : float
        Weibull shape parameter.
    eta : float
        Weibull scale parameter (hours).

    Returns
    -------
    ValidationResult
        PASS if both parameters are within bounds; FAIL otherwise.
    """
    checks: list[ValidationCheck] = []

    # Positivity
    beta_pos = beta > 0
    checks.append(_check(
        name="beta_positive",
        passed=beta_pos,
        severity=ValidationSeverity.ERROR,
        message=(
            f"beta = {beta:.8f} is positive."
            if beta_pos
            else f"beta = {beta:.8f} is non-positive."
        ),
    ))

    eta_pos = eta > 0
    checks.append(_check(
        name="eta_positive",
        passed=eta_pos,
        severity=ValidationSeverity.ERROR,
        message=(
            f"eta = {eta:,.4f} is positive."
            if eta_pos
            else f"eta = {eta:,.4f} is non-positive."
        ),
    ))

    # Within config bounds
    beta_bounded = config.BETA_MIN <= beta <= config.BETA_MAX
    checks.append(_check(
        name="beta_in_bounds",
        passed=beta_bounded,
        severity=ValidationSeverity.WARNING,
        message=(
            f"beta = {beta:.8f} is within "
            f"[{config.BETA_MIN}, {config.BETA_MAX}]."
            if beta_bounded
            else (
                f"beta = {beta:.8f} is outside "
                f"[{config.BETA_MIN}, {config.BETA_MAX}]."
            )
        ),
    ))

    eta_bounded = config.ETA_MIN <= eta <= config.ETA_MAX
    checks.append(_check(
        name="eta_in_bounds",
        passed=eta_bounded,
        severity=ValidationSeverity.WARNING,
        message=(
            f"eta = {eta:,.4f} is within "
            f"[{config.ETA_MIN}, {config.ETA_MAX:,.0f}]."
            if eta_bounded
            else (
                f"eta = {eta:,.4f} is outside "
                f"[{config.ETA_MIN}, {config.ETA_MAX:,.0f}]."
            )
        ),
    ))

    # Finiteness
    finite = math.isfinite(beta) and math.isfinite(eta)
    checks.append(_check(
        name="parameters_finite",
        passed=finite,
        severity=ValidationSeverity.ERROR,
        message=(
            "Both parameters are finite."
            if finite
            else (
                f"Non-finite parameter(s): "
                f"beta = {beta}, eta = {eta}."
            )
        ),
    ))

    return _build_generic_result(checks)


def validate_solver_result(result: SolverResult) -> ValidationResult:
    """Post-fit validation: is the solver output numerically trustworthy?

    Runs Stage 5 checks against a completed SolverResult.  Used by
    mle_pipeline.py after each solver returns to decide whether the
    result should be accepted, flagged, or rejected.

    Parameters
    ----------
    result : SolverResult
        A completed solver output.

    Returns
    -------
    ValidationResult
        PASS / WARN / FAIL with detailed checks.
    """
    checks = _stage_5_solver(result)
    return _build_generic_result(checks)


def validate_covariance(covariance: NDArray) -> ValidationResult:
    """Validate the estimated covariance matrix of (β̂, η̂).

    Checks shape, finiteness, symmetry, positive-definiteness,
    conditioning, and the implied correlation coefficient.

    Parameters
    ----------
    covariance : NDArray
        Estimated covariance matrix, expected shape (2, 2).

    Returns
    -------
    ValidationResult
    """
    checks: list[ValidationCheck] = []

    shape_check = _validate_cov_shape(covariance)
    checks.append(shape_check)
    if not shape_check.passed:
        return _build_generic_result(checks)

    checks.append(_validate_cov_finite(covariance))
    if _has_error(checks):
        return _build_generic_result(checks)

    checks.append(_validate_cov_symmetric(covariance))
    checks.append(_validate_cov_positive_definite(covariance))
    checks.append(_validate_cov_variances_positive(covariance))
    checks.append(_validate_cov_condition_number(covariance))
    checks.append(_validate_cov_correlation(covariance))

    return _build_generic_result(checks)


def validate_hessian(hessian: NDArray) -> ValidationResult:
    """Validate the observed information (Hessian) matrix ∇²ℓ(θ̂).

    At a true maximum of the log-likelihood, the Hessian must be
    negative definite.  This function checks shape, finiteness,
    symmetry, negative-definiteness, and conditioning.

    Parameters
    ----------
    hessian : NDArray
        Hessian matrix ∇²ℓ at the optimum, expected shape (2, 2).

    Returns
    -------
    ValidationResult
    """
    checks: list[ValidationCheck] = []

    shape_check = _validate_hess_shape(hessian)
    checks.append(shape_check)
    if not shape_check.passed:
        return _build_generic_result(checks)

    checks.append(_validate_hess_finite(hessian))
    if _has_error(checks):
        return _build_generic_result(checks)

    checks.append(_validate_hess_symmetric(hessian))
    checks.append(_validate_hess_negative_definite(hessian))
    checks.append(_validate_hess_condition(hessian))

    return _build_generic_result(checks)


def validate_trace(
    trace: list[OptimizationTraceEntry],
) -> ValidationResult:
    """Validate the optimisation trace for convergence quality.

    Checks that the trace is non-empty, log-likelihood is
    non-decreasing, parameters remain within bounds, and does not
    exhibit oscillatory behavior indicating convergence difficulty.

    Parameters
    ----------
    trace : list[OptimizationTraceEntry]
        Per-iteration optimisation history.

    Returns
    -------
    ValidationResult
    """
    checks: list[ValidationCheck] = []

    non_empty = _validate_trace_non_empty(trace)
    checks.append(non_empty)
    if not non_empty.passed:
        return _build_generic_result(checks)

    checks.append(_validate_trace_monotonic(trace))
    checks.append(_validate_trace_bounds(trace))
    checks.append(_validate_trace_oscillation(trace))

    return _build_generic_result(checks)
