"""
estimation — Phase 5 Weibull MLE Estimation Engine
====================================================
GUHYA / VRATA — Federated Wind-Turbine Reliability Analysis

This package implements the centralised Maximum Likelihood Estimation
pipeline for 2-parameter Weibull analysis of right-censored survival
data from wind-turbine operators A, B, and C.

Module Index
────────────
  config.py          Numerical assumptions (constants, bounds, tolerances)
  models.py          Canonical dataclass contracts (the communication layer)
  validation.py      Pre-fit dataset validation
  likelihood.py      Weibull log-likelihood evaluation
  derivatives.py     Analytical gradient and Hessian
  scipy_solver.py    SciPy-based optimiser
  newton_solver.py   Custom Newton–Raphson solver
  diagnostics.py     Post-estimation goodness-of-fit tests
  visualization.py   Convergence and diagnostic plots
  manifest.py        Ground-truth manifest construction
  report.py          Markdown / LaTeX report generation
  mle_pipeline.py    Pipeline orchestration

Author  : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target  : IDSCS 2026 / Springer LNNS
"""

from .config import (
    ENGINE_NAME,
    ENGINE_VERSION,
    ESTIMATION_METHOD,
    EXPERIMENT_NAME,
    MANIFEST_VERSION,
)

from .models import (
    # Enums
    SolverName,
    ValidationSeverity,
    ValidationStatus,
    # Dataclasses
    AgreementResult,
    DerivativeResult,
    DiagnosticResult,
    FitResult,
    FitTask,
    GoodnessOfFit,
    InformationCriteria,
    LikelihoodContext,
    LikelihoodResult,
    ManifestEntry,
    OptimizationMetadata,
    OptimizationTraceEntry,
    ParameterEstimate,
    PipelineSummary,
    SolverResult,
    SurvivalDataset,
    ValidationCheck,
    ValidationResult,
)

__all__ = [
    # Config
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "ESTIMATION_METHOD",
    "EXPERIMENT_NAME",
    "MANIFEST_VERSION",
    # Enums
    "SolverName",
    "ValidationSeverity",
    "ValidationStatus",
    # Dataclasses
    "SurvivalDataset",
    "FitTask",
    "ValidationCheck",
    "ValidationResult",
    "LikelihoodContext",
    "LikelihoodResult",
    "DerivativeResult",
    "OptimizationTraceEntry",
    "ParameterEstimate",
    "OptimizationMetadata",
    "SolverResult",
    "AgreementResult",
    "InformationCriteria",
    "GoodnessOfFit",
    "DiagnosticResult",
    "FitResult",
    "ManifestEntry",
    "PipelineSummary",
]

__version__ = ENGINE_VERSION
