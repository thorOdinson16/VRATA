"""
mle_pipeline.py
=====================================

Philosophy
----------
This file is the Operating System of Phase 5.

It contains **almost no mathematics**.

Its sole responsibility is orchestration:

    Load  →  Validate  →  Solve  →  Verify  →  Diagnose  →  Export

Everything else is delegated to specialist modules:

    validation.py          — gatekeeper for dataset admissibility
    scipy_solver.py        — L-BFGS-B bounded MLE via SciPy
    newton_solver.py       — exact Newton–Raphson with line search
    diagnostics.py         — AIC/BIC, CIs, agreement, reproducibility
    models.py              — all data contracts (FitResult, PipelineSummary …)

What this module NEVER contains
--------------------------------
    ❌  Likelihood equations   → likelihood.py
    ❌  Gradient / Hessian     → derivatives.py
    ❌  Hessian inversion       → derivatives.py / diagnostics.py
    ❌  Optimisation loop       → scipy_solver.py / newton_solver.py
    ❌  Confidence intervals    → diagnostics.py
    ❌  Validation logic        → validation.py
    ❌  Plotting                → visualization.py
    ❌  Report generation       → report.py
    ❌  JSON serialisation      → manifest.py

The pipeline only ORCHESTRATES.  It only RETURNS DATA.

Execution Model
---------------
For each (operator, component) slot:

    SurvivalDataset
        │
        ▼
    Stage 1  —  _validate()           validation.py
        │
        ▼  [FAIL → skip, record failure]
        │
        ▼
    Stage 2  —  _run_scipy()          scipy_solver.py
        │
        ▼
    Stage 3  —  _run_newton()         newton_solver.py
        │
        ▼
    Stage 4  —  _compare()            AgreementResult.from_solver_results()
        │
        ▼
    Stage 5  —  _diagnose()           diagnostics.DiagnosticEngine
        │
        ▼
    Stage 6  —  _build_fit_result()   FitResult (models.py)
        │
        ▼
    Stage 7  —  _make_manifest_entry  ManifestEntry.from_fit_result()
        │
        ▼
    FitResult returned

Public API
----------
    PipelineConfig        — configuration dataclass
    MLEPipeline           — the pipeline class
        .load_datasets()  → dict[str, SurvivalDataset]
        .fit_one()        → FitResult
        .fit_all()        → list[FitResult]
        .run()            → PipelineSummary

    run_pipeline()        — convenience one-liner


"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import config
from . import diagnostics as diag_module
from .diagnostics import DiagnosticEngine
from .manifest import save_manifest, ManifestValidationError
from .models import (
    AgreementResult,
    DiagnosticResult,
    FitResult,
    FitTask,
    GoodnessOfFit,
    InformationCriteria,
    ManifestEntry,
    ParameterEstimate,
    PipelineSummary,
    SolverName,
    SolverResult,
    SurvivalDataset,
    ValidationResult,
    ValidationStatus,
)
from .newton_solver import NewtonSolver
from .scipy_solver import SciPySolver
from .validation import validate_dataset, validate_solver_result

log = logging.getLogger(__name__)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PIPELINE CONFIGURATION                                                 ║
# ║                                                                         ║
# ║  All runtime options live here.  Nothing is hard-coded inside          ║
# ║  MLEPipeline.  Change one field and the entire pipeline adapts.        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass
class PipelineConfig:
    """Configuration for the MLE pipeline.

    Every tunable behaviour lives here.  Downstream pipeline logic reads
    only this object — never os.environ, never command-line arguments
    directly, never magic constants buried in code.

    Attributes
    ----------
    data_dir : Path
        Directory containing the operator survival parquet files.
    output_dir : Path
        Directory to write manifest files and any pipeline artefacts.
    run_scipy : bool
        Whether to run the SciPy (L-BFGS-B) solver.
    run_newton : bool
        Whether to run the Newton–Raphson solver.
    primary_solver : SolverName
        Which solver's result is used as the official estimate when
        both converge.  Falls back automatically if the preferred solver
        fails.
    fit_by_component : bool
        If True, fit each (operator, component) pair separately.
        If False, pool all components per operator before fitting.
    pooled : bool
        If True, also add one fleet-level pooled dataset (all operators,
        all components combined).
    run_diagnostics : bool
        Whether to run post-estimation diagnostics (AIC/BIC/CIs).
    run_comparison : bool
        Whether to compare solvers and compute AgreementResult.
    agreement_tolerance : float
        Override for config.AGREEMENT_TOL.  None = use config default.
    operators : list[str] | None
        Whitelist of operator IDs to process.  None = all discovered.
    components : list[str] | None
        Whitelist of component types to process.  None = all discovered.
    verbose : bool
        When True, emit INFO-level progress messages.
    fail_fast : bool
        When True, raise on the first solver failure.
        When False, collect failures and continue.
    """

    data_dir: Path = Path(
        r"c:\Users\Abhijnan B C\Downloads\VRATA\VRATA\data\processed"
    )
    output_dir: Path = Path(
        r"c:\Users\Abhijnan B C\Downloads\VRATA\VRATA\reliability_estimation\output"
    )
    run_scipy: bool = True
    run_newton: bool = True
    primary_solver: SolverName = SolverName.SCIPY
    fit_by_component: bool = False   # pooled per operator by default
    pooled: bool = False             # fleet-level pooled fit
    run_diagnostics: bool = True
    run_comparison: bool = True
    agreement_tolerance: Optional[float] = None
    operators: Optional[list[str]] = None
    components: Optional[list[str]] = None
    verbose: bool = True
    fail_fast: bool = False

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)

    @property
    def effective_agreement_tolerance(self) -> float:
        """Return the agreement tolerance, falling back to config."""
        if self.agreement_tolerance is not None:
            return self.agreement_tolerance
        return getattr(config, "AGREEMENT_TOL", config.MAX_RELATIVE_ERROR)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  DATASET LOADER                                                         ║
# ║                                                                         ║
# ║  The only place in the pipeline that knows about parquet files.        ║
# ║  Returns SurvivalDataset objects — nothing else.                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class _DatasetLoader:
    """Loads operator parquet files and wraps them as SurvivalDataset objects.

    This private helper centralises all I/O in a single, testable class.
    The pipeline itself never calls ``pd.read_parquet`` — it delegates
    entirely to this loader.

    Parquet schema expected:
        operator_id            str
        component              str
        time_to_event_hours    float64
        event_observed         int (0 or 1)

    Everything else is ignored.
    """

    _OPERATOR_FILES: dict[str, str] = {
        "Operator_A": "operator_a_survival.parquet",
        "Operator_B": "operator_b_survival.parquet",
        "Operator_C": "operator_c_survival.parquet",
    }

    _TIME_COL  = "time_to_event_hours"
    _EVENT_COL = "event_observed"
    _OP_COL    = "operator_id"
    _COMP_COL  = "component"

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir

    # ── Public ────────────────────────────────────────────────────────────

    def load_operator(
        self,
        operator_id: str,
        component: Optional[str] = None,
    ) -> SurvivalDataset:
        """Load one operator's data, optionally filtered to a single component.

        Parameters
        ----------
        operator_id : str
            One of {"Operator_A", "Operator_B", "Operator_C"}.
        component : str | None
            If given, filter to that component only.  If None, pool all
            components for that operator.

        Returns
        -------
        SurvivalDataset
        """
        df = self._read_operator(operator_id)
        if component is not None:
            df = df[df[self._COMP_COL] == component]
            if df.empty:
                raise ValueError(
                    f"No data for operator={operator_id!r}, "
                    f"component={component!r}."
                )
        comp_label = component if component is not None else "pooled"
        return self._to_dataset(df, operator_id, comp_label)

    def load_all_operators(
        self,
        operators: Optional[list[str]] = None,
    ) -> dict[str, SurvivalDataset]:
        """Load pooled (all-component) datasets for each operator.

        Returns
        -------
        dict mapping operator_id → SurvivalDataset
        """
        target = operators or list(self._OPERATOR_FILES.keys())
        result: dict[str, SurvivalDataset] = {}
        for op in target:
            result[op] = self.load_operator(op, component=None)
        return result

    def load_by_component(
        self,
        operators: Optional[list[str]] = None,
        components: Optional[list[str]] = None,
    ) -> dict[tuple[str, str], SurvivalDataset]:
        """Load one SurvivalDataset per (operator, component) pair.

        Returns
        -------
        dict mapping (operator_id, component) → SurvivalDataset
        """
        target_ops = operators or list(self._OPERATOR_FILES.keys())
        result: dict[tuple[str, str], SurvivalDataset] = {}

        for op in target_ops:
            df = self._read_operator(op)
            available = df[self._COMP_COL].unique().tolist()
            target_comps = components if components is not None else available

            for comp in target_comps:
                comp_df = df[df[self._COMP_COL] == comp]
                if comp_df.empty:
                    log.debug("No data: %s / %s — skipping", op, comp)
                    continue
                result[(op, comp)] = self._to_dataset(comp_df, op, comp)

        return result

    def load_fleet_pooled(
        self,
        operators: Optional[list[str]] = None,
    ) -> SurvivalDataset:
        """Load all operators and all components into one fleet-level dataset.

        Returns
        -------
        SurvivalDataset with operator_id="fleet", component="pooled"
        """
        target = operators or list(self._OPERATOR_FILES.keys())
        frames: list[pd.DataFrame] = []
        for op in target:
            frames.append(self._read_operator(op))

        combined = pd.concat(frames, ignore_index=True)
        return self._to_dataset(combined, operator_id="fleet", component="pooled")

    def discover_components(self, operator_id: str) -> list[str]:
        """Return the component types present in an operator's file."""
        df = self._read_operator(operator_id)
        return sorted(df[self._COMP_COL].unique().tolist())

    # ── Private ───────────────────────────────────────────────────────────

    def _read_operator(self, operator_id: str) -> pd.DataFrame:
        """Read the parquet file for one operator."""
        filename = self._OPERATOR_FILES.get(operator_id)
        if filename is None:
            raise ValueError(
                f"Unknown operator: {operator_id!r}.  "
                f"Known operators: {list(self._OPERATOR_FILES.keys())}."
            )
        path = self._data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Parquet file not found: {path}.  "
                f"Run prepare_survival_dataset.py first."
            )
        return pd.read_parquet(path)

    def _to_dataset(
        self,
        df: pd.DataFrame,
        operator_id: str,
        component: str,
    ) -> SurvivalDataset:
        """Convert a DataFrame slice to a SurvivalDataset."""
        time  = df[self._TIME_COL].to_numpy(dtype=np.float64)
        event = df[self._EVENT_COL].to_numpy(dtype=np.int8)

        name = f"{operator_id}_{component}"
        return SurvivalDataset(
            name=name,
            operator_id=operator_id,
            component=component,
            time=time,
            event=event,
            metadata={
                "source_file": self._OPERATOR_FILES.get(operator_id, "fleet"),
                "engine": config.ENGINE_NAME,
                "engine_version": config.ENGINE_VERSION,
            },
        )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  PIPELINE STAGES (private implementation)                               ║
# ║                                                                         ║
# ║  Each stage is a pure function: data in → data out.                   ║
# ║  No side effects.  No mutation.  No I/O.                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _validate(dataset: SurvivalDataset) -> ValidationResult:
    """Stage 1: Gate the dataset through pre-fit validation.

    Delegates entirely to validation.validate_dataset().
    The pipeline reads only the returned ValidationResult.

    Returns
    -------
    ValidationResult
        status ∈ {PASS, WARN, FAIL}.  FAIL means estimation is unsafe.
    """
    return validate_dataset(dataset)


def _run_scipy(
    dataset: SurvivalDataset,
    cfg: PipelineConfig,
) -> Optional[SolverResult]:
    """Stage 2: Run the SciPy L-BFGS-B solver.

    Returns
    -------
    SolverResult if cfg.run_scipy is True, else None.
    None is also returned if the solver raises an unexpected exception,
    which is logged at ERROR level.
    """
    if not cfg.run_scipy:
        return None
    try:
        solver = SciPySolver(dataset)
        result = solver.fit()
        log.info(
            "SciPy  %s/%s → β=%.4f η=%.1f ℓ=%.4f [%s] iters=%d",
            dataset.operator_id, dataset.component,
            result.beta, result.eta, result.log_likelihood,
            "CONV" if result.converged else "FAIL",
            result.iterations,
        )
        return result
    except Exception as exc:  # noqa: BLE001
        log.error(
            "SciPy failed for %s/%s: %s",
            dataset.operator_id, dataset.component, exc,
        )
        return None


def _run_newton(
    dataset: SurvivalDataset,
    cfg: PipelineConfig,
) -> Optional[SolverResult]:
    """Stage 3: Run the Newton–Raphson solver.

    Returns
    -------
    SolverResult if cfg.run_newton is True, else None.
    None if the solver raises an unexpected exception.
    """
    if not cfg.run_newton:
        return None
    try:
        solver = NewtonSolver()
        result = solver.fit(dataset)
        log.info(
            "Newton %s/%s → β=%.4f η=%.1f ℓ=%.4f [%s] iters=%d",
            dataset.operator_id, dataset.component,
            result.beta, result.eta, result.log_likelihood,
            "CONV" if result.converged else "FAIL",
            result.iterations,
        )
        return result
    except Exception as exc:  # noqa: BLE001
        log.error(
            "Newton failed for %s/%s: %s",
            dataset.operator_id, dataset.component, exc,
        )
        return None


def _compare(
    scipy_result: Optional[SolverResult],
    newton_result: Optional[SolverResult],
    cfg: PipelineConfig,
) -> Optional[AgreementResult]:
    """Stage 4: Cross-solver agreement check.

    Uses AgreementResult.from_solver_results() — pure model logic.
    This stage does NOT compute tolerances itself; it reads them from
    the model-layer classmethod which in turn reads config.

    Returns
    -------
    AgreementResult | None
        None if fewer than two converged solver results are available.
    """
    if not cfg.run_comparison:
        return None
    if scipy_result is None or newton_result is None:
        return None
    if not scipy_result.converged or not newton_result.converged:
        log.debug(
            "Agreement skipped: scipy_conv=%s newton_conv=%s",
            scipy_result.converged if scipy_result else "N/A",
            newton_result.converged if newton_result else "N/A",
        )
        return None
    agreement = AgreementResult.from_solver_results(scipy_result, newton_result)
    status = "PASS" if agreement.passed else "FAIL"
    log.info(
        "Agreement %s: Δβ=%.6f Δη=%.4f Δℓ=%.6f",
        status, agreement.beta_difference, agreement.eta_difference,
        agreement.ll_difference,
    )
    return agreement


def _diagnose(
    dataset: SurvivalDataset,
    primary_result: Optional[SolverResult],
    cfg: PipelineConfig,
) -> Optional[DiagnosticResult]:
    """Stage 6: Post-estimation diagnostics.

    Delegates ALL diagnostic computation to DiagnosticEngine.build_diagnostic_result().

    The pipeline NEVER computes AIC, BIC, CIs, KS, or AD directly.
    The pipeline NEVER imports scipy.stats.
    The pipeline NEVER constructs InformationCriteria, GoodnessOfFit, or
    ParameterEstimate dataclasses manually.

    Pipeline responsibility is ORCHESTRATION ONLY.

    Returns
    -------
    DiagnosticResult | None
        None if cfg.run_diagnostics is False or if primary_result did not converge.
    """
    if not cfg.run_diagnostics:
        return None

    # ── Unified diagnostic factory ────────────────────────────────────────
    # This single call handles AIC, BIC, CIs, KS, AD, all at once.
    # No pipeline logic needed beyond "call the engine".
    return DiagnosticEngine.build_diagnostic_result(dataset, primary_result)



def _select_primary(
    scipy_result: Optional[SolverResult],
    newton_result: Optional[SolverResult],
    cfg: PipelineConfig,
) -> tuple[Optional[SolverResult], SolverName]:
    """Determine which solver's result is the primary estimate.

    Priority order:
        1. Preferred solver (cfg.primary_solver) if it converged.
        2. The other solver if it converged.
        3. The preferred solver even if it did not converge
           (so the caller can inspect failure diagnostics).

    Returns
    -------
    (primary_result, primary_solver_name)
    """
    preferred_result = (
        scipy_result if cfg.primary_solver == SolverName.SCIPY
        else newton_result
    )
    fallback_result = (
        newton_result if cfg.primary_solver == SolverName.SCIPY
        else scipy_result
    )
    fallback_name = (
        SolverName.NEWTON if cfg.primary_solver == SolverName.SCIPY
        else SolverName.SCIPY
    )

    if preferred_result is not None and preferred_result.converged:
        return preferred_result, cfg.primary_solver
    if fallback_result is not None and fallback_result.converged:
        log.warning(
            "Primary solver (%s) did not converge; falling back to %s.",
            cfg.primary_solver.value, fallback_name.value,
        )
        return fallback_result, fallback_name
    # Neither converged — return preferred for failure inspection
    return preferred_result, cfg.primary_solver


def _build_fit_result(
    dataset: SurvivalDataset,
    validation: ValidationResult,
    scipy_result: Optional[SolverResult],
    newton_result: Optional[SolverResult],
    agreement: Optional[AgreementResult],
    diagnostics: Optional[DiagnosticResult],
    primary_solver: SolverName,
) -> FitResult:
    """Assemble a FitResult from all pipeline stage outputs."""
    return FitResult(
        dataset=dataset,
        validation=validation,
        scipy_result=scipy_result,
        newton_result=newton_result,
        agreement=agreement,
        diagnostics=diagnostics,
        primary_solver=primary_solver,
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  MLEPipeline — the main class                                           ║
# ║                                                                         ║
# ║  The pipeline owns the execution flow.  It delegates every domain-     ║
# ║  specific responsibility to the appropriate specialist module.         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class MLEPipeline:
    """Orchestrator for the Phase 5 Weibull MLE estimation pipeline.

    This class contains almost no mathematics.  Its job is:

        1.  Load survival datasets from parquet files.
        2.  Gate each dataset through validation.
        3.  Run SciPy and Newton solvers.
        4.  Compare solver results.
        5.  Compute post-estimation diagnostics.
        6.  Assemble FitResult and ManifestEntry objects.
        7.  Return a PipelineSummary.

    Parameters
    ----------
    cfg : PipelineConfig
        Full configuration for this pipeline run.  Defaults to a
        PipelineConfig() with sensible defaults if not supplied.

    Examples
    --------
    >>> pipeline = MLEPipeline()
    >>> summary = pipeline.run()
    >>> print(f"Processed {summary.n_components} components, "
    ...       f"{summary.n_success} successful.")

    >>> # Fine-grained control:
    >>> datasets = pipeline.load_datasets()
    >>> for name, ds in datasets.items():
    ...     result = pipeline.fit_one(ds)
    ...     print(result)
    """

    def __init__(self, cfg: Optional[PipelineConfig] = None) -> None:
        self._cfg = cfg or PipelineConfig()
        self._loader = _DatasetLoader(self._cfg.data_dir)

        # Initialize repository cache once at startup (not on every manifest save)
        from . import manifest as manifest_module
        manifest_module.initialize_repository_cache()

        if self._cfg.verbose:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            )

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC : Data loading
    # ─────────────────────────────────────────────────────────────────────

    def load_datasets(self) -> dict[str, SurvivalDataset]:
        """Load all configured survival datasets.

        The exact set depends on PipelineConfig:
            fit_by_component=False  → one pooled dataset per operator
            fit_by_component=True   → one dataset per (operator, component)
            pooled=True             → additionally a fleet-level dataset

        Returns
        -------
        dict[str, SurvivalDataset]
            Keys are human-readable labels (e.g., "Operator_A",
            "Operator_A/Bearing", "fleet/pooled").
        """
        cfg = self._cfg
        result: dict[str, SurvivalDataset] = {}

        if cfg.fit_by_component:
            comp_map = self._loader.load_by_component(
                operators=cfg.operators,
                components=cfg.components,
            )
            for (op, comp), ds in comp_map.items():
                result[f"{op}/{comp}"] = ds
        else:
            op_map = self._loader.load_all_operators(operators=cfg.operators)
            for op, ds in op_map.items():
                result[op] = ds

        if cfg.pooled:
            fleet_ds = self._loader.load_fleet_pooled(operators=cfg.operators)
            result["fleet/pooled"] = fleet_ds

        log.info("Loaded %d dataset(s).", len(result))
        for label, ds in result.items():
            log.info("  %-30s  n=%d  r=%d  censoring=%.1f%%",
                     label, ds.n, ds.r, ds.censoring_fraction * 100)
        return result

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC : Single-dataset fit
    # ─────────────────────────────────────────────────────────────────────

    def fit_one(self, dataset: SurvivalDataset) -> FitResult:
        """Run the full pipeline for a single SurvivalDataset.

        This method is the core unit of work.  Every stage is isolated
        into its own private function.  The pipeline itself contains
        no domain logic — it only orchestrates.

        Execution flow:

            _validate()  →  _run_scipy()  →  _run_newton()
                →  _compare()  →  _diagnose()  →  _build_fit_result()

        Parameters
        ----------
        dataset : SurvivalDataset
            Must have been constructed by load_datasets() or built
            manually for unit tests.

        Returns
        -------
        FitResult
            Complete result including validation, solver outputs,
            agreement, and diagnostics.

        Notes
        -----
        If validation returns FAIL, the solver stages are skipped and
        a FitResult with None solver results is returned.
        """
        log.info(
            "══ Fitting %s/%s  (n=%d, r=%d) ══",
            dataset.operator_id, dataset.component, dataset.n, dataset.r,
        )

        # ── Stage 1: Validation ───────────────────────────────────────────
        validation = _validate(dataset)
        log.info(
            "Validation: %s  (warnings=%d, errors=%d)",
            validation.status.value,
            len(validation.warnings),
            len(validation.errors),
        )

        if validation.status == ValidationStatus.FAIL:
            log.warning(
                "Validation FAIL for %s/%s — skipping estimation.",
                dataset.operator_id, dataset.component,
            )
            return _build_fit_result(
                dataset=dataset,
                validation=validation,
                scipy_result=None,
                newton_result=None,
                agreement=None,
                diagnostics=None,
                primary_solver=self._cfg.primary_solver,
            )

        # ── Stage 2: SciPy solver ─────────────────────────────────────────
        scipy_result = _run_scipy(dataset, self._cfg)

        # ── Stage 3: Newton solver ────────────────────────────────────────
        newton_result = _run_newton(dataset, self._cfg)

        # ── Stage 4: Primary solver selection ─────────────────────────────
        primary_result, primary_solver_name = _select_primary(
            scipy_result, newton_result, self._cfg,
        )

        # ── Stage 5: Agreement check ──────────────────────────────────────
        agreement = _compare(scipy_result, newton_result, self._cfg)

        # ── Stage 6: Diagnostics ──────────────────────────────────────────
        diagnostics = (
            _diagnose(dataset, primary_result, self._cfg)
            if primary_result is not None
            else None
        )

        # ── Stage 7: Assemble FitResult ───────────────────────────────────
        fit = _build_fit_result(
            dataset=dataset,
            validation=validation,
            scipy_result=scipy_result,
            newton_result=newton_result,
            agreement=agreement,
            diagnostics=diagnostics,
            primary_solver=primary_solver_name,
        )

        self._log_fit_summary(fit)
        return fit

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC : Multi-dataset fit
    # ─────────────────────────────────────────────────────────────────────

    def fit_all(
        self,
        datasets: Optional[dict[str, SurvivalDataset]] = None,
    ) -> list[FitResult]:
        """Run fit_one() on every dataset in the collection.

        Parameters
        ----------
        datasets : dict[str, SurvivalDataset] | None
            If None, calls load_datasets() first.

        Returns
        -------
        list[FitResult]
            One FitResult per dataset, in load order.
        """
        if datasets is None:
            datasets = self.load_datasets()

        results: list[FitResult] = []
        n = len(datasets)

        for i, (label, ds) in enumerate(datasets.items(), start=1):
            log.info("─── Dataset %d/%d : %s ───", i, n, label)
            try:
                fit = self.fit_one(ds)
                results.append(fit)
            except Exception as exc:  # noqa: BLE001
                log.error("Unexpected error fitting %s: %s", label, exc)
                if self._cfg.fail_fast:
                    raise

        return results

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC : Operator / component / pooled convenience methods
    # ─────────────────────────────────────────────────────────────────────

    def fit_operator(self, operator_id: str) -> FitResult:
        """Fit a pooled (all-component) dataset for one operator.

        Parameters
        ----------
        operator_id : str
            E.g., "Operator_A".

        Returns
        -------
        FitResult
        """
        ds = self._loader.load_operator(operator_id, component=None)
        return self.fit_one(ds)

    def fit_component(self, operator_id: str, component: str) -> FitResult:
        """Fit one (operator, component) pair.

        Parameters
        ----------
        operator_id : str
        component : str
            E.g., "Gearbox".

        Returns
        -------
        FitResult
        """
        ds = self._loader.load_operator(operator_id, component=component)
        return self.fit_one(ds)

    def fit_pooled(self) -> FitResult:
        """Fit a fleet-level pooled dataset (all operators, all components).

        Returns
        -------
        FitResult
        """
        ds = self._loader.load_fleet_pooled(operators=self._cfg.operators)
        return self.fit_one(ds)

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC : Manifest construction
    # ─────────────────────────────────────────────────────────────────────

    def build_manifest(
        self,
        fit_results: list[FitResult],
    ) -> list[ManifestEntry]:
        """Construct ManifestEntry objects from a list of FitResults.

        Parameters
        ----------
        fit_results : list[FitResult]
            Output of fit_all().

        Returns
        -------
        list[ManifestEntry]
            One entry per successfully converged fit.
        """
        entries: list[ManifestEntry] = []
        for fit in fit_results:
            if not fit.converged:
                log.debug(
                    "Skipping manifest entry for %s/%s (did not converge).",
                    fit.operator, fit.component,
                )
                continue
            try:
                entry = ManifestEntry.from_fit_result(fit)
                entries.append(entry)
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Failed to build ManifestEntry for %s/%s: %s",
                    fit.operator, fit.component, exc,
                )
        log.info("Built %d manifest entries.", len(entries))
        return entries

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC : Main run() — top-level entry point
    # ─────────────────────────────────────────────────────────────────────

    def run(self) -> PipelineSummary:
        """Execute the complete MLE pipeline and return a PipelineSummary.

        This is the canonical entry point for automated runs.

        Execution:
            1.  Load all datasets (per PipelineConfig).
            2.  Fit each dataset: validate → solve → diagnose.
            3.  Build manifest entries for converged fits.
            4.  Compute aggregate statistics.
            5.  Return PipelineSummary.

        Returns
        -------
        PipelineSummary
            Aggregate pipeline statistics plus the full list of
            FitResult and ManifestEntry objects.
        """
        pipeline_start = time.perf_counter()
        log.info(
            "════ %s  v%s  ════  Starting pipeline run",
            config.ENGINE_NAME, config.ENGINE_VERSION,
        )

        # ── Step 1: Load ──────────────────────────────────────────────────
        datasets = self.load_datasets()

        # ── Step 2: Fit all ───────────────────────────────────────────────
        fit_results = self.fit_all(datasets)

        # ── Step 3: Manifest ──────────────────────────────────────────────
        manifest_entries = self.build_manifest(fit_results)

        # ── Step 4: Aggregate statistics ─────────────────────────────────
        elapsed = time.perf_counter() - pipeline_start
        summary = self._build_summary(fit_results, manifest_entries, elapsed)

        log.info(
            "════ Pipeline complete  %.2fs | %d/%d success  ════",
            elapsed, summary.n_success, summary.n_components,
        )

        return summary

    # ─────────────────────────────────────────────────────────────────────
    # PRIVATE : Summary assembly
    # ─────────────────────────────────────────────────────────────────────

    def _build_summary(
        self,
        fit_results: list[FitResult],
        manifest_entries: list[ManifestEntry],
        elapsed: float,
    ) -> PipelineSummary:
        """Compute aggregate pipeline statistics."""
        n_success  = sum(1 for f in fit_results if f.converged)
        n_failed   = sum(1 for f in fit_results if not f.converged)
        n_warnings = sum(
            1 for f in fit_results
            if f.converged and f.agreement is not None and not f.agreement.passed
        )

        # Count distinct operators from loaded datasets
        operators_seen: set[str] = {f.operator for f in fit_results}

        return PipelineSummary(
            n_datasets=len(fit_results),
            n_components=len(fit_results),
            n_operators=len(operators_seen),
            total_runtime_seconds=elapsed,
            n_success=n_success,
            n_failed=n_failed,
            n_warnings=n_warnings,
            fit_results=fit_results,
            manifest_entries=manifest_entries,
            engine_name=config.ENGINE_NAME,
            engine_version=config.ENGINE_VERSION,
        )

    # ─────────────────────────────────────────────────────────────────────
    # PRIVATE : Logging helpers
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _log_fit_summary(fit: FitResult) -> None:
        """Emit a structured one-line summary for a completed FitResult."""
        if fit.beta is None:
            log.warning(
                "  %-30s  FAILED (no converged result)",
                f"{fit.operator}/{fit.component}",
            )
            return

        agree_str = ""
        if fit.agreement is not None:
            agree_str = f"  agree={'PASS' if fit.agreement.passed else 'FAIL'}"

        aic_str = ""
        if fit.diagnostics is not None:
            aic_str = f"  AIC={fit.diagnostics.aic:.2f}"

        ci_str = ""
        if (
            fit.diagnostics is not None
            and fit.diagnostics.estimate.ci_beta is not None
        ):
            lo, hi = fit.diagnostics.estimate.ci_beta
            ci_str = f"  CI_β=[{lo:.4f}, {hi:.4f}]"

        log.info(
            "  %-30s  β=%.4f  η=%.2f  ℓ=%.4f%s%s%s",
            f"{fit.operator}/{fit.component}",
            fit.beta,
            fit.eta,
            fit.primary_result.log_likelihood if fit.primary_result else float("nan"),
            agree_str,
            aic_str,
            ci_str,
        )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  CONVENIENCE FUNCTIONS                                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def run_pipeline(cfg: Optional[PipelineConfig] = None) -> PipelineSummary:
    """One-liner: create an MLEPipeline and run it.

    Parameters
    ----------
    cfg : PipelineConfig | None
        Pipeline configuration.  Uses defaults if None.

    Returns
    -------
    PipelineSummary
        Complete results with FitResults, ManifestEntries, and stats.

    Examples
    --------
    >>> summary = run_pipeline()
    >>> for fit in summary.fit_results:
    ...     print(fit)

    >>> # Custom config:
    >>> cfg = PipelineConfig(run_newton=False, verbose=False)
    >>> summary = run_pipeline(cfg)
    """
    pipeline = MLEPipeline(cfg)
    return pipeline.run()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  CLI ENTRY POINT                                                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _parse_cli_args() -> PipelineConfig:
    """Parse command-line arguments into a PipelineConfig."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="mle_pipeline",
        description=(
            "VRATA / GUHYA — Phase 5 Weibull MLE Estimation Pipeline.\n"
            "Runs validation, SciPy, Newton, agreement check, and diagnostics "
            "for all configured operators and components."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PipelineConfig().data_dir,
        help="Directory containing operator_*_survival.parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PipelineConfig().output_dir,
        help="Output directory for manifest files.",
    )
    parser.add_argument(
        "--no-scipy",
        action="store_true",
        help="Disable the SciPy L-BFGS-B solver.",
    )
    parser.add_argument(
        "--no-newton",
        action="store_true",
        help="Disable the Newton–Raphson solver.",
    )
    parser.add_argument(
        "--by-component",
        action="store_true",
        help="Fit each (operator, component) pair separately.",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Also fit a fleet-level pooled dataset.",
    )
    parser.add_argument(
        "--operators",
        nargs="+",
        default=None,
        metavar="OP",
        help="Whitelist of operator IDs to process.",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        default=None,
        metavar="COMP",
        help="Whitelist of component types to process.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress INFO-level output.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise on the first solver failure instead of continuing.",
    )

    args = parser.parse_args()

    return PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        run_scipy=not args.no_scipy,
        run_newton=not args.no_newton,
        fit_by_component=args.by_component,
        pooled=args.pooled,
        operators=args.operators,
        components=args.components,
        verbose=not args.quiet,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    cfg = _parse_cli_args()
    summary = run_pipeline(cfg)

    # Print a structured summary table to stdout
    print()
    print(f"{'─'*70}")
    print(f"  {config.ENGINE_NAME} v{config.ENGINE_VERSION} — Pipeline Summary")
    print(f"{'─'*70}")
    print(f"  Datasets   : {summary.n_datasets}")
    print(f"  Operators  : {summary.n_operators}")
    print(f"  Success    : {summary.n_success}/{summary.n_components}")
    print(f"  Warnings   : {summary.n_warnings}")
    print(f"  Failed     : {summary.n_failed}")
    print(f"  Runtime    : {summary.total_runtime_seconds:.2f}s")
    print(f"  Rate       : {summary.success_rate:.1%}")
    print(f"{'─'*70}")
    print()

    if summary.fit_results:
        print(f"  {'Operator/Component':<30}  {'β':>8}  {'η':>10}  {'ℓ':>12}  AIC")
        print(f"  {'─'*28:<30}  {'─'*8}  {'─'*10}  {'─'*12}  {'─'*8}")
        for fit in summary.fit_results:
            if fit.beta is None:
                row_beta = "  (failed)"
                row_eta  = ""
                row_ll   = ""
                row_aic  = ""
            else:
                row_beta = f"{fit.beta:>8.4f}"
                row_eta  = f"{fit.eta:>10.2f}"
                ll = fit.primary_result.log_likelihood if fit.primary_result else float("nan")
                row_ll   = f"{ll:>12.4f}"
                row_aic  = (
                    f"{fit.diagnostics.aic:>8.2f}"
                    if fit.diagnostics is not None
                    else "      N/A"
                )
            print(
                f"  {fit.operator+'/'+fit.component:<30}  "
                f"{row_beta}  {row_eta}  {row_ll}  {row_aic}"
            )
    print()
