#!/usr/bin/env python3
"""
run_phase5.py
=============


Philosophy
----------
This file is the ONLY place a human or a CI runner types
``python run_phase5.py``.  It is an orchestration entry point, not a
library.  Every domain computation it touches was already performed
by ``reliability_estimation.estimation`` — this script loads a config,
runs the pipeline, and saves what the pipeline already produced.

What this script does
----------------------
    configure_logging()
        │
        ▼
    build_pipeline_config(cli_args)   → PipelineConfig
        │
        ▼
    MLEPipeline(cfg).run()            → PipelineSummary
        │
        ▼
    save_manifest(...)                → ground_truth_manifest.json (+ .sha256)
    export_fit_results(...)           → fit_results.parquet
    export_pipeline_summary(...)      → pipeline_summary.json
    export_agreement_report(...)      → agreement_report.json
    export_run_metadata(...)          → run_metadata.json
        │
        ▼
    print_execution_summary(...)
        │
        ▼
    return exit code (0 = clean, 1 = failures / validation problems)

What this script NEVER contains
--------------------------------
    ✗  Weibull likelihood, gradient, or Hessian code      → likelihood.py / derivatives.py
    ✗  Newton–Raphson iteration                            → newton_solver.py
    ✗  SciPy L-BFGS-B optimisation                         → scipy_solver.py
    ✗  Dataset admissibility / validation rules            → validation.py
    ✗  AIC/BIC, KS/AD, confidence-interval computation     → diagnostics.py
    ✗  Cross-solver agreement computation                  → models.AgreementResult
    ✗  Manifest schema validation or JSON serialisation    → manifest.py
    ✗  RAMS / reliability calculations

Everything below this line is I/O, argument parsing, and reshaping
data the pipeline already computed into on-disk artefacts. Nothing
here computes a statistic that didn't already exist on a FitResult,
PipelineSummary, or AgreementResult object.

Note on ``fit_results.parquet`` / ``pipeline_summary.json`` /
``agreement_report.json``
--------------------------------------------------------------
These three exporters are deliberately thin (flatten-and-write only).
``manifest.py`` and ``models.py`` already own the actual computation
and the richer serialisation formats (``ManifestEntry.to_dict()``,
``PipelineSummary.summary_dict()``, ``AgreementResult.summary_dict()``).
As the project's ``report.py`` module (listed in the package's own
module index but not yet implemented) comes online, these three
functions should be moved there verbatim — they don't belong in a
long-term sense in the CLI entry point, only for now because there is
nowhere else for them to live yet.

Usage
-----
    python run_phase5.py
    python run_phase5.py --component
    python run_phase5.py --operator Operator_A
    python run_phase5.py --operator Operator_A Operator_B
    python run_phase5.py --solver scipy
    python run_phase5.py --solver newton
    python run_phase5.py --output custom_directory
    python run_phase5.py --quiet
    python run_phase5.py --fail-fast


"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# ══════════════════════════════════════════════════════════════════════════
# FIX IMPORT PATH: Allow script to run from any directory (CI/Docker/HPC)
# ══════════════════════════════════════════════════════════════════════════
# Add parent directories to sys.path so that reliability_estimation package
# can be imported regardless of where the script is invoked from.
_script_dir = Path(__file__).resolve().parent  # reliability_estimation/estimation
_pkg_dir = _script_dir.parent.parent  # The VRATA root directory
if str(_pkg_dir) not in sys.path:
    sys.path.insert(0, str(_pkg_dir))

import numpy as np
import pandas as pd

from reliability_estimation.estimation import config
from reliability_estimation.estimation.manifest import (
    ManifestValidationError,
    save_manifest,
)
from reliability_estimation.estimation.mle_pipeline import MLEPipeline, PipelineConfig
from reliability_estimation.estimation.models import FitResult, PipelineSummary, SolverName

log = logging.getLogger("run_phase5")


# ══════════════════════════════════════════════════════════════════════════
# OUTPUT FILENAMES — single source of truth for this script's artefacts
# ══════════════════════════════════════════════════════════════════════════

LOG_FILENAME = "phase5_execution.log"
FIT_RESULTS_FILENAME = "fit_results.parquet"
PIPELINE_SUMMARY_FILENAME = "pipeline_summary.json"
AGREEMENT_REPORT_FILENAME = "agreement_report.json"
RUN_METADATA_FILENAME = "run_metadata.json"
EXECUTION_FILENAME = "execution.json"  # NEW: fingerprint verification


# ══════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════

def configure_logging(output_dir: Path, quiet: bool) -> Path:
    """Configure root logging: always to file, optionally to console.

    Uses ``force=True`` so this call wins even though
    ``MLEPipeline.__init__`` also calls ``logging.basicConfig`` — the
    first ``basicConfig`` call in a process normally sticks, so without
    ``force=True`` the pipeline's own call would silently override
    whatever we set up here if it ran first.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / LOG_FILENAME

    handlers: list[logging.Handler] = [
        logging.FileHandler(log_path, mode="w", encoding="utf-8")
    ]
    if not quiet:
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    log.info("Logging configured -> %s", log_path)
    return log_path


# ══════════════════════════════════════════════════════════════════════════
# RUN IDENTIFICATION & HASHING (NEW - Priority 2 & 3)
# ══════════════════════════════════════════════════════════════════════════

def generate_run_id() -> str:
    """Generate a unique execution identifier.
    
    Format: YYYYMMDD_HHMMSS_RANDOM
    Example: 20260710_223155_4F9A3B
    
    Benefits:
    - Deterministic prefix (timestamp) for chronological sorting
    - Random suffix ensures uniqueness even for concurrent runs
    - Used to correlate all output files to a single execution
    """
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    random_suffix = uuid.uuid4().hex[:6].upper()
    return f"{timestamp}_{random_suffix}"


def compute_file_hash(file_path: Path, algorithm: str = "sha256") -> str:
    """Compute hash of a file for integrity verification."""
    hasher = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dict_hash(data: dict[str, Any], algorithm: str = "sha256") -> str:
    """Compute hash of a dictionary (JSON-serialized with sort_keys)."""
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"))
    hasher = hashlib.new(algorithm)
    hasher.update(serialized.encode())
    return hasher.hexdigest()




# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════

def parse_cli_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the Phase 5 entry point."""
    parser = argparse.ArgumentParser(
        prog="run_phase5",
        description=(
            "GUHYA / VRATA - Phase 5 Weibull MLE estimation engine.\n"
            "Loads survival datasets, runs the dual-solver (SciPy + Newton) "
            "estimation pipeline, and exports the full artefact set: "
            "ground_truth_manifest.json, fit_results.parquet, "
            "pipeline_summary.json, agreement_report.json, "
            "phase5_execution.log, and run_metadata.json."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing operator_*_survival.parquet files. "
             "Defaults to the built-in PipelineConfig path.",
    )
    parser.add_argument(
        "--output", "--output-dir",
        dest="output_dir",
        type=Path,
        default=None,
        help="Directory to write all Phase 5 artefacts. "
             "Defaults to the built-in PipelineConfig path.",
    )
    parser.add_argument(
        "--component",
        dest="fit_by_component",
        action="store_true",
        help="Fit each (operator, component) pair separately, instead of "
             "pooling all components per operator.",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Additionally fit one fleet-level dataset pooling every "
             "operator and component together.",
    )
    parser.add_argument(
        "--operator",
        dest="operators",
        nargs="+",
        default=None,
        metavar="OP",
        help="Restrict the run to one or more operator IDs "
             "(e.g. --operator Operator_A).",
    )
    parser.add_argument(
        "--components",
        dest="components",
        nargs="+",
        default=None,
        metavar="COMP",
        help="Restrict the run to one or more component types "
             "(e.g. --components Gearbox Bearing).",
    )
    parser.add_argument(
        "--solver",
        choices=["scipy", "newton", "both"],
        default="both",
        help="Which solver(s) to run. 'both' (default) runs SciPy and "
             "Newton and cross-checks agreement between them; 'scipy' or "
             "'newton' runs only that solver (agreement is skipped).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress console log output. The log file is always written.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately on the first solver/pipeline failure "
             "instead of collecting failures and continuing.",
    )

    return parser.parse_args(argv)


def build_pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    """Translate parsed CLI arguments into a PipelineConfig.

    No pipeline behaviour is decided here beyond what PipelineConfig
    already exposes — this function only maps flags to fields.
    """
    run_scipy = args.solver in ("scipy", "both")
    run_newton = args.solver in ("newton", "both")
    primary_solver = SolverName.NEWTON if args.solver == "newton" else SolverName.SCIPY

    kwargs: dict[str, Any] = dict(
        run_scipy=run_scipy,
        run_newton=run_newton,
        primary_solver=primary_solver,
        fit_by_component=args.fit_by_component,
        pooled=args.pooled,
        operators=args.operators,
        components=args.components,
        verbose=not args.quiet,
        fail_fast=args.fail_fast,
    )
    if args.data_dir is not None:
        kwargs["data_dir"] = args.data_dir
    if args.output_dir is not None:
        kwargs["output_dir"] = args.output_dir

    return PipelineConfig(**kwargs)


# ══════════════════════════════════════════════════════════════════════════
# EXPORT: fit_results.parquet
# ══════════════════════════════════════════════════════════════════════════

def _fit_result_to_row(fit: FitResult) -> dict[str, Any]:
    """Flatten one FitResult into a single tabular row.

    Every value here was already computed upstream (validation.py,
    scipy_solver.py / newton_solver.py, diagnostics.py, models.py).
    This function performs no estimation and no statistics — it only
    reshapes existing dataclass fields into parquet-friendly scalar
    columns for tabular analysis (e.g. quick pandas filtering, plotting
    in Person 4's evaluation notebooks).
    """
    estimate = fit.estimate
    diagnostics = fit.diagnostics
    agreement = fit.agreement
    primary = fit.primary_result

    se_beta = se_eta = None
    if estimate is not None and estimate.standard_errors is not None:
        se_beta, se_eta = estimate.standard_errors

    ci_beta_lo = ci_beta_hi = None
    if estimate is not None and estimate.ci_beta is not None:
        ci_beta_lo, ci_beta_hi = estimate.ci_beta

    ci_eta_lo = ci_eta_hi = None
    if estimate is not None and estimate.ci_eta is not None:
        ci_eta_lo, ci_eta_hi = estimate.ci_eta

    return {
        "operator": fit.operator,
        "component": fit.component,
        "primary_solver": fit.primary_solver.value,
        "converged": fit.converged,
        "beta": fit.beta,
        "eta": fit.eta,
        "se_beta": se_beta,
        "se_eta": se_eta,
        "ci_beta_lo": ci_beta_lo,
        "ci_beta_hi": ci_beta_hi,
        "ci_eta_lo": ci_eta_lo,
        "ci_eta_hi": ci_eta_hi,
        "log_likelihood": primary.log_likelihood if primary is not None else None,
        "aic": diagnostics.aic if diagnostics is not None else None,
        "bic": diagnostics.bic if diagnostics is not None else None,
        "ks_passed": diagnostics.ks_passed if diagnostics is not None else None,
        "agreement_passed": agreement.passed if agreement is not None else None,
        "n_observations": fit.dataset.n,
        "n_failures": fit.dataset.r,
        "censoring_fraction": fit.dataset.censoring_fraction,
        "validation_status": fit.validation.status.value,
    }


def export_fit_results(summary: PipelineSummary, output_dir: Path) -> Path:
    """Write one row per fitted (operator, component) to fit_results.parquet."""
    rows = [_fit_result_to_row(fit) for fit in summary.fit_results]
    df = pd.DataFrame(rows)

    out_path = output_dir / FIT_RESULTS_FILENAME
    df.to_parquet(out_path, index=False)
    log.info("Fit results written -> %s (%d rows)", out_path, len(df))
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# EXPORT: pipeline_summary.json
# ══════════════════════════════════════════════════════════════════════════

def export_pipeline_summary(summary: PipelineSummary, output_dir: Path) -> Path:
    """Dump PipelineSummary.summary_dict() — already computed — to disk."""
    out_path = output_dir / PIPELINE_SUMMARY_FILENAME
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary.summary_dict(), f, indent=2)
    log.info("Pipeline summary written -> %s", out_path)
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# EXPORT: agreement_report.json
# ══════════════════════════════════════════════════════════════════════════

def _ensure_json_serializable(obj: Any) -> Any:
    """Recursively convert numpy types to Python types for JSON serialization.
    
    Handles numpy booleans, integers, floats, and nested structures.
    """
    import numpy as np
    
    if isinstance(obj, dict):
        return {k: _ensure_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_ensure_json_serializable(item) for item in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    else:
        return obj


def export_agreement_report(
    summary: PipelineSummary,
    cfg: PipelineConfig,
    output_dir: Path,
) -> Path:
    """Aggregate every FitResult.agreement into a single report.

    Only collects and counts numbers AgreementResult already computed
    (models.AgreementResult.from_solver_results, invoked inside
    mle_pipeline._compare). This function performs no new agreement
    computation — it is a presentation layer over existing results.
    """
    entries: list[dict[str, Any]] = []
    n_checked = 0
    n_passed = 0

    for fit in summary.fit_results:
        if fit.agreement is None:
            continue
        n_checked += 1
        if fit.agreement.passed:
            n_passed += 1
        entries.append({
            "operator": fit.operator,
            "component": fit.component,
            **fit.agreement.summary_dict(),
        })

    report = {
        "agreement_tolerance": cfg.effective_agreement_tolerance,
        "n_pairs_checked": n_checked,
        "n_pairs_passed": n_passed,
        "pass_rate": round(n_passed / n_checked, 4) if n_checked else None,
        "entries": entries,
    }

    # Ensure all values are JSON-serializable (convert numpy types to Python types)
    report = _ensure_json_serializable(report)

    out_path = output_dir / AGREEMENT_REPORT_FILENAME
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info(
        "Agreement report written -> %s (%d/%d passed)",
        out_path, n_passed, n_checked,
    )
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# EXPORT: run_metadata.json
# ══════════════════════════════════════════════════════════════════════════

def _cfg_to_serializable(cfg: PipelineConfig) -> dict[str, Any]:
    """Convert PipelineConfig to JSON-friendly types (Path -> str, Enum -> value)."""
    return {
        "data_dir": str(cfg.data_dir),
        "output_dir": str(cfg.output_dir),
        "run_scipy": cfg.run_scipy,
        "run_newton": cfg.run_newton,
        "primary_solver": cfg.primary_solver.value,
        "fit_by_component": cfg.fit_by_component,
        "pooled": cfg.pooled,
        "run_diagnostics": cfg.run_diagnostics,
        "run_comparison": cfg.run_comparison,
        "agreement_tolerance": cfg.effective_agreement_tolerance,
        "operators": cfg.operators,
        "components": cfg.components,
        "verbose": cfg.verbose,
        "fail_fast": cfg.fail_fast,
    }


def export_run_metadata(
    cfg: PipelineConfig,
    args: argparse.Namespace,
    elapsed_seconds: float,
    output_dir: Path,
) -> Path:
    """Record how this run was invoked, for reproducibility."""
    cli_args = dict(vars(args))
    for key, value in cli_args.items():
        if isinstance(value, Path):
            cli_args[key] = str(value)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "engine_name": config.ENGINE_NAME,
        "engine_version": config.ENGINE_VERSION,
        "cli_args": cli_args,
        "resolved_config": _cfg_to_serializable(cfg),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
        },
        "wall_clock_seconds": round(elapsed_seconds, 3),
    }

    out_path = output_dir / RUN_METADATA_FILENAME
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    log.info("Run metadata written -> %s", out_path)
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# EXPORT: execution.json (NEW - Priority 3: Fingerprint Verification)
# ══════════════════════════════════════════════════════════════════════════

def export_execution_metadata(
    run_id: str,
    output_dir: Path,
    manifest_path: Optional[Path] = None,
) -> Path:
    """Write execution fingerprints for dataset/output verification.
    
    This JSON file contains hashes of all major outputs and the configuration,
    allowing verification that all files were generated in the same execution
    run. Useful for:
    - Paper reproducibility (cross-check all outputs belong together)
    - CI/Docker/HPC job verification
    - Detecting partial/corrupted runs
    
    Structure:
    {
        "run_id": "20260710_223155_4F9A3B",
        "timestamp_utc": "2026-07-10T22:31:55.123456+00:00",
        "manifest_hash": "abc123...",
        "fit_results_hash": "def456...",
        "pipeline_summary_hash": "ghi789...",
        "agreement_report_hash": "jkl012...",
        "run_metadata_hash": "mno345..."
    }
    """
    hashes = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    
    # Hash each exported file if it exists
    expected_files = {
        "manifest_hash": "ground_truth_manifest.json",
        "fit_results_hash": FIT_RESULTS_FILENAME,
        "pipeline_summary_hash": PIPELINE_SUMMARY_FILENAME,
        "agreement_report_hash": AGREEMENT_REPORT_FILENAME,
        "run_metadata_hash": RUN_METADATA_FILENAME,
    }
    
    for hash_key, filename in expected_files.items():
        file_path = output_dir / filename
        if file_path.exists():
            try:
                hashes[hash_key] = compute_file_hash(file_path)
            except Exception as e:
                log.warning("Could not hash %s: %s", file_path, e)
                hashes[hash_key] = None
        else:
            hashes[hash_key] = None
    
    out_path = output_dir / EXECUTION_FILENAME
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2, sort_keys=True)
    
    log.info("Execution metadata written -> %s (run_id=%s)", out_path, run_id)
    return out_path


# ══════════════════════════════════════════════════════════════════════════
# CONSOLIDATED EXPORT (NEW - Priority 1: Single Entry Point)
# ══════════════════════════════════════════════════════════════════════════

def export_all(
    summary: PipelineSummary,
    cfg: PipelineConfig,
    args: argparse.Namespace,
    elapsed_seconds: float,
    output_dir: Path,
) -> dict[str, Path]:
    """CONSOLIDATED EXPORT: All output files in one call.
    
    This function replaces the following separate calls:
        - save_manifest(...)
        - export_fit_results(...)
        - export_pipeline_summary(...)
        - export_agreement_report(...)
        - export_run_metadata(...)
    
    Benefits:
    - Single entry point for all exports (follows SRP)
    - Generates run_id once and embeds it in outputs
    - Creates execution.json for fingerprint verification
    - Simplifies CLI orchestration logic
    
    Returns
    -------
    dict[str, Path]
        Maps output type to file path:
        {
            "manifest": Path,
            "fit_results": Path,
            "pipeline_summary": Path,
            "agreement_report": Path,
            "run_metadata": Path,
            "execution": Path,
        }
    """
    run_id = generate_run_id()
    log.info("Generated execution run_id: %s", run_id)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    
    # ── Manifest: entirely delegated to manifest.py ────────────────────────
    if summary.manifest_entries:
        try:
            manifest_path = save_manifest(
                summary.manifest_entries,
                output_dir=output_dir,
                dataset_name=config.EXPERIMENT_NAME,
            )
            paths["manifest"] = manifest_path
            log.info("Ground-truth manifest written -> %s (run_id=%s)", manifest_path, run_id)
        except ManifestValidationError:
            log.exception("Manifest validation failed.")
            paths["manifest"] = None
    else:
        log.warning(
            "No converged fits produced manifest entries — "
            "skipping ground_truth_manifest.json."
        )
        paths["manifest"] = None
    
    # ── Remaining artefacts: thin serialisation of already-computed data ──
    paths["fit_results"] = export_fit_results(summary, output_dir)
    paths["pipeline_summary"] = export_pipeline_summary(summary, output_dir)
    paths["agreement_report"] = export_agreement_report(summary, cfg, output_dir)
    paths["run_metadata"] = export_run_metadata(cfg, args, elapsed_seconds, output_dir)
    
    # ── NEW: Execution fingerprints for verification ──────────────────────
    paths["execution"] = export_execution_metadata(
        run_id,
        output_dir,
        manifest_path=paths.get("manifest"),
    )
    
    log.info("All exports complete — run_id=%s", run_id)
    return paths

def print_execution_summary(summary: PipelineSummary) -> None:
    """Print a concise, human-readable summary table to stdout."""
    print()
    print(f"{'─' * 70}")
    print(f"  {summary.engine_name} v{summary.engine_version} — Phase 5 Summary")
    print(f"{'─' * 70}")
    print(f"  Datasets   : {summary.n_datasets}")
    print(f"  Operators  : {summary.n_operators}")
    print(f"  Success    : {summary.n_success}/{summary.n_components}")
    print(f"  Warnings   : {summary.n_warnings}")
    print(f"  Failed     : {summary.n_failed}")
    print(f"  Runtime    : {summary.total_runtime_seconds:.2f}s")
    print(f"  Rate       : {summary.success_rate:.1%}")
    print(f"{'─' * 70}")
    print()

    if not summary.fit_results:
        return

    print(f"  {'Operator/Component':<30}  {'β':>8}  {'η':>10}  {'ℓ':>12}  AIC")
    print(f"  {'─' * 28:<30}  {'─' * 8}  {'─' * 10}  {'─' * 12}  {'─' * 8}")
    for fit in summary.fit_results:
        if fit.beta is None:
            row = f"  {'(failed)':<8}  {'':>10}  {'':>12}  {'':>8}"
        else:
            ll = fit.primary_result.log_likelihood if fit.primary_result else float("nan")
            aic = f"{fit.diagnostics.aic:>8.2f}" if fit.diagnostics is not None else "     N/A"
            row = f"  {fit.beta:>8.4f}  {fit.eta:>10.2f}  {ll:>12.4f}  {aic}"
        print(f"  {fit.operator + '/' + fit.component:<30}{row}")
    print()


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main(argv: Optional[list[str]] = None) -> int:
    args = parse_cli_args(argv)
    cfg = build_pipeline_config(args)

    configure_logging(cfg.output_dir, quiet=args.quiet)
    log.info(
        "Phase 5 run starting — data_dir=%s output_dir=%s solver=%s",
        cfg.data_dir, cfg.output_dir, args.solver,
    )

    run_start = time.perf_counter()

    pipeline = MLEPipeline(cfg)
    try:
        summary = pipeline.run()
    except Exception:
        log.exception("Pipeline run failed with an unhandled exception.")
        return 1

    exit_code = 0
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    elapsed = time.perf_counter() - run_start

    # ── CONSOLIDATED EXPORT (NEW - Priority 1, 2, 3) ──────────────────────
    # Replaces 5 separate export calls with a single entry point that:
    # - Generates run_id and embeds it in outputs (Priority 2)
    # - Consolidates all exports (Priority 1)
    # - Creates execution.json for fingerprint verification (Priority 3)
    export_paths = export_all(summary, cfg, args, elapsed, cfg.output_dir)

    print_execution_summary(summary)

    if summary.n_failed > 0:
        exit_code = max(exit_code, 1)
    if args.fail_fast and summary.n_failed > 0:
        log.error("--fail-fast set and %d fit(s) failed.", summary.n_failed)
        exit_code = 1

    log.info("Phase 5 run complete — exit_code=%d", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())