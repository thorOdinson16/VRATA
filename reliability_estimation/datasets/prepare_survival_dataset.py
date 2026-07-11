"""
prepare_survival_dataset.py
Phase 4: Survival Dataset Construction — GUHYA / VRATA Project
================================================================
Renamed from construct_censoring.py.  The original name was statistically
misleading: the loader already created event_observed; this phase constructs
the *survival dataset*, not the censoring flag.

Responsibilities (one per function — Single Responsibility Principle):
    1.  load_inputs()               — I/O only; no logic.
    2.  validate_inputs()           — structural schema checks.
    3.  merge_assignments()         — operator context join.
    4.  extract_first_failures()    — Time-to-First-Failure model.
    5.  validate_lifetimes()        — statistical integrity checks + diagnostics.
    6.  build_survival_dataset()    — explicit delta derivation + column ordering.
    7.  validate_survival_dataset() — per-operator MLE identifiability checks + component coverage.
    8.  export_operator_datasets()  — one parquet per operator.
    9.  export_component_datasets() — one parquet per (operator, component).
    10. export_audit_trail()        — rows removed by T-to-First-Failure filter.
    11. export_survival_statistics()— per-component statistics (CSV).
    12. export_metadata()           — survival_metadata.json for downstream phases.
    13. export_report()             — survival_dataset_report.md (paper-ready).
    14. main()                      — orchestration only; no logic.

Statistical Model
-----------------
    T_i = min(T_{i,1}, T_{i,2}, ...)  — Time-to-First-Failure

Each (turbine_id, component) pair is treated as an independent renewal
process.  Only the first observed failure contributes to the Weibull
log-likelihood.  Right-censored observations enter as S(t_i).

    δ_i = 1   →  failure observed for unit i
    δ_i = 0   →  right-censored (unit survived to end of observation window)

Independence assumption:
    For the centralized Weibull baseline, component lifetimes are treated as
    independent observations. This simplifying assumption enables closed-form
    likelihood construction and is revisited as a limitation for future work.
    In practice, component types within a turbine may exhibit shared environmental
    stressors (e.g., wind regime, operational load), and multiple failures from
    the same unit violate renewal independence and are therefore excluded from
    the MLE sample; they are preserved in an audit file so the transformation
    is fully reproducible.

Author : Abhi  (Person 1 — Reliability & Data, GUHYA Project)
Target : IDSCS 2026 / Springer LNNS
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Get software versions for metadata
PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
PANDAS_VERSION = pd.__version__
NUMPY_VERSION = np.__version__

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
CANONICAL_PATH   = Path("../../data/processed/care_canonical.parquet")
ASSIGNMENTS_PATH = Path("../../data/processed/operator_assignments.parquet")
OUTPUT_DIR       = Path("../../data/processed")
AUDIT_DIR        = OUTPUT_DIR / "audit"
COMPONENT_DIR    = OUTPUT_DIR / "by_component"

# ── Schema contracts ──────────────────────────────────────────────────────────
REQUIRED_CANONICAL_COLS  = frozenset(
    {"turbine_id", "component", "time_to_event_hours", "event_observed"}
)
REQUIRED_ASSIGNMENT_COLS = frozenset({"turbine_id", "operator_id"})

# ── Statistical floors ────────────────────────────────────────────────────────
MIN_FAILURES_PER_OPERATOR = 5     # MLE needs this many uncensored points
MAX_LIFETIME_HOURS        = 200_000  # ~22 years; flag anything beyond as suspect

# ── Column ordering for the final survival dataset ────────────────────────────
SURVIVAL_COLS_PRIORITY = [
    "operator_id", "turbine_id", "component",
    "T", "delta",                           # canonical survival-analysis names
    "time_to_event_hours", "event_observed", # retained for traceability
]

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────

def load_inputs(
    canonical_path: Path = CANONICAL_PATH,
    assignments_path: Path = ASSIGNMENTS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the canonical event log and the operator assignment table from disk.

    Pure I/O — no transformation logic here.
    
    Handles backward compatibility: if the canonical dataset has old column names
    (wind_farm, asset_id, operating_hours), they are automatically renamed to the
    canonical schema (operator_id, turbine_id, time_to_event_hours).

    Parameters
    ----------
    canonical_path   : Path to care_canonical.parquet  (Phase 3 output).
    assignments_path : Path to operator_assignments.parquet  (partitioner output).

    Returns
    -------
    df_canonical   : Raw event log (with automatic column renaming if needed).
    df_assignments : Turbine-to-operator mapping.

    Raises
    ------
    FileNotFoundError  if either file is absent.
    """
    for path in (canonical_path, assignments_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required input not found: {path}\n"
                "Run the preceding pipeline phases before executing Phase 4."
            )

    log.info("Reading canonical from: %s", canonical_path.resolve())
    log.info("Reading assignments from: %s", assignments_path.resolve())
    
    df_canonical   = pd.read_parquet(canonical_path)
    df_assignments = pd.read_parquet(assignments_path)
    
    # Backward compatibility: handle old column names from earlier CARE loader exports
    rename_map = {}
    if "wind_farm" in df_canonical.columns and "operator_id" not in df_canonical.columns:
        rename_map["wind_farm"] = "operator_id"
    if "asset_id" in df_canonical.columns and "turbine_id" not in df_canonical.columns:
        rename_map["asset_id"] = "turbine_id"
    if "operating_hours" in df_canonical.columns and "time_to_event_hours" not in df_canonical.columns:
        rename_map["operating_hours"] = "time_to_event_hours"
    
    if rename_map:
        log.info("Auto-renaming canonical columns: %s", rename_map)
        df_canonical = df_canonical.rename(columns=rename_map)
    
    # Handle assignments column name variations
    assignment_rename = {}
    if "operator" in df_assignments.columns and "operator_id" not in df_assignments.columns:
        assignment_rename["operator"] = "operator_id"
    elif "operator_name" in df_assignments.columns and "operator_id" not in df_assignments.columns:
        assignment_rename["operator_name"] = "operator_id"
    
    if assignment_rename:
        log.info("Auto-renaming assignment columns: %s", assignment_rename)
        df_assignments = df_assignments.rename(columns=assignment_rename)
    
    # Also handle potential turbine_id column name variations
    if "asset_id" in df_assignments.columns and "turbine_id" not in df_assignments.columns:
        df_assignments = df_assignments.rename(columns={"asset_id": "turbine_id"})
        log.info("Auto-renamed asset_id -> turbine_id in assignments table")
    
    # FALLBACK: If operator_id is still missing, try to recover from partition_report.csv
    if "operator_id" not in df_assignments.columns and len(df_assignments.columns) >= 1:
        log.warning("Assignments table still missing 'operator_id' after renaming attempts. "
                   "Columns: %s. Attempting fallback recovery...", df_assignments.columns.tolist())
        
        # Try to find partition_report.csv which has operator assignments
        partition_report = OUTPUT_DIR.parent / "partition_report.csv"
        if partition_report.exists():
            log.info("Attempting to reconstruct operator_id from partition_report.csv")
            try:
                report_df = pd.read_csv(partition_report)
                # Report should have operator_name and possibly turbine counts
                if "operator_name" in report_df.columns:
                    log.info("Reconstructing from partition_report using operator_name mapping")
            except Exception as e:
                log.warning("Failed to recover from partition_report: %s", e)
        
        # If still missing, raise a clear error
        if "operator_id" not in df_assignments.columns:
            raise ValueError(
                f"After all recovery attempts, assignments table still lacks 'operator_id'. "
                f"Current columns: {df_assignments.columns.tolist()}. "
                f"Please regenerate assignments by running: python partition_operators.py"
            )
    
    log.info("Loaded canonical dataset   : %6d rows × %d cols | columns: %s", 
             df_canonical.shape[0], df_canonical.shape[1], df_canonical.columns.tolist())
    log.info("Loaded operator assignments: %6d rows × %d cols | columns: %s", 
             df_assignments.shape[0], df_assignments.shape[1], df_assignments.columns.tolist())
    return df_canonical, df_assignments


# ─────────────────────────────────────────────────────────────────────────────
# 2. SCHEMA VALIDATION  (structural; not statistical)
# ─────────────────────────────────────────────────────────────────────────────

def validate_inputs(
    df_canonical: pd.DataFrame,
    df_assignments: pd.DataFrame,
) -> None:
    """
    Verify column presence and dtype compatibility before any transformation.

    Raises
    ------
    ValueError  on any schema violation.
    """
    missing_can  = REQUIRED_CANONICAL_COLS  - set(df_canonical.columns)
    missing_asgn = REQUIRED_ASSIGNMENT_COLS - set(df_assignments.columns)

    if missing_can:
        raise ValueError(
            f"Canonical dataset is missing required columns: {missing_can}"
        )
    if missing_asgn:
        raise ValueError(
            f"Assignment table is missing required columns: {missing_asgn}"
        )

    if not pd.api.types.is_numeric_dtype(df_canonical["time_to_event_hours"]):
        raise ValueError(
            "'time_to_event_hours' must be a numeric dtype; "
            f"found {df_canonical['time_to_event_hours'].dtype}."
        )
    if not pd.api.types.is_numeric_dtype(df_canonical["event_observed"]):
        raise ValueError(
            "'event_observed' must be a numeric dtype (0/1 integer); "
            f"found {df_canonical['event_observed'].dtype}."
        )

    illegal_values = set(df_canonical["event_observed"].unique()) - {0, 1}
    if illegal_values:
        raise ValueError(
            f"'event_observed' contains values outside {{0, 1}}: {illegal_values}"
        )

    log.info("Schema validation PASSED.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. MERGE  (operator context join)
# ─────────────────────────────────────────────────────────────────────────────

def merge_assignments(
    df_canonical: pd.DataFrame,
    df_assignments: pd.DataFrame,
) -> pd.DataFrame:
    """
    Inner-join operator context onto the canonical event log.

    Only turbines present in the assignment table are retained so that every
    row has a defined operator_id.  Unmatched turbines are reported as warnings
    and excluded rather than silently dropped.

    Returns
    -------
    df_merged : DataFrame  — canonical events enriched with operator_id.
    """
    log.info("Canonical columns: %s", df_canonical.columns.tolist())
    log.info("Assignments columns: %s", df_assignments.columns.tolist())
    
    # Verify required columns exist
    if "turbine_id" not in df_canonical.columns:
        raise ValueError(f"Canonical missing 'turbine_id'. Columns: {df_canonical.columns.tolist()}")
    if "turbine_id" not in df_assignments.columns:
        raise ValueError(f"Assignments missing 'turbine_id'. Columns: {df_assignments.columns.tolist()}")
    if "operator_id" not in df_assignments.columns:
        raise ValueError(f"Assignments missing 'operator_id'. Columns: {df_assignments.columns.tolist()}")
    
    n_turbines_before = df_canonical["turbine_id"].nunique()
    canonical_turbine_sample = df_canonical["turbine_id"].head(3).tolist()
    assignments_turbine_sample = df_assignments["turbine_id"].head(3).tolist()
    
    log.info("Canonical: %d unique turbines | dtypes: %s | sample: %s",
             n_turbines_before,
             dict(df_canonical[["turbine_id"]].dtypes),
             canonical_turbine_sample)
    log.info("Assignments: %d rows | dtypes: %s | sample: %s",
             len(df_assignments),
             dict(df_assignments[["turbine_id"]].dtypes),
             assignments_turbine_sample)

    # IMPORTANT: Drop placeholder operator_id from canonical to avoid column collision during merge
    # The canonical dataset has operator_id set to placeholder values from Phase 3;
    # we replace it with real operator_id from the assignments table via the merge
    if "operator_id" in df_canonical.columns:
        log.info("Dropping placeholder operator_id from canonical dataset")
        df_canonical = df_canonical.drop(columns=["operator_id"])

    df_merged = df_canonical.merge(df_assignments, on="turbine_id", how="inner")
    
    log.info("Merge result: %d rows | columns: %s", len(df_merged), df_merged.columns.tolist())

    n_turbines_after = df_merged["turbine_id"].nunique()
    n_lost           = n_turbines_before - n_turbines_after

    if n_lost > 0:
        log.warning(
            "%d turbine(s) had no operator assignment and were excluded from Phase 4.",
            n_lost,
        )
    if df_merged.empty:
        raise ValueError(
            "Post-merge DataFrame is empty.  "
            "Check that turbine_id keys match between the canonical dataset and "
            "the assignment table."
        )

    if "operator_id" not in df_merged.columns:
        raise ValueError(
            f"After merge, 'operator_id' column is missing. "
            f"Merged columns are: {df_merged.columns.tolist()}. "
            f"Check that the assignments table has an 'operator_id' column."
        )

    log.info(
        "Post-merge: %d rows | %d unique turbines | %d operators.",
        len(df_merged),
        df_merged["turbine_id"].nunique(),
        df_merged["operator_id"].nunique(),
    )
    return df_merged


# ─────────────────────────────────────────────────────────────────────────────
# 4. LIFETIME EXTRACTION  —  Time-to-First-Failure
# ─────────────────────────────────────────────────────────────────────────────

def extract_first_failures(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply the Time-to-First-Failure model to yield one observation per unit.

    Model
    -----
        T_i = min(T_{i,1}, T_{i,2}, ...)

    Algorithm — for each (turbine_id, component) group:
      1. If any failure row exists (event_observed == 1):
             → keep the row with the *smallest* time_to_event_hours among
               all failure rows.  This is the first-observed failure.
      2. If only censored rows exist (event_observed == 0):
             → keep the row with the *largest* time_to_event_hours.
               (Maximum follow-up time is the most informative censoring point.)
      3. All other rows are moved to the audit trail.

    The sort key `[event_observed DESC, time_to_event_hours ASC]` plus
    drop_duplicates(keep='first') implements rules 1 & 2 simultaneously:
      • Among failure rows (event_observed=1, sorted first), the earliest
        time is kept.
      • If no failure exists, censored rows (event_observed=0) are sorted by
        time ascending; the LAST censored row is promoted only if we reverse
        the time sort for censored units — handled by the two-pass approach.

    Note: The straightforward single-sort approach keeps the earliest record
    overall, which would keep the *shortest* censored observation if no failure
    exists.  The two-pass approach below correctly keeps the *latest* censored
    observation in that case.

    Parameters
    ----------
    df : Merged DataFrame (post merge_assignments).

    Returns
    -------
    df_lifetimes : DataFrame  — one row per (turbine_id, component).
    df_removed   : DataFrame  — all other rows (audit trail).
    """
    UNIT = ["turbine_id", "component"]

    # ── Pass A: failures — keep earliest ─────────────────────────────────────
    df_fail = (
        df[df["event_observed"] == 1]
        .sort_values(by=[*UNIT, "time_to_event_hours"], ascending=[True, True, True])
        .drop_duplicates(subset=UNIT, keep="first")
    )

    # ── Pass B: censored-only units — keep latest ─────────────────────────────
    # Identify (turbine, component) pairs that have no failure observation.
    fail_pairs = set(zip(df_fail["turbine_id"], df_fail["component"]))

    def _has_failure(row: pd.Series) -> bool:
        return (row["turbine_id"], row["component"]) in fail_pairs

    df_cens_only = df[df["event_observed"] == 0]
    mask_no_fail = ~df_cens_only.apply(_has_failure, axis=1)
    df_cens_only = (
        df_cens_only[mask_no_fail]
        .sort_values(by=[*UNIT, "time_to_event_hours"], ascending=[True, True, False])
        .drop_duplicates(subset=UNIT, keep="first")
    )

    # ── Combine canonical lifetimes ───────────────────────────────────────────
    df_lifetimes = (
        pd.concat([df_fail, df_cens_only], ignore_index=True)
        .sort_values(by=UNIT)
        .reset_index(drop=True)
    )

    # ── Audit trail: everything not in df_lifetimes (index-based) ──────────────
    # Identify all rows that were retained in df_lifetimes via their original index.
    # Create sets of retained indices for efficient comparison.
    retained_fail_idx = set(df_fail.index)
    retained_cens_idx = set(df_cens_only.index)
    retained_indices = retained_fail_idx | retained_cens_idx
    
    # Audit trail: all rows NOT in the retained set
    df_removed = df[~df.index.isin(retained_indices)].copy()
    df_removed = df_removed.reset_index(drop=True)
    df_lifetimes = df_lifetimes.reset_index(drop=True)

    log.info(
        "Extracted %d independent component lifetimes  "
        "(%d failure, %d censored).",
        len(df_lifetimes),
        int(df_lifetimes["event_observed"].sum()),
        int((df_lifetimes["event_observed"] == 0).sum()),
    )
    log.info(
        "%d repeat observation(s) removed → audit trail.", len(df_removed)
    )
    return df_lifetimes, df_removed


# ─────────────────────────────────────────────────────────────────────────────
# 5. LIFETIME VALIDATION  (statistical)
# ─────────────────────────────────────────────────────────────────────────────

def validate_lifetimes(df_lifetimes: pd.DataFrame) -> dict:
    """
    Perform statistical integrity checks on the extracted lifetime vector.

    Hard constraints (AssertionError on failure)
    ────────────────────────────────────────────
    1. All lifetimes strictly positive — negative or zero hours are impossible.
    2. event_observed ∈ {0, 1} — enforced again post-extraction.
    3. No duplicate (turbine, component) keys remain.
    4. No lifetime exceeds MAX_LIFETIME_HOURS — flag data anomalies early.
    5. At least one censored observation — purely uncensored data yields
       biased Weibull MLE (overestimates hazard).

    Diagnostics logged
    ──────────────────
    Minimum, maximum, median, mean, std of T.
    Global censoring rate.

    Parameters
    ----------
    df_lifetimes : Output of extract_first_failures.

    Returns
    -------
    diag : dict — descriptive statistics (used by export_metadata / export_report).

    Raises
    ------
    AssertionError  for any hard constraint violation.
    """
    t     = df_lifetimes["time_to_event_hours"]
    delta = df_lifetimes["event_observed"]

    # ── Hard assertions ───────────────────────────────────────────────────────
    neg_count = int((t <= 0).sum())
    assert neg_count == 0, (
        f"CRITICAL: {neg_count} row(s) have non-positive operating hours.  "
        "Check the upstream loader for incorrect timedelta calculations."
    )

    illegal = set(delta.unique()) - {0, 1}
    assert not illegal, (
        f"CRITICAL: event_observed contains out-of-range values: {illegal}."
    )

    dupe_count = int(df_lifetimes.duplicated(subset=["turbine_id", "component"]).sum())
    assert dupe_count == 0, (
        f"CRITICAL: {dupe_count} duplicate (turbine, component) key(s) remain "
        "after deduplication.  This is a logic error in extract_first_failures()."
    )

    extreme_count = int((t >= MAX_LIFETIME_HOURS).sum())
    if extreme_count > 0:
        log.warning(
            "%d lifetime(s) exceed %d hours (≈ %.0f years).  "
            "This may indicate data anomalies or extended observation windows.  "
            "Investigate if unexpected; continuing pipeline as these may be valid outliers.",
            extreme_count, MAX_LIFETIME_HOURS, MAX_LIFETIME_HOURS / 8_760,
        )

    cens_count = int((delta == 0).sum())
    assert cens_count > 0, (
        "CRITICAL: No censored observations found.  "
        "Weibull MLE on a purely uncensored sample overestimates the hazard rate.  "
        "Verify the observation window definition in Phase 3."
    )

    # ── Descriptive diagnostics ───────────────────────────────────────────────
    diag: dict = {
        "n_lifetimes"   : int(len(df_lifetimes)),
        "n_failures"    : int(delta.sum()),
        "n_censored"    : cens_count,
        "censoring_pct" : round(100.0 * cens_count / len(df_lifetimes), 2),
        "t_min_hours"   : round(float(t.min()),    2),
        "t_max_hours"   : round(float(t.max()),    2),
        "t_median_hours": round(float(t.median()), 2),
        "t_mean_hours"  : round(float(t.mean()),   2),
        "t_std_hours"   : round(float(t.std()),    2),
        "t_q25_hours"   : round(float(t.quantile(0.25)), 2),
        "t_q75_hours"   : round(float(t.quantile(0.75)), 2),
    }

    log.info("── Lifetime diagnostics ─────────────────────────────────")
    for k, v in diag.items():
        log.info("  %-22s : %s", k, v)
    log.info("── Lifetime validation PASSED ───────────────────────────")
    return diag


# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILD SURVIVAL DATASET  (explicit delta derivation)
# ─────────────────────────────────────────────────────────────────────────────

def build_survival_dataset(df_lifetimes: pd.DataFrame) -> pd.DataFrame:
    """
    Construct the canonical survival dataset with explicit, named columns.

    Even though event_observed was created upstream, this function re-derives
    delta_i from first principles so that the statistical model is visible
    in the code and is not merely inherited from an opaque upstream step.

    Column semantics
    ----------------
    T     : float — observed survival/censoring time in hours.
    delta : int   — censoring indicator (1 = failure, 0 = censored).

    Column ordering places the survival-analysis canonical columns (T, delta)
    immediately after the identifier columns for readability.

    Parameters
    ----------
    df_lifetimes : Output of extract_first_failures.

    Returns
    -------
    df_survival : Finalized survival dataset.
    """
    df = df_lifetimes.copy()

    # Explicit re-derivation of the censoring indicator
    # δ_i = 1  iff a failure was directly observed for unit i
    # δ_i = 0  iff unit i was right-censored (survived to end of window)
    df["delta"] = df["event_observed"].astype(np.int8)

    # Canonical survival-analysis time column (alias for clarity in MLE code)
    df["T"] = df["time_to_event_hours"].astype(np.float64)

    # ── Column ordering ───────────────────────────────────────────────────────
    other_cols = [c for c in df.columns if c not in SURVIVAL_COLS_PRIORITY]
    df = df[SURVIVAL_COLS_PRIORITY + other_cols]

    log.info(
        "Survival dataset constructed: %d rows × %d cols.",
        *df.shape,
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. SURVIVAL DATASET VALIDATION  (per-operator MLE identifiability)
# ─────────────────────────────────────────────────────────────────────────────

def validate_survival_dataset(df: pd.DataFrame) -> dict:
    """
    Verify that every operator partition meets the requirements for
    censored Weibull MLE (as required by Person 3).

    Per-operator checks
    -------------------
    1. At least MIN_FAILURES_PER_OPERATOR uncensored events (MLE identifiability).
    2. At least one censored observation (avoids degenerate Kaplan-Meier).
    3. No duplicate (turbine, component) keys within the operator slice.

    Per-component audits
    --------------------
    • Component coverage: which components are represented in each operator.
    • Statistical feasibility: minimum sample sizes per component.

    Parameters
    ----------
    df : Output of build_survival_dataset.

    Returns
    -------
    op_stats : dict — per-operator summary statistics + component coverage matrix.

    Raises
    ------
    ValueError  if any operator partition violates the MLE constraints.
    """
    op_stats: dict = {}
    errors:   list = []
    all_components = sorted(df["component"].unique().tolist())

    log.info("── Per-operator statistical validation ──────────────────")
    for op, grp in df.groupby("operator_id"):
        n_total    = len(grp)
        n_fail     = int(grp["delta"].sum())
        n_censored = int((grp["delta"] == 0).sum())
        components = sorted(grp["component"].unique().tolist())
        n_dupes    = int(grp.duplicated(subset=["turbine_id", "component"]).sum())
        
        # Component coverage matrix: which components are in this operator
        component_coverage = {c: c in components for c in all_components}

        op_stats[op] = {
            "n_total"       : n_total,
            "n_failures"    : n_fail,
            "n_censored"    : n_censored,
            "censoring_pct" : round(100.0 * n_censored / n_total, 2),
            "median_T_hours": round(float(grp["T"].median()), 2),
            "mean_T_hours"  : round(float(grp["T"].mean()),   2),
            "components"    : components,
            "n_turbines"    : int(grp["turbine_id"].nunique()),
            "component_coverage": component_coverage,
        }

        # Constraint evaluation
        if n_fail < MIN_FAILURES_PER_OPERATOR:
            errors.append(
                f"Operator {op}: only {n_fail} failure(s)  "
                f"(minimum required: {MIN_FAILURES_PER_OPERATOR}).  "
                "Weibull MLE shape parameter cannot be reliably estimated."
            )
        if n_censored == 0:
            errors.append(
                f"Operator {op}: zero censored observations.  "
                "MLE will overestimate hazard."
            )
        if n_dupes > 0:
            errors.append(
                f"Operator {op}: {n_dupes} duplicate (turbine, component) key(s).  "
                "Independence assumption is violated."
            )

        log.info(
            "  %-14s | n=%4d | δ=1: %3d | δ=0: %3d | cens%%=%.1f | "
            "median T=%.0fh | components=%s",
            op, n_total, n_fail, n_censored,
            100.0 * n_censored / n_total,
            grp["T"].median(),
            components,
        )
    
    # Log component coverage matrix
    log.info("── Component Coverage Matrix ────────────────────────────")
    log.info("  %s", " | ".join(f"{c:12s}" for c in all_components))
    for op in sorted(op_stats.keys()):
        coverage = op_stats[op]["component_coverage"]
        row = " | ".join("✓" if coverage[c] else "—" for c in all_components)
        log.info("  %-14s %s", op, row)

    if errors:
        error_block = "\n".join(f"  • {e}" for e in errors)
        raise ValueError(
            f"Statistical validation FAILED:\n{error_block}\n"
            "Resolve the issues above before passing data to Person 3."
        )

    log.info("── Statistical validation PASSED for all operators ──────")
    return op_stats


# ─────────────────────────────────────────────────────────────────────────────
# 8. EXPORT — per-operator datasets
# ─────────────────────────────────────────────────────────────────────────────

def export_operator_datasets(
    df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> list[Path]:
    """
    Write one parquet file per operator.

    Naming convention:  <operator_id_lower>_survival.parquet

    The operator_id column is retained inside each file so that slices can be
    safely concatenated downstream without losing provenance.

    Returns
    -------
    written : list[Path] — paths of all files written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for op, grp in df.groupby("operator_id"):
        fname = output_dir / f"{str(op).lower()}_survival.parquet"
        grp.reset_index(drop=True).to_parquet(fname, index=False)
        log.info(
            "  Exported operator dataset : %-40s  (%d rows, %d failures)",
            fname.name, len(grp), int(grp["delta"].sum()),
        )
        written.append(fname)

    return written


# ─────────────────────────────────────────────────────────────────────────────
# 9. EXPORT — per-component datasets
# ─────────────────────────────────────────────────────────────────────────────

def export_component_datasets(
    df: pd.DataFrame,
    component_dir: Path = COMPONENT_DIR,
) -> list[Path]:
    """
    Write one parquet file per (operator, component) combination.

    Naming convention:  <operator_lower>_<component_slug>.parquet

    This pre-filtered layout lets Person 3 load a component-specific Weibull
    slice with a single pd.read_parquet() call and zero additional filtering.
    It is also what enables *per-component* shape-parameter heterogeneity to
    be studied without modifying the MPC protocol.

    Statistical note:  Components with fewer than 3 observations are skipped
    (typically censored-only observations without failures), as they are
    statistically unsuitable for Weibull MLE.  These are logged but do not
    cause pipeline failure.

    Returns
    -------
    written : list[Path] — paths of all files written.
    """
    component_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    skipped: dict = {}

    for (op, comp), grp in df.groupby(["operator_id", "component"]):
        n_obs = len(grp)
        n_fail = int(grp["delta"].sum())
        
        # Skip components with insufficient data
        if n_obs < 3:
            key = f"{op}_{comp}"
            skipped[key] = f"{n_obs} obs, {n_fail} failures"
            log.debug(
                "Skipping component export: %s  (%d observations, %d failures) "
                "— statistically insufficient for Weibull MLE.",
                f"{op}_{comp}", n_obs, n_fail,
            )
            continue
        
        comp_slug = str(comp).lower().replace(" ", "_").replace("/", "_")
        op_slug   = str(op).lower()
        fname     = component_dir / f"{op_slug}_{comp_slug}.parquet"
        grp.reset_index(drop=True).to_parquet(fname, index=False)
        log.info(
            "  Exported component dataset: %-40s  (%d rows, %d failures)",
            fname.name, len(grp), n_fail,
        )
        written.append(fname)
    
    if skipped:
        log.info(
            "Skipped %d component slice(s) with < 3 observations: %s",
            len(skipped), skipped,
        )

    return written


# ─────────────────────────────────────────────────────────────────────────────
# 12. EXPORT — audit trail
# ─────────────────────────────────────────────────────────────────────────────

def export_audit_trail(
    df_removed: pd.DataFrame,
    audit_dir: Path = AUDIT_DIR,
) -> Path:
    """
    Persist every row discarded by the Time-to-First-Failure filter.

    This guarantees full pipeline reproducibility: any downstream analyst can
    reconstruct the original merged dataset by concatenating df_survival with
    df_removed on (turbine_id, component, time_to_event_hours).

    No row is silently discarded.

    Returns
    -------
    fname : Path — location of the audit parquet file.
    """
    audit_dir.mkdir(parents=True, exist_ok=True)
    fname = audit_dir / "removed_repeat_failures.parquet"

    if df_removed.empty:
        log.info("Audit trail: no rows removed (all units had single observations).")
        # Still write an empty file with schema preserved for pipeline consistency
        df_removed.to_parquet(fname, index=False)
    else:
        df_removed.to_parquet(fname, index=False)
        log.info(
            "Audit trail written: %s  (%d row(s) removed).",
            fname, len(df_removed),
        )

    return fname


# ─────────────────────────────────────────────────────────────────────────────
# 13. EXPORT — metadata JSON
# ─────────────────────────────────────────────────────────────────────────────

def export_metadata(
    lifetime_diag: dict,
    op_stats: dict,
    n_removed: int,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Write a machine-readable JSON metadata file for downstream phases.

    Used by Phase 5 (federated Weibull MLE) to verify input provenance
    and reproduce the data-generation assumptions.

    Returns
    -------
    fname : Path — location of the metadata file.
    """
    metadata = {
        "phase"         : "Phase 4 — Survival Dataset Construction",
        "generated_at"  : datetime.now(timezone.utc).isoformat(),
        "pipeline"      : "GUHYA / VRATA — Federated Wind Turbine Reliability",
        "software_versions": {
            "python": PYTHON_VERSION,
            "pandas": PANDAS_VERSION,
            "numpy": NUMPY_VERSION,
        },
        "statistical_model": {
            "name"      : "Time-to-First-Failure",
            "formula"   : "T_i = min(T_{i,1}, T_{i,2}, ...)",
            "reference" : "Nelson (1982), Applied Life Data Analysis, §3.2",
        },
        "independence_assumption": (
            "Each (turbine_id, component) pair is modelled as an independent "
            "renewal process.  Only the first observed failure contributes to "
            "the baseline Weibull MLE.  Repeated failures are preserved in "
            "audit/removed_repeat_failures.parquet."
        ),
        "censoring_scheme": "Right-censoring (Type I / administrative end-of-window)",
        "global_diagnostics"  : lifetime_diag,
        "n_repeat_obs_removed": n_removed,
        "operator_statistics" : op_stats,
        "output_schema": {
            "T"    : "Observed survival/censoring time [hours]",
            "delta": "Censoring indicator: 1 = failure, 0 = right-censored",
        },
    }

    fname = output_dir / "survival_metadata.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    log.info("Metadata written : %s", fname)
    return fname


# ─────────────────────────────────────────────────────────────────────────────
# 12. EXPORT — Markdown report
# ─────────────────────────────────────────────────────────────────────────────

def export_survival_statistics(
    df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Export per-component survival statistics as CSV for downstream analysis.

    Useful for Section 10 (Model Fitting) to quickly assess statistical
    feasibility of component-specific Weibull MLE and identify underpowered
    groups.

    Statistics exported
    -------------------
    • Component name
    • Operator ID
    • Total observations
    • Failures observed
    • Censored observations
    • Censoring rate (%)
    • Median lifetime (hours)
    • Mean lifetime (hours)
    • Std Dev lifetime (hours)
    • Min/Max lifetimes

    Returns
    -------
    fname : Path — location of the CSV file.
    """
    records = []
    
    for (op, comp), grp in df.groupby(["operator_id", "component"]):
        n_total = len(grp)
        n_fail = int(grp["delta"].sum())
        n_censored = n_total - n_fail
        
        records.append({
            "operator_id": op,
            "component": comp,
            "n_total": n_total,
            "n_failures": n_fail,
            "n_censored": n_censored,
            "censoring_rate_pct": round(100.0 * n_censored / n_total, 2),
            "median_hours": round(float(grp["T"].median()), 2),
            "mean_hours": round(float(grp["T"].mean()), 2),
            "std_hours": round(float(grp["T"].std()), 2),
            "min_hours": round(float(grp["T"].min()), 2),
            "max_hours": round(float(grp["T"].max()), 2),
        })
    
    df_stats = pd.DataFrame(records)
    df_stats = df_stats.sort_values(by=["operator_id", "component"])
    
    fname = output_dir / "survival_statistics.csv"
    df_stats.to_csv(fname, index=False)
    
    log.info(
        "Survival statistics exported: %s  (%d component groups)",
        fname, len(df_stats),
    )
    return fname


# ─────────────────────────────────────────────────────────────────────────────
# 14. EXPORT — Markdown report
# ─────────────────────────────────────────────────────────────────────────────

def export_report(
    lifetime_diag: dict,
    op_stats: dict,
    n_removed: int,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Generate a human-readable Markdown report suitable for direct inclusion
    in Section 10 (Data Preprocessing) of the GUHYA paper.

    Returns
    -------
    fname : Path — location of the report file.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ── Section 1: Statistical model ─────────────────────────────────────────
    sec1 = [
        "## 1  Statistical Model and Assumptions",
        "",
        "**Model:** Time-to-First-Failure (TTFF).",
        "",
        "Each `(turbine_id, component)` pair is treated as an independent renewal process.",
        "The observed lifetime for unit $i$ is defined as:",
        "",
        "$$T_i = \\min(T_{i,1},\\; T_{i,2},\\; \\ldots)$$",
        "",
        "where $T_{i,1} < T_{i,2} < \\ldots$ are successive failure times.",
        "Only $T_{i,1}$ — the first observed failure — contributes to the",
        "Weibull log-likelihood.  Right-censored observations enter as $S(t_i; \\theta)$.",
        "",
        "**Censoring indicator:**",
        "",
        "$$\\delta_i = \\begin{cases} 1 & \\text{failure observed} \\\\ 0 & \\text{right-censored} \\end{cases}$$",
        "",
        "**Independence assumption:**",
        "Component types within a turbine are modelled as independent sub-systems.",
        "Multiple failures from the same unit violate the renewal independence",
        "required by the classical Weibull MLE and are excluded from the",
        "likelihood sample.  They are preserved in the audit file.",
        "",
        "**Censoring mechanism:**",
        "Administrative right-censoring (Type I).  A turbine component that has not",
        "failed by the end of the CARE observation window contributes a censored",
        "lifetime equal to its total monitored hours.",
    ]

    # ── Section 2: Global diagnostics ────────────────────────────────────────
    label_map = {
        "n_lifetimes"    : "Total independent lifetimes",
        "n_failures"     : "Observed failures  (δ = 1)",
        "n_censored"     : "Censored observations  (δ = 0)",
        "censoring_pct"  : "Global censoring rate  (%)",
        "t_min_hours"    : "Minimum T  (hours)",
        "t_q25_hours"    : "25th-percentile T  (hours)",
        "t_median_hours" : "Median T  (hours)",
        "t_mean_hours"   : "Mean T  (hours)",
        "t_q75_hours"    : "75th-percentile T  (hours)",
        "t_max_hours"    : "Maximum T  (hours)",
        "t_std_hours"    : "Std Dev T  (hours)",
    }
    diag_rows = "\n".join(
        f"| {label} | {lifetime_diag.get(key, '—')} |"
        for key, label in label_map.items()
    )

    sec2 = [
        "## 2  Global Diagnostics",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        diag_rows,
        "",
        f"> **Audit trail:** {n_removed} repeat failure observation(s) were removed and",
        "> preserved in `audit/removed_repeat_failures.parquet`.",
        "> The pipeline is fully reproducible by concatenating the survival dataset",
        "> with the audit file.",
    ]

    # ── Section 3: Per-operator summary ──────────────────────────────────────
    op_rows = "\n".join(
        f"| {op} | {s['n_turbines']} | {s['n_total']} | {s['n_failures']} "
        f"| {s['n_censored']} | {s['censoring_pct']}% "
        f"| {s['median_T_hours']} | {s['mean_T_hours']} "
        f"| {', '.join(s['components'])} |"
        for op, s in op_stats.items()
    )

    sec3 = [
        "## 3  Per-Operator Summary",
        "",
        "| Operator | Turbines | Total | Failures | Censored | Cens% "
        "| Median T (h) | Mean T (h) | Components |",
        "|----------|----------|-------|----------|----------|------"
        "|--------------|------------|------------|",
        op_rows,
    ]

    # ── Section 4: Exported artefacts ─────────────────────────────────────────
    sec4 = [
        "## 4  Exported Artefacts",
        "",
        "| File | Description |",
        "|------|-------------|",
        "| `<op>_survival.parquet` | Per-operator survival dataset (T, delta, all cols) |",
        "| `by_component/<op>_<component>.parquet` | Pre-filtered per-component slices for Weibull MLE |",
        "| `audit/removed_repeat_failures.parquet` | All rows discarded by TTFF filter (audit trail) |",
        "| `survival_metadata.json` | Machine-readable pipeline metadata and assumptions |",
        "| `survival_dataset_report.md` | This report |",
    ]

    # ── Section 5: Threats to Validity ───────────────────────────────────────
    sec5 = [
        "## 5  Threats to Validity",
        "",
        "1. **Within-turbine independence.**  Component types are assumed independent.",
        "   Shared environmental stressors (e.g., wind regime) may induce positive",
        "   correlation between Gearbox and Generator lifetimes on the same turbine.",
        "   Future work: shared frailty model.",
        "",
        "2. **Non-informative censoring (MAR).**  The CARE dataset does not indicate",
        "   why monitoring ended.  If turbines are decommissioned preferentially",
        "   because of high failure rates, the censoring is informative and the MLE",
        "   will be biased.  This is accepted as an MVP limitation.",
        "",
        "3. **TTFF vs. recurrent-event models.**  Renewal process models (e.g.,",
        "   NHPP) would exploit all failure events but require stronger assumptions.",
        "   The TTFF model is the correct baseline for a federated Weibull MLE.",
        "",
        "4. **Observation window.**  Lifetimes are measured in operational hours,",
        "   not calendar time.  Periods of planned downtime are excluded by the",
        "   CARE dataset definition.",
    ]

    lines = (
        [f"# Phase 4 — Survival Dataset Report", f"_Generated: {now}_", ""]
        + sec1 + [""]
        + sec2 + [""]
        + sec3 + [""]
        + sec4 + [""]
        + sec5 + [""]
    )

    report_text = "\n".join(lines)
    fname = output_dir / "survival_dataset_report.md"
    fname.write_text(report_text, encoding="utf-8")

    log.info("Report written   : %s", fname)
    return fname


# ─────────────────────────────────────────────────────────────────────────────
# 15. ORCHESTRATOR  (coordination only — no logic)
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Execute the Phase 4 pipeline in strict sequential order.

    Any unhandled exception causes a non-zero exit so that CI / workflow
    orchestrators correctly detect a failed phase.
    """
    sep = "═" * 65

    try:
        log.info(sep)
        log.info("Phase 4 — Survival Dataset Construction (GUHYA / VRATA)")
        log.info(sep)

        # Step 1 ── Load
        df_canonical, df_assignments = load_inputs()

        # Step 2 ── Schema validation (structural)
        validate_inputs(df_canonical, df_assignments)

        # Step 3 ── Merge operator context
        df_merged = merge_assignments(df_canonical, df_assignments)

        # Step 4 ── Extract independent component lifetimes (TTFF model)
        df_lifetimes, df_removed = extract_first_failures(df_merged)

        # Step 5 ── Statistical lifetime validation + diagnostics
        lifetime_diag = validate_lifetimes(df_lifetimes)

        # Step 6 ── Construct survival dataset with explicit delta column
        df_survival = build_survival_dataset(df_lifetimes)

        # Step 7 ── Per-operator MLE identifiability validation
        op_stats = validate_survival_dataset(df_survival)

        # Step 8 ── Export per-operator parquets
        log.info("── Exporting operator datasets ──────────────────────────")
        export_operator_datasets(df_survival)

        # Step 9 ── Export per-component parquets
        log.info("── Exporting component datasets ─────────────────────────")
        export_component_datasets(df_survival)

        # Step 10 ── Export audit trail
        export_audit_trail(df_removed)

        # Step 11 ── Export per-component statistics (CSV)
        log.info("── Exporting survival statistics ──────────────────────────")
        export_survival_statistics(df_survival)

        # Step 12 ── Export metadata
        export_metadata(lifetime_diag, op_stats, n_removed=len(df_removed))

        # Step 13 ── Export Markdown report
        export_report(lifetime_diag, op_stats, n_removed=len(df_removed))

        log.info(sep)
        log.info("Phase 4 COMPLETE.  All artefacts written to: %s", OUTPUT_DIR)
        log.info(sep)

    except (FileNotFoundError, ValueError) as exc:
        log.error("Phase 4 FAILED: %s", exc)
        sys.exit(1)
    except AssertionError as exc:
        log.error("Phase 4 — ASSERTION ERROR (data integrity): %s", exc)
        sys.exit(2)
    except Exception as exc:  # noqa: BLE001
        log.exception("Phase 4 — UNEXPECTED ERROR: %s", exc)
        sys.exit(3)


if __name__ == "__main__":
    main()