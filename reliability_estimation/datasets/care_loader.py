"""
===============================================================================
VRATA
CARE Dataset Loader

Author:
Project:            VRATA
Module:             reliability_estimation.datasets.care_loader
Version:            1.0.0

Description
-----------
Research-grade dataset loader for the CARE ("CARE To Compare") wind turbine
reliability dataset.

Responsibilities
----------------
1. Discover the CARE dataset root and its wind farm sub-directories.
2. Load every farm's event_info.csv (one row per labeled maintenance /
   anomaly event) and locate the matching per-event SCADA extract under
   datasets/{event_id}.csv.
3. Validate dataset integrity (required columns, single-asset events,
   10-minute sampling cadence).
4. Standardize free-text component labels via keyword normalization.
5. Compute operating hours (exposure time) per event.
6. Generate right-censoring labels (event_observed) from event_label.
7. Assemble and validate the canonical reliability DataFrame.
8. Export the canonical dataset (Parquet, falling back to CSV) and print a
   per-farm summary.

This module intentionally ignores SCADA telemetry (the hundreds of
sensor/power/wind_speed columns) because the Reliability Estimation module's baseline Weibull
estimator only requires

    time_to_event      (-> "operating_hours" below)
    event_observed

The resulting dataframe becomes the ground truth for the centralized
Weibull Maximum Likelihood Estimation benchmark.

Notes on the real data layout (verified against 01_dataset_recon.ipynb)
------------------------------------------------------------------------
- Each wind farm directory is *doubly nested*, e.g.:
      <CARE_To_Compare>/Wind Farm A/Wind Farm A/event_info.csv
      <CARE_To_Compare>/Wind Farm A/Wind Farm A/feature_description.csv
      <CARE_To_Compare>/Wind Farm A/Wind Farm A/datasets/{event_id}.csv
- event_info.csv (";"-separated) has exactly these 7 columns:
      event_id, event_label, event_start, event_start_id,
      event_end, event_end_id, event_description
  event_description is missing (NaN) for roughly half of all events.
- Per-event SCADA extracts under datasets/ are named "<event_id>.csv" and
  contain (among ~90-960 sensor columns) the metadata columns:
      time_stamp, asset_id, id, train_test, status_type_id
  Sampling cadence is 10 minutes (a handful of gaps exist; validation
  checks the *modal* interval, not every single one).
- The turbine-reported fault flag is status_type_id == 4, not a column
  literally named "status_type" (that was a naming assumption in an
  earlier draft of this module and has been corrected here).
- Component labels must be derived from the free-text
  ``event_description`` column, which is frequently missing and often a
  concatenation of multiple shorthand fault codes.
===============================================================================
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

__version__ = "1.0.0"

__all__ = [
    "CARELoader",
    "CanonicalEventRecord",
    "CAREDatasetError",
    "CAREDiscoveryError",
    "CAREValidationError",
    "load_care_dataset",
    "discover_care_root",
    "discover_farm_paths",
    "normalize_component",
    "event_to_observed",
    "compute_operating_hours",
    "main",
]

# =============================================================================
# Logging Configuration
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

# =============================================================================
# Exceptions
# =============================================================================
#
# Each error subclasses both a common base (so callers can catch every CARE
# loader failure with one except clause) and the "natural" builtin exception
# type (so existing code written against plain ValueError / FileNotFoundError
# keeps working unmodified).

class CAREDatasetError(Exception):
    """Base class for all errors raised by the CARE dataset loader."""

class CAREDiscoveryError(CAREDatasetError, FileNotFoundError):
    """Raised when the CARE root, a wind farm, or an event file can't be found."""

class CAREValidationError(CAREDatasetError, ValueError):
    """Raised when loaded CARE data fails a structural or integrity check."""

# =============================================================================
# Dataset Constants
# =============================================================================

SOURCE_DATASET = "CARE"

EXPECTED_INTERVAL_MINUTES = 10
EXPECTED_INTERVAL_SECONDS = EXPECTED_INTERVAL_MINUTES * 60

CSV_SEPARATOR = ";"

UNKNOWN_COMPONENT = "Unknown"
DEFAULT_COMPONENT = "Turbine"

EVENT_INFO_FILENAME = "event_info.csv"
FEATURE_DESCRIPTION_FILENAME = "feature_description.csv"  # not used by this loader
DATASETS_DIR_NAME = "datasets"
DATASET_FILE_SUFFIX = ".csv"

EXPECTED_FARM_COUNT = 3

# Turbine-reported status code that indicates an active fault, per the
# canonical mapping worked out during reconnaissance (status_type_id == 4).
STATUS_ANOMALY_CODE = 4

# Columns pulled from each per-event SCADA extract. Only "time_stamp" and
# "asset_id" are strictly required (see validate_timeseries); status_type_id
# is read opportunistically for data-quality diagnostics.
TIMESERIES_METADATA_COLUMNS = ["time_stamp", "asset_id", "status_type_id"]
TIMESERIES_REQUIRED_COLUMNS = ["time_stamp", "asset_id"]

# =============================================================================
# Canonical Schema
# =============================================================================

# Internal columns used during construction (validation, diagnostics)
_INTERNAL_COLUMNS = [
    "source_dataset",
    "wind_farm",
    "event_id",
    "dataset_file",
    "asset_id",
    "component",
    "event_label",
    "event_observed",
    "event_start",
    "event_end",
    "operating_hours",
    "n_samples",
]

# Final exported columns (schema-compliant: only 5 required columns)
CANONICAL_COLUMNS = [
    "operator_id",
    "turbine_id",
    "component",
    "time_to_event_hours",
    "event_observed",
]

@dataclass
class CanonicalEventRecord:
    """
    One row of the canonical reliability dataset (internal representation).

    Contains all fields used for validation and diagnostics; exported
    dataframe filters to CANONICAL_COLUMNS only.
    """

    source_dataset: str
    wind_farm: str
    event_id: int
    dataset_file: str
    asset_id: str
    component: str
    event_label: str
    event_observed: int
    event_start: pd.Timestamp
    event_end: pd.Timestamp
    operating_hours: float
    n_samples: int

    def to_dict(self) -> Dict[str, object]:
        return {column: getattr(self, column) for column in _INTERNAL_COLUMNS}

# =============================================================================
# Component Mapping
# =============================================================================
#
# Order matters: normalize_component() returns the *first* matching keyword,
# so earlier entries take precedence over later ones when a description
# contains more than one keyword (e.g. "Generator bearing failure" matches
# "bearing" before it would match "generator"). The first ten entries
# reproduce the original mapping exactly; the rest extend coverage based on
# the actual free-text vocabulary observed across all three wind farms
# (see 01_dataset_recon.ipynb, Wind Farm C event descriptions).

COMPONENT_KEYWORDS = {
    "gearbox": "Gearbox",
    "bearing": "Bearing",
    "generator": "Generator",
    "transformer": "Transformer",
    "hydraulic": "Hydraulic",
    "converter": "Converter",
    "electrical": "Electrical",
    "blade": "Blade",
    "rotor": "Rotor",
    "temperature": "Thermal",
    # Extended coverage (appended, lower precedence than the original set):
    "pitch": "Pitch",
    "yaw": "Yaw",
    "brake": "Brake",
    "oil": "Lubrication",
    "cooling": "Cooling",
    "coupling": "Coupling",
    "grounding": "Grounding",
    "communication": "Control",
    "control": "Control",
}

# =============================================================================
# Component Utilities
# =============================================================================

def normalize_component(description: Optional[str]) -> str:
    """
    Convert raw CARE event descriptions into standardized
    reliability component categories.

    Parameters
    ----------
    description
        Raw event description. May be None / NaN (~50-60% of events across
        all three farms have no description).

    Returns
    -------
    str
        Canonical component name. Falls back to DEFAULT_COMPONENT when the
        description is missing or matches no known keyword.
    """
    if pd.isna(description):
        return DEFAULT_COMPONENT

    description = str(description).strip().lower()

    if description == "":
        return DEFAULT_COMPONENT

    for keyword, component in COMPONENT_KEYWORDS.items():
        if keyword in description:
            return component

    return DEFAULT_COMPONENT

# =============================================================================
# Event Utilities
# =============================================================================

def event_to_observed(label: object) -> int:
    """
    Convert a CARE event_label into a right-censoring indicator.

    "anomaly" -> 1 (failure observed)
    anything else (in practice, "normal") -> 0 (censored)
    """
    return 1 if str(label).strip().lower() == "anomaly" else 0

# =============================================================================
# Time-Series Validation
# =============================================================================

def validate_sampling_interval(
    timestamps: pd.Series,
    raise_on_error: bool = True,
) -> float:
    """
    Verify that a SCADA extract uses a (modally) constant 10-minute
    sampling interval, tolerating a small number of gaps/irregularities.

    Parameters
    ----------
    timestamps
        The time_stamp column of a single per-event SCADA extract.
    raise_on_error
        If True (default), raise CAREValidationError when the *modal*
        interval isn't 10 minutes. If False, log a warning instead and
        continue -- useful for exploratory loads of partial / dirty data.

    Returns
    -------
    float
        The number of non-modal intervals detected (0 for a perfectly
        regular series), returned so callers can log/aggregate data
        quality without re-computing it.

    Raises
    ------
    CAREValidationError
        If ``raise_on_error`` is True and the modal interval isn't
        10 minutes.
    """
    ts = pd.to_datetime(timestamps).sort_values()
    intervals = ts.diff().dropna()

    if len(intervals) == 0:
        return 0.0

    modal_interval = intervals.mode().iloc[0]
    modal_seconds = modal_interval.total_seconds()
    n_irregular = int((intervals != modal_interval).sum())

    if modal_seconds != EXPECTED_INTERVAL_SECONDS:
        message = (
            f"Expected a modal {EXPECTED_INTERVAL_MINUTES}-minute sampling "
            f"interval but detected {modal_seconds / 60:.1f} minutes "
            f"({n_irregular} of {len(intervals)} intervals are irregular)."
        )
        if raise_on_error:
            raise CAREValidationError(message)
        logger.warning(message)

    elif n_irregular > 0:
        logger.debug(
            "%d/%d intervals deviate from the modal %d-minute cadence "
            "(gaps in the SCADA record); modal cadence is otherwise intact.",
            n_irregular, len(intervals), EXPECTED_INTERVAL_MINUTES,
        )

    return float(n_irregular)

# =============================================================================
# Operating Time
# =============================================================================

def compute_operating_hours(
    dataframe: pd.DataFrame,
    strict: bool = True,
) -> float:
    """
    Compute the operating (exposure) duration of an event window, in hours.

    The CARE dataset uses 10-minute intervals, so:

        operating_hours = n_samples / 6.0

    This counts *valid recorded SCADA samples*, not raw wall-clock elapsed
    time -- if you need the latter for cross-validation, see
    ``compute_elapsed_calendar_hours``.

    Parameters
    ----------
    dataframe
        A single per-event SCADA extract containing a "time_stamp" column.
    strict
        Forwarded to validate_sampling_interval; set False to warn instead
        of raising on irregular cadence.
    """
    validate_sampling_interval(dataframe["time_stamp"], raise_on_error=strict)
    return len(dataframe) / 6.0

def compute_elapsed_calendar_hours(dataframe: pd.DataFrame) -> float:
    """
    Compute the wall-clock hours spanned by an event window
    (max(time_stamp) - min(time_stamp)), for diagnostic comparison against
    ``compute_operating_hours``. A large discrepancy between the two
    indicates missing SCADA samples within the nominal event window.
    """
    ts = pd.to_datetime(dataframe["time_stamp"])
    if len(ts) < 2:
        return 0.0
    return (ts.max() - ts.min()).total_seconds() / 3600.0

# =============================================================================
# Dataset Validation
# =============================================================================

def validate_required_columns(dataframe: pd.DataFrame, required: Sequence[str]) -> None:
    """Verify required columns exist, raising with the full missing set."""
    missing = [c for c in required if c not in dataframe.columns]
    if missing:
        raise CAREValidationError(f"Missing columns: {missing}")

def validate_asset_id(dataframe: pd.DataFrame) -> str:
    """Ensure every CARE event's SCADA extract contains exactly one turbine."""
    assets = dataframe["asset_id"].unique()
    if len(assets) != 1:
        raise CAREValidationError(
            f"Each CARE event must contain exactly one asset; found {len(assets)}: "
            f"{list(assets)}"
        )
    return str(assets[0])

def validate_event_info(dataframe: pd.DataFrame) -> None:
    """Validate a farm's event_info.csv against its known 7-column schema."""
    required = [
        "event_id",
        "event_label",
        "event_start",
        "event_end",
        "event_description",
    ]
    validate_required_columns(dataframe, required)

def validate_timeseries(dataframe: pd.DataFrame) -> None:
    """Validate a single per-event CARE SCADA extract."""
    validate_required_columns(dataframe, TIMESERIES_REQUIRED_COLUMNS)
    validate_asset_id(dataframe)
    validate_sampling_interval(dataframe["time_stamp"], raise_on_error=False)

# =============================================================================
# Path Utilities
# =============================================================================

def discover_care_root(start: Optional[Path] = None) -> Path:
    """
    Automatically locate the CARE dataset root by searching for
    event_info.csv files and inferring their common ancestor.

    Unlike a fixed ``parents[N]`` offset, this works regardless of exactly
    how deeply each wind farm directory is nested (the real CARE archive
    happens to double-nest each farm, e.g. ".../Wind Farm A/Wind Farm A/",
    but this function does not hard-code that assumption).

    Parameters
    ----------
    start
        Directory to search from (recursively). Defaults to the current
        working directory.

    Raises
    ------
    CAREDiscoveryError
        If no event_info.csv files are found, or if the files found do not
        share a consistent dataset root.
    """
    if start is None:
    # Project root = .../VRATA
        start = Path(__file__).resolve().parents[2]
    else:
        start = Path(start).resolve()

    candidates = sorted(start.rglob(EVENT_INFO_FILENAME))

    if not candidates:
        raise CAREDiscoveryError(
            f"Unable to locate the CARE dataset: no '{EVENT_INFO_FILENAME}' "
            f"files found under {start}."
        )

    farm_dirs = [c.parent for c in candidates]

    if len(farm_dirs) == 1:
        # Not enough siblings to infer a common path; fall back to the
        # known CARE nesting depth (<root>/<Wind Farm X>/<Wind Farm X>/...).
        root = farm_dirs[0].parents[1] if len(farm_dirs[0].parents) > 1 else farm_dirs[0].parent
    else:
        root = Path(os.path.commonpath([str(d) for d in farm_dirs]))

    if len(candidates) != EXPECTED_FARM_COUNT:
        logger.warning(
            "Expected %d wind farm(s) but found %d '%s' file(s) under %s. "
            "Proceeding with a partial dataset.",
            EXPECTED_FARM_COUNT, len(candidates), EVENT_INFO_FILENAME, root,
        )

    logger.info("Discovered CARE dataset root: %s", root)
    logger.info("Detected wind farms:")

    for farm in sorted(root.rglob("event_info.csv")):
        logger.info("  %s", farm.parent)
    return root

def discover_farm_paths(care_root: Path) -> Dict[str, Path]:
    """
    Find each wind farm's directory under a known CARE root.

    Farm identifiers are derived from the last whitespace-separated token
    of the directory name (e.g. "Wind Farm A" -> "A"), matching the
    convention used throughout the recon notebook.

    Returns
    -------
    Dict[str, Path]
        Mapping of farm identifier -> farm directory, sorted by identifier.
    """
    care_root = Path(care_root)
    event_info_files = sorted(care_root.rglob(EVENT_INFO_FILENAME))

    if not event_info_files:
        raise CAREDiscoveryError(
            f"No '{EVENT_INFO_FILENAME}' files found under {care_root}."
        )

    farm_paths: Dict[str, Path] = {}
    for f in event_info_files:
        farm_dir = f.parent
        farm_id = farm_dir.name.split()[-1]

        if farm_id in farm_paths and farm_paths[farm_id] != farm_dir:
            raise CAREDiscoveryError(
                f"Ambiguous farm identifier '{farm_id}': matches both "
                f"{farm_paths[farm_id]} and {farm_dir}."
            )
        farm_paths[farm_id] = farm_dir

    return dict(sorted(farm_paths.items()))

# =============================================================================
# CARELoader
# =============================================================================

class CARELoader:
    """
    High-level orchestrator that loads, validates, and canonicalizes the
    CARE wind turbine reliability dataset into the (time_to_event,
    event_observed) ground truth required by the centralized Weibull MLE
    benchmark.

    Examples
    --------
    >>> loader = CARELoader()                     # auto-discovers the root
    >>> canonical = loader.load_all()
    >>> loader.summary(canonical)
    >>> loader.export(canonical, "care_canonical.parquet")
    """

    def __init__(
        self,
        care_root: Optional[Path] = None,
        farms: Optional[List[str]] = None,
        strict_sampling: bool = True,
        load_full_timeseries: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        care_root
            Path to the CARE_To_Compare root directory. Auto-discovered
            from the current working directory if omitted.
        farms
            Restrict loading to these farm identifiers (e.g. ["A", "B"]).
            Defaults to every farm discovered under care_root.
        strict_sampling
            If True (default), raise on non-10-minute modal sampling
            intervals. If False, warn and continue -- useful when working
            with a known-imperfect subset of the data.
        load_full_timeseries
            If True, load every column of each per-event SCADA extract
            instead of just the lean metadata columns. Substantially
            slower (some farm C extracts have 950+ columns) and not
            needed for the Weibull benchmark, but available for future
            SCADA-based modeling work.
        """
        self.care_root = Path(care_root) if care_root is not None else discover_care_root()
        self.strict_sampling = strict_sampling
        self.load_full_timeseries = load_full_timeseries

        self.farm_paths: Dict[str, Path] = discover_farm_paths(self.care_root)

        if farms is not None:
            unknown = sorted(set(farms) - set(self.farm_paths))
            if unknown:
                raise CAREDiscoveryError(
                    f"Unknown farm(s) requested: {unknown}. "
                    f"Available: {sorted(self.farm_paths)}"
                )
            self.farm_paths = {f: p for f, p in self.farm_paths.items() if f in farms}

        # Store internal dataframe for validation/summary operations
        self.internal_df: Optional[pd.DataFrame] = None

        logger.info(
            "CARELoader initialized | root=%s | farms=%s",
            self.care_root, sorted(self.farm_paths),
        )

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #

    def load_event_info(self, farm: str) -> pd.DataFrame:
        """Load and validate a single farm's event_info.csv."""
        path = self.farm_paths[farm] / EVENT_INFO_FILENAME
        dataframe = pd.read_csv(path, sep=CSV_SEPARATOR, encoding="utf-8")
        validate_event_info(dataframe)
        return dataframe

    def _resolve_dataset_path(self, farm: str, event_id: int) -> Path:
        """Locate the SCADA extract for a given farm/event_id pair."""
        candidate = (
            self.farm_paths[farm] / DATASETS_DIR_NAME
            / f"{event_id}{DATASET_FILE_SUFFIX}"
        )
        if not candidate.exists():
            raise CAREDiscoveryError(
                f"Missing SCADA extract for farm {farm}, event_id={event_id}: "
                f"{candidate}"
            )
        return candidate

    def _load_timeseries(self, dataset_path: Path) -> pd.DataFrame:
        """Load a single per-event SCADA extract (lean by default)."""
        if self.load_full_timeseries:
            dataframe = pd.read_csv(dataset_path, sep=CSV_SEPARATOR, encoding="utf-8")
        else:
            dataframe = pd.read_csv(
                dataset_path,
                sep=CSV_SEPARATOR,
                encoding="utf-8",
                usecols=lambda c: c in TIMESERIES_METADATA_COLUMNS,
            )
        validate_timeseries(dataframe)
        return dataframe

    def _build_canonical_record(
        self,
        farm: str,
        event_row: pd.Series,
        timeseries: pd.DataFrame,
        dataset_path: Path,
    ) -> CanonicalEventRecord:
        """Combine one event_info row and its SCADA extract into one record."""
        asset_id = validate_asset_id(timeseries)
        operating_hours = compute_operating_hours(timeseries, strict=self.strict_sampling)
        event_label = str(event_row["event_label"]).strip().lower()
        event_observed = event_to_observed(event_label)

        self._check_status_consistency(
            farm=farm,
            event_id=int(event_row["event_id"]),
            timeseries=timeseries,
            event_observed=event_observed,
        )

        return CanonicalEventRecord(
            source_dataset=SOURCE_DATASET,
            wind_farm=farm,
            event_id=int(event_row["event_id"]),
            dataset_file=dataset_path.name,
            asset_id=asset_id,
            component=normalize_component(event_row.get("event_description")),
            event_label=event_label,
            event_observed=event_observed,
            event_start=pd.to_datetime(event_row["event_start"]),
            event_end=pd.to_datetime(event_row["event_end"]),
            operating_hours=operating_hours,
            n_samples=len(timeseries),
        )

    def _check_status_consistency(
        self,
        farm: str,
        event_id: int,
        timeseries: pd.DataFrame,
        event_observed: int,
    ) -> None:
        """
        Non-blocking data-quality diagnostic: cross-check the event-level
        anomaly label against the turbine-reported status_type_id channel,
        where available. Never raises -- only logs.
        """
        if "status_type_id" not in timeseries.columns:
            return

        anomaly_fraction = float((timeseries["status_type_id"] == STATUS_ANOMALY_CODE).mean())
        status_failure = (timeseries["status_type_id"] == STATUS_ANOMALY_CODE).any()

        if event_observed == 0 and anomaly_fraction > 0.5:
            logger.warning(
                "Farm %s event_id=%s is labeled 'normal' but %.0f%% of its "
                "SCADA samples report status_type_id == %d.",
                farm, event_id, anomaly_fraction * 100, STATUS_ANOMALY_CODE,
            )
        elif event_observed == 1 and not status_failure:
            logger.debug(
                "Farm %s event_id=%s is labeled 'anomaly' but no SCADA "
                "samples report status_type_id == %d (label likely reflects "
                "a downstream/manual determination, not the live status flag).",
                farm, event_id, STATUS_ANOMALY_CODE,
            )

    def load_farm(self, farm: str) -> pd.DataFrame:
        """Load, validate, and canonicalize every event for a single farm."""
        if farm not in self.farm_paths:
            raise CAREDiscoveryError(
                f"Farm '{farm}' is not among the discovered farms: "
                f"{sorted(self.farm_paths)}"
            )

        event_info = self.load_event_info(farm)
        records: List[Dict[str, object]] = []
        skipped: List[Dict[str, object]] = []

        for _, row in event_info.iterrows():
            event_id = int(row["event_id"])
            try:
                dataset_path = self._resolve_dataset_path(farm, event_id)
                timeseries = self._load_timeseries(dataset_path)
                record = self._build_canonical_record(farm, row, timeseries, dataset_path)
                records.append(record.to_dict())
            except (CAREDatasetError, ValueError, FileNotFoundError) as exc:
                logger.warning("Skipping farm=%s event_id=%s: %s", farm, event_id, exc)
                skipped.append({"farm": farm, "event_id": event_id, "reason": str(exc)})

        if skipped:
            logger.warning(
                "Farm %s: %d/%d events skipped due to errors.",
                farm, len(skipped), len(event_info),
            )

        return pd.DataFrame.from_records(records, columns=_INTERNAL_COLUMNS)

    def load_all(self) -> pd.DataFrame:
        """Load, validate, and canonicalize every event across all farms."""
        frames = [self.load_farm(farm) for farm in sorted(self.farm_paths)]
        internal_df = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=_INTERNAL_COLUMNS)
        )
        self.validate_canonical(internal_df)
        
        # Store internal dataframe for summary/diagnostics
        self.internal_df = internal_df
        
        # Convert internal representation to canonical export schema.
        # Note: operator_id is a TEMPORARY PLACEHOLDER for wind_farm.
        # Long term, wind farms may be partitioned into multiple operators.
        canonical = internal_df[[
            "wind_farm",
            "asset_id",
            "component",
            "operating_hours",
            "event_observed",
        ]].copy()
        
        # Map internal columns to canonical export schema
        canonical["operator_id"] = canonical["wind_farm"]
        canonical["turbine_id"] = canonical["asset_id"]
        canonical["time_to_event_hours"] = canonical["operating_hours"]
        
        # Select only the 5 canonical columns in the required order
        canonical = canonical[[
            "operator_id",
            "turbine_id",
            "component",
            "time_to_event_hours",
            "event_observed",
        ]]
        
        # Sort for deterministic, reproducible export
        canonical = canonical.sort_values(
            by=["operator_id", "turbine_id", "time_to_event_hours"],
            ignore_index=True,
        )
        
        return canonical

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #

    def validate_canonical(self, dataframe: pd.DataFrame) -> None:
        """
        Validate the fully-assembled canonical dataset (internal representation).

        Raises
        ------
        CAREValidationError
            If required columns are missing, operating_hours is
            non-positive/missing, event_observed isn't binary, or
            (wind_farm, event_id) pairs are duplicated.
        """
        if dataframe.empty:
            logger.warning("Canonical dataframe is empty -- no events were successfully loaded.")
            return

        missing_cols = [c for c in _INTERNAL_COLUMNS if c not in dataframe.columns]
        if missing_cols:
            raise CAREValidationError(f"Canonical dataframe missing columns: {missing_cols}")

        bad_hours = dataframe["operating_hours"].isna() | (dataframe["operating_hours"] <= 0)
        if bad_hours.any():
            raise CAREValidationError(
                "Non-positive or missing operating_hours detected for:\n"
                f"{dataframe.loc[bad_hours, ['wind_farm', 'event_id']].to_string(index=False)}"
            )

        if not dataframe["event_observed"].isin([0, 1]).all():
            raise CAREValidationError("event_observed column must be binary (0/1).")

        duplicates = dataframe.duplicated(subset=["wind_farm", "event_id"])
        if duplicates.any():
            raise CAREValidationError(
                "Duplicate (wind_farm, event_id) pairs detected:\n"
                f"{dataframe.loc[duplicates, ['wind_farm', 'event_id']].to_string(index=False)}"
            )

        logger.info(
            "Canonical dataset validated OK | events=%d | farms=%d",
            len(dataframe), dataframe["wind_farm"].nunique(),
        )

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def summary(self, dataframe: pd.DataFrame = None) -> pd.DataFrame:
        """Per-farm event counts, censoring rate, and operating-hour stats.
        
        Uses the internally-stored dataframe if available (recommended),
        or accepts an explicit internal dataframe argument.
        """
        # Use stored internal dataframe if no argument provided
        if dataframe is None:
            if self.internal_df is None:
                logger.warning(
                    "summary() called without data and no internal_df stored. "
                    "Call load_all() first or pass the internal dataframe explicitly."
                )
                return pd.DataFrame(
                    columns=[
                        "wind_farm", "n_events", "n_failures", "censoring_rate",
                        "mean_operating_hours", "median_operating_hours",
                        "min_operating_hours", "max_operating_hours",
                    ]
                )
            dataframe = self.internal_df
        
        if dataframe.empty:
            return pd.DataFrame(
                columns=[
                    "wind_farm", "n_events", "n_failures", "censoring_rate",
                    "mean_operating_hours", "median_operating_hours",
                    "min_operating_hours", "max_operating_hours",
                ]
            )

        grouped = dataframe.groupby("wind_farm").agg(
            n_events=("event_id", "count"),
            n_failures=("event_observed", "sum"),
            censoring_rate=("event_observed", lambda s: 1.0 - s.mean()),
            mean_operating_hours=("operating_hours", "mean"),
            median_operating_hours=("operating_hours", "median"),
            min_operating_hours=("operating_hours", "min"),
            max_operating_hours=("operating_hours", "max"),
        ).round(3)

        return grouped.reset_index()

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #

    def export(self, dataframe: pd.DataFrame, output_path: Path, fmt: str = "parquet") -> Path:
        """
        Export the canonical dataset.

        Parameters
        ----------
        output_path
            Destination file path.
        fmt
            "parquet" (default) or "csv". If "parquet" is requested but no
            Parquet engine (pyarrow / fastparquet) is installed, falls
            back to CSV automatically and logs a warning rather than
            crashing.

        Returns
        -------
        Path
            The path actually written (may differ from output_path if a
            Parquet -> CSV fallback occurred).
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = fmt.lower()

        if fmt == "parquet":
            try:
                dataframe.to_parquet(output_path, index=False)
                logger.info("Exported canonical dataset to Parquet: %s", output_path)
                return output_path
            except ImportError:
                fallback_path = output_path.with_suffix(".csv")
                logger.warning(
                    "No Parquet engine (pyarrow/fastparquet) is installed; "
                    "falling back to CSV: %s",
                    fallback_path,
                )
                dataframe.to_csv(fallback_path, index=False)
                return fallback_path
        elif fmt == "csv":
            dataframe.to_csv(output_path, index=False)
            logger.info("Exported canonical dataset to CSV: %s", output_path)
            return output_path
        else:
            raise ValueError(f"Unsupported export format: {fmt!r}. Use 'parquet' or 'csv'.")

# =============================================================================
# Functional convenience API
# =============================================================================

def load_care_dataset(
    care_root: Optional[Path] = None,
    farms: Optional[List[str]] = None,
    strict_sampling: bool = True,
) -> pd.DataFrame:
    """
    One-call convenience wrapper around CARELoader for scripts and notebooks
    that don't need the class's finer-grained control.

    >>> df = load_care_dataset()
    """
    return CARELoader(
        care_root=care_root,
        farms=farms,
        strict_sampling=strict_sampling,
    ).load_all()

# =============================================================================
# CLI
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="care_loader",
        description=(
            "Load, validate, and canonicalize the CARE wind turbine "
            "reliability dataset into a (time_to_event, event_observed) "
            "ground-truth table."
        ),
    )
    parser.add_argument(
        "--care-root", type=Path, default=None,
        help="Path to the CARE_To_Compare root directory. Auto-discovered "
             "from the current directory if omitted.",
    )
    parser.add_argument(
        "--farms", type=str, default=None,
        help="Comma-separated farm identifiers to load, e.g. 'A,B'. "
             "Defaults to every farm discovered under --care-root.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("care_canonical.parquet"),
        help="Output file path for the canonical dataset.",
    )
    parser.add_argument(
        "--format", choices=["parquet", "csv"], default="parquet",
        help="Export format (falls back to CSV automatically if no Parquet "
             "engine is installed).",
    )
    parser.add_argument(
        "--no-strict-sampling", action="store_true",
        help="Warn instead of raising on non-10-minute modal sampling intervals.",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser

def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logger.setLevel(args.log_level)

    farms = [f.strip() for f in args.farms.split(",")] if args.farms else None

    try:
        loader = CARELoader(
            care_root=args.care_root,
            farms=farms,
            strict_sampling=not args.no_strict_sampling,
        )
        canonical = loader.load_all()
    except CAREDatasetError as exc:
        logger.error("Failed to load CARE dataset: %s", exc)
        return 1

    if canonical.empty:
        logger.error("No events were successfully loaded; nothing to export.")
        return 1

    print("\nPer-farm summary:")
    print(loader.summary().to_string(index=False))

    output_path = loader.export(canonical, args.output, fmt=args.format)
    print(f"\nCanonical dataset ({len(canonical)} events) written to: {output_path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())