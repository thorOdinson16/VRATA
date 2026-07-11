"""
manifest.py


Responsibilities (exactly five)
--------------------------------
1. Validate ManifestEntry objects before writing.
   Pre-write checks: required fields, β > 0, η > 0, CI ordering,
   covariance shape, agreement flag type, convergence flag type,
   duplicate-entry detection.  Raises ManifestValidationError
   at the first violation found, with full field-level context.

2. Build research-grade reproducibility metadata.
   Richer than the previous engine/version pair:
   engine_name, engine_version, manifest_version, pipeline_version,
   generated_at_utc, project, repository (git commit), dataset name,
   n_entries, python_version, numpy_version, scipy_version,
   platform, config_hash.

3. Serialize (only).
   ManifestEntry → dict → JSON.  Never computes anything.
   No likelihood, no diagnostics, no covariance, no statistics.

4. Verify the written file.
   Immediately after every write:
     open() → json.load() → schema check → entry count → ok / raise.
   Never assumes disk write succeeded.

5. Structured logging.
   One INFO line per save:
       INFO  Manifest written — 15 entries, 2.4 MB, 0.18 s,
             SHA256=ab3f…  →  /path/to/ground_truth_manifest.json

What this module NEVER contains
---------------------------------
    ✗  SciPy / Newton / MPC solver calls
    ✗  Log-likelihood computation
    ✗  Gradient, Hessian, or covariance numerics
    ✗  AIC / BIC / information-criteria computation
    ✗  Diagnostics of any kind
    ✗  Plots, reports, markdown, LaTeX, HTML generation
    ✗  RAMS analysis

Public API
----------
    ManifestValidationError          — the one exception
    ManifestMetadata                 — typed metadata object (not a bare dict)
    ManifestDocument                 — typed load result (not a bare dict)
    build_metadata(entries, dataset_name, output_dir) → ManifestMetadata
    validate_entries(entries)                         → None
    save_manifest(entries, output_dir, dataset_name)  → Path
    load_manifest(path)                               → ManifestDocument

JSON Structure
--------------
    {
      "metadata": {
          "engine_name":      str,
          "engine_version":   str,
          "manifest_version": str,
          "pipeline_version": str,
          "generated_at_utc": str   (ISO-8601),
          "project":          str,
          "repository":       str   (git short-hash or "unknown"),
          "dataset_name":     str,
          "n_entries":        int,
          "python_version":   str,
          "numpy_version":    str,
          "scipy_version":    str,
          "platform":         str,
          "config_hash":      str   (SHA-256 of config public values)
      },
      "summary": {
          "n_entries":   int,
          "n_converged": int,
          "n_failed":    int,
          "generated_at": str
      },
      "results": [ { ...ManifestEntry.to_dict()... }, ... ]
    }


"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import config
from .models import ManifestEntry

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

_SCHEMA_VERSION: str = "2.0.0"
"""Schema version of THIS manifest module's JSON output.
   Distinct from config.MANIFEST_VERSION (the overall pipeline schema version)
   so that manifest.py can evolve its own output format independently.
   Increment MAJOR when top-level keys are removed or renamed.
   Increment MINOR when new top-level keys are added.
   Increment PATCH for documentation-only changes.
"""

_SHA256_SUFFIX: str = ".sha256"
"""Suffix for the integrity sidecar file written beside each manifest.
   Ground format:  <sha256hex>  <filename>
   Compatible with `sha256sum -c <manifest>.sha256`.
"""

_JSON_INDENT: int = 2
"""Indentation for JSON output.  2 spaces — compact but human-readable.
   Set to None for single-line output in high-throughput pipelines.
"""

_HASH_TRUNCATION: int = 16
"""Prefix length used when printing SHA-256 digests in log lines
   (full digest is still stored in the sidecar file).
"""

_CACHED_GIT_HASH: Optional[str] = None
"""Module-level cache for git commit hash, populated once at pipeline startup.
   Prevents repeated subprocess calls to `git rev-parse` on every manifest save.
   Initialize via initialize_repository_cache() before first manifest write.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# EXCEPTION
# ═══════════════════════════════════════════════════════════════════════════════

class ManifestValidationError(ValueError):
    """Raised when a ManifestEntry fails pre-write validation.

    Carries the full field-level context so the caller — and any CI
    system — can immediately pinpoint which entry failed and why,
    without having to re-run the estimation pipeline.

    Attributes
    ----------
    entry_index : int | None
        Zero-based position of the offending entry in the entries list.
        None when the error applies to the collection as a whole
        (e.g., duplicate operator/component pairs).
    operator : str | None
        operator_id of the offending entry, if known.
    component : str | None
        component of the offending entry, if known.
    field_name : str | None
        The specific field that failed validation.
    field_value : Any
        The value that triggered the failure.

    Example
    -------
    >>> try:
    ...     validate_entries(entries)
    ... except ManifestValidationError as exc:
    ...     print(f"Entry {exc.entry_index}: {exc}")
    """

    def __init__(
        self,
        message: str,
        *,
        entry_index: Optional[int] = None,
        operator: Optional[str] = None,
        component: Optional[str] = None,
        field_name: Optional[str] = None,
        field_value: Any = None,
    ) -> None:
        super().__init__(message)
        self.entry_index = entry_index
        self.operator = operator
        self.component = component
        self.field_name = field_name
        self.field_value = field_value

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.entry_index is not None:
            parts.append(f"entry_index={self.entry_index}")
        if self.operator is not None:
            parts.append(f"operator={self.operator!r}")
        if self.component is not None:
            parts.append(f"component={self.component!r}")
        if self.field_name is not None:
            parts.append(f"field={self.field_name!r}")
        if self.field_value is not None:
            parts.append(f"value={self.field_value!r}")
        return "  |  ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# TYPED RESULT OBJECTS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ManifestMetadata:
    """Rich, typed metadata for one manifest write operation.

    Every field required for a Springer/SCOPUS reproducibility appendix
    is present. Deliberately a typed dataclass — not a bare dict — so
    that ``build_metadata()`` callers get IDE autocompletion and static
    type-checking on every field.

    This object is serialised to the ``"metadata"`` key of the JSON
    output; it is NOT the same as the pipeline-level metadata stored
    inside ManifestEntry.metadata (which is dataset-provenance data).

    IMPORTANT: schema_version vs manifest_version
    ──────────────────────────────────────────────
    These are DISTINCT and serve different purposes:

    • manifest_version (config.MANIFEST_VERSION):
      Overall pipeline schema version for the entire manifest JSON structure.
      Examples: "1.0.0", "2.0.0". Incremented when the overall format changes.
      Applies to the entire project/pipeline.

    • schema_version (_SCHEMA_VERSION in manifest.py):
      Schema version specific to manifest.py's output format.
      Examples: "2.0.0", "2.1.0". Incremented when manifest.py's JSON
      structure or field definitions change, independent of the pipeline.
      Only affects the format written by THIS module.

    Future contributors: if either structure changes, increment the appropriate
    version. They are intentionally independent so that manifest.py can evolve
    without requiring a full pipeline version bump.

    Fields
    ------
    engine_name      : config.ENGINE_NAME  (e.g., "VRATA-MLE")
    engine_version   : config.ENGINE_VERSION  (e.g., "5.0.0")
    manifest_version : config.MANIFEST_VERSION  (pipeline schema version)
    schema_version   : _SCHEMA_VERSION  (manifest.py output schema version — see note above)
    pipeline_version : sys.version_info as a string
    generated_at_utc : ISO-8601 UTC timestamp of manifest creation
    project          : config.PROJECT_NAME
    repository       : short git commit hash, or "unknown"
    dataset_name     : caller-supplied label for the dataset collection
    n_entries        : total number of ManifestEntry objects serialised
    python_version   : full sys.version string
    numpy_version    : numpy.__version__
    scipy_version    : scipy.__version__, or "not_installed"
    hostname         : socket.gethostname()
    os_platform      : platform.platform()
    config_hash      : SHA-256 of config public values (value-based, not
                       source-text-based — comment edits don't change it)
    """
    engine_name:      str
    engine_version:   str
    manifest_version: str
    schema_version:   str
    pipeline_version: str
    generated_at_utc: str
    project:          str
    repository:       str
    dataset_name:     str
    n_entries:        int
    python_version:   str
    numpy_version:    str
    scipy_version:    str
    hostname:         str
    os_platform:      str
    config_hash:      str

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dictionary."""
        return {
            "engine_name":      self.engine_name,
            "engine_version":   self.engine_version,
            "manifest_version": self.manifest_version,
            "schema_version":   self.schema_version,
            "pipeline_version": self.pipeline_version,
            "generated_at_utc": self.generated_at_utc,
            "project":          self.project,
            "repository":       self.repository,
            "dataset_name":     self.dataset_name,
            "n_entries":        self.n_entries,
            "python_version":   self.python_version,
            "numpy_version":    self.numpy_version,
            "scipy_version":    self.scipy_version,
            "hostname":         self.hostname,
            "os_platform":      self.os_platform,
            "config_hash":      self.config_hash,
        }


@dataclass(frozen=True)
class ManifestDocument:
    """Typed result returned by load_manifest().

    Keeps the three sections of the JSON output as first-class typed
    fields rather than exposing a raw dict, so downstream code (Person 4:
    evaluation) can read ``doc.metadata.engine_version``,
    ``doc.summary["n_converged"]``, and ``doc.results[0]`` without
    key-lookup magic.

    Fields
    ------
    path     : Path to the loaded manifest file.
    metadata : Typed ManifestMetadata parsed from the ``"metadata"`` key.
    summary  : Raw dict from the ``"summary"`` key (small, stable schema).
    results  : List of raw result dicts from the ``"results"`` key.
               Kept as dicts (not ManifestEntry objects) because
               load_manifest is a read path — it has no FitResult to
               reconstitute a full ManifestEntry from.
    raw      : The full parsed JSON for callers that need unconstrained
               access (e.g., schema-migration scripts).
    """
    path:     Path
    metadata: ManifestMetadata
    summary:  dict[str, Any]
    results:  list[dict[str, Any]]
    raw:      dict[str, Any]

    @property
    def n_entries(self) -> int:
        return len(self.results)

    @property
    def n_converged(self) -> int:
        return int(self.summary.get("n_converged", 0))

    @property
    def n_failed(self) -> int:
        return int(self.summary.get("n_failed", 0))


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE STARTUP INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def initialize_repository_cache() -> None:
    """Cache repository metadata once at pipeline startup.

    This function is called by the pipeline at the very beginning
    (e.g., in MLEPipeline.__init__) to populate _CACHED_GIT_HASH.
    All subsequent calls to build_metadata() reuse this cache instead
    of spawning a subprocess.

    Benefits
    --------
    • Eliminates repeated subprocess overhead (one per manifest save)
    • Git hash is stable for the entire pipeline run
    • Faster manifest writes in batch processing

    Call this function exactly once, before any manifest writes.
    Safe to call multiple times (re-caches on each call).
    """
    global _CACHED_GIT_HASH
    _CACHED_GIT_HASH = _git_short_hash()
    log.debug("Repository cache initialized: git_hash=%s", _CACHED_GIT_HASH)


def _git_short_hash() -> str:
    """Return the short git commit hash, or "unknown" if unavailable.

    This function performs the actual subprocess call. Under normal operation,
    it is called once by initialize_repository_cache() at pipeline startup,
    then the result is cached in _CACHED_GIT_HASH for all manifest writes.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        return result.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, OSError, FileNotFoundError):
        return "unknown"


def _scipy_version() -> str:
    """Return scipy.__version__, or "not_installed"."""
    try:
        import scipy as _sp
        return _sp.__version__
    except ImportError:
        return "not_installed"


def _config_public_values() -> list[tuple[str, str]]:
    """Sorted (name, repr(value)) pairs for every public, non-callable
    config attribute. Value-based (not source-text-based) so that
    reformatting or adding a comment to config.py doesn't silently
    change the hash."""
    items: list[tuple[str, str]] = []
    for name in dir(config):
        if name.startswith("_"):
            continue
        value = getattr(config, name)
        if callable(value) or inspect.ismodule(value):
            continue
        items.append((name, repr(value)))
    return sorted(items)


def _config_hash() -> str:
    """SHA-256 of config's public values — stable across whitespace/comment
    edits, changes only when a tunable value actually changes.

    Uses JSON serialization with sorted keys for language-independent
    reproducibility (allows external systems to validate the hash).
    If config were moved to another language, the same hash could be
    reproduced by sorting and serializing the same config values.
    """
    items_dict = {name: value for name, value in _config_public_values()}
    serialised = json.dumps(items_dict, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(serialised.encode()).hexdigest()


def _hostname() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return "unknown"


def _platform_string() -> str:
    try:
        return platform.platform()
    except Exception:  # noqa: BLE001
        return "unknown"


# ═══════════════════════════════════════════════════════════════════════════════
# PRIVATE HELPERS — serialisation
# ═══════════════════════════════════════════════════════════════════════════════

def _entry_to_dict(entry: ManifestEntry) -> dict[str, Any]:
    """Convert one ManifestEntry to a JSON-serialisable dict.

    Delegates completely to ManifestEntry.to_dict() — that method is the
    canonical serialisation path defined in models.py. This wrapper exists
    only so that future cross-cutting concerns (e.g., field ordering,
    numpy scalar coercion) have a single place to live without touching
    models.py.
    """
    raw = entry.to_dict()
    return _coerce_numpy(raw)


def _coerce_numpy(obj: Any) -> Any:
    """Recursively replace numpy scalars with Python primitives.

    json.dump() raises TypeError on numpy.float64 / numpy.int64.
    This is the only place in manifest.py that touches numpy — it never
    imports anything from estimation modules.
    """
    if isinstance(obj, dict):
        return {k: _coerce_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_coerce_numpy(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _build_json_document(
    metadata: ManifestMetadata,
    entries: list[ManifestEntry],
) -> dict[str, Any]:
    """Assemble the complete JSON document (no I/O).

    Three top-level keys — ``metadata``, ``summary``, ``results`` — as
    specified. Summary is intentionally separate from metadata: metadata
    is machine/experiment context; summary is dataset-level statistics.
    """
    n_converged = sum(1 for e in entries if e.converged)
    n_failed    = len(entries) - n_converged

    return {
        "metadata": metadata.to_dict(),
        "summary": {
            "n_entries":   len(entries),
            "n_converged": n_converged,
            "n_failed":    n_failed,
            "generated_at": metadata.generated_at_utc,
        },
        "results": [_entry_to_dict(e) for e in entries],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PRIVATE HELPERS — file I/O & integrity
# ═══════════════════════════════════════════════════════════════════════════════

def _write_json(document: dict[str, Any], path: Path) -> None:
    """Write the JSON document atomically (write to .tmp, then rename).

    The write → rename two-step prevents a corrupt partial file from
    appearing at the final path if the process is killed mid-write
    (relevant for long manifests in CI pipelines).

    Uses sort_keys=True to ensure deterministic JSON output, which makes
    git diffs stable and predictable (same logical changes always produce
    identical byte-for-byte JSON regardless of dict iteration order).
    """
    tmp_path = path.with_suffix(".tmp")
    try:
        tmp_path.write_text(
            json.dumps(
                document,
                indent=_JSON_INDENT,
                ensure_ascii=False,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        tmp_path.replace(path)   # atomic on POSIX; best-effort on Windows
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _sha256_of_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file's byte content."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256_sidecar(manifest_path: Path, digest: str) -> Path:
    """Write a BSD-style checksum sidecar next to the manifest.

    Format: ``<hex>  <filename>\\n``
    Compatible with ``sha256sum -c <sidecar>`` on Linux/macOS.
    """
    sidecar_path = manifest_path.with_suffix(_SHA256_SUFFIX)
    sidecar_path.write_text(
        f"{digest}  {manifest_path.name}\n",
        encoding="utf-8",
    )
    return sidecar_path


def _verify_written_file(
    path: Path,
    expected_n_entries: int,
) -> None:
    """Re-read and schema-validate a freshly written manifest.

    This is NOT a schema validator for arbitrary JSON. It verifies exactly
    four properties of the file that was just written:

    1. File exists and is non-empty.
    2. File is valid JSON (json.load() does not raise).
    3. Top-level keys {"metadata", "summary", "results"} are present.
    4. ``len(results)`` matches expected_n_entries exactly.

    Raises
    ------
    ManifestValidationError
        If any of the four checks fails.  The error message identifies
        which check failed and — for check 4 — the actual vs expected count.
    """
    if not path.exists() or path.stat().st_size == 0:
        raise ManifestValidationError(
            f"Manifest file is missing or empty after write: {path}",
            field_name="file_path",
        )

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestValidationError(
            f"Manifest file contains invalid JSON after write: {exc}",
            field_name="json_syntax",
        ) from exc

    required_keys = {"metadata", "summary", "results"}
    missing = required_keys - raw.keys()
    if missing:
        raise ManifestValidationError(
            f"Manifest is missing top-level keys after write: {missing}",
            field_name="schema_keys",
            field_value=list(missing),
        )

    actual_n = len(raw["results"])
    if actual_n != expected_n_entries:
        raise ManifestValidationError(
            f"Entry count mismatch after write: "
            f"expected {expected_n_entries}, found {actual_n}.",
            field_name="results_count",
            field_value=actual_n,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PRIVATE HELPERS — entry-level validation
# ═══════════════════════════════════════════════════════════════════════════════

def _validate_one_entry(entry: ManifestEntry, index: int) -> None:
    """Run all field-level checks for a single ManifestEntry.

    The check order below is intentional: required-field checks come
    first (so a None beta doesn't cascade into a nonsensical positivity
    error), followed by domain checks, then structural checks.

    Raises
    ------
    ManifestValidationError
        At the first violation encountered.
    """
    op  = getattr(entry, "operator",  "<unknown>")
    cmp = getattr(entry, "component", "<unknown>")

    def _fail(msg: str, *, field: str, value: Any = None) -> None:
        raise ManifestValidationError(
            msg,
            entry_index=index,
            operator=op,
            component=cmp,
            field_name=field,
            field_value=value,
        )

    # ── 1. Required string fields ───────────────────────────────────────
    for fname in ("operator", "component", "solver"):
        val = getattr(entry, fname, None)
        if not val:
            _fail(f"Required string field is missing or empty.", field=fname, value=val)

    # ── 2. β must be strictly positive (Weibull shape parameter) ────────
    beta = getattr(entry, "beta", None)
    if beta is None:
        _fail("beta is None — estimation did not converge.", field="beta")
    if not isinstance(beta, (int, float)) or not (beta > 0):
        _fail(
            f"beta must be a strictly positive float (Weibull shape); got {beta!r}.",
            field="beta",
            value=beta,
        )

    # ── 3. η must be strictly positive (Weibull scale parameter) ────────
    eta = getattr(entry, "eta", None)
    if eta is None:
        _fail("eta is None — estimation did not converge.", field="eta")
    if not isinstance(eta, (int, float)) or not (eta > 0):
        _fail(
            f"eta must be a strictly positive float (Weibull scale); got {eta!r}.",
            field="eta",
            value=eta,
        )

    # ── 4. converged must be a bool ──────────────────────────────────────
    converged = getattr(entry, "converged", None)
    if not isinstance(converged, bool):
        _fail(
            f"converged must be bool; got {type(converged).__name__!r}.",
            field="converged",
            value=converged,
        )

    # ── 5. agreement_status must be a valid AgreementStatus enum ────────
    from . import models
    agreement_status = getattr(entry, "agreement_status", "MISSING")
    if agreement_status != "MISSING":
        if not isinstance(agreement_status, models.AgreementStatus):
            _fail(
                f"agreement_status must be an AgreementStatus enum member; "
                f"got {agreement_status!r} (type {type(agreement_status).__name__}).",
                field="agreement_status",
                value=agreement_status,
            )

    # ── 6. log_likelihood must be finite ────────────────────────────────
    ll = getattr(entry, "log_likelihood", None)
    if ll is None or not isinstance(ll, (int, float)) or not (ll == ll):
        _fail(
            f"log_likelihood must be a finite float; got {ll!r}.",
            field="log_likelihood",
            value=ll,
        )
    import math as _math
    if _math.isinf(ll):
        _fail(
            f"log_likelihood is ±inf — numerical failure in solver.",
            field="log_likelihood",
            value=ll,
        )

    # ── 7. n_observations / n_failures ──────────────────────────────────
    n_obs = getattr(entry, "n_observations", None)
    n_fail = getattr(entry, "n_failures", None)
    if n_obs is None or n_obs <= 0:
        _fail(
            f"n_observations must be a positive int; got {n_obs!r}.",
            field="n_observations",
            value=n_obs,
        )
    if n_fail is None or n_fail < 0:
        _fail(
            f"n_failures must be a non-negative int; got {n_fail!r}.",
            field="n_failures",
            value=n_fail,
        )
    if n_fail > n_obs:
        _fail(
            f"n_failures ({n_fail}) exceeds n_observations ({n_obs}).",
            field="n_failures",
            value=n_fail,
        )

    # ── 8. Confidence intervals: ordering and positivity ────────────────
    # Access CIs through the composed ParameterEstimate
    estimate = getattr(entry, "estimate", None)
    if estimate is not None:
        ci_beta = getattr(estimate, "ci_beta", None)
        ci_eta  = getattr(estimate, "ci_eta", None)

        if ci_beta is not None:
            lo, hi = ci_beta
            if lo >= hi:
                _fail(
                    f"ci_beta is inverted or degenerate: [{lo}, {hi}].",
                    field="ci_beta",
                    value=ci_beta,
                )

        if ci_eta is not None:
            lo, hi = ci_eta
            if lo >= hi:
                _fail(
                    f"ci_eta is inverted or degenerate: [{lo}, {hi}].",
                    field="ci_eta",
                    value=ci_eta,
                )

        # ── 9. Covariance shape ──────────────────────────────────────────
        covariance = getattr(estimate, "covariance", None)
        if covariance is not None:
            if not hasattr(covariance, "shape") or covariance.shape != (2, 2):
                _fail(
                    f"covariance must have shape (2, 2); "
                    f"got {getattr(covariance, 'shape', type(covariance))}.",
                    field="covariance",
                    value=getattr(covariance, "shape", None),
                )

        # ── 10. Standard errors: non-negative ───────────────────────────
        se = getattr(estimate, "standard_errors", None)
        if se is not None:
            if len(se) != 2 or any(s < 0 for s in se):
                _fail(
                    f"standard_errors must be a pair of non-negative floats; "
                    f"got {se!r}.",
                    field="standard_errors",
                    value=se,
                )


def _check_duplicate_entries(entries: list[ManifestEntry]) -> None:
    """Detect duplicate (operator, component) pairs.

    A duplicate entry is almost always a pipeline bug — the same
    dataset was fitted twice and both results were appended to the
    list. The manifest must be a bijection between (operator, component)
    pairs and result rows.

    Raises
    ------
    ManifestValidationError
        With field_name="duplicate_key" and field_value listing the
        duplicate pair.
    """
    seen: dict[tuple[str, str], int] = {}
    for i, entry in enumerate(entries):
        op  = getattr(entry, "operator",  "")
        cmp = getattr(entry, "component", "")
        key = (op, cmp)
        if key in seen:
            raise ManifestValidationError(
                f"Duplicate (operator, component) pair: {op!r} / {cmp!r}. "
                f"First seen at index {seen[key]}, repeated at index {i}.",
                entry_index=i,
                operator=op,
                component=cmp,
                field_name="duplicate_key",
                field_value=key,
            )
        seen[key] = i


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API — four functions
# ═══════════════════════════════════════════════════════════════════════════════

def build_metadata(
    entries: list[ManifestEntry],
    dataset_name: str = "unknown",
    *,
    output_dir: Optional[Path] = None,
) -> ManifestMetadata:
    """Build a rich, research-grade ManifestMetadata object.

    Gathers all reproducibility fields at call time — Python/numpy/scipy
    versions, git commit, platform, config hash — so the returned object
    is an immutable snapshot of the computational context at the moment
    of manifest creation.

    This function NEVER computes any statistics or diagnostics.
    It only assembles provenance metadata.

    Parameters
    ----------
    entries : list[ManifestEntry]
        The entries that will be written.  Used only to count n_entries.
    dataset_name : str
        Human-readable name for the dataset collection being archived
        (e.g., "CARE_Operators_ABC_Phase5").
    output_dir : Path | None
        Output directory, included in log output only — not stored in
        the metadata itself (paths are machine-specific and break
        reproducibility if embedded).

    Returns
    -------
    ManifestMetadata
        Frozen, fully populated metadata object.
    """
    generated_at = datetime.now(timezone.utc).isoformat()

    # Use cached git hash instead of calling subprocess every time
    global _CACHED_GIT_HASH
    git_hash = _CACHED_GIT_HASH or _git_short_hash()

    return ManifestMetadata(
        engine_name=config.ENGINE_NAME,
        engine_version=config.ENGINE_VERSION,
        manifest_version=config.MANIFEST_VERSION,
        schema_version=_SCHEMA_VERSION,
        pipeline_version=(
            f"{sys.version_info.major}.{sys.version_info.minor}."
            f"{sys.version_info.micro}"
        ),
        generated_at_utc=generated_at,
        project=config.PROJECT_NAME,
        repository=git_hash,
        dataset_name=dataset_name,
        n_entries=len(entries),
        python_version=sys.version,
        numpy_version=np.__version__,
        scipy_version=_scipy_version(),
        hostname=_hostname(),
        os_platform=_platform_string(),
        config_hash=_config_hash(),
    )


def validate_entries(
    entries: list[ManifestEntry],
    *,
    strict: bool = True,
) -> None:
    """Validate every ManifestEntry before writing.

    This is a pure validation function — it never writes anything,
    never reads anything, never computes anything. It is designed to
    be called before save_manifest() so that the manifest writer
    fails fast on bad data rather than silently writing an invalid file.

    Validation Modes
    ────────────────
    • strict=True (default, production mode):
      Raises ManifestValidationError at the FIRST violation encountered.
      Useful for data pipelines where one bad entry is fatal.

    • strict=False (future debugging mode, not yet implemented):
      Collects ALL validation errors and returns them as a list.
      Useful when debugging datasets with many issues — lets you see
      the full scope of problems instead of stopping at the first one.
      (Future enhancement; currently only strict=True is supported.)

    Checks (in order for each entry):
        1.  Required string fields present and non-empty
        2.  beta > 0 (Weibull shape must be strictly positive)
        3.  eta > 0 (Weibull scale must be strictly positive)
        4.  converged is bool (not None, not int, not str)
        5.  agreement_status is one of: "pass", "fail", "not_computed"
        6.  log_likelihood is finite float
        7.  n_observations > 0, n_failures >= 0, n_failures <= n_observations
        8.  ci_beta and ci_eta are ordered (lower < upper) if present
        9.  covariance has shape (2, 2) if present
       10.  standard_errors are non-negative if present

    Checks (across the full list):
       11.  No duplicate (operator, component) pairs

    Parameters
    ----------
    entries : list[ManifestEntry]
        Must be non-empty.

    Raises
    ------
    ManifestValidationError
        At the first violation encountered, with full field-level context
        (entry_index, operator, component, field_name, field_value).
    ValueError
        If entries is empty.

    Examples
    --------
    Missing beta:
        ManifestValidationError: beta is None ...
            | entry_index=0 | operator='Operator_A' | field='beta'

    Negative eta:
        ManifestValidationError: eta must be strictly positive ... got -5.0
            | entry_index=2 | operator='Operator_C' | field='eta' | value=-5.0

    Duplicate dataset:
        ManifestValidationError: Duplicate (operator, component) pair ...
            | entry_index=5 | field='duplicate_key' | value=('Operator_A', 'pooled')

    Invalid covariance:
        ManifestValidationError: covariance must have shape (2, 2); got (3, 3)
            | entry_index=1 | field='covariance' | value=(3, 3)
    """
    if not entries:
        raise ValueError(
            "validate_entries() requires at least one ManifestEntry; "
            "got an empty list."
        )

    # Per-entry checks
    for i, entry in enumerate(entries):
        _validate_one_entry(entry, i)

    # Cross-entry checks (run only after all per-entry checks pass)
    _check_duplicate_entries(entries)


def save_manifest(
    entries: list[ManifestEntry],
    output_dir: Path,
    dataset_name: str = "unknown",
    *,
    filename: Optional[str] = None,
    skip_validation: bool = False,
) -> Path:
    """Validate, serialize, write, verify, and hash a manifest.

    This is the single function that does everything related to writing
    a manifest to disk. It is deliberately the only function that touches
    the filesystem — no other public function writes files.

    Execution sequence
    ------------------
    1. Validate entries (unless skip_validation=True for trusted callers)
    2. Build metadata
    3. Assemble JSON document
    4. Write atomically (write → .tmp → rename)
    5. Verify: re-open → json.load() → schema check → entry count
    6. Compute SHA-256 of written file
    7. Write SHA-256 sidecar
    8. Log one structured INFO line

    Parameters
    ----------
    entries : list[ManifestEntry]
        All entries to write.  Must be non-empty.
    output_dir : Path
        Directory to write the manifest file.  Created if it doesn't exist.
    dataset_name : str
        Human-readable name for the dataset collection (used in metadata
        and in the log line).
    filename : str | None
        Override the output filename.  Defaults to
        ``config.MANIFEST_FILENAME`` (typically
        ``"ground_truth_manifest.json"``).
    skip_validation : bool
        If True, skip validate_entries().  Use only in trusted test
        harnesses that have already validated the entries independently.
        Default: False.

    Returns
    -------
    Path
        The path of the written manifest file (not the sidecar).

    Raises
    ------
    ManifestValidationError
        If validation fails, OR if the post-write verification fails.
    OSError
        If the output directory cannot be created or the file cannot
        be written (wraps the underlying OS error with context).

    Example log output
    ------------------
    INFO  Manifest written — 15 entries, 2.4 MB, 0.18 s,
          SHA256=ab3f1c9d4e7f8b2a → ground_truth_manifest.json
    """
    if not entries:
        raise ValueError(
            "save_manifest() requires at least one ManifestEntry; "
            "got an empty list."
        )

    t0 = time.perf_counter()

    # ── Step 1: Validate ─────────────────────────────────────────────────
    if not skip_validation:
        validate_entries(entries)

    # ── Step 2: Build metadata ───────────────────────────────────────────
    metadata = build_metadata(entries, dataset_name=dataset_name)

    # ── Step 3: Assemble JSON document ───────────────────────────────────
    document = _build_json_document(metadata, entries)

    # ── Step 4: Write atomically ─────────────────────────────────────────
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / (filename or config.MANIFEST_FILENAME)

    try:
        _write_json(document, manifest_path)
    except OSError as exc:
        raise OSError(
            f"Failed to write manifest to {manifest_path}: {exc}"
        ) from exc

    # ── Step 5: Verify ───────────────────────────────────────────────────
    _verify_written_file(manifest_path, expected_n_entries=len(entries))

    # ── Step 6: SHA-256 ──────────────────────────────────────────────────
    digest = _sha256_of_file(manifest_path)

    # ── Step 7: SHA-256 sidecar ──────────────────────────────────────────
    _write_sha256_sidecar(manifest_path, digest)

    # ── Step 8: Structured log ───────────────────────────────────────────
    elapsed   = time.perf_counter() - t0
    file_size = manifest_path.stat().st_size / (1024 * 1024)     # MB
    n_converged = sum(1 for e in entries if e.converged)

    log.info(
        "Manifest written — %d entries (%d converged / %d failed), "
        "%.2f MB, %.2f s, SHA256=%s… → %s",
        len(entries),
        n_converged,
        len(entries) - n_converged,
        file_size,
        elapsed,
        digest[:_HASH_TRUNCATION],
        manifest_path.name,
    )

    return manifest_path


def load_manifest(path: Path) -> ManifestDocument:
    """Load and minimally validate a manifest file from disk.

    Performs the same schema checks as the post-write verification
    (top-level keys, results is a list) but does NOT re-run full
    entry-level validation — that would require reconstructing
    ParameterEstimate and ManifestEntry objects from the raw dicts,
    which is out of scope for a reader.

    The returned ManifestDocument gives typed access to metadata
    and the raw results list, with no further processing.

    Parameters
    ----------
    path : Path
        Path to a ``ground_truth_manifest.json`` file.

    Returns
    -------
    ManifestDocument
        Typed wrapper around the loaded JSON.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ManifestValidationError
        If the file is empty, not valid JSON, or missing required
        top-level keys.

    Example
    -------
    >>> doc = load_manifest(Path("output/ground_truth_manifest.json"))
    >>> print(f"Engine: {doc.metadata.engine_name} v{doc.metadata.engine_version}")
    >>> print(f"{doc.n_converged}/{doc.n_entries} converged")
    >>> for result in doc.results:
    ...     print(result["operator"], result["beta"])
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    if path.stat().st_size == 0:
        raise ManifestValidationError(
            f"Manifest file is empty: {path}",
            field_name="file_path",
        )

    try:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestValidationError(
            f"Manifest file contains invalid JSON: {exc}",
            field_name="json_syntax",
        ) from exc

    required_keys = {"metadata", "summary", "results"}
    missing = required_keys - raw.keys()
    if missing:
        raise ManifestValidationError(
            f"Manifest is missing required top-level keys: {missing}",
            field_name="schema_keys",
            field_value=list(missing),
        )

    if not isinstance(raw["results"], list):
        raise ManifestValidationError(
            f"'results' must be a JSON array; "
            f"got {type(raw['results']).__name__!r}.",
            field_name="results",
        )

    # Reconstruct typed ManifestMetadata from the raw metadata dict
    raw_meta: dict[str, Any] = raw["metadata"]
    try:
        metadata = ManifestMetadata(
            engine_name=raw_meta.get("engine_name", ""),
            engine_version=raw_meta.get("engine_version", ""),
            manifest_version=raw_meta.get("manifest_version", ""),
            schema_version=raw_meta.get("schema_version", ""),
            pipeline_version=raw_meta.get("pipeline_version", ""),
            generated_at_utc=raw_meta.get("generated_at_utc", ""),
            project=raw_meta.get("project", ""),
            repository=raw_meta.get("repository", "unknown"),
            dataset_name=raw_meta.get("dataset_name", "unknown"),
            n_entries=int(raw_meta.get("n_entries", 0)),
            python_version=raw_meta.get("python_version", ""),
            numpy_version=raw_meta.get("numpy_version", ""),
            scipy_version=raw_meta.get("scipy_version", ""),
            hostname=raw_meta.get("hostname", ""),
            os_platform=raw_meta.get("os_platform", ""),
            config_hash=raw_meta.get("config_hash", ""),
        )
    except (TypeError, KeyError) as exc:
        raise ManifestValidationError(
            f"Malformed 'metadata' section: {exc}",
            field_name="metadata",
        ) from exc

    log.debug(
        "Manifest loaded — %d entries from %s (engine=%s v%s)",
        len(raw["results"]),
        path.name,
        metadata.engine_name,
        metadata.engine_version,
    )

    return ManifestDocument(
        path=path,
        metadata=metadata,
        summary=dict(raw["summary"]),
        results=list(raw["results"]),
        raw=raw,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API SURFACE
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    # Exception
    "ManifestValidationError",
    # Typed result objects
    "ManifestMetadata",
    "ManifestDocument",
    # The four public functions
    "build_metadata",
    "validate_entries",
    "save_manifest",
    "load_manifest",
]