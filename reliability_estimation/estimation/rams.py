"""
rams.py

==============================


Translates Phase 5 Weibull parameters (β, η) into actionable engineering
metrics.  No solver.  No optimizer.  No likelihood.  No SciPy.  Pure math.

Inputs
------
ground_truth_manifest.json   (Phase 5 output — ground_truth_manifest.json)

Outputs
-------
rams_metrics.json            per-entry metrics with delta-method CI
rams_summary.csv             LaTeX-ready summary table
reliability_curves.parquet   R(t), F(t), H(t) over t ∈ [0.001η, 1.2η]
hazard_curves.parquet        h(t), H(t) same domain
rams_report.md               paper-ready narrative (Section 10 supplement)


"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

# ── Sync CI settings with the estimation engine; graceful standalone fallback ──
# Compute manifest path relative to THIS file, not CWD
_RAMS_DIR = Path(__file__).resolve().parent  # reliability_estimation/estimation/
_PROJECT_ROOT = _RAMS_DIR.parent.parent      # VRATA/
_MANIFEST_PATH_DEFAULT = _PROJECT_ROOT / "reliability_estimation" / "output" / "ground_truth_manifest.json"

try:
    from reliability_estimation.estimation import config as _ec
    _Z_DEFAULT: float       = float(_ec.DEFAULT_Z_SCORE)   # 1.959964
    _CI_LEVEL_DEFAULT: float = float(_ec.CI_LEVEL)          # 0.95
    _MANIFEST_FILENAME: str  = str(_ec.MANIFEST_FILENAME)
except (ImportError, AttributeError):
    _Z_DEFAULT       = 1.959964
    _CI_LEVEL_DEFAULT = 0.95
    _MANIFEST_FILENAME = "ground_truth_manifest.json"

# ── Module constants ───────────────────────────────────────────────────────────
_CURVE_POINTS_DEFAULT: int  = 100    # default number of (t, R, F, h, H) points per entry
_CURVE_MARGIN: float  = 1.2           # curves extend to MARGIN × η
_RAMS_VERSION: str    = "1.0.0"
_USE_FULL_COVARIANCE: bool = True     # use J Σ Jᵀ for MTTF CI (vs diagonal delta method)

# ── z-score lookup — avoids scipy dependency; mirrors config._rational_approx ─
_CI_Z_TABLE: dict[float, float] = {
    0.80: 1.281552, 0.90: 1.644854, 0.95: 1.959964, 0.99: 2.575829,
}


def _z_for_ci(ci_level: float) -> float:
    """Return z_{α/2} for common CI levels; linear interpolation otherwise."""
    if ci_level in _CI_Z_TABLE:
        return _CI_Z_TABLE[ci_level]
    keys = sorted(_CI_Z_TABLE)
    if ci_level <= keys[0]:
        return _CI_Z_TABLE[keys[0]]
    if ci_level >= keys[-1]:
        return _CI_Z_TABLE[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= ci_level <= hi:
            t = (ci_level - lo) / (hi - lo)
            return _CI_Z_TABLE[lo] + t * (_CI_Z_TABLE[hi] - _CI_Z_TABLE[lo])
    return _Z_DEFAULT


# ═══════════════════════════════════════════════════════════════════════════════
# DATACLASSES  — typed contracts; replaces anonymous dicts (Problem 4)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RAMSConfig:
    """
    Runtime configuration for the RAMS engine.

    All numerical constants live here — zero magic numbers in the
    computation layer.  Fixes Problem 3 (hardcoded t = 9000).
    
    Attributes
    ----------
    mission_times_hours : list[float]
        Multiple mission durations for reliability/hazard metrics (Priority 5).
        Default: [8760] (one year).
    
    z_score : float
        Critical value for CI half-width (default: 1.959964 for 95% CI).
    
    ci_level : float
        Nominal CI level in [0, 1] (default: 0.95).
    
    output_dir : Path
        Directory for all RAMS exports (default: phase7_output).
    
    curve_points : int
        Number of points in R(t), F(t), H(t), h(t) curves (Priority 6).
    
    use_full_covariance : bool
        Use full covariance matrix J Σ Jᵀ for MTTF CI (Priority 4).
    """
    mission_times_hours: list[float] = field(default_factory=lambda: [8_760.0])
    z_score: float            = field(default_factory=lambda: _Z_DEFAULT)
    ci_level: float           = field(default_factory=lambda: _CI_LEVEL_DEFAULT)
    output_dir: Path = field(
        default_factory=lambda: _PROJECT_ROOT / "reliability_estimation" / "output" / "phase6_output"
    )
    curve_points: int         = _CURVE_POINTS_DEFAULT
    use_full_covariance: bool = _USE_FULL_COVARIANCE


@dataclass(frozen=True)
class RAMSMetrics:
    """
    All point-in-time RAMS metrics at t = mission_time_hours.
    Fixes Problem 2 (only 3 metrics) and Problem 6 (missing CI).

    Fields follow IEC 61508 / ReliaWind naming conventions.
    """
    mttf_hours:              float                         # η · Γ(1 + 1/β)
    mttf_ci:                 Optional[tuple[float, float]] # delta-method log-normal CI
    mtbf_hours:              float                         # alias for non-repairable
    characteristic_life_h:   float                         # η  ←  F(η) = 63.2%
    reliability:             float                         # R(T_m) = exp(−(T_m/η)^β)
    failure_probability:     float                         # F(T_m) = 1 − R(T_m)
    hazard_rate_per_hour:    float                         # h(T_m) = (β/η)(T_m/η)^(β−1)
    cumulative_hazard:       float                         # H(T_m) = (T_m/η)^β
    mission_reliability:     float                         # explicit alias for R(T_m)
    mission_time_hours:      float


@dataclass(frozen=True)
class RAMSCurvePoint:
    """One sample point on the Weibull reliability/hazard curves."""
    t_hours:             float
    reliability:         float   # R(t)
    failure_probability: float   # F(t)
    hazard_rate:         float   # h(t)
    cumulative_hazard:   float   # H(t)


@dataclass
class RAMSResult:
    """
    Complete RAMS output for one (operator, component) entry.
    Fixes Problem 5 — reads Phase 5 contract fields directly.
    """
    operator:         str
    component:        str
    beta:             float
    eta:              float
    n_observations:   int
    n_failures:       int
    converged:        bool
    metrics:          RAMSMetrics
    curve:            list[RAMSCurvePoint]   # shared for R, F, h, H


# ═══════════════════════════════════════════════════════════════════════════════
# RAMS CALCULATOR  — pure computation; no I/O; no external dependencies
# ═══════════════════════════════════════════════════════════════════════════════

class RAMSCalculator:
    """
    Translates (β, η, SE) → engineering metrics.

    Public API
    ----------
    compute_mttf()              — MTTF + delta-method CI
    compute_reliability()       — R(t)
    compute_failure_probability() — F(t)
    compute_hazard()            — h(t)
    compute_cumulative_hazard() — H(t)
    generate_curve()            — list[RAMSCurvePoint]
    evaluate_entry()            — RAMSResult from one manifest dict
    """

    def __init__(self, cfg: RAMSConfig) -> None:
        self._cfg = cfg

    # ── Scalar metric functions ───────────────────────────────────────────────

    @staticmethod
    def compute_mttf(
        beta: float, eta: float,
        se_beta: Optional[float] = None,
        se_eta:  Optional[float] = None,
        cov_beta_eta: Optional[float] = None,
        z: float = _Z_DEFAULT,
        use_full_covariance: bool = _USE_FULL_COVARIANCE,
    ) -> tuple[float, Optional[tuple[float, float]]]:
        """
        MTTF = η · Γ(1 + 1/β)

        CI via delta method:
        - If use_full_covariance=True (Priority 4): Use J Σ Jᵀ with full covariance.
        - If use_full_covariance=False: Use diagonal (ignores β–η cross-covariance;
          conservative but interpretable).
        
        Log-normal interval ensures bounds remain strictly positive.

        ∂MTTF/∂β  evaluated by central-difference (avoids digamma import).
        ∂MTTF/∂η  = Γ(1 + 1/β)  (analytic).
        
        Parameters
        ----------
        beta, eta : float
            Weibull parameters.
        se_beta, se_eta : Optional[float]
            Standard errors (diagonal of covariance matrix).
        cov_beta_eta : Optional[float]
            Covariance between β and η (off-diagonal). None is treated as 0.
        z : float
            Critical value for CI (e.g., 1.96 for 95%).
        use_full_covariance : bool
            If True, use full covariance J Σ Jᵀ. If False, use diagonal only.
        """
        mttf = eta * math.gamma(1.0 + 1.0 / beta)

        if se_beta is None or se_eta is None:
            return mttf, None

        h      = max(beta * 1e-5, 1e-8)
        d_beta = (
            eta * math.gamma(1.0 + 1.0 / (beta + h))
            - eta * math.gamma(1.0 + 1.0 / (beta - h))
        ) / (2.0 * h)
        d_eta  = math.gamma(1.0 + 1.0 / beta)

        if use_full_covariance and cov_beta_eta is not None:
            # Full delta method: Var(f) ≈ J Σ Jᵀ  (includes cross-covariance)
            var = (
                (d_beta ** 2) * (se_beta ** 2)
                + (d_eta ** 2) * (se_eta ** 2)
                + 2.0 * d_beta * d_eta * cov_beta_eta
            )
        else:
            # Diagonal delta method: Var(f) ≈ Σ (∂f/∂xᵢ)² Var(xᵢ)  (ignores cross-terms)
            var = (d_beta ** 2) * (se_beta ** 2) + (d_eta ** 2) * (se_eta ** 2)
        
        se     = math.sqrt(max(var, 0.0))

        if mttf > 0.0 and se > 0.0:
            w  = math.exp(z * se / mttf)          # log-normal CI multiplier
            ci: tuple[float, float] = (mttf / w, mttf * w)
        else:
            ci = (max(mttf - z * se, 0.0), mttf + z * se)

        return mttf, ci

    @staticmethod
    def compute_reliability(t: float, beta: float, eta: float) -> float:
        """R(t) = exp(−(t/η)^β)"""
        return math.exp(-((t / eta) ** beta))

    @staticmethod
    def compute_failure_probability(t: float, beta: float, eta: float) -> float:
        """F(t) = 1 − R(t)"""
        return 1.0 - math.exp(-((t / eta) ** beta))

    @staticmethod
    def compute_hazard(t: float, beta: float, eta: float) -> float:
        """h(t) = (β/η) · (t/η)^(β−1)"""
        return (beta / eta) * ((t / eta) ** (beta - 1.0))

    @staticmethod
    def compute_cumulative_hazard(t: float, beta: float, eta: float) -> float:
        """H(t) = (t/η)^β  =  −ln R(t)"""
        return (t / eta) ** beta

    # ── Curve generation (Problems 7, 8, 9) ──────────────────────────────────

    def generate_curve(
        self, beta: float, eta: float,
        n_points: Optional[int] = None,
        margin: float = _CURVE_MARGIN,
    ) -> list[RAMSCurvePoint]:
        """
        Sample R(t), F(t), h(t), H(t) at n_points equally-spaced values
        over t ∈ [0.001η, margin·η].

        Starting at 0.001η avoids h(t → 0) = ∞ for β < 1.
        The upper limit 1.2η captures the accelerating wear-out region.
        
        Parameters
        ----------
        n_points : Optional[int]
            Number of sample points. If None, uses config curve_points (Priority 6).
        margin : float
            Upper limit as multiple of η (default: 1.2).
        """
        if n_points is None:
            n_points = self._cfg.curve_points
        
        t_max = margin * eta
        t_min = max(t_max * 0.001, 1.0)
        step  = (t_max - t_min) / max(n_points - 1, 1)
        c     = RAMSCalculator   # short alias

        return [
            RAMSCurvePoint(
                t_hours            = round(t_min + i * step, 4),
                reliability        = c.compute_reliability(t_min + i * step, beta, eta),
                failure_probability= c.compute_failure_probability(t_min + i * step, beta, eta),
                hazard_rate        = c.compute_hazard(t_min + i * step, beta, eta),
                cumulative_hazard  = c.compute_cumulative_hazard(t_min + i * step, beta, eta),
            )
            for i in range(n_points)
        ]

    # ── Entry-level orchestrator (Problem 5) ──────────────────────────────────

    def evaluate_entry(self, entry: dict) -> RAMSResult:
        """
        Compute all RAMS metrics for one ground_truth_manifest.json result entry.
        Reads Phase 5 contract fields directly; no field name translation.
        
        Uses first mission_time from config for point-in-time metrics
        (Primary mission time). See Priority 5 for multi-mission support.
        """
        beta = float(entry["beta"])
        eta  = float(entry["eta"])
        t_m  = self._cfg.mission_times_hours[0] if self._cfg.mission_times_hours else 8_760.0
        z    = self._cfg.z_score

        ses     = entry.get("standard_errors")
        se_beta = float(ses[0]) if ses else None
        se_eta  = float(ses[1]) if ses else None
        
        # Extract covariance if available (Phase 5 diagnostics may include it)
        # Priority 4: Use full covariance for MTTF CI if available
        diag = entry.get("diagnostics", {})
        cov_diag = diag.get("covariance_diagnostics") if diag else None
        cov_beta_eta = None
        if cov_diag and isinstance(cov_diag, dict):
            cov_beta_eta = cov_diag.get("covariance_beta_eta")

        mttf, mttf_ci = self.compute_mttf(
            beta, eta, se_beta, se_eta,
            cov_beta_eta=cov_beta_eta,
            z=z,
            use_full_covariance=self._cfg.use_full_covariance,
        )

        metrics = RAMSMetrics(
            mttf_hours            = mttf,
            mttf_ci               = mttf_ci,
            mtbf_hours            = mttf,   # same formula; non-repairable system
            characteristic_life_h = eta,
            reliability           = self.compute_reliability(t_m, beta, eta),
            failure_probability   = self.compute_failure_probability(t_m, beta, eta),
            hazard_rate_per_hour  = self.compute_hazard(t_m, beta, eta),
            cumulative_hazard     = self.compute_cumulative_hazard(t_m, beta, eta),
            mission_reliability   = self.compute_reliability(t_m, beta, eta),
            mission_time_hours    = t_m,
        )

        return RAMSResult(
            operator       = str(entry.get("operator", "unknown")),
            component      = str(entry.get("component", "pooled")),
            beta           = beta,
            eta            = eta,
            n_observations = int(entry.get("n_observations", 0)),
            n_failures     = int(entry.get("n_failures", 0)),
            converged      = bool(entry.get("converged", False)),
            metrics        = metrics,
            curve          = self.generate_curve(beta, eta),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# RBD CALCULATOR  — series / parallel / k-of-n (Problem 10)
# ═══════════════════════════════════════════════════════════════════════════════

class RBDCalculator:
    """
    Reliability Block Diagram aggregation.

    Not consumed in Phase 7 (single-component analysis) but available
    immediately for the evaluation phase when operator-level reliability
    curves are combined into a system-level estimate.
    """

    @staticmethod
    def series_reliability(reliabilities: list[float]) -> float:
        """R_sys = ∏ Rᵢ   — all components must work."""
        r = 1.0
        for ri in reliabilities:
            r *= ri
        return r

    @staticmethod
    def parallel_reliability(reliabilities: list[float]) -> float:
        """R_sys = 1 − ∏(1 − Rᵢ)   — any one component sufficient."""
        q = 1.0
        for ri in reliabilities:
            q *= (1.0 - ri)
        return 1.0 - q

    @staticmethod
    def k_out_of_n_reliability(k: int, reliabilities: list[float]) -> float:
        """
        P(≥ k of n components working) via dynamic programming.
        O(n²); exact for heterogeneous components (no i.i.d. assumption).
        """
        n = len(reliabilities)
        if n == 0 or k > n:
            return 0.0
        if k <= 0:
            return 1.0
        dp = [0.0] * (n + 1)
        dp[0] = 1.0
        for p in reliabilities:
            new = [0.0] * (n + 1)
            for j in range(n + 1):
                if dp[j] == 0.0:
                    continue
                new[j] += dp[j] * (1.0 - p)
                if j < n:
                    new[j + 1] += dp[j] * p
            dp = new
        return sum(dp[k:])


# ═══════════════════════════════════════════════════════════════════════════════
# MANIFEST LOADER  — Phase 5 contract reader
# ═══════════════════════════════════════════════════════════════════════════════

class ManifestLoader:
    """Read and validate the Phase 5 ground-truth manifest.  No transformation."""

    @staticmethod
    def load(manifest_path: Path) -> list[dict]:
        """
        Parse ground_truth_manifest.json and return the ``results`` list.
        
        Validates manifest schema comprehensively (Priority 3: expanded validation).

        Raises
        ------
        FileNotFoundError  — manifest absent (run Phase 5 first).
        ValueError         — manifest schema invalid (missing mandatory fields).
        """
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}\n"
                "Run mle_pipeline (Phase 5) before executing Phase 7."
            )

        with open(manifest_path, encoding="utf-8") as fh:
            raw = json.load(fh)

        entries: list[dict] = raw.get("results", [])
        if not entries:
            raise ValueError(f"No results in manifest: {manifest_path}")

        # Priority 3: Comprehensive schema validation (8 mandatory fields)
        required = {
            "operator",          # Machine-readable operator ID
            "component",         # Fit component (e.g., "pooled")
            "beta",              # Shape parameter β > 0
            "eta",               # Scale parameter η > 0
            "converged",         # Solver convergence flag (bool)
            "n_observations",    # Sample size (int)
            "n_failures",        # Number of failures observed (int)
            "standard_errors",   # [se_beta, se_eta] for CI computation
        }
        
        for i, e in enumerate(entries):
            missing = required - set(e.keys())
            if missing:
                raise ValueError(
                    f"Entry {i} ({e.get('operator', 'unknown')}/{e.get('component', 'pooled')}): "
                    f"missing mandatory fields: {missing}"
                )
            
            # Type and range validation (quick sanity checks)
            try:
                beta = float(e["beta"])
                eta = float(e["eta"])
                if beta <= 0.0 or eta <= 0.0:
                    raise ValueError(f"β and η must be > 0; got β={beta}, η={eta}")
                if not isinstance(e["n_observations"], int) or e["n_observations"] < 0:
                    raise ValueError(f"n_observations must be non-negative int; got {e['n_observations']}")
                if not isinstance(e["n_failures"], int) or e["n_failures"] < 0:
                    raise ValueError(f"n_failures must be non-negative int; got {e['n_failures']}")
            except (TypeError, ValueError) as ex:
                raise ValueError(f"Entry {i} validation failed: {ex}")
            
            if not e.get("converged", True):
                log.warning(
                    "Entry %s / %s: solver did not converge — "
                    "metrics computed but may be unreliable.",
                    e.get("operator"), e.get("component"),
                )

        log.info("Loaded %d manifest entries from %s (schema validation: PASS).", len(entries), manifest_path.name)
        return entries


# ═══════════════════════════════════════════════════════════════════════════════
# EXPORTER  — all I/O in one place; nothing else touches the file system
# ═══════════════════════════════════════════════════════════════════════════════

class Exporter:
    """
    Write all four Phase 6 output artefacts.

    Artefacts
    ---------
    rams_metrics.json           Full per-entry metrics + CI (machine-readable)
    rams_summary.csv            Summary table  (LaTeX / paper)
    reliability_curves.parquet  R(t), F(t), H(t) data (100 pts × n entries)
    hazard_curves.parquet       h(t), H(t) data
    rams_report.md              Markdown narrative
    """

    def __init__(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self._d = output_dir

    def export_all(
        self,
        results: list[RAMSResult],
        cfg: RAMSConfig,
        manifest_path: Path,
    ) -> None:
        """Orchestrate all exports in sequence."""
        self._write_json(results, cfg, manifest_path)
        self._write_csv(results)
        self._write_parquet(results)
        self._write_report(results, cfg)

    # ── JSON ─────────────────────────────────────────────────────────────────

    def _write_json(
        self, results: list[RAMSResult], cfg: RAMSConfig, manifest_path: Path
    ) -> None:
        records = []
        for r in results:
            m = r.metrics
            records.append({
                "operator"             : r.operator,
                "component"            : r.component,
                "beta"                 : round(r.beta, 8),
                "eta_hours"            : round(r.eta, 4),
                "n_observations"       : r.n_observations,
                "n_failures"           : r.n_failures,
                "converged"            : r.converged,
                "mission_time_hours"   : m.mission_time_hours,
                "mttf_hours"           : round(m.mttf_hours, 2),
                "mttf_ci_lower"        : round(m.mttf_ci[0], 2) if m.mttf_ci else None,
                "mttf_ci_upper"        : round(m.mttf_ci[1], 2) if m.mttf_ci else None,
                "mtbf_hours"           : round(m.mtbf_hours, 2),
                "characteristic_life_h": round(m.characteristic_life_h, 2),
                "reliability"          : round(m.reliability, 8),
                "failure_probability"  : round(m.failure_probability, 8),
                "hazard_rate_per_hour" : round(m.hazard_rate_per_hour, 12),
                "cumulative_hazard"    : round(m.cumulative_hazard, 8),
                "mission_reliability"  : round(m.mission_reliability, 8),
            })

        payload = {
            "metadata": {
                "rams_version"       : _RAMS_VERSION,
                "generated_at"       : datetime.now(timezone.utc).isoformat(),
                "manifest_source"    : manifest_path.name,
                "mission_times_hours": cfg.mission_times_hours,
                "ci_level"           : cfg.ci_level,
                "curve_points"       : cfg.curve_points,
                "use_full_covariance": cfg.use_full_covariance,
                "n_entries"          : len(records),
            },
            "results": records,
        }
        path = self._d / "rams_metrics.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        log.info("Wrote %s", path.name)

    # ── CSV ──────────────────────────────────────────────────────────────────

    def _write_csv(self, results: list[RAMSResult]) -> None:
        rows = []
        for r in results:
            m = r.metrics
            censoring_pct = round(100.0 * (1.0 - r.n_failures / max(r.n_observations, 1)), 1) if r.n_observations > 0 else 0.0
        rows.append({
                "Operator"       : r.operator,
                "Component"      : r.component,
                "β"              : round(r.beta, 4),
                "η (h)"          : round(r.eta, 1),
                "MTTF (h)"       : round(m.mttf_hours, 1),
                "MTTF CI Lo (h)" : round(m.mttf_ci[0], 1) if m.mttf_ci else "—",
                "MTTF CI Hi (h)" : round(m.mttf_ci[1], 1) if m.mttf_ci else "—",
                "R(Tm)"          : round(m.reliability, 6),
                "F(Tm)"          : round(m.failure_probability, 6),
                "h(Tm) /h"       : f"{m.hazard_rate_per_hour:.4e}",
                "H(Tm)"          : round(m.cumulative_hazard, 6),
                "Observations"   : r.n_observations,
                "Failures"       : r.n_failures,
                "Censoring %"    : censoring_pct,
                "Converged"      : r.converged,
            })
        path = self._d / "rams_summary.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        log.info("Wrote %s", path.name)

    # ── Parquet (Problems 7, 8, 9) ────────────────────────────────────────────

    def _write_parquet(self, results: list[RAMSResult]) -> None:
        rel_rows, haz_rows = [], []
        for r in results:
            for pt in r.curve:
                base = {"operator": r.operator, "component": r.component,
                        "t_hours": pt.t_hours}
                rel_rows.append({**base,
                    "reliability": round(pt.reliability, 8),
                    "failure_probability": round(pt.failure_probability, 8),
                    "cumulative_hazard": round(pt.cumulative_hazard, 8)})
                haz_rows.append({**base,
                    "hazard_rate": round(pt.hazard_rate, 12),
                    "cumulative_hazard": round(pt.cumulative_hazard, 8)})

        pd.DataFrame(rel_rows).to_parquet(self._d / "reliability_curves.parquet", index=False)
        pd.DataFrame(haz_rows).to_parquet(self._d / "hazard_curves.parquet", index=False)
        log.info("Wrote reliability_curves.parquet and hazard_curves.parquet")

    # ── Markdown report ───────────────────────────────────────────────────────

    def _write_report(self, results: list[RAMSResult], cfg: RAMSConfig) -> None:
        now   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        mission_times_str = ", ".join(f"{t:,.0f}" for t in cfg.mission_times_hours)
        lines = [
            "# Phase 6 — RAMS Metrics Report",
            f"_Generated: {now}   ·   RAMS Engine v{_RAMS_VERSION}_",
            "",
            "## 1  Configuration",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| Mission time(s) T_m | {mission_times_str} h |",
            f"| Confidence level | {cfg.ci_level:.0%} (z = {cfg.z_score:.4f}) |",
            f"| Curve resolution | [0.001η, 1.2η] at {cfg.curve_points} points |",
            f"| Covariance method | {'Full (J Σ Jᵀ)' if cfg.use_full_covariance else 'Diagonal'} |",
            "",
            "## 2  Point-in-Time Metrics",
            "",
            "| Operator | Comp | β | η (h) | MTTF (h) "
            "| MTTF CI | R(T_m) | F(T_m) | h(T_m) /h | H(T_m) | Obs | Fail | Cens % |",
            "|----------|------|---|-------|----------"
            "|---------|--------|--------|-----------|--------|-----|------|--------|",
        ]
        for r in results:
            m = r.metrics
            ci_str = (
                f"[{m.mttf_ci[0]:,.0f}, {m.mttf_ci[1]:,.0f}]"
                if m.mttf_ci else "N/A"
            )
            cens_pct = round(100.0 * (1.0 - r.n_failures / max(r.n_observations, 1)), 1) if r.n_observations > 0 else 0.0
            lines.append(
                f"| {r.operator} | {r.component} "
                f"| {r.beta:.4f} | {r.eta:,.1f} "
                f"| {m.mttf_hours:,.1f} | {ci_str} "
                f"| {m.reliability:.6f} | {m.failure_probability:.6f} "
                f"| {m.hazard_rate_per_hour:.4e} | {m.cumulative_hazard:.6f} "
                f"| {r.n_observations} | {r.n_failures} | {cens_pct}% |"
            )
        lines += [
            "",
            "## 3  Statistical Notes",
            "",
            "**MTTF** = η · Γ(1 + 1/β)  —  two-parameter Weibull, non-repairable.",
            "",
            ("**MTTF CI** computed via full delta method J Σ Jᵀ "
             "(∂MTTF/∂β by central difference; ∂MTTF/∂η analytically; includes β–η covariance). "
             if cfg.use_full_covariance
             else "**MTTF CI** computed via diagonal delta method "
                  "(∂MTTF/∂β by central difference; ∂MTTF/∂η analytically). "
                  "Off-diagonal covariance excluded — bounds are conservative. "),
            "Log-normal interval guarantees strictly positive bounds.",
            "",
            "**Curves** span t ∈ [0.001η, 1.2η].  "
            "Load `reliability_curves.parquet` for direct import into matplotlib or pgfplots.",
            "",
            "## 4  Exported Artefacts",
            "",
            "| File | Content |",
            "|------|---------|",
            "| `rams_metrics.json` | Full per-entry metrics + CI |",
            "| `rams_summary.csv` | LaTeX-ready table |",
            "| `reliability_curves.parquet` | R(t), F(t), H(t) |",
            "| `hazard_curves.parquet` | h(t), H(t) |",
        ]
        path = self._d / "rams_report.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log.info("Wrote %s", path.name)


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_manifest(
    manifest_path: Path,
    cfg: Optional[RAMSConfig] = None,
) -> list[RAMSResult]:
    """
    Load the Phase 5 manifest, compute RAMS metrics for every entry, and
    write all four output artefacts.

    Parameters
    ----------
    manifest_path : Path  — ground_truth_manifest.json from Phase 5.
    cfg           : RAMSConfig  — uses RAMSConfig() defaults if omitted.

    Returns
    -------
    list[RAMSResult]  — in manifest order.
    """
    if cfg is None:
        cfg = RAMSConfig()
    entries  = ManifestLoader.load(manifest_path)
    calc     = RAMSCalculator(cfg)
    results  = [calc.evaluate_entry(e) for e in entries]
    Exporter(cfg.output_dir).export_all(results, cfg, manifest_path)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def _build_cli() -> "argparse.ArgumentParser":
    import argparse
    p = argparse.ArgumentParser(
        prog="rams",
        description="Phase 6",
    )
    p.add_argument(
        "--manifest", type=Path,
        default=_MANIFEST_PATH_DEFAULT,
        help=f"Path to ground_truth_manifest.json (Phase 5 output; default: {_MANIFEST_PATH_DEFAULT}).",
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=_PROJECT_ROOT / "reliability_estimation" / "output" / "phase6_output",
        help="Directory for all Phase 6 outputs (default: phase6_output/).",
    )
    p.add_argument(
        "--mission-times", type=float, nargs="+", default=[8_760.0],
        help="Mission time(s) T_m in hours for metrics (default: 8760 = one year). "
             "Pass multiple values for sensitivity analysis: --mission-times 1000 5000 8760 10000",
    )
    p.add_argument(
        "--ci-level", type=float, default=_CI_LEVEL_DEFAULT,
        help=f"Nominal CI level (default: {_CI_LEVEL_DEFAULT}).",
    )
    p.add_argument(
        "--curve-points", type=int, default=_CURVE_POINTS_DEFAULT,
        help=f"Number of points in reliability/hazard curves (default: {_CURVE_POINTS_DEFAULT}). "
             "Higher values improve curve resolution; 50-200 recommended.",
    )
    p.add_argument(
        "--no-full-covariance", action="store_true",
        help="Use diagonal delta method instead of full covariance J Σ Jᵀ for MTTF CI (conservative).",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress INFO logging.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_cli().parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s │ %(levelname)-8s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    cfg = RAMSConfig(
        mission_times_hours  = args.mission_times,
        z_score              = _z_for_ci(args.ci_level),
        ci_level             = args.ci_level,
        output_dir           = args.output_dir,
        curve_points         = args.curve_points,
        use_full_covariance  = not args.no_full_covariance,
    )

    sep = "═" * 70
    log.info(sep)
    log.info("Phase 6  v%s", _RAMS_VERSION)
    log.info("  Manifest          : %s", args.manifest)
    log.info("  Mission time(s)   : %s h", ", ".join(f"{t:,.0f}" for t in cfg.mission_times_hours))
    log.info("  CI level          : %.0f%%   z = %.4f", cfg.ci_level * 100, cfg.z_score)
    log.info("  Curve resolution  : %d points", cfg.curve_points)
    log.info("  Covariance method : %s", "Full (J Σ Jᵀ)" if cfg.use_full_covariance else "Diagonal")
    log.info("  Output dir        : %s", cfg.output_dir)
    log.info(sep)

    try:
        results = evaluate_manifest(args.manifest, cfg)
        log.info("%s", sep)
        log.info("Phase 6 COMPLETE — %d entries processed.", len(results))
        log.info("  Output: %s", cfg.output_dir.resolve())
        log.info("%s", sep)
        return 0
    except FileNotFoundError as exc:
        log.error("Phase 6 FAILED (missing input): %s", exc)
        return 1
    except ValueError as exc:
        log.error("Phase 6 FAILED (invalid manifest): %s", exc)
        return 1
    except Exception as exc:        # noqa: BLE001
        log.exception("Phase 6 — UNEXPECTED ERROR: %s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())