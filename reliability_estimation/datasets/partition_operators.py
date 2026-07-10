"""
Stratified Multi-Objective Operator Partitioning
=================================================

Phase 3 of the GARUDA v3 pipeline: partitions turbines across operators
(A/B/C) such that failure counts, operating hours, event counts, turbine
counts, and per-component failure counts are simultaneously balanced.

Replaces the single-objective greedy (min failures, then min hours) with
a weighted multi-objective simulation: for every turbine, all candidate
operators are tentatively evaluated and the assignment that minimizes a
normalized, weighted variance score across five objectives is chosen.

Outputs:
    operator_assignments.parquet   - source-of-truth turbine -> operator map
    partition_report.csv           - paper-ready per-operator summary
    partition_metrics.json         - balance-quality statistics (var/std/CV)
    partition_metadata.json        - seed, algorithm, timestamp, version
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("partition_operators")

# --------------------------------------------------------------------------
# 1. Configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PartitionConfig:
    seed: int = 42
    algorithm_name: str = "Weighted Greedy Multi-Objective Optimization"
    version: str = "3.0.0"

    input_path: Path = Path("../../data/processed/care_canonical.parquet")
    output_dir: Path = Path("../../data/processed")

    operator_names: tuple = ("Operator_A", "Operator_B", "Operator_C")

    # Objective weights (Problem 5 / recommended scoring)
    w_failures: float = 2.0
    w_hours: float = 1.5
    w_turbines: float = 1.0
    w_events: float = 1.0
    w_components: float = 2.5

    eps: float = 1e-9

    # Statistical validation tolerances (Problem 10)
    max_failure_gap: int = 1          # max - min failures across operators
    max_hours_pct_gap: float = 0.10   # (max - min) / mean hours
    max_events_pct_gap: float = 0.10  # (max - min) / mean events
    require_all_operators_have_failures: bool = True

    hard_fail_on_violation: bool = False  # True -> raise; False -> log + continue


# --------------------------------------------------------------------------
# 2. Operator state
# --------------------------------------------------------------------------

@dataclass
class OperatorState:
    name: str
    turbines: List[str] = field(default_factory=list)
    failures: float = 0.0
    hours: float = 0.0
    events: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)

    def n_turbines(self) -> int:
        return len(self.turbines)

    def clone_with(self, row: pd.Series, component_cols: List[str]) -> "OperatorState":
        """Return a hypothetical copy of this state with `row` tentatively added."""
        new = OperatorState(
            name=self.name,
            turbines=self.turbines + [row.name],
            failures=self.failures + row["total_failures"],
            hours=self.hours + row["total_hours"],
            events=self.events + row["total_events"],
            components=dict(self.components),
        )
        for col in component_cols:
            new.components[col] = new.components.get(col, 0.0) + row.get(col, 0.0)
        return new


# --------------------------------------------------------------------------
# 3. Turbine profile construction
# --------------------------------------------------------------------------

def build_turbine_profiles(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    """Aggregate per-turbine failure/event/hour/component statistics."""
    failures_df = df[df["event_observed"] == 1]

    if not failures_df.empty:
        comp_counts = failures_df.groupby(["turbine_id", "component"]).size().unstack(fill_value=0)
    else:
        comp_counts = pd.DataFrame()

    profile = df.groupby("turbine_id").agg(
        total_events=("event_observed", "count"),
        total_failures=("event_observed", "sum"),
        total_hours=("time_to_event_hours", "sum"),
    )

    profile = profile.join(comp_counts).fillna(0)
    component_cols = comp_counts.columns.tolist() if not comp_counts.empty else []
    return profile, component_cols


# --------------------------------------------------------------------------
# 4. Component rarity (Problem 6)
# --------------------------------------------------------------------------

def compute_rarity_priority(profile: pd.DataFrame, component_cols: List[str], eps: float) -> pd.Series:
    """
    Score each turbine by how much of its failure history sits in globally
    rare components. Turbines holding rare-component failures are prioritized
    (assigned earlier) so no single operator can accidentally monopolize a
    scarce failure mode and starve the others of estimable Weibull data.
    """
    if not component_cols:
        return pd.Series(0.0, index=profile.index)

    global_counts = profile[component_cols].sum(axis=0)
    inverse_frequency = 1.0 / (global_counts + eps)

    # Higher score = more of this turbine's failures are in rare components.
    rarity_priority = (profile[component_cols] * inverse_frequency).sum(axis=1)
    return rarity_priority


# --------------------------------------------------------------------------
# 5. Multi-objective scoring (Problems 1-4)
# --------------------------------------------------------------------------

def _normalized_variance(values: List[float], eps: float) -> float:
    """Scale-invariant variance (squared coefficient of variation)."""
    arr = np.array(values, dtype=float)
    mean = arr.mean()
    var = arr.var()  # population variance
    return var / (mean ** 2 + eps)


def score_candidate(
    candidate_states: Dict[str, OperatorState],
    component_cols: List[str],
    cfg: PartitionConfig,
) -> float:
    """
    Compute the weighted, normalized multi-objective score for a hypothetical
    set of three operator states (one tentatively updated, two unchanged).
    Lower is better.
    """
    failures = [s.failures for s in candidate_states.values()]
    hours = [s.hours for s in candidate_states.values()]
    turbines = [s.n_turbines() for s in candidate_states.values()]
    events = [s.events for s in candidate_states.values()]

    var_failures = _normalized_variance(failures, cfg.eps)
    var_hours = _normalized_variance(hours, cfg.eps)
    var_turbines = _normalized_variance(turbines, cfg.eps)
    var_events = _normalized_variance(events, cfg.eps)

    if component_cols:
        comp_vars = []
        for col in component_cols:
            comp_vals = [s.components.get(col, 0.0) for s in candidate_states.values()]
            comp_vars.append(_normalized_variance(comp_vals, cfg.eps))
        var_components = float(np.mean(comp_vars))
    else:
        var_components = 0.0

    score = (
        cfg.w_failures * var_failures
        + cfg.w_hours * var_hours
        + cfg.w_turbines * var_turbines
        + cfg.w_events * var_events
        + cfg.w_components * var_components
    )
    return score


# --------------------------------------------------------------------------
# 6. Core partitioning algorithm
# --------------------------------------------------------------------------

def stratified_partition(cfg: PartitionConfig = PartitionConfig()) -> None:
    np.random.seed(cfg.seed)

    logger.info("Loading canonical dataset from %s", cfg.input_path)
    df = pd.read_parquet(cfg.input_path)

    profile, component_cols = build_turbine_profiles(df)
    logger.info("Built profiles for %d turbines across %d component types",
                len(profile), len(component_cols))

    rarity_priority = compute_rarity_priority(profile, component_cols, cfg.eps)
    profile = profile.assign(_rarity_priority=rarity_priority)

    # Sort: failure count desc -> rarity priority desc -> hours desc (Problems 1 & 6)
    profile = profile.sort_values(
        by=["total_failures", "_rarity_priority", "total_hours"],
        ascending=[False, False, False],
    )

    operators: Dict[str, OperatorState] = {
        name: OperatorState(name=name) for name in cfg.operator_names
    }

    # Evaluate every turbine against all candidate operators (Problem 4)
    for turbine_id, row in profile.iterrows():
        row = row.copy()
        row.name = turbine_id

        best_op_name = None
        best_score = np.inf

        for op_name in cfg.operator_names:
            hypothetical = dict(operators)
            hypothetical[op_name] = operators[op_name].clone_with(row, component_cols)

            score = score_candidate(hypothetical, component_cols, cfg)
            if score < best_score:
                best_score = score
                best_op_name = op_name

        operators[best_op_name] = operators[best_op_name].clone_with(row, component_cols)

    logger.info("Assignment complete. Turbine counts: %s",
                {name: op.n_turbines() for name, op in operators.items()})

    assignment_df = _build_assignment_df(operators)
    report_df, metrics = _build_report_and_metrics(operators, component_cols)

    _run_statistical_validation(operators, cfg)

    _export_all(assignment_df, report_df, metrics, cfg)


# --------------------------------------------------------------------------
# 7. Assignment / report / metrics construction
# --------------------------------------------------------------------------

def _build_assignment_df(operators: Dict[str, OperatorState]) -> pd.DataFrame:
    records = [
        {"turbine_id": t_id, "operator_id": op.name}
        for op in operators.values()
        for t_id in op.turbines
    ]
    return pd.DataFrame(records)


def _balance_stats(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=float)
    mean = arr.mean()
    std = arr.std()
    var = arr.var()
    cv = std / mean if mean > 0 else 0.0
    return {
        "values": arr.tolist(),
        "mean": float(mean),
        "std": float(std),
        "variance": float(var),
        "coefficient_of_variation": float(cv),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "range": float(arr.max() - arr.min()),
    }


def _build_report_and_metrics(
    operators: Dict[str, OperatorState],
    component_cols: List[str],
) -> tuple[pd.DataFrame, dict]:
    report_rows = []
    for op in operators.values():
        row = {
            "Operator": op.name,
            "Turbines": op.n_turbines(),
            "Failures": int(op.failures),
            "Total Events": int(op.events),
            "Operating Hours": round(op.hours, 2),
            "Failure %": f"{(op.failures / max(1, op.events)) * 100:.1f}%",
        }
        for col in component_cols:
            row[col] = int(op.components.get(col, 0.0))
        report_rows.append(row)

    report_df = pd.DataFrame(report_rows)
    cols = ["Operator", "Turbines", "Failures"] + component_cols + ["Total Events", "Operating Hours", "Failure %"]
    report_df = report_df[cols]

    # Problem 5 / 7: quantified balance metrics
    metrics = {
        "failures": _balance_stats([op.failures for op in operators.values()]),
        "hours": _balance_stats([op.hours for op in operators.values()]),
        "events": _balance_stats([op.events for op in operators.values()]),
        "turbines": _balance_stats([op.n_turbines() for op in operators.values()]),
        "components": {
            col: _balance_stats([op.components.get(col, 0.0) for op in operators.values()])
            for col in component_cols
        },
    }

    print("\n" + "=" * 80)
    print("PHASE 3: STRATIFIED RELIABILITY PARTITIONING REPORT")
    print("=" * 80)
    print(report_df.to_string(index=False))
    print("-" * 80)
    print(f"Failure CV: {metrics['failures']['coefficient_of_variation']:.4f}  "
          f"| Hours CV: {metrics['hours']['coefficient_of_variation']:.4f}  "
          f"| Events CV: {metrics['events']['coefficient_of_variation']:.4f}")
    print("=" * 80 + "\n")

    return report_df, metrics


# --------------------------------------------------------------------------
# 8. Statistical validation (Problem 10) - fail loudly, but report all violations
# --------------------------------------------------------------------------

def _run_statistical_validation(operators: Dict[str, OperatorState], cfg: PartitionConfig) -> None:
    failures = [op.failures for op in operators.values()]
    hours = [op.hours for op in operators.values()]
    events = [op.events for op in operators.values()]

    violations = []

    failure_gap = max(failures) - min(failures)
    if failure_gap > cfg.max_failure_gap:
        violations.append(
            f"Failure gap {failure_gap:.1f} exceeds tolerance {cfg.max_failure_gap}"
        )

    mean_hours = np.mean(hours)
    hours_pct_gap = (max(hours) - min(hours)) / mean_hours if mean_hours > 0 else 0.0
    if hours_pct_gap > cfg.max_hours_pct_gap:
        violations.append(
            f"Hours gap {hours_pct_gap:.1%} exceeds tolerance {cfg.max_hours_pct_gap:.1%}"
        )

    mean_events = np.mean(events)
    events_pct_gap = (max(events) - min(events)) / mean_events if mean_events > 0 else 0.0
    if events_pct_gap > cfg.max_events_pct_gap:
        violations.append(
            f"Events gap {events_pct_gap:.1%} exceeds tolerance {cfg.max_events_pct_gap:.1%}"
        )

    if cfg.require_all_operators_have_failures:
        zero_failure_ops = [op.name for op in operators.values() if op.failures == 0]
        if zero_failure_ops:
            violations.append(
                f"Operators with zero failures (cannot fit reliability model): {zero_failure_ops}"
            )

    if violations:
        message = "Statistical validation FAILED:\n  - " + "\n  - ".join(violations)
        if cfg.hard_fail_on_violation:
            raise ValueError(message)
        else:
            logger.warning(message)
    else:
        logger.info("Statistical validation PASSED: all balance tolerances satisfied.")


# --------------------------------------------------------------------------
# 9. Export (Problems 8 & 9)
# --------------------------------------------------------------------------

def _export_all(
    assignment_df: pd.DataFrame,
    report_df: pd.DataFrame,
    metrics: dict,
    cfg: PartitionConfig,
) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    assignment_path = cfg.output_dir / "operator_assignments.parquet"
    report_path = cfg.output_dir / "partition_report.csv"
    metrics_path = cfg.output_dir / "partition_metrics.json"
    metadata_path = cfg.output_dir / "partition_metadata.json"

    assignment_df.to_parquet(assignment_path, index=False)
    report_df.to_csv(report_path, index=False)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    metadata = {
        "seed": cfg.seed,
        "algorithm": cfg.algorithm_name,
        "version": cfg.version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "weights": {
            "failures": cfg.w_failures,
            "hours": cfg.w_hours,
            "turbines": cfg.w_turbines,
            "events": cfg.w_events,
            "components": cfg.w_components,
        },
        "validation_tolerances": {
            "max_failure_gap": cfg.max_failure_gap,
            "max_hours_pct_gap": cfg.max_hours_pct_gap,
            "max_events_pct_gap": cfg.max_events_pct_gap,
        },
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Exported:\n  %s\n  %s\n  %s\n  %s",
                assignment_path, report_path, metrics_path, metadata_path)


if __name__ == "__main__":
    stratified_partition(PartitionConfig())