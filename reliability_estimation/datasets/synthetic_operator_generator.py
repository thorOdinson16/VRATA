"""
reliability_estimation/datasets/synthetic_operator_generator.py

Phase 2 (partial): synthetic operator generation for heterogeneity testing.

A full neural CVAE (as sketched in the original proposal) was evaluated and
rejected: with only 3 real operators to condition on, a neural encoder/
decoder would not have enough data to learn a trustworthy latent space --
it would effectively memorize 3 clusters and produce unreliable output at
any (beta, eta) not matching one of those 3 real operators almost exactly.

This module is a validated parametric substitute that serves the same
purpose (generate synthetic operators with controllable, heterogeneous
Weibull reliability profiles) using methods appropriately sized for the
available data:

  - Component-category distribution: fit as a simple categorical
    distribution from the real dataset (a multinomial over ~11 known
    categories is a well-supported estimate from 45 real turbines; a
    neural generative model over the same data would not be).
  - Failure/censoring time: sampled DIRECTLY from Weibull(beta, eta) for
    a caller-specified target (beta, eta) -- this is the actual
    heterogeneity lever Phase 2 needs, and it is exactly, checkably
    correct by construction (see validate_synthetic_operator.py).

Output matches reliability_estimation.datasets.care_loader.CANONICAL_COLUMNS
exactly, so synthetic operators load through the existing real-data
pipeline (care_loader.py, prepare_survival_dataset.py, partition_operators.py)
with zero changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# Must match reliability_estimation.datasets.care_loader.CANONICAL_COLUMNS
# exactly -- kept as a literal copy (not imported) to avoid a hard dependency
# from this generator module back into care_loader.py's internal structure;
# a mismatch here will surface immediately and loudly at care_loader
# validation time (validate_required_columns), not silently.
CANONICAL_COLUMNS = [
    "operator_id",
    "turbine_id",
    "component",
    "time_to_event_hours",
    "event_observed",
]

# Pooled real-data component frequencies, from the actual CARE dataset,
# confirmed against the real pooled dataset (all three real operators,
# 45 rows total):
#   dfs = [pd.read_parquet(f"data/processed/operator_{x}_survival.parquet")
#          for x in ["a", "b", "c"]]
#   pd.concat(dfs)["component"].value_counts().to_dict()
# This is the DEFAULT distribution synthetic operators draw components
# from; callers may override with their own dict via
# component_distribution=... to construct a deliberately different
# maintenance profile for a specific synthetic operator.
DEFAULT_COMPONENT_DISTRIBUTION = {
    "Turbine": 27,
    "Bearing": 5,
    "Hydraulic": 5,
    "Pitch": 4,
    "Thermal": 3,
    "Gearbox": 2,
    "Transformer": 2,
    "Rotor": 2,
    "Blade": 2,
    "Lubrication": 2,
    "Control": 2,
    "Converter": 1,
    "Yaw": 1,
    "Brake": 1,
    "Cooling": 1,
}


@dataclass
class SyntheticOperatorSpec:
    """Specification for one synthetic operator's generation.

    beta, eta: target Weibull shape/scale -- this operator's censored MLE,
        fit on the generated data alone, should recover these values
        (see validate_synthetic_operator.py's acceptance test).
    n_turbines: how many synthetic turbines to generate for this operator.
    operator_id: label for this synthetic operator. Should not collide
        with real operator_id values (Operator_A/B/C) or other synthetic
        operators -- caller's responsibility; a naming convention like
        "Synthetic_D", "Synthetic_E", ... is recommended.
    censoring_quantile: the synthetic observation cutoff is set at this
        quantile of Weibull(beta, eta) itself, NOT a fixed hour value.
        This keeps the failure/censoring mix sensible regardless of what
        beta/eta is requested -- a fixed global horizon tuned to the real
        data's scale would over- or under-censor synthetic operators with
        very different reliability profiles. Default 0.70 means roughly
        70% of turbines are expected to have failed by the cutoff, 30%
        censored, when beta/eta match their own distribution (the actual
        observed split will vary with the specific random draw).
    component_distribution: optional override of the per-turbine
        component-category distribution for this specific operator.
        Defaults to DEFAULT_COMPONENT_DISTRIBUTION (pooled real data) if
        not given.
    turbine_id_prefix: synthetic turbine IDs are formed as
        f"{turbine_id_prefix}{i}" for i in range(n_turbines), to avoid
        collision with real turbine_id values (which are currently small
        bare integers as strings, e.g. "10", "11", "2").
    """

    operator_id: str
    beta: float
    eta: float
    n_turbines: int
    censoring_quantile: float = 0.70
    component_distribution: Optional[dict[str, int]] = None
    turbine_id_prefix: str = "SYN"

    def __post_init__(self) -> None:
        if self.beta <= 0:
            raise ValueError(f"beta must be positive; got {self.beta}")
        if self.eta <= 0:
            raise ValueError(f"eta must be positive; got {self.eta}")
        if self.n_turbines <= 0:
            raise ValueError(f"n_turbines must be positive; got {self.n_turbines}")
        if not (0.0 < self.censoring_quantile < 1.0):
            raise ValueError(
                f"censoring_quantile must be in (0, 1); got {self.censoring_quantile}"
            )


def _weibull_quantile(beta: float, eta: float, q: float) -> float:
    """Closed-form quantile function of Weibull(beta, eta).

    F(t) = 1 - exp(-(t/eta)^beta)  =>  F^{-1}(q) = eta * (-ln(1-q))^(1/beta)
    """
    return eta * (-np.log(1.0 - q)) ** (1.0 / beta)


def _sample_components(rng: np.random.Generator, n: int, distribution: dict[str, int]) -> np.ndarray:
    """Draw n component labels from a categorical distribution given as
    raw counts (normalized internally)."""
    categories = list(distribution.keys())
    counts = np.array([distribution[c] for c in categories], dtype=float)
    probs = counts / counts.sum()
    return rng.choice(categories, size=n, p=probs)


def generate_synthetic_operator(
    spec: SyntheticOperatorSpec,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Generate one synthetic operator's canonical-schema dataframe.

    Failure times are sampled directly from Weibull(spec.beta, spec.eta).
    A turbine is right-censored (event_observed=0) if its sampled failure
    time exceeds the censoring cutoff (spec.censoring_quantile-th quantile
    of the same Weibull distribution); its recorded time_to_event_hours is
    then the cutoff itself, not the (unobserved) sampled failure time --
    matching how right-censoring works in the real data (a censored
    turbine's recorded hours is "still running as of data collection",
    not a guess at when it will eventually fail.

    Returns
    -------
    pd.DataFrame with exactly CANONICAL_COLUMNS, ready to pass through
    care_loader.py / prepare_survival_dataset.py unchanged.
    """
    rng = rng if rng is not None else np.random.default_rng()

    distribution = spec.component_distribution or DEFAULT_COMPONENT_DISTRIBUTION

    cutoff = _weibull_quantile(spec.beta, spec.eta, spec.censoring_quantile)

    # Sample true (possibly unobserved) failure times via inverse-CDF
    # sampling from Weibull(beta, eta).
    u = rng.uniform(low=1e-12, high=1.0 - 1e-12, size=spec.n_turbines)
    true_failure_times = spec.eta * (-np.log(1.0 - u)) ** (1.0 / spec.beta)

    event_observed = (true_failure_times <= cutoff).astype(int)
    time_to_event_hours = np.where(event_observed == 1, true_failure_times, cutoff)

    components = _sample_components(rng, spec.n_turbines, distribution)
    turbine_ids = [f"{spec.turbine_id_prefix}{i}" for i in range(spec.n_turbines)]

    df = pd.DataFrame({
        "operator_id": spec.operator_id,
        "turbine_id": turbine_ids,
        "component": components,
        "time_to_event_hours": time_to_event_hours,
        "event_observed": event_observed,
    })

    return df[CANONICAL_COLUMNS]


def generate_synthetic_fleet(
    specs: list[SyntheticOperatorSpec],
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Generate and concatenate multiple synthetic operators into one
    canonical-schema dataframe, e.g. for constructing a heterogeneous
    multi-operator fleet to stress-test Newton-Raphson/MPC convergence
    beyond the real 3-operator dataset's range.

    Uses one shared rng across all operators (sequential draws) so the
    whole fleet's generation is reproducible from a single seed.
    """
    rng = rng if rng is not None else np.random.default_rng()

    operator_ids = [s.operator_id for s in specs]
    if len(operator_ids) != len(set(operator_ids)):
        raise ValueError(f"Duplicate operator_id values in specs: {operator_ids}")

    frames = [generate_synthetic_operator(spec, rng=rng) for spec in specs]
    return pd.concat(frames, ignore_index=True)[CANONICAL_COLUMNS]