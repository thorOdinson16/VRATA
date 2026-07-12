"""
local_contributions.py

Computes the four scalar sufficient statistics each operator must reveal
per Newton-Raphson round. These are the ONLY quantities that ever leave
an operator's local machine (as MPC secret shares) -- never raw (t, delta).

Reformulated in terms of x = t/eta (see score_function_approx.py for the
algebraic derivation of why this is valid and how eta^beta cancels out
of the final score function).

Contract with Person 2 (MPC layer):
    Input  : local (t, delta) arrays + current beta_k, eta_k   [stays local]
    Output : LocalContribution(n_f, S1_x, S2_x, S3)             [gets secret-shared]
"""

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class LocalContribution:
    """One operator's per-round contribution to the fleet-wide Newton update.

    S1_x = sum(x_i^beta)             over ALL observations, x_i = t_i/eta
    S2_x = sum(x_i^beta * ln(x_i))   over ALL observations
    S3   = sum(ln(t_i))              over FAILURES ONLY (exact, not x-based)
    n_f  = number of failures (uncensored) for this operator
    """
    n_f: int
    S1_x: float
    S2_x: float
    S3: float


def compute_local_contribution(
    time: NDArray[np.float64],
    event: NDArray[np.int8],
    beta: float,
    eta: float,
) -> LocalContribution:
    """Compute one operator's local partial sums for the current beta_k, eta_k.

    Parameters
    ----------
    time  : local lifetimes/censoring times (hours), shape (n,). Never shared.
    event : censoring indicator, 1=failure 0=censored, shape (n,). Never shared.
    beta  : current fleet-wide beta_k (public, broadcast each round).
    eta   : current fleet-wide eta_k (public, broadcast each round).

    Returns
    -------
    LocalContribution -- the only object that should ever be passed to
    the MPC secret-sharing layer.
    """
    if beta <= 0:
        raise ValueError(f"beta must be positive; got {beta}")
    if eta <= 0:
        raise ValueError(f"eta must be positive; got {eta}")
    if time.shape != event.shape:
        raise ValueError("time and event must have the same shape")

    x = time / eta
    x_beta = np.power(x, beta)
    log_x = np.log(x)

    failure_mask = event == 1

    S1_x = float(np.sum(x_beta))
    S2_x = float(np.sum(x_beta * log_x))
    S3 = float(np.sum(np.log(time[failure_mask]))) if np.any(failure_mask) else 0.0
    n_f = int(np.sum(failure_mask))

    return LocalContribution(n_f=n_f, S1_x=S1_x, S2_x=S2_x, S3=S3)


def aggregate_contributions(
    contributions: list[LocalContribution],
) -> LocalContribution:
    """Fleet-wide sum of per-operator contributions.

    In production this summation happens INSIDE the MPC protocol (Person 2's
    responsibility) -- operators never see each other's LocalContribution.
    This plain-sum version exists so Step 1 can be validated in pure Python
    before any MPC code exists.
    """
    return LocalContribution(
        n_f=sum(c.n_f for c in contributions),
        S1_x=sum(c.S1_x for c in contributions),
        S2_x=sum(c.S2_x for c in contributions),
        S3=sum(c.S3 for c in contributions),
    )