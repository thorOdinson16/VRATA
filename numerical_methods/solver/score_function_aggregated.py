"""
score_function_aggregated.py

MPC-compatible reformulation of score_function.py.

compute_score_function() in score_function.py takes raw failure_times and
censored_times arrays as input — correct for centralized use, but incompatible
with the MPC design, where no operator's raw times ever leave its own machine.

This module provides the same score/eta formulas, but taking only the four
aggregated sufficient statistics (n_f, S1, S2, S3) as input — the exact
quantities MPC reveals after secure aggregation each round. No raw array
ever appears here.
"""


def compute_score_function_aggregated(beta: float, n_f: int, S1: float, S2: float, S3: float) -> float:
    """
    Same formula as score_function.compute_score_function, but operating on
    pre-aggregated fleet-wide sums instead of raw arrays.

    f(beta) = n_f/beta + S3 - n_f * (S2 / S1)
    """
    return (n_f / beta) + S3 - n_f * (S2 / S1)


def compute_eta_aggregated(beta: float, n_f: int, S1: float) -> float:
    """
    Same formula as newton_raphson_solver.compute_eta, but operating on
    pre-aggregated fleet-wide sums instead of raw arrays.

    eta(beta) = (S1 / n_f) ^ (1/beta)
    """
    return (S1 / n_f) ** (1.0 / beta)