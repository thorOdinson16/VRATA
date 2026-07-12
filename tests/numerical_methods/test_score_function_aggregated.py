"""
test_score_function_aggregated.py

Verifies score_function_aggregated.py produces identical output to the
existing validated score_function.py, using real project data.
"""

import sys
from pathlib import Path
import numpy as np
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from numerical_methods.solver.score_function import compute_score_function
from numerical_methods.solver.score_function_aggregated import (
    compute_score_function_aggregated,
    compute_eta_aggregated,
)


def load_data(path):
    failure_times, censored_times = [], []
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            t = float(row["time_to_event_hours"])
            (failure_times if int(row["event_observed"]) == 1 else censored_times).append(t)
    return np.array(failure_times), np.array(censored_times)


if __name__ == "__main__":
    failure_times, censored_times = load_data(
        "numerical_methods/exploration/synthetic_operator_data.csv"
    )
    n_f = len(failure_times)

    for beta in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        f_original, sums = compute_score_function(beta, failure_times, censored_times)
        f_aggregated = compute_score_function_aggregated(
            beta, sums["n_f"], sums["S1"], sums["S2"], sums["S3"]
        )
        diff = abs(f_original - f_aggregated)
        status = "OK" if diff < 1e-9 else "MISMATCH"
        print(f"beta={beta:.2f}  original={f_original:.6f}  aggregated={f_aggregated:.6f}  diff={diff:.2e}  [{status}]")

    beta_fixed = 2.0
    _, sums = compute_score_function(beta_fixed, failure_times, censored_times)
    eta_original = (sums["S1"] / n_f) ** (1.0 / beta_fixed)
    eta_aggregated = compute_eta_aggregated(beta_fixed, sums["n_f"], sums["S1"])
    print(f"\neta check @ beta={beta_fixed}: original={eta_original:.4f}  aggregated={eta_aggregated:.4f}")